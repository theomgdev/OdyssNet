"""
State payload codecs.

A codec decides how many bytes one `(dim,)` state costs at rest and how it is
reconstructed. The vault only ever hands a codec a contiguous `(rows, dim)`
float tensor and a matching byte view, so a new codec is two methods and a
registry entry.
"""

from typing import Protocol, runtime_checkable

import numpy as np
import torch


@runtime_checkable
class StateCodec(Protocol):
    """Encode/decode a batch of state vectors to and from raw bytes."""

    #: Stable identifier written into the shard header.
    codec_id: int
    name: str

    def payload_bytes(self, dim: int) -> int:
        """Bytes one encoded state of width `dim` occupies."""
        ...

    def encode(self, states: torch.Tensor) -> np.ndarray:
        """`(rows, dim)` float tensor -> `(rows, payload_bytes)` uint8 array."""
        ...

    def decode(self, raw: np.ndarray, dim: int) -> torch.Tensor:
        """`(rows, payload_bytes)` uint8 array -> `(rows, dim)` float32 tensor."""
        ...


class FloatCodec:
    """Passthrough at a chosen float width."""

    _DTYPES = {
        'fp32': (torch.float32, np.float32, 4, 1),
        'fp16': (torch.float16, np.float16, 2, 2),
        'bf16': (torch.bfloat16, None, 2, 3),
    }

    def __init__(self, precision: str = 'fp32'):
        if precision not in self._DTYPES:
            raise ValueError(
                f"precision must be one of {sorted(self._DTYPES)}, got {precision!r}")
        self.name = precision
        torch_dtype, np_dtype, size, codec_id = self._DTYPES[precision]
        self.torch_dtype = torch_dtype
        self.np_dtype = np_dtype
        self.elem_bytes = size
        self.codec_id = codec_id

    def payload_bytes(self, dim: int) -> int:
        return dim * self.elem_bytes

    def encode(self, states: torch.Tensor) -> np.ndarray:
        # bfloat16 has no numpy dtype, so it travels as its raw 2-byte pattern.
        packed = states.detach().to(torch.float32).to(self.torch_dtype).contiguous().cpu()
        # Explicit width rather than -1: an empty `(0, dim)` input leaves
        # nothing for reshape to infer a row size from.
        width = self.payload_bytes(states.shape[1]) if states.ndim == 2 else 0
        return packed.view(torch.uint8).numpy().reshape(states.shape[0], width)

    def decode(self, raw: np.ndarray, dim: int) -> torch.Tensor:
        flat = torch.from_numpy(np.ascontiguousarray(raw).reshape(-1))
        return flat.view(self.torch_dtype).reshape(-1, dim).to(torch.float32)


class Int8AffineCodec:
    """
    Per-state affine quantization: `q = round((x - zero) / scale)`.

    The scale and zero point are stored per state rather than per tier, so one
    outlier state cannot widen the range every other state is measured in.
    Costs `dim + 8` bytes against fp32's `4 * dim`.
    """

    codec_id = 10
    name = 'int8'

    def payload_bytes(self, dim: int) -> int:
        return dim + 8

    def encode(self, states: torch.Tensor) -> np.ndarray:
        x = states.detach().to(torch.float32).cpu()
        lo = x.amin(dim=1, keepdim=True)
        hi = x.amax(dim=1, keepdim=True)
        # A constant state has zero range; a unit scale keeps it exact.
        scale = ((hi - lo) / 255.0).clamp(min=1e-20)
        q = ((x - lo) / scale).round().clamp(0, 255).to(torch.uint8)
        params = torch.cat((scale, lo), dim=1).contiguous().view(torch.uint8)
        return torch.cat((q, params), dim=1).numpy()

    def decode(self, raw: np.ndarray, dim: int) -> torch.Tensor:
        raw = np.ascontiguousarray(raw).reshape(-1, dim + 8)
        q = torch.from_numpy(raw[:, :dim].copy()).to(torch.float32)
        params = torch.from_numpy(raw[:, dim:].copy()).view(torch.float32)
        scale, lo = params[:, :1], params[:, 1:]
        return q * scale + lo


_BY_NAME = {
    'fp32': lambda: FloatCodec('fp32'),
    'fp16': lambda: FloatCodec('fp16'),
    'bf16': lambda: FloatCodec('bf16'),
    'int8': Int8AffineCodec,
}


def build_codec(spec) -> StateCodec:
    """A codec from its name, or an already-built codec unchanged."""
    if isinstance(spec, str):
        if spec not in _BY_NAME:
            raise ValueError(
                f"unknown codec {spec!r}; expected one of {sorted(_BY_NAME)}")
        return _BY_NAME[spec]()
    if not isinstance(spec, StateCodec):
        raise TypeError(f"codec must be a name or a StateCodec, got {type(spec).__name__}")
    return spec


def codec_from_id(codec_id: int) -> StateCodec:
    """The codec a shard header names — how a store reopens its own bytes."""
    for factory in _BY_NAME.values():
        codec = factory()
        if codec.codec_id == codec_id:
            return codec
    raise ValueError(f"shard was written with unknown codec id {codec_id}")
