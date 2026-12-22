"""
Unit tests for odyssnet.core.network.OdyssNet.

Covers:
- Initialization (default, custom, auto-size)
- Weight initialisation strategies
- Activation and gate configurations
- Forward pass (pulse mode, stream mode, sequential, vocab)
- State management (reset, detach)
- Utility methods (get_num_params, regenerate_weak_weights, device property)
- Structural invariants (diagonal constraint on W)
- Sparse cores (the connectivity mask and its three guards)
"""

import pytest
import torch
import torch.nn as nn

from odyssnet import ChaosGrad, OdyssNet, OdyssNetTrainer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make(n=4, in_ids=None, out_ids=None, **kwargs):
    in_ids = in_ids or [0]
    out_ids = out_ids or [n - 1]
    return OdyssNet(num_neurons=n, input_ids=in_ids, output_ids=out_ids, device="cpu", **kwargs)


# ===========================================================================
# Initialisation
# ===========================================================================

class TestInitialisation:
    def test_default_construction(self):
        model = _make(4)
        assert model.num_neurons == 4
        assert model.input_ids == [0]
        assert model.output_ids == [3]

    def test_w_shape(self):
        model = _make(5)
        assert model.W.shape == (5, 5)

    def test_b_shape(self):
        model = _make(5)
        assert model.B.shape == (5,)

    def test_memory_feedback_shape(self):
        model = _make(5)
        assert model.memory_feedback.shape == (5,)

    def test_norm_is_rms_norm(self):
        model = _make(4)
        assert isinstance(model.norm, nn.RMSNorm)

    def test_w_diagonal_zero_after_init(self):
        model = _make(6)
        diag = model.W.diag()
        assert torch.all(diag == 0.0), "Diagonal of W must be zero after init"

    def test_state_shape(self):
        model = _make(4)
        assert model.state.shape == (1, 4)

    def test_auto_size_minus_one(self):
        model = OdyssNet(num_neurons=-1, input_ids=[0, 1], output_ids=[3], device="cpu")
        assert model.num_neurons == 4  # max(3) + 1

    def test_multiple_input_output_ids(self):
        model = OdyssNet(num_neurons=6, input_ids=[0, 1, 2], output_ids=[3, 4, 5], device="cpu")
        assert len(model.input_ids) == 3
        assert len(model.output_ids) == 3
        assert model.input_scale.shape == (3,)
        assert model.output_scale.shape == (3,)

    def test_pulse_mode_default_true(self):
        model = _make(4)
        assert model.pulse_mode is True

    def test_pulse_mode_off(self):
        model = _make(4, pulse_mode=False)
        assert model.pulse_mode is False

    @pytest.mark.parametrize("kwargs", [
        dict(input_ids=[0, 9], output_ids=[3]),
        dict(input_ids=[0], output_ids=[-1]),
    ])
    def test_ids_outside_the_core_raise(self, kwargs):
        with pytest.raises(ValueError, match="must lie in"):
            OdyssNet(num_neurons=4, device="cpu", **kwargs)

    def test_unknown_vocab_mode_raises(self):
        with pytest.raises(ValueError, match="vocab_mode"):
            _make(4, vocab_size=5, vocab_mode="discrte")


# ===========================================================================
# Weight Initialisation Strategies
# ===========================================================================

INIT_STRATEGIES = [
    "quiet",
    "micro_quiet",
    "micro_quiet_warm",   # used by mnist_record, mnist_reverse_record
    "classic",
    "xavier_uniform",
    "orthogonal",
    "zero",
    "one",
    "resonant",
    "uniform",
]


class TestWeightInit:
    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="xavier_unifrom"):
            _make(4, weight_init="xavier_unifrom")

    @pytest.mark.parametrize("strategy", INIT_STRATEGIES)
    def test_strategy_produces_finite_weights(self, strategy):
        model = _make(4, weight_init=strategy)
        assert torch.isfinite(model.W).all(), f"Non-finite values in W with strategy '{strategy}'"

    def test_zero_init_all_zeros(self):
        model = _make(4, weight_init="zero")
        # off-diagonal should be ~0 (init zeros, diagonal forced 0)
        off_diag = model.W.clone().fill_diagonal_(0.0)
        assert off_diag.abs().max().item() == pytest.approx(0.0, abs=1e-6)

    def test_resonant_spectral_radius_leq_one(self):
        model = _make(8, weight_init="resonant")
        with torch.no_grad():
            sigma_max = torch.linalg.matrix_norm(model.W, ord=2).item()
        assert sigma_max <= 1.0 + 1e-5, f"Spectral radius {sigma_max:.4f} > 1 for resonant init"

    def test_list_weight_init_overrides_slots(self):
        model = _make(4, weight_init=["quiet", "resonant", "quiet", "zero"])
        assert torch.isfinite(model.W).all()

    def test_single_string_expands_enc_dec(self):
        # 'resonant' as str -> enc_dec = 'quiet', core = 'resonant'
        model = _make(4, weight_init="resonant")
        assert model.core_weight_init == "resonant"
        assert model.enc_dec_weight_init == "quiet"


# ===========================================================================
# Activation Functions
# ===========================================================================

ACTIVATIONS = ["none", "tanh", "relu", "leaky_relu", "sigmoid", "gelu", "silu"]


class TestActivations:
    @pytest.mark.parametrize("act", ACTIVATIONS)
    def test_activation_forward_runs(self, act):
        model = _make(4, activation=act)
        x = torch.randn(2, 4)
        out, _ = model(x, steps=2)
        assert torch.isfinite(out).all()

    def test_unknown_activation_raises(self):
        with pytest.raises(ValueError):
            _make(4, activation="unknown_act")

    def test_list_activation_independent_slots(self):
        model = _make(4, activation=["none", "tanh", "tanh", "none"])
        assert isinstance(model.act, nn.Tanh)
        assert isinstance(model.enc_dec_act, nn.Identity)

    def test_three_element_activation_list(self):
        # Used by convergence_mnist_reverse_record.py
        model = _make(4, activation=["tanh", "tanh", "tanh"])
        assert isinstance(model.enc_dec_act, nn.Tanh)
        assert isinstance(model.act, nn.Tanh)
        assert isinstance(model.mem_act, nn.Tanh)
        x = torch.randn(2, 4)
        out, _ = model(x, steps=3)
        assert torch.isfinite(out).all()


# ===========================================================================
# Gate Configurations
# ===========================================================================

class TestGates:
    def test_no_gate_by_default(self):
        model = _make(4)
        assert model.input_gate is None
        assert model.output_gate is None
        assert model.core_gate is None

    def test_memory_gate_created_by_default(self):
        # Default gate = ['none', 'none', 'identity']
        model = _make(4)
        assert model.memory_gate is not None

    def test_sigmoid_gate_creates_all_params(self):
        model = _make(4, gate="sigmoid")
        assert model.input_gate is not None
        assert model.output_gate is not None
        assert model.core_gate is not None
        assert model.memory_gate is not None

    def test_none_gate_disables_all(self):
        model = _make(4, gate=["none", "none", "none"])
        assert model.input_gate is None
        assert model.core_gate is None
        assert model.memory_gate is None

    def test_gate_list_partial_override(self):
        model = _make(4, gate=["sigmoid", "none"])
        # enc_dec gate on, core off, memory uses default 'identity'
        assert model.input_gate is not None
        assert model.core_gate is None
        assert model.memory_gate is not None


# ===========================================================================
# Forward Pass
# ===========================================================================

class TestForward:
    def test_pulse_mode_output_shape(self):
        model = _make(4)
        x = torch.randn(2, 4)
        out, h = model(x, steps=3)
        # (batch, steps, neurons)
        assert out.shape == (2, 3, 4)
        assert h.shape == (2, 4)

    def test_single_step_returns_one_output(self):
        model = _make(4)
        x = torch.randn(2, 4)
        out, _ = model(x, steps=1)
        assert out.shape == (2, 1, 4)

    def test_stream_mode_sequential_input(self):
        # (Batch, Steps, Neurons) input with pulse_mode=False
        model = _make(4, pulse_mode=False)
        x = torch.randn(2, 5, 4)  # 5 sequential steps
        out, _ = model(x, steps=5)
        assert out.shape == (2, 5, 4)

    def test_output_neurons_scaled(self):
        model = _make(4, in_ids=[0], out_ids=[3])
        with torch.no_grad():
            model.output_scale.fill_(2.0)
        x = torch.randn(1, 4)
        out, _ = model(x, steps=1)
        # Output neurons should be scaled by 2
        assert out.shape[2] == 4  # full state returned; scaling applied only at out_ids

    def test_none_input_steps_from_state(self):
        model = _make(4)
        out, _ = model(None, steps=3)
        assert out.shape == (1, 3, 4)

    def test_initial_state_injection(self):
        model = _make(4)
        custom_state = torch.ones(2, 4)
        x = torch.randn(2, 4)
        out, h = model(x, steps=2, current_state=custom_state)
        assert out.shape == (2, 2, 4)
        assert h.shape == (2, 4)

    def test_dropout_disabled_in_eval(self):
        model = OdyssNet(num_neurons=4, input_ids=[0], output_ids=[3], device="cpu", dropout_rate=0.5)
        model.eval()
        x = torch.randn(4, 4)
        model.reset_state(batch_size=4)
        out1, _ = model(x, steps=3)
        model.reset_state(batch_size=4)
        out2, _ = model(x, steps=3)
        assert torch.allclose(out1, out2), "Eval mode must produce deterministic outputs"

    def test_gradient_flows_through_forward(self):
        model = _make(4)
        x = torch.randn(2, 4, requires_grad=False)
        model.reset_state(2)
        out, _ = model(x, steps=3)
        loss = out.sum()
        loss.backward()
        assert model.W.grad is not None
        assert model.B.grad is not None

    def test_non_pulse_2d_input_vco_pattern(self):
        # convergence_sine_wave.py: pulse_mode=False with a 2D (batch, neurons) input.
        # The input is held constant across all steps (continuous VCO mode).
        model = _make(4, pulse_mode=False)
        x = torch.randn(2, 4)
        out, h = model(x, steps=5)
        assert out.shape == (2, 5, 4)
        assert h.shape == (2, 4)

    def test_non_pulse_2d_all_steps_see_input(self):
        # In non-pulse 2D mode the cached input is injected every step,
        # so the output should differ from a zero-input run.
        model = _make(4, pulse_mode=False)
        x_nonzero = torch.ones(1, 4) * 5.0
        x_zero = torch.zeros(1, 4)
        model.reset_state(1)
        out_signal, _ = model(x_nonzero, steps=3)
        model.reset_state(1)
        out_zero, _ = model(x_zero, steps=3)
        assert not torch.allclose(out_signal, out_zero)

    def test_gradient_checkpointing_forward(self):
        # Used by experiment_llm.py; must produce finite outputs and allow backward.
        model = OdyssNet(
            num_neurons=4, input_ids=[0], output_ids=[3],
            device="cpu", gradient_checkpointing=True,
        )
        model.train()
        x = torch.randn(2, 4)
        out, _ = model(x, steps=3)
        assert torch.isfinite(out).all()
        out.sum().backward()
        assert model.W.grad is not None

    def test_return_sequence_false_shape(self):
        # return_sequence=False returns only the final step, saving VRAM.
        model = _make(4)
        x = torch.randn(2, 4)
        out_full, h_full = model(x, steps=5, return_sequence=True)
        model.reset_state(2)
        out_last, h_last = model(x, steps=5, return_sequence=False)
        # Full sequence: (B, T, N); last-only: (B, 1, N)
        assert out_full.shape == (2, 5, 4)
        assert out_last.shape == (2, 1, 4)
        # Both runs produce the same final hidden state
        assert torch.allclose(h_full, h_last, atol=1e-5)
        # The single output step matches the last step of the full run
        assert torch.allclose(out_last[:, 0, :], out_full[:, -1, :], atol=1e-5)

    def test_return_sequence_false_gradient_flows(self):
        # Gradients must flow through W when only the final step is collected.
        model = _make(4)
        model.train()
        x = torch.randn(2, 4)
        out, _ = model(x, steps=3, return_sequence=False)
        out.sum().backward()
        assert model.W.grad is not None


class TestIndexInput:
    """Integer input in direct mode: -1 is silence, else an index or a neuron ID."""

    def _model(self):
        torch.manual_seed(0)
        return _make(n=12, in_ids=[2, 5, 9], out_ids=[11])

    def test_local_indices_equal_the_dense_one_hot(self):
        model = self._model()
        tokens = torch.tensor([[0, 2], [-1, 1]])
        # Dense input is scaled by the forward pass itself.
        dense = torch.zeros(2, 2, 12)
        dense[0, 0, 2] = dense[0, 1, 9] = dense[1, 1, 5] = 1.0
        h0 = torch.zeros(2, 12)
        _, h_i = model(tokens, steps=2, current_state=h0)
        _, h_d = model(dense, steps=2, current_state=h0)
        assert torch.allclose(h_i, h_d, atol=1e-6)

    def test_neuron_ids_are_mapped_and_unknown_ids_dropped(self):
        model = self._model()
        # 9 is outside the local range [0, 3), so this step reads neuron IDs;
        # 4 is not an input neuron and injects nothing.
        h0 = torch.zeros(2, 12)
        _, h_id = model(torch.tensor([[9], [4]]), steps=3, current_state=h0)
        _, h_local = model(torch.tensor([[2], [-1]]), steps=3, current_state=h0)
        assert torch.equal(h_id, h_local)


# ===========================================================================
# Vocab / Projection Mode
# ===========================================================================

class TestVocabMode:
    def test_vocab_mode_output_shape(self):
        model = OdyssNet(
            num_neurons=8,
            input_ids=list(range(4)),
            output_ids=list(range(4, 8)),
            device="cpu",
            vocab_size=16,
            vocab_mode="discrete",
        )
        x = torch.randint(0, 16, (2, 5))  # (Batch, Seq)
        out, h = model(x, steps=5)
        # (batch, steps, vocab_size)
        assert out.shape == (2, 5, 16)

    def test_vocab_mode_continuous_proj(self):
        model = OdyssNet(
            num_neurons=8,
            input_ids=list(range(4)),
            output_ids=list(range(4, 8)),
            device="cpu",
            vocab_size=(16, 16),
            vocab_mode="continuous",
        )
        assert model.proj is not None
        assert model.embed is None

    def test_vocab_mode_hybrid(self):
        model = OdyssNet(
            num_neurons=8,
            input_ids=list(range(4)),
            output_ids=list(range(4, 8)),
            device="cpu",
            vocab_size=16,
            vocab_mode="hybrid",
        )
        assert model.proj is not None
        assert model.embed is not None

    def test_vocab_continuous_sequential_chunked_input(self):
        # convergence_mnist_record.py: continuous vocab with sequential 3D input
        # Input shape (batch, num_chunks, chunk_size) -> projected per chunk.
        model = OdyssNet(
            num_neurons=10,
            input_ids=list(range(3)),
            output_ids=list(range(3, 10)),
            device="cpu",
            vocab_size=[79, 10],
            vocab_mode="continuous",
        )
        x = torch.randn(4, 10, 79)   # (batch, 10 chunks, 79 pixels each)
        out, h = model(x, steps=10)
        assert out.shape == (4, 10, 10)

    def test_vocab_continuous_scalar_input_generation(self):
        # convergence_mnist_reverse_record.py: single scalar input, multi-step output
        model = OdyssNet(
            num_neurons=12,
            input_ids=[0, 1],
            output_ids=list(range(2, 8)),
            device="cpu",
            vocab_size=[1, 49],
            vocab_mode="continuous",
            activation=["tanh", "tanh", "tanh"],
            weight_init="micro_quiet_warm",
        )
        x = torch.randn(4, 1, 1)   # (batch, 1 step, 1 feature)
        out, h = model(x, steps=21)
        assert out.shape == (4, 21, 49)

    def test_vocab_discrete_tie_embeddings(self):
        # experiment_llm.py: tie_embeddings=True shares embed <-> output_decoder weights.
        model = OdyssNet(
            num_neurons=8,
            input_ids=list(range(4)),
            output_ids=list(range(4, 8)),
            device="cpu",
            vocab_size=16,
            vocab_mode="discrete",
            tie_embeddings=True,
        )
        # Tied: embed.weight and output_decoder.weight are the same tensor
        assert model.embed.weight is model.output_decoder.weight

    def test_vocab_discrete_sequential_token_input(self):
        # experiment_llm.py: integer token indices as (batch, seq_len) input.
        model = OdyssNet(
            num_neurons=8,
            input_ids=list(range(4)),
            output_ids=list(range(4, 8)),
            device="cpu",
            vocab_size=32,
            vocab_mode="discrete",
        )
        x = torch.randint(0, 32, (2, 6))   # (batch, seq_len) token ids
        out, h = model(x, steps=6)
        assert out.shape == (2, 6, 32)


# ===========================================================================
# State Management
# ===========================================================================

class TestStateManagement:
    def test_reset_state_zeros(self):
        model = _make(4)
        model.state = torch.ones(1, 4)
        model.reset_state(batch_size=3)
        assert model.state.shape == (3, 4)
        assert model.state.sum().item() == pytest.approx(0.0)

    def test_detach_state_breaks_grad(self):
        model = _make(4)
        x = torch.randn(1, 4, requires_grad=True)
        out, h = model(x, steps=2)
        # Store graded state
        model.state = h
        model.detach_state()
        assert not model.state.requires_grad

    def test_reset_state_default_batch_one(self):
        model = _make(4)
        model.reset_state()
        assert model.state.shape[0] == 1

    @pytest.mark.parametrize("vocab", [None, 5])
    def test_deepcopy_after_continuous_forward(self, vocab):
        """A continuous-input forward must not leave graph tensors on the model."""
        import copy
        model = _make(4, pulse_mode=False, vocab_size=vocab)
        x = torch.randn(2, 4) if vocab is None else torch.randint(0, vocab, (2, 3))
        model(x, steps=3)
        clone = copy.deepcopy(model)
        assert torch.equal(clone.W, model.W)


# ===========================================================================
# Diagonal Constraint
# ===========================================================================

class TestDiagonalConstraint:
    def test_w_diagonal_stays_zero_after_forward(self):
        model = _make(6)
        x = torch.randn(2, 6)
        model(x, steps=5)
        assert torch.all(model.W.diag() == 0.0)

    def test_w_diagonal_stays_zero_after_gradient_step(self):
        model = _make(6)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.randn(2, 6)
        out, _ = model(x, steps=3)
        out.sum().backward()
        opt.step()
        assert torch.all(model.W.diag() == 0.0)


# ===========================================================================
# Sparse Core
# ===========================================================================

class TestSparseCore:
    def test_a_dense_core_has_no_mask_to_save(self):
        for density in (None, 1.0):
            model = _make(6, density=density)
            assert model.W_mask is None and model.density is None
            assert "W_mask" not in model.state_dict()

    def test_a_sparse_core_is_the_dense_one_masked(self):
        """One variable: the mask draws nothing from the seed's stream, so the
        same seed gives the same core, cut and rescaled, and the same
        everything built after it."""
        kw = dict(in_ids=list(range(8)), attn_heads=1, attn_head_dim=4)
        torch.manual_seed(3)
        dense, after_dense = _make(40, **kw), torch.rand(4)
        torch.manual_seed(3)
        sparse, after_sparse = _make(40, density=0.25, **kw), torch.rand(4)
        assert torch.equal(after_dense, after_sparse)
        assert torch.equal(sparse.W, dense.W * sparse.W_mask / sparse.density ** 0.5)
        assert torch.equal(sparse.attn.q_proj.weight, dense.attn.q_proj.weight)

    def test_absent_synapses_are_not_parameters(self):
        model = _make(200, density=0.1)
        assert not model.W_mask.diagonal().any()
        assert abs(model.density - 0.1) < 0.01
        raw = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert model.get_num_params() == raw - int((~model.W_mask).sum())

    def test_absent_synapses_stay_zero_through_training(self):
        model = _make(30, in_ids=list(range(6)), density=0.3)
        trainer = OdyssNetTrainer(model, device="cpu", synaptic_noise=1e-3,
                                  gradient_persistence=0.5)
        before = model.W.detach().clone()
        x, y = torch.randn(8, 6), torch.randn(8, 1)
        for _ in range(5):
            trainer.train_batch(x, y, thinking_steps=4)
        assert torch.all(model.W[~model.W_mask] == 0.0)
        assert (model.W != before)[model.W_mask].all()

    def test_the_hook_masks_the_gradient(self):
        model = _make(20, density=0.3)
        out, _ = model(torch.randn(3, 20), steps=4)
        out.sum().backward()
        assert torch.all(model.W.grad[~model.W_mask] == 0.0)
        assert model.W.grad[model.W_mask].abs().sum() > 0

    def test_chaosgrad_holds_the_mask_on_its_own(self):
        model = _make(20, density=0.3)
        opt = ChaosGrad.from_model(model, lr=1e-2)
        absent = ~model.W_mask
        with torch.no_grad():
            model.W.normal_()                   # written past every guard
        for p in model.parameters():
            p.grad = torch.randn_like(p)        # never passes the hook
        opt.step()
        assert torch.all(model.W[absent] == 0.0)
        # An absent synapse leaves no trace in the moments either.
        assert torch.all(opt.state[model.W]['exp_avg'][absent] == 0.0)

    def test_the_trainer_holds_the_mask_behind_a_plain_optimizer(self):
        model = _make(20, in_ids=list(range(4)), density=0.3)
        model.W.register_hook(lambda g: g + 1.0)    # leaks onto absent synapses
        trainer = OdyssNetTrainer(model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                                  device="cpu")
        trainer.train_batch(torch.randn(3, 4), torch.randn(3, 1), thinking_steps=3)
        assert torch.all(model.W[~model.W_mask] == 0.0)

    def test_revive_never_creates_a_synapse(self):
        model = _make(30, density=0.3)
        live = int(model.W_mask.sum())
        with torch.no_grad():
            model.W.zero_()
        revived, _ = model.regenerate_weak_weights(threshold=0.01)
        assert revived == live
        assert torch.all(model.W[~model.W_mask] == 0.0)
        assert torch.all(model.W[model.W_mask] != 0.0)
        # A share is a share of the synapses that exist.
        revived, _ = model.regenerate_weak_weights(percentage=0.5)
        assert abs(revived - live / 2) <= 1

    @pytest.mark.parametrize("density", [0.0, -0.5, 1.5])
    def test_density_outside_the_unit_interval_raises(self, density):
        with pytest.raises(ValueError, match="density"):
            _make(6, density=density)

    def test_a_plastic_sparse_core_is_refused(self):
        with pytest.raises(ValueError, match="plastic"):
            _make(6, density=0.5, hebb_type="temporal")


# ===========================================================================
# Utility Methods
# ===========================================================================

class TestUtilityMethods:
    def test_get_num_params_excludes_diagonal(self):
        model = _make(4)
        n_params = model.get_num_params()
        # W diagonal (4 values) excluded
        raw = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_params == raw - model.W.shape[0]

    def test_get_num_params_frozen_core(self):
        model = _make(4)
        model.W.requires_grad_(False)
        raw = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert model.get_num_params() == raw

    def test_regenerate_weak_weights_returns_counts(self):
        model = _make(6)
        with torch.no_grad():
            model.W.data.fill_(0.001)
            model.W.fill_diagonal_(0.0)
        revived, total = model.regenerate_weak_weights(threshold=0.01)
        assert revived >= 0
        assert total == model.get_num_params()

    def test_regenerate_diagonal_not_revived(self):
        model = _make(6)
        with torch.no_grad():
            model.W.data.fill_(0.0)  # All weak including diagonal
        model.regenerate_weak_weights(threshold=0.01)
        assert torch.all(model.W.diag() == 0.0)

    def test_regenerate_percentage_mode(self):
        model = _make(6)
        revived, total = model.regenerate_weak_weights(percentage=0.1)
        assert revived >= 0

    def test_device_property_returns_w_device(self):
        model = _make(4)
        assert model.device == model.W.device


# ===========================================================================
# Hebbian Learning
# ===========================================================================

class TestHebbian:
    def test_disabled_by_default(self):
        model = _make(4)
        assert model.hebb_type is None
        assert model.t_hebb_factor is None
        assert model.t_hebb_decay is None
        assert model.s_hebb_factor is None
        assert model.s_hebb_decay is None
        assert not hasattr(model, 't_hebb_state_W')
        assert not hasattr(model, 's_hebb_state_W')

    def test_temporal_only_parameters_created(self):
        model = _make(4, hebb_type="temporal", hebb_res="global")
        assert model.hebb_type == "temporal"
        assert isinstance(model.t_hebb_factor, nn.Parameter)
        assert isinstance(model.t_hebb_decay, nn.Parameter)
        assert model.s_hebb_factor is None
        assert model.s_hebb_decay is None
        assert hasattr(model, 't_hebb_state_W')
        assert not hasattr(model, 's_hebb_state_W')

    def test_spatial_only_parameters_created(self):
        model = _make(4, hebb_type="spatial", hebb_res="global")
        assert model.hebb_type == "spatial"
        assert isinstance(model.s_hebb_factor, nn.Parameter)
        assert isinstance(model.s_hebb_decay, nn.Parameter)
        assert model.t_hebb_factor is None
        assert model.t_hebb_decay is None
        assert hasattr(model, 's_hebb_state_W')
        assert not hasattr(model, 't_hebb_state_W')

    def test_both_mode_parameters_created(self):
        model = _make(4, hebb_type="both", hebb_res="global")
        assert model.hebb_type == "both"
        assert isinstance(model.t_hebb_factor, nn.Parameter)
        assert isinstance(model.s_hebb_factor, nn.Parameter)
        assert hasattr(model, 't_hebb_state_W')
        assert hasattr(model, 's_hebb_state_W')

    def test_buffer_shapes(self):
        model = _make(6, hebb_type="both", hebb_res="global")
        assert model.t_hebb_state_W.shape == (6, 6)
        assert model.s_hebb_state_mem.shape == (6,)

    def test_initial_factor_bounds(self):
        # sigmoid(-3.0) ≈ 0.047, sigmoid(2.2) ≈ 0.90
        model = _make(4, hebb_type="both", hebb_res="global")
        lr  = torch.sigmoid(model.t_hebb_factor).item()
        ret = torch.sigmoid(model.s_hebb_decay).item()
        assert 0.0 < lr < 0.15
        assert 0.85 < ret < 1.0

    def test_forward_runs_with_hebbian(self):
        model = _make(4, hebb_type="both", hebb_res="global")
        x = torch.randn(2, 4)
        out, h = model(x, steps=3)
        assert out.shape == (2, 3, 4)
        assert torch.isfinite(out).all()

    def test_state_updates_after_forward(self):
        model = _make(4, hebb_type="both", hebb_res="global")
        x = torch.randn(2, 4)
        model(x, steps=3)
        # Hebbian state must be non-zero after a non-trivial forward pass.
        assert model.t_hebb_state_W.abs().sum().item() > 0.0
        assert model.s_hebb_state_mem.abs().sum().item() > 0.0

    def test_diagonal_zero_in_hebb_state_w(self):
        # hebb_state_W must mirror the W diagonal constraint.
        model = _make(6, hebb_type="both", hebb_res="global")
        x = torch.randn(2, 6)
        model(x, steps=10)
        assert model.t_hebb_state_W.diagonal().abs().max().item() == 0.0
        assert model.s_hebb_state_W.diagonal().abs().max().item() == 0.0

    def test_gradient_flows_to_factors(self):
        model = _make(4, hebb_type="both", hebb_res="global")
        model.train()
        x = torch.randn(2, 4)
        out, _ = model(x, steps=3)
        out.sum().backward()
        assert model.t_hebb_factor.grad is not None
        assert model.s_hebb_factor.grad is not None
        assert torch.isfinite(model.t_hebb_factor.grad).all()

    def test_reset_clears_hebb_state(self):
        # Verify that reset_state() zeroes buffers for all active hebb_type modes.
        for htype in ("temporal", "spatial", "both"):
            model = _make(4, hebb_type=htype, hebb_res="global")
            x = torch.randn(2, 4)
            model(x, steps=3)
            if htype in ("temporal", "both"):
                assert model.t_hebb_state_W.abs().sum().item() > 0.0
            model.reset_state()
            if htype in ("temporal", "both"):
                assert model.t_hebb_state_W.abs().sum().item() == 0.0
            if htype in ("spatial", "both"):
                assert model.s_hebb_state_W.abs().sum().item() == 0.0

    def test_gradient_checkpointing_compatible(self):
        model = OdyssNet(
            num_neurons=4, input_ids=[0], output_ids=[3],
            device="cpu", gradient_checkpointing=True, hebb_type="both", hebb_res="global"
        )
        model.train()
        x = torch.randn(2, 4)
        out, _ = model(x, steps=3)
        assert torch.isfinite(out).all()
        out.sum().backward()
        assert model.t_hebb_factor.grad is not None

    def test_gradient_checkpointing_matches_plain(self):
        # Recompute must be exact: same outputs, same gradients, same trace.
        def run(ckpt):
            torch.manual_seed(11)
            model = _make(6, hebb_type="both", hebb_res="neuron",
                          gradient_checkpointing=ckpt)
            with torch.no_grad():          # the gain is zero-initialized
                model.hebb_norm.weight.fill_(0.6)
            model.train()
            torch.manual_seed(3)
            x = torch.randn(2, 6)
            out, _ = model(x, steps=4)
            out.pow(2).mean().backward()
            grads = {n: p.grad.clone() for n, p in model.named_parameters()
                     if p.grad is not None}
            return out, grads, model.t_hebb_state_W.clone()

        out_a, grads_a, trace_a = run(False)
        out_b, grads_b, trace_b = run(True)
        assert torch.equal(out_a, out_b)
        assert torch.equal(trace_a, trace_b)
        assert grads_a.keys() == grads_b.keys()
        for name in grads_a:
            assert torch.equal(grads_a[name], grads_b[name]), name

    def test_trace_read_is_replay_safe(self):
        # The read is recomputed in the backward pass, by which time the history
        # holds every later write too. It must mask itself back to what it saw:
        # counting the then-live write both as live and as history is the whole
        # difference between a correct gradient and a plausible one.
        from odyssnet.core.plasticity import PlasticTrace

        torch.manual_seed(4)
        paths, batch, n, steps = 1, 2, 6, 5
        lr = torch.rand(paths, n) * 0.3 + 0.1
        ret = torch.rand(paths, n) * 0.4 + 0.5
        carry = torch.randn(paths, n, n) * 0.1
        carry -= torch.diag_embed(carry.diagonal(dim1=-2, dim2=-1))
        gain, core = torch.rand(n) + 0.5, torch.randn(n, n) * 0.1
        core.fill_diagonal_(0.0)
        states = [torch.randn(batch, n) for _ in range(steps + 1)]

        trace = PlasticTrace(lr=lr, ret=ret, carry=carry, gain=gain, core=core,
                             steps=steps, batch=batch, dtype=torch.float32)
        seen = []
        for t in range(steps):
            pos, kept = trace.retired + (trace.live_c is not None), trace.retired
            live_c = (trace.live_c if trace.live_c is not None
                      else states[t].new_zeros(paths, batch, n))
            live_h = (trace.live_h if trace.live_h is not None
                      else torch.zeros_like(states[t]))
            out, rms = trace._read(states[t], live_c, live_h, lr, ret, gain,
                                   pos, kept)
            seen.append((states[t], live_c.clone(), live_h.clone(), pos, kept,
                         out.clone()))
            trace.live_gate = trace._gate(rms)
            trace.write(states[t].unsqueeze(0), states[t + 1])

        trace.finish()                       # every slot is written by now
        for h, live_c, live_h, pos, kept, before in seen:
            again, _ = trace._read(h, live_c, live_h, lr, ret, gain, pos, kept)
            assert torch.equal(again, before)

    def test_trace_pools_the_batch(self):
        # The buffer holds the batch mean of the per-example traces, which is
        # what lets a batch be read as a colony. Running rows together and
        # running them apart then averaging must agree.
        def buffer_of(x):
            torch.manual_seed(6)
            model = _make(8, hebb_type="temporal", hebb_res="neuron")
            with torch.no_grad():
                model.hebb_norm.weight.fill_(0.6)
            model.reset_state(x.shape[0])
            with torch.no_grad():
                model(x, steps=4, current_state=torch.zeros(x.shape[0], 8))
            return model.t_hebb_state_W.clone()

        torch.manual_seed(7)
        rows = torch.randn(4, 8)
        together = buffer_of(rows)
        apart = torch.stack([buffer_of(rows[i:i + 1]) for i in range(4)]).mean(0)
        assert torch.allclose(together, apart, atol=1e-6)
        assert torch.equal(together.diagonal(), torch.zeros(8))

    def test_trace_holds_no_matrix(self):
        # The point of the form: the graph never holds a (B, N, N) tensor, and
        # what it does hold grows with the step count, not with its square.
        n, batch = 16, 2

        def held(steps):
            model = _make(n, hebb_type="both", hebb_res="neuron")
            model.train()
            sizes = []

            def pack(t):
                sizes.append(t.numel())
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
                out, _ = model(torch.randn(batch, n), steps=steps)
                out.sum()
            return max(sizes), sum(sizes)

        biggest, short = held(4)
        _, long = held(8)
        assert biggest < batch * n * n
        assert long < 3 * short          # linear in steps, not quadratic

    def test_trace_survives_autocast(self):
        # The trace is contractions, and autocast puts contractions in half
        # whatever their inputs are. Its constants are built inside the forward
        # pass, so they need the float32 guard the step already has -- and the
        # second call is what exercises it, once the buffer is non-zero.
        model = _make(12, hebb_type="both", hebb_res="neuron")
        model.train()
        x = torch.randn(3, 12)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            for _ in range(2):
                out, _ = model(x, steps=4)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        assert torch.isfinite(model.t_hebb_state_W).all()
        assert model.t_hebb_state_W.dtype == torch.float32

    def test_invalid_hebb_type_raises(self):
        with pytest.raises(ValueError):
            _make(4, hebb_type="invalid")
            
    def test_invalid_hebb_res_raises(self):
        with pytest.raises(ValueError):
            _make(4, hebb_type="both", hebb_res="invalid")


# ===========================================================================
# Heterogeneous Hebbian Resolutions
# ===========================================================================

class TestHebbianTypes:
    def test_none_no_params(self):
        model = _make(6)
        assert model.hebb_type is None
        assert model.t_hebb_factor is None

    def test_global_scalar_shape(self):
        model = _make(6, hebb_type="both", hebb_res="global")
        assert model.t_hebb_factor.shape == torch.Size([])
        assert model.s_hebb_decay.shape  == torch.Size([])

    def test_neuron_vector_shape(self):
        n = 6
        model = _make(n, hebb_type="both", hebb_res="neuron")
        assert model.t_hebb_factor.shape == (n,)
        assert model.s_hebb_decay.shape  == (n,)

    def test_neuron_gradient_flows_to_factor_vector(self):
        model = _make(4, hebb_type="temporal", hebb_res="neuron")
        model.train()
        x = torch.randn(2, 4)
        out, _ = model(x, steps=3)
        out.sum().backward()
        assert model.t_hebb_factor.grad is not None
        assert model.t_hebb_factor.grad.shape == (4,)
        assert torch.isfinite(model.t_hebb_factor.grad).all()


# ===========================================================================
# Hebbian repair: the properties the 3.1 plasticity rewrite has to hold
# ===========================================================================

class TestHebbianRepair:
    def test_plasticity_starts_as_an_exact_no_op(self):
        """Zero gain plus RNG-free construction is what makes `hebb_type` a
        one-variable ablation: both arms must share a core and agree."""
        torch.manual_seed(0)
        plain = _make(6, hebb_type=None)
        torch.manual_seed(0)
        plastic = _make(6, hebb_type="both", hebb_res="neuron")
        assert torch.equal(plain.W, plastic.W)

        x = torch.randn(3, 6)
        a, _ = plain(x, steps=5)
        b, _ = plastic(x, steps=5)
        assert torch.allclose(a, b, atol=1e-6)

    def test_the_gain_is_trainable(self):
        """The gain is a straight multiplier on the contribution, so it has
        to receive gradient — without it plasticity can never leave zero."""
        model = _make(6, hebb_type="both", hebb_res="neuron")
        model.train()
        out, _ = model(torch.randn(3, 6), steps=5)
        out.pow(2).sum().backward()
        assert model.hebb_norm.weight.grad is not None
        assert model.hebb_norm.weight.grad.abs().sum().item() > 0.0

    def test_a_batch_is_the_examples_run_one_at_a_time(self):
        """A shared trace would average per-example associations away, making
        training exercise a different function than inference."""
        model = _make(6, hebb_type="both", hebb_res="neuron")
        with torch.no_grad():
            model.hebb_norm.weight.fill_(1.0)   # gain off its zero start
        x = torch.randn(4, 6)

        model.reset_state()
        batched, _ = model(x, steps=6)

        singles = []
        for i in range(x.shape[0]):
            model.reset_state()
            out, _ = model(x[i:i + 1], steps=6)
            singles.append(out)
        assert torch.allclose(batched, torch.cat(singles), atol=1e-5)

    def test_the_two_mechanisms_stay_distinct(self):
        """The two mechanisms share one stacked code path; the path axis must
        keep them apart."""
        model = _make(6, hebb_type="both", hebb_res="neuron")
        model(torch.randn(3, 6), steps=6)
        assert not torch.allclose(model.t_hebb_state_W, model.s_hebb_state_W)
        assert model.t_hebb_state_W.abs().sum().item() > 0.0
        assert model.s_hebb_state_W.abs().sum().item() > 0.0

    @pytest.mark.parametrize("res", ["global", "neuron"])
    @pytest.mark.parametrize("htype", ["temporal", "spatial", "both"])
    def test_every_type_and_resolution_trains(self, res, htype):
        """The path axis carries one entry per active mechanism, and each
        resolution broadcasts differently against it."""
        model = _make(5, hebb_type=htype, hebb_res=res)
        model.train()
        with torch.no_grad():
            model.hebb_norm.weight.fill_(0.5)
        out, _ = model(torch.randn(2, 5), steps=4)
        assert torch.isfinite(out).all()
        out.pow(2).sum().backward()
        for name in ("t_hebb_factor", "s_hebb_factor", "t_hebb_decay", "s_hebb_decay"):
            param = getattr(model, name)
            if param is not None:
                assert param.grad is not None
                assert torch.isfinite(param.grad).all()
