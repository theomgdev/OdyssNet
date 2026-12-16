"""
odyssnet.align — fine-tuning a vocab-mode OdyssNet toward what people (or a
judge) prefer, after pretraining or distillation.

    sft  = SFTTrainer(model, [(prompt, answer), ...])        # imitate answers
    dpo  = DPOTrainer(model, [(prompt, chosen, rejected), ...])  # prefer one of two
    grpo = GRPOTrainer(model, prompts, reward_fn)            # maximise a reward

All three run through `OdyssNetTrainer` (zero-config ChaosGrad unless `lr` is
given), take token ids in the model's own vocabulary, and score only the
answer tokens. Every sequence starts from a cold state. A model wrapped in a
`KnowledgeOdyssWrapper` reads its table as usual; the table is frozen while
aligning unless `train_table=True`, because alignment should change how the
core uses what it knows, not what the table holds — and a frozen table keeps
the reference model exact.
"""

from .sequences import pack, sequence_logprobs, sample, token_logprobs
from .loss import SFTLoss, DPOLoss, GRPOLoss
from .trainers import SFTTrainer, DPOTrainer, GRPOTrainer, TeacherReward

__all__ = [
    'pack', 'sequence_logprobs', 'sample', 'token_logprobs',
    'SFTLoss', 'DPOLoss', 'GRPOLoss',
    'SFTTrainer', 'DPOTrainer', 'GRPOTrainer', 'TeacherReward',
]
