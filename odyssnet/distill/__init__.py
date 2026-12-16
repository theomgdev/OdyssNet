"""
Distillation: a teacher LLM's predictions into a student OdyssNet, and its
hidden states into the student's knowledge table.

    from odyssnet.distill import HFTeacher, run_teacher, VocabMap, Distiller

    teacher = HFTeacher('Qwen/Qwen3.5-0.8B', device='cuda')
    cache, projector = run_teacher(teacher, tokens, 'cache/', k=32,
                                   table=table, hasher=hasher)   # one pass
    vocab = VocabMap.from_counts(np.load('cache/counts.npy'), 8192)
    d = Distiller(student, cache, vocab=vocab, seq_len=128, batch_size=16)
    d.train(steps=20_000, eval_every=1000, checkpoint='run/')

See `docs/KNOWLEDGE.md` and `examples/advanced/experiment_distill.py`.
"""

from .cache import TeacherCache, VocabMap
from .distiller import CacheStreams, Distiller
from .harvest import KnowledgeProjector, run_teacher
from .loss import SparseKDLoss, kd_metrics, pack_targets, unpack_targets
from .teacher import FunctionTeacher, HFTeacher

__all__ = [
    'TeacherCache', 'VocabMap', 'CacheStreams', 'Distiller',
    'KnowledgeProjector', 'run_teacher', 'SparseKDLoss', 'kd_metrics',
    'pack_targets', 'unpack_targets', 'FunctionTeacher', 'HFTeacher',
]
