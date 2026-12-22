"""H_both: the train-only harvest and the other-text harvest, count-weighted."""
import shutil
from odyssnet.state_memory import KnowledgeTable
shutil.copytree('tmp/knowledge/tables/H_train', 'tmp/knowledge/tables/H_both')
a = KnowledgeTable.open('tmp/knowledge/tables/H_both')
a.merge(KnowledgeTable.open('tmp/knowledge/tables/H_other'))
a.save()
print(a.stats())
