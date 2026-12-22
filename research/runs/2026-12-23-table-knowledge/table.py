"""Markdown tables from the probe JSONs: overall, then NLL / KL per bucket."""
import json, os
order = [('arm_B_notable', 'no table'), ('arm_E', 'harvest of the whole corpus (Dec 19)'),
         ('arm_H_train', 'harvest of the training stretch'), ('arm_H_train_min4', 'same, rows seen < 4 times dropped'),
         ('arm_N_all', 'next-token counts, whole corpus'), ('arm_N_train', 'next-token counts, training stretch'),
         ('arm_S_train', 'training-stretch harvest, rows shuffled'), ('arm_Z', 'rows trained from zero'),
         ('arm_H_other', 'harvest of other wikisent2 text'), ('arm_H_other_frozen', 'same, rows frozen'),
         ('arm_H_both', 'training stretch + other text')]
R = {k: json.load(open(f'tmp/knowledge/probe/{k}.json')) for k, _ in order
     if os.path.exists(f'tmp/knowledge/probe/{k}.json')}
print('| table | KL | NLL | top-1 |\n| :--- | ---: | ---: | ---: |')
for k, name in order:
    if k in R:
        a = R[k]['all']; print(f"| {name} | {a['kl']:.3f} | {a['nll']:.3f} | {a['agree']:.3f} |")
any_ = next(iter(R.values()))
for metric in ('nll', 'kl'):
    cols = [b for b in any_ if b != 'all']
    print(f"\n{metric.upper()} by bucket (share of tail positions in the header)\n")
    print('| table | ' + ' | '.join(f"{c} ({any_[c]['share']:.0%})" for c in cols) + ' |')
    print('| :--- |' + ' ---: |' * len(cols))
    for k, name in order:
        if k in R:
            print(f"| {name} | " + ' | '.join(f"{R[k][c][metric]:.2f}" for c in cols) + ' |')
