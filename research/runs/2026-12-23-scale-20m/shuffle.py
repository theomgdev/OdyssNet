"""A random 1M lines of wikisent2 in a fixed order: the file is sorted.
Arguments: the source file, then the file to write."""
import sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding='utf-8', errors='replace') as f:
    lines = f.readlines()
order = np.random.default_rng(0).permutation(len(lines))[:1_000_000]
with open(dst, 'w', encoding='utf-8', newline='') as f:
    f.writelines(lines[i] if lines[i].endswith('\n') else lines[i] + '\n' for i in order)
print(len(lines), 'lines;', len(order), 'written')
