"""Regenerate Table 6's 'wj' column (hidden-to-output weights) with NumPy only.

MATLAB's default stream (Mersenne Twister, seed 5489) is NumPy's RandomState(5489).
wj = rands(1, 10) = -1 + 2 * rand(1, 10), drawn at stream positions 3129-3138 (0-based).

Writes compare.csv (published, generated, diff). Exits non-zero unless every wj value equals the
generated value rounded to the 4 significant digits the paper prints.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
START, N = 3129, 10

rs = np.random.RandomState(5489)
stream = rs.random_sample(START + N)       # = MATLAB rng('default'); rand(START + N, 1)
generated = -1 + 2 * stream[START:START + N]

rows = list(csv.DictReader(open(HERE / 'table6.csv', encoding='utf-8')))
out, ok = [], 0
for i, r in enumerate(rows):
    pub = float(r['wj'])
    g = float(generated[i])
    same = float(f'{g:.4g}') == pub          # printed with 4 significant digits
    ok += same
    d = pub - g
    out.append({'neuron': r['Number of Neurons'], 'wj_published': r['wj'], 'wj_generated': repr(g),
                'wj_diff': '0' if d == 0 else f'{d:.2e}'})
    print(f"neuron {r['Number of Neurons']:>2}: published {pub:>8}  generated {g: .6f}  {'ok' if same else 'MISMATCH'}")
with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)
print(f'\n{ok} of {len(rows)} wj values reproduced (seed 5489, -1 + 2*rand, draws {START}-{START + N - 1}).')
sys.exit(0 if ok == len(rows) else 1)
