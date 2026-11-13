"""Consistency checks on Table 6 and Table 7 that need no random-number generator, plus two
stream searches that show what does NOT match. NumPy only."""
import csv
import itertools
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'table6.csv', encoding='utf-8')))
cols = list(rows[0])
wi = np.array([[float(r[c]) for c in cols[1:5]] for r in rows])
bi = np.array([float(r['bi']) for r in rows])
wj = np.array([float(r['wj']) for r in rows])
bj = float(rows[0]['bj'])
inputs = ['Initial Dye Concentration', 'Initial pH', 'Contact Time', 'Temperature']

print('1. Structure of the hidden layer (10 neurons, 4 inputs)')
mag = 2 * 0.7 * 10 ** (1 / 4)                  # 2 * 0.7 * S**(1/R), the Nguyen-Widrow scale
norms = np.linalg.norm(wi, axis=1)
print(f'   scale 2*0.7*10^(1/4) = {mag:.5f}')
print(f'   row norms of wi: min {norms.min():.5f}, max {norms.max():.5f}  (every row within {abs(norms - mag).max():.1e} of the scale)')
lin = mag * np.linspace(-1, 1, 10)
print('   |bi| vs scale * |linspace(-1, 1, 10)|, largest difference: '
      f'{abs(abs(bi) - abs(lin)).max():.1e} (printed precision 5e-5)')
print('   bi is therefore +-scale * {1, 7/9, 5/9, 3/9, 1/9} in order, as in a Nguyen-Widrow initialisation of a '
      'tansig layer;\n   a network after training would not keep these exact ratios.')
sign_prod = np.sign(bi) * np.sign(lin)
n_match = int((sign_prod == np.sign(wi[:, 1])).sum())
print(f'   sign(bi)*sign(linspace) equals the sign of the "Initial pH" weight in {n_match} of 10 rows '
      f'(row(s) differing: {[i + 1 for i in range(10) if sign_prod[i] != np.sign(wi[i, 1])]})')

print('\n2. One output bias')
print(f'   bj is printed once ({bj}) for all 10 neurons; wj has {len(set(wj))} distinct values.')

print('\n3. Garson importances from Table 6 versus Table 7')
t7 = np.array([20.23, 35.95, 7.54, 36.27])

def garson(w_in, w_out):
    share = np.abs(w_in) / np.abs(w_in).sum(axis=1, keepdims=True)    # |w_ie| / sum_g |w_ge|
    contrib = (share * np.abs(w_out)[:, None]).sum(axis=0)
    return 100 * contrib / contrib.sum()

g10 = garson(wi, wj)
for n, a, b in zip(inputs, g10, t7):
    print(f'   {n:<26} Garson from Table 6 (10 neurons) {a:6.2f}%   Table 7 {b:6.2f}%')
print(f'   largest difference {abs(g10 - t7).max():.2f} points')
best = min((abs(garson(wi[list(s)], wj[list(s)]) - t7).max(), s)
           for k in range(1, 11) for s in itertools.combinations(range(10), k))
print(f'   best match over all 1,023 subsets of neurons: largest difference {best[0]:.2f} points '
      f'(neurons {[i + 1 for i in best[1]]})')
g3 = garson(wi[:3], wj[:3])
print('   first 3 neurons (the "3 neurons" topology of section 3.4): '
      + ', '.join(f'{a:.2f}' for a in g3))
print('   Table 7 percentages sum to', round(t7.sum(), 2))

print('\n4. Text of section 3.4 against Table 7')
print('   Text: "temperature ... 36.27% followed by 20.23% of initial concentration, 35.95% of initial pH, and 7.54%')
print('   of contact time". Table 7 order column: Temperature 1, Initial pH 2, Initial dye concentration 3, Contact time 4.')
print('   Section 3.4 also says 3 hidden neurons were optimal; Table 6 lists 10.')

rs = np.random.RandomState(5489)
v = -1 + 2 * rs.random_sample(300000)

print('\n5. Neighbours of the wj block in the seed-5489 stream (-1 + 2*u)')
print('   draws 3119-3128 (before):', np.round(v[3119:3129], 4).tolist())
print('   draws 3139-3148 (after): ', np.round(v[3139:3149], 4).tolist())
hits = np.where(abs(v - bj) < 5e-5)[0]
print(f'   bj = {bj}: {len(hits)} draws in the first 300,000 lie within 5e-5 of it '
      f'(about {300000 * 5e-5:.0f} expected by chance); none within 3000-3300: {not any(3000 < h < 3300 for h in hits)}')

print('\n6. Search for the wi direction vectors in the seed-5489 stream')
d = wi / norms[:, None]
n = 300000 - 40
found = {}
# vectorised: normalised rows of rands(10, 4) compared with the unit rows of wi
idx = np.arange(n)
for name, offs in (('column-major 10x4', lambda i, c: i + 10 * c), ('row-major 10x4', lambda i, c: 4 * i + c)):
    blk = np.stack([np.stack([v[idx + offs(i, c)] for c in range(4)], axis=1) for i in range(10)], axis=1)
    unit = blk / np.linalg.norm(blk, axis=2, keepdims=True)
    err = np.abs(unit - d[None]).reshape(n, -1).max(axis=1)
    found[name] = (err.min(), int(err.argmin()))
    print(f'   {name}: best start {found[name][1]}, largest abs. deviation of a unit-row component {found[name][0]:.3f}'
          ' (a match needs < 1e-3)')
print('   -> no window of 40 consecutive uniform draws gives the wi rows; see also screen/ (rngdetect, 5 columns, no hit).')
