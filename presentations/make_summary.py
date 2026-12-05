"""Data for the one-slide summary of the four design axes: each ablation against K1 on CelebA."""
import csv
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def col(path, name):
    rows = list(csv.DictReader(open(ROOT / path)))
    return {int(r['epoch']): float(r[name]) for r in rows if r.get(name)}
width = 'docs/celeba128-width-20261130/results.csv'
wide = 'docs/celeba128-wide-20261114/continuation-160/matched-FID.csv'
k1 = col(wide, 'K1')
arms = [('1: K8, order 8', col(wide, 'K8')), ('2: R1, q removed', col(width, 'R1')),
        ('3: W3, diagonal P', col(width, 'W3')), ('4: W1, shared P', col(width, 'W1'))]
def verdict(a):
    g = {e: a[e] - k1[e] for e in (120, 140, 160)}
    if all(abs(v) < 1 for v in g.values()): return 'tie', g[160]
    if abs(g[160]) >= 1 and all((v > 0) == (g[160] > 0) for v in g.values()): return 'real', g[160]
    return 'unclear', g[160]
lines = ['idx label fam fid txt', f'1 {{K1: Euler, dense P}} 1 {k1[160]!r} {k1[160]:.3f}']
gaps = []
for i, (label, a) in enumerate(arms, start=2):
    v, g = verdict(a)
    lines.append(f'{i} {{{label}}} 2 {a[160]!r} {a[160]:.3f}')
    gaps.append(f'\\celebagap{{{i}}}{{{v}}}{{{g:+.3f}}}')
(HERE / 'data/axes_summary.dat').write_text('\n'.join(lines) + '\n')
(HERE / 'data/axes_summary_gaps.tex').write_text('\\newcommand{\\axesgaps}{' + ''.join(gaps) + '}\n')
print('\n'.join(lines)); print(gaps)
