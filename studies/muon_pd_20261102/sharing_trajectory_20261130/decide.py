"""Apply the registered Q1-Q3 decision rules of the sharing-equivariance protocol to results.csv."""
import csv
import json
from pathlib import Path

DOC = Path(__file__).resolve().parents[3] / 'docs/report4/sharing-equivariance'
SHARED = 'state_midpoint4'
COMPARATORS = {'Stage': 'stage_operator_midpoint4', 'Stage0': 'contrast_operator_midpoint4',
               'FreeISRU': 'free_isru', 'SwiGLU': 'swiglu64'}
ROWS = {(r['law'], r['model'], int(r['step'])): r for r in csv.DictReader((DOC / 'results.csv').open())}


def value(law, model, step, key):
    return float(ROWS[law, model, step][key])


def gap(law, model, step, key):
    """Comparator minus Shared."""
    return value(law, model, step, key) - value(law, SHARED, step, key)


def bank_gaps(law, model, step, field):
    return [gap(law, model, step, f'{field}_bank{b}_sw2') for b in range(4)]


def q1(model):
    """Ring8 model asymmetry at the 16 checkpoints from 5k to 20k."""
    steps = range(5000, 20001, 1000)
    shared = [value('Ring8', SHARED, s, 'model_asymmetry') for s in steps]
    other = [value('Ring8', model, s, 'model_asymmetry') for s in steps]
    lower = sum(a < b for a, b in zip(shared, other))
    mean_shared, mean_other = sum(shared) / 16, sum(other) / 16
    if lower >= 13 and mean_shared < mean_other:
        verdict = 'supported'
    elif 16 - lower >= 13 and mean_other < mean_shared:
        verdict = 'reversed'
    else:
        verdict = 'mixed'
    return dict(verdict=verdict, shared_lower=lower, checkpoints=16, mean_shared=mean_shared, mean_comparator=mean_other)


def q2(model):
    """Ring8 at 20k: the original-field gap D_o and the projected-field gap D_p."""
    d_o, d_p = (gap('Ring8', model, 20000, f'{f}_pooled_sw2') for f in ('original', 'projected'))
    banks_o, banks_p = (bank_gaps('Ring8', model, 20000, f) for f in ('original', 'projected'))
    if not all(b > 0 for b in banks_o):
        verdict = 'not applicable'
    elif d_p <= 0.25 * d_o:
        verdict = 'diminishes'
    elif d_p >= 0.75 * d_o and all(b > 0 for b in banks_p):
        verdict = 'persists'
    else:
        verdict = 'partial'
    trajectory = [dict(step=s, d_o=gap('Ring8', model, s, 'original_pooled_sw2'),
                       d_p=gap('Ring8', model, s, 'projected_pooled_sw2')) for s in range(10000, 20001, 2000)]
    return dict(verdict=verdict, d_o=d_o, d_p=d_p, original_banks_positive=sum(b > 0 for b in banks_o),
                projected_banks_positive=sum(b > 0 for b in banks_p), trajectory=trajectory)


def q3(model, broken):
    """A(law) at 20k on the original fields. `broken` is W50 or G30."""
    laws = ('Ring8', 'W25', 'W50') if broken == 'W50' else ('Ring8', 'G30')
    a = {law: gap(law, model, 20000, 'original_pooled_sw2') for law in laws}
    positive = {law: sum(b > 0 for b in bank_gaps(law, model, 20000, 'original')) for law in laws}
    # The ordering condition needs an intermediate level. G has one level, so it reduces to A(Ring8) > A(G30).
    ordered = all(a[x] > a[y] for x, y in zip(laws, laws[1:]))
    shared_breaking = value(broken, SHARED, 20000, 'breaking_error')
    comparator_breaking = value(broken, model, 20000, 'breaking_error')
    small = a[broken] <= 0.25 * a['Ring8'] or a[broken] < 0
    if small and ordered and shared_breaking > comparator_breaking:
        verdict = 'equivariance-specific'
    elif a[broken] >= 0.75 * a['Ring8'] and positive[broken] == 4:
        verdict = 'general'
    else:
        verdict = 'mixed'
    return dict(verdict=verdict, advantage=a, banks_positive=positive, ratio=a[broken] / a['Ring8'],
                small=small, ordered=ordered, shared_breaking=shared_breaking, comparator_breaking=comparator_breaking)


def combined(one, two, three):
    if one != 'supported':
        return 'H is not supported at this budget'
    if two != 'diminishes':
        return 'sharing lowers symmetry error, but that does not account for its generation advantage'
    if three == 'equivariance-specific':
        return 'sharing helps on Ring8 through a bias toward C8-equivariant fields'
    if three == 'general':
        return 'equivariance is one route, not the whole explanation'
    return 'not covered by the registered table (Q3 mixed)'


def main():
    decision = {}
    for name, model in COMPARATORS.items():
        one, two = q1(model), q2(model)
        mass, placement = q3(model, 'W50'), q3(model, 'G30')
        decision[name] = dict(q1=one, q2=two, q3_mass=mass, q3_placement=placement,
                              combined_mass=combined(one['verdict'], two['verdict'], mass['verdict']),
                              combined_placement=combined(one['verdict'], two['verdict'], placement['verdict']))
        print(f"{name:9s} Q1 {one['verdict']} ({one['shared_lower']}/16)  "
              f"Q2 {two['verdict']} (D_o {two['d_o']:+.3f}, D_p {two['d_p']:+.3f})  "
              f"Q3 mass {mass['verdict']} (ratio {mass['ratio']:+.3f})  "
              f"Q3 placement {placement['verdict']} (ratio {placement['ratio']:+.3f})")
        print(f"          mass: {decision[name]['combined_mass']}; placement: {decision[name]['combined_placement']}")
    record = dict(protocol='docs/report4/sharing-equivariance/protocol.md', headline_comparator='Stage',
                  shared=SHARED, comparators=COMPARATORS, decision=decision)
    (DOC / 'decision.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
