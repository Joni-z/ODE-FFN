"""Apply the registered rule of docs/report4/sharing-late/protocol.md to results.csv."""
import csv
import json
import statistics
from pathlib import Path

DOC = Path(__file__).resolve().parents[3] / 'docs/report4/sharing-late'
EVEN = Path(__file__).resolve().parents[3] / 'docs/report4/sharing-equivariance/results.csv'
SHARED = 'state_midpoint4'
COMPARATORS = {'Stage': 'stage_operator_midpoint4', 'Stage0': 'contrast_operator_midpoint4',
               'FreeISRU': 'free_isru', 'SwiGLU': 'swiglu64'}
LAWS = ('Ring8', 'W25', 'W50', 'G30')


def medians(path, steps):
    sw2 = {}
    for row in csv.DictReader(path.open()):
        if int(row['step']) in steps and row['original_pooled_sw2']:
            sw2.setdefault((row['law'], row['model']), {})[int(row['step'])] = float(row['original_pooled_sw2'])
    for key, values in sw2.items():
        assert sorted(values) == sorted(steps), key
    return {key: statistics.median(values.values()) for key, values in sw2.items()}


def advantage(med):
    return {name: {law: med[law, model] - med[law, SHARED] for law in LAWS} for name, model in COMPARATORS.items()}


def verdict(a):
    if a['Ring8'] <= 0:
        return dict(mass='not applicable', placement='not applicable')
    if a['Ring8'] > a['W25'] > a['W50'] and a['W50'] <= 0.25 * a['Ring8']:
        mass = 'confirms H'
    elif a['W50'] >= 0.75 * a['Ring8']:
        mass = 'contradicts H (general)'
    else:
        mass = 'not confirmed'
    placement = 'confirms H' if a['G30'] <= 0.25 * a['Ring8'] else 'not confirmed'
    return dict(mass=mass, placement=placement)


def main():
    odd = advantage(medians(DOC / 'results.csv', (15000, 17000, 19000)))
    even = advantage(medians(EVEN, (16000, 18000, 20000)))
    decision = {name: dict(advantage=odd[name], **verdict(odd[name]), even_descriptive=even[name]) for name in COMPARATORS}
    for name, d in decision.items():
        a = d['advantage']
        print(f"{name:8s} A_med " + ' '.join(f'{law} {a[law]:+.3f}' for law in LAWS) + f" | mass: {d['mass']} | placement: {d['placement']}")
    (DOC / 'decision.json').write_text(json.dumps(dict(protocol='docs/report4/sharing-late/protocol.md', shared=SHARED,
                                                       decisive_steps=[15000, 17000, 19000], descriptive_steps=[16000, 18000, 20000],
                                                       decision=decision), indent=2) + '\n')


if __name__ == '__main__':
    main()
