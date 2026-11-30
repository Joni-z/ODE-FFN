"""Apply the registered rule of docs/report4/late-checkpoints/protocol.md to results.csv."""
import csv
import json
import statistics
from pathlib import Path

DOC = Path(__file__).resolve().parents[3] / 'docs/report4/late-checkpoints'
MIDPOINT = 'state_midpoint4'


def main():
    scores = {}
    for row in csv.DictReader((DOC / 'results.csv').open()):
        scores.setdefault(row['model'], {})[int(row['step'])] = float(row['pooled_sw2'])
    mid = list(scores[MIDPOINT].values())
    mid_median = statistics.median(mid)
    decision = {}
    for model, by_step in scores.items():
        if model == MIDPOINT:
            continue
        median = statistics.median(by_step.values())
        below = sum(x < median for x in mid)
        if mid_median < median and below >= 4:
            verdict = 'holds'
        elif mid_median > median and below <= 1:
            verdict = 'reverses'
        else:
            verdict = 'mixed'
        decision[model] = dict(verdict=verdict, control_median=median, midpoint_median=mid_median,
                               midpoint_checkpoints_below_control_median=below, midpoint_checkpoints=len(mid))
        print(f'{model}: midpoint median {mid_median:.3f} vs {median:.3f}; {below}/{len(mid)} below -> {verdict}')
    (DOC / 'decision.json').write_text(json.dumps(dict(protocol='docs/report4/late-checkpoints/protocol.md',
                                                       scores=scores, decision=decision), indent=2) + '\n')


if __name__ == '__main__':
    main()
