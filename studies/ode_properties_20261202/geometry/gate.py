"""Require a passing replay and timing gate in every new measurement process."""
from common import read
from runtime import OUT, REPLAYS


def open_gate():
    import torch
    budget = read(OUT/'budget.json')
    if budget['projected_hours'] > 8 or budget['gpu'] != torch.cuda.get_device_name():
        raise ValueError('Budget or GPU mismatch')
    for label, epoch in REPLAYS:
        row = read(OUT / f'e3-{label}-{epoch}.json')
        result = row['reproduction']
        if row['gpu'] != budget['gpu'] or result['tokens'] != 6144 or result['sign_mismatches'] or result['max_abs_log_error'] > 1e-8:
            raise ValueError(f'Missing passing control for {label} {epoch}')
