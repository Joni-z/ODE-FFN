"""Raw E3/E3b records and the paired historical check. Standard library only."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path('/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/geometry4x')
E3 = ROOT / 'docs/report4/ode-properties/geometry.json'
RUN_RECORD = ROOT / 'docs/celeba128-k1-4x-20261203/results.json'
EPOCHS = (20, 40, 60, 80, 100)
FLOWS = {(b, f) for b in range(12) for f in (1, 2)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def historical(epoch):
    manifest = read(E3)
    name = f'e3-K1-{epoch}.json'
    path = Path(manifest['raw_path']) / name
    if sha(path) != manifest['raw_sha256'][name]:
        raise ValueError(f'E3 raw digest differs: {path}')
    raw = read(path)
    identity = raw['identity']
    rec, = [r for r in manifest['checkpoints'] if (r['model'], r['epoch']) == ('K1', epoch)]
    if (any(identity[k] != v for k, v in rec.items())
            or raw['bank_sha256'] != manifest['bank_sha256']):
        raise ValueError(f'E3 identity differs at epoch {epoch}')
    return raw


def keyed(raw):
    result = {}
    counts = Counter()
    for r in raw['tokens']:
        key = tuple(r[k] for k in ('block', 'flow', 't', 'image', 'token'))
        counts[key[:2]] += 1
        if (key in result or r['sign'] not in (-1, 1) or r['step_signs'] != [r['sign']]
                or not math.isfinite(r['logabs'])):
            raise ValueError(f'Invalid determinant at {key}')
        result[key] = r
    if set(counts) != FLOWS or set(counts.values()) != {256}:
        raise ValueError('Expected 24 flows with 256 unique token positions each')
    return result


def replay_check(replay, reference):
    if replay['identity'] != reference['identity'] or replay['bank_sha256'] != reference['bank_sha256']:
        raise ValueError('K1 replay checkpoint or input bank differs')
    new, old = keyed(replay), keyed(reference)
    if new.keys() != old.keys():
        raise ValueError('K1 token positions differ')
    wrong = sum(r['sign'] != old[k]['sign'] for k, r in new.items())
    delta = max(abs(r['logabs'] - old[k]['logabs']) for k, r in new.items())
    folded = [k for k, r in new.items() if r['sign'] < 0]
    flows = len({k[:2] for k in folded})
    if wrong or delta > 1e-8 or (flows, len(folded)) != (3, 228):
        raise ValueError(f'K1 reproduction failed: {wrong=}, {delta=}, {flows=}, tokens={len(folded)}')
    return dict(tokens=len(new), folded_flows=flows, folded_tokens=len(folded),
                sign_mismatches=wrong, max_abs_logdet_error=delta)
