"""Common bank, checkpoint and hook bindings for E3 through E5."""
import contextlib
import csv
import os
from pathlib import Path

import torch

from bank import bank_sha256, load_bank
from common import cfg, eager_metadata, file_hash, publish, read
from controls_measure import layers, records, setup
from util.midpoint_eval import UnconditionalHeunEMA

OUT = Path('/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/geometry')
ROOT = Path(__file__).resolve().parents[3]
DOC = ROOT / 'docs/report4/ode-insight'
PARENT = read(DOC / 'results.json')
REFS = records(PARENT)
REPLAYS = [(label, epoch) for label in ('K1', 'M4') for epoch in (0, 160)]


def inputs():
    eager_metadata()
    if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1':
        raise ValueError('Environment forces TF32')
    bank = load_bank()
    if bank_sha256() != PARENT['input_bank']['sha256']:
        raise ValueError('Input bank SHA256')
    return bank


def model_for(label, epoch):
    if epoch or label in ('K1', 'M4'):
        return setup(label, epoch, REFS)
    # W1 stores 12 shared matrices, W2 stores 48 factors.
    ref = REFS[label, epoch]
    path = Path(ref['path'])
    if file_hash(path) != ref['sha256']:
        raise ValueError(f'{label} initialization snapshot hash')
    args = cfg(label)
    torch.manual_seed(args.seed)
    model = UnconditionalHeunEMA(args)
    weights = {k:v for k,v in model.state_dict().items() if '.mlp.ode' in k}
    snap = torch.load(path, weights_only=True, map_location='cpu')
    if (snap['completed_epochs'], snap['ffn'], snap['width'], args.seed) != (0, args.ffn, args.ode_hidden_dim, 0):
        raise ValueError(f'{label} initialization metadata')
    if weights.keys() != snap['operators'].keys() or any(not torch.equal(v, snap['operators'][k]) for k,v in weights.items()):
        raise ValueError(f'{label} seed-zero reconstruction')
    return model.eval().requires_grad_(False).cuda(), dict(model=label, epoch=0, path=str(path),
        sha256=ref['sha256'], seed=0, weights='initial', exact_operators=len(weights))


@contextlib.contextmanager
def flow_inputs(model, callback):
    """Identify two call sites even in W1 where the module is shared."""
    unique = {id(layer): layer for _, _, layer in layers(model)}
    order = list(layers(model))
    calls = 0
    def hook(layer, args):
        nonlocal calls
        b, f, expected = order[calls % 24]
        if layer is not expected or args[0].dtype != torch.float32:
            raise ValueError(f'Unexpected call site or dtype at {b}-{f}')
        calls += 1
        callback(b, f, layer, args[0])
    hooks = [layer.register_forward_pre_hook(hook) for layer in unique.values()]
    try:
        yield
        if calls == 0 or calls % 24:
            raise ValueError(f'Incomplete forward, {calls} call sites')
    finally:
        for h in hooks:
            h.remove()


def norms(label, epoch, identity):
    path = DOC / ('m4-flow.csv' if label == 'M4' else 'operators.csv')
    if file_hash(path) != PARENT['table_sha256'][path.name]:
        raise ValueError('Operator norm table hash')
    found = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row.get('kind', 'operator') != 'operator' or row['model'] != label or int(row['epoch']) != epoch:
                continue
            if (row.get('sha256') or row['checkpoint_sha256']) != identity['sha256']:
                raise ValueError('Norm and checkpoint hash mismatch')
            flows = (1, 2) if row['flow'] == '1=2' else (int(row['flow']),)
            for f in flows:
                found[int(row['block']), f] = float(row['spectral_norm'])
    if len(found) != 24:
        raise ValueError('Incomplete norm table')
    return found


def save(name, **data):
    publish(OUT / f'{name}.json', dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
            bank_sha256=PARENT['input_bank']['sha256'], **data))
