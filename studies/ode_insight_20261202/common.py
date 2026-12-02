"""Identities, read-only checkpoint loading and the registered hidden solvers."""
import contextlib
import functools
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from denoiser import Denoiser
from util.celeba_ablation import HISTORICAL, RUNS, STUDIES, recipe
from util.midpoint_eval import ema_model, file_hash

SRC = Path(__file__).resolve().parents[2]
OPS = RUNS.parents[1] / 'operations/ode-insight-20261202'
DATA = RUNS.parents[1] / 'datasets'
ARMS = {'K1': 'isru_d', 'R1': 'linear_shell', 'W1': 'shared_flow', 'W2': 'lowrank_flow',
        'W3': 'diag_flow', 'T': 'diag_linear', 'T2': 'lowrank_linear'}
TIMES = (0.1, 0.3, 0.5, 0.7, 0.9)
LINEAR = {'R1','T','T2'}
RECORDS = {
    'R1':'celeba128-ablation-20261130/results.json',
    'W1':'celeba128-width-20261130/results.json', 'W2':'celeba128-width-20261130/results.json',
    'W3':'celeba128-width-20261130/results.json','T':'celeba128-twin-20261201/results.json',
    'T2':'celeba128-twin2-20261201/screen.json',
}
def read(path):
    return json.loads(path.read_text())


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
        os.link(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def run_dir(label):
    arm = ARMS[label]
    if label=='K1':
        return RUNS / HISTORICAL[arm]
    study, = [s for s in STUDIES.values() if arm in s.arms]
    return RUNS / study.run_name(arm)


def cfg(label):
    args = recipe(ARMS[label])
    args.data_path = str(DATA)
    return args


def initial_path(label):
    if label in ('K1','R1'):
        return run_dir('K1')/'operators/epoch-0000.pth'
    return run_dir(label)/'operators-0000.pt'


def initial(label):
    path = initial_path(label)
    record = torch.load(path, map_location='cpu', weights_only=True)
    args = cfg(label)
    if record['completed_epochs'] != 0 or (label in ('K1','R1') and record['ode_order'] != 1):
        raise ValueError(f'Wrong initialization: {path}')
    if label not in ('K1','R1'):
        if (record['ffn'],record['width']) != (args.ffn,args.ode_hidden_dim):
            raise ValueError(f'Wrong initialization: {path}')
    return record['operators']


def digest_tensors(tensors):
    digest = hashlib.sha256()
    for key,tensor in tensors:
        digest.update(key.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def initial_check():
    snap = initial('K1')
    result = {}
    archives = [SRC/'docs/celeba128-wide-20261114/cpu-check.json',
                SRC/'docs/celeba128-ablation-20261130/cpu.json']
    known = [read(archives[0])['models']['k1']['ffn_sha256'],
             read(archives[1])['models']['linear_shell']['mlp']]
    for label in ('K1','R1'):
        torch.manual_seed(0)
        model = Denoiser(cfg(label))
        weights = model.state_dict()
        names = {k for k in weights if '.mlp.ode' in k}
        if names != set(snap) or not all(torch.equal(weights[k],snap[k]) for k in names):
            raise ValueError(f'{label}: seed-zero reconstruction differs from saved K1 initial operators')
        digest = digest_tensors((k,v) for k,v in weights.items() if '.mlp.' in k)
        print(label,'initial FFN',digest,'archived FFN fingerprints',known,flush=True)
        if digest not in known:
            raise ValueError(f'{label}: reconstructed FFN matches neither archived CPU fingerprint')
        result[label] = dict(ffn_sha256=digest, exact_operator_count=len(names),
                             initial_snapshot=str(initial_path(label)), snapshot_sha256=file_hash(initial_path(label)),
                             cpu_records={str(p.relative_to(SRC)):h for p,h in zip(archives,known)})
        del model,weights
    return result


@functools.lru_cache(None)
def recorded(label):
    if label=='K1':
        old = read(SRC/'docs/celeba128-wide-20261114/completed-results.json')['arms']
        end = read(SRC/'docs/celeba128-width-20261130/E0.json')['arms']['isru_d']
        first, = [v for v in old.values() if v['args']['ode_order']==1]
        return {100:first['checkpoint_sha256'],160:end['checkpoint_sha256']}
    doc = read(SRC/'docs'/RECORDS[label])
    arm = ARMS[label]
    if doc['source_commit'] != (run_dir(label)/'source-commit.txt').read_text().strip():
        raise ValueError(f'{label}: run commit differs from archived record')
    fids = doc['fid'] if label=='T2' else doc['arms'][arm]['fid']
    return {int(e):r.get('receipt',r)['checkpoint_sha256'] for e,r in fids.items()}


def checkpoint(label,epoch):
    path = run_dir(label)/f'checkpoint-{epoch:04d}.pth'
    digest = file_hash(path)
    expected = recorded(label).get(epoch)
    if expected and digest != expected:
        raise ValueError(f'{label} {epoch}: {path} expected {expected}, found {digest}')
    state = torch.load(path, weights_only=False,mmap=True,map_location='cpu')
    args = cfg(label)
    for name in ('ffn','ode_hidden_dim','seed','model','dataset','class_num','img_size','noise_scale',
                 'ema_decay1','label_drop_prob','cfg','t_eps','sampling_method','num_sampling_steps'):
        if getattr(state['args'],name) != getattr(args,name):
            raise ValueError(f'{path}: unexpected {name}: {getattr(state["args"],name)}')
    if state['epoch']+1 != epoch or (label=='K1' and state['args'].ode_order!=1):
        raise ValueError(f'Checkpoint identity: {path}')
    if 'model_ema1' not in state:
        raise ValueError(f'Missing EMA: {path}')
    return path,state,dict(path=str(path),sha256=digest,epoch=epoch,model=label,ema=0.9999,archived_sha256=expected)


def load_model(label,epoch):
    path,state,identity = checkpoint(label,epoch)
    del state
    return ema_model(path,epoch,ARMS[label],torch.device('cuda'),cfg(label),single_branch=True),identity


def q(y):
    return y * torch.rsqrt(1 + 1.2*y.square())


def solve(flow,y,method,steps):
    def drift(x):
        return flow.proj(q(x))
    for _ in range(steps):
        if method=='euler':
            y = y + drift(y)/steps
        elif method=='rk4':
            a = drift(y)
            b = drift(y+a/(2*steps))
            c = drift(y+b/(2*steps))
            d = drift(y+c/steps)
            y = y+(a+2*b+2*c+d)/(6*steps)
        else:
            raise ValueError(method)
    return y


@contextlib.contextmanager
def solver(model,method,steps):
    flows = [layer for block in model.net.blocks for layer in (block.mlp.ode1,block.mlp.ode2)]
    if len(set(flows))!=24:
        raise ValueError('C is defined for the distinct K1/W3 flows only')
    try:
        for flow in flows:
            flow.forward = functools.partial(solve,flow,method=method,steps=steps)
        yield
    finally:
        for flow in flows:
            del flow.forward


def eager_metadata():
    from torch._dynamo import config
    if os.environ.get('TORCH_COMPILE_DISABLE') != '1' or not config.disable:
        raise RuntimeError('Part B/C requires TORCH_COMPILE_DISABLE=1 before importing JiT')
    return dict(compiled=False, autocast='cuda-bfloat16')


def timed(fn):
    torch.cuda.synchronize()
    start = time.monotonic()
    value = fn()
    torch.cuda.synchronize()
    return value,time.monotonic()-start
