"""Shared model identities and the fixed CelebA128 recipe."""
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from ffn import LR_CONTROL_PARENTS, MLP_INIT_ARMS, WIDTHS
from main_jit import get_args_parser

ROOT = Path('/scratch/zz5070/ODE_FFN')
OPS = ROOT / 'operations/celeba-ablation-20261130'
RUNS = ROOT / 'runs/celeba'
ARMS = {'linear_shell': 'linear-w1200', 'swiglu_narrow': 'swiglu-w1200'}
HISTORICAL = {'swiglu': '20261114-b16-swiglu-s0-to160', 'isru_d': '20261114-b16-isrud-w1200-k1-s0'}
COUNTS = {'linear_shell': 130402560, 'swiglu_narrow': 106939776, 'swiglu': 130405632}

WIDTH_OPS = ROOT / 'operations/celeba-width-20261130'
WIDTH_ARMS = {'shared_flow': 'shared-w1536', 'lowrank_flow': 'lowrank-w2048-r192', 'diag_flow': 'diag-w3071'}
WIDTH_COUNTS = {'shared_flow': 130347264, 'lowrank_flow': 130347264, 'diag_flow': 130402536}


@dataclass(frozen=True)
class Study:
    name: str
    ops: Path
    arms: dict
    counts: dict

    run_date: str = '20261201'
    screen_gate_gpu_hours: float = 0
    screen_cap_gpu_hours: int = 0

    def run_name(self, arm):
        return f'{self.run_date}-{self.arms[arm]}-s0'

    def docs(self, code):
        return code / 'docs' / self.ops.name.replace('celeba-', 'celeba128-', 1)

    def wrapper(self, code):
        return code / 'slurm' / f'celeba_{self.name}.slurm'


ABLATION = Study('ablation', OPS, ARMS, COUNTS)
WIDTH = Study('width', WIDTH_OPS, WIDTH_ARMS, WIDTH_COUNTS)
TWIN = Study('twin', ROOT / 'operations/celeba-twin-20261201',
             {'diag_linear': 'diag-linear-w3071'}, {'diag_linear': 130402536})
TWIN2 = Study('twin2', ROOT / 'operations/celeba-twin2-20261201',
              {'lowrank_linear': 'lowrank-linear-w2048-r192'}, {'lowrank_linear': 130347264})
GATE = Study('gate', ROOT / 'operations/celeba-gate-20261202',
             {'swiglu_ode2': 'swiglu-ode2', 'swiglu_exp': 'swiglu-exp'},
             {'swiglu_ode2': COUNTS['swiglu'], 'swiglu_exp': COUNTS['swiglu']}, run_date='20261202')
N1 = Study('n1', ROOT / 'operations/celeba-n1-20261202',
           {'mlp': 'mlp-w1200'}, {'mlp': 95842560}, run_date='20261202')
OVERPARAM_MLP = ('mlp_init', 'mlp_init_2x', 'mlp_init_4x')
OVERPARAM = Study('overparam', ROOT / 'operations/celeba-overparam-20261203',
                  {**{a: a.replace('_', '-') + '-w1200' for a in OVERPARAM_MLP},
                   'swiglu_linear': 'swiglu-linear'},
                  {**dict.fromkeys(OVERPARAM_MLP, 95_842_560), 'swiglu_linear': 180_737_280},
                  run_date='20261203', screen_gate_gpu_hours=15, screen_cap_gpu_hours=18)
LRCONTROLS = Study('lrcontrols', ROOT / 'operations/celeba-lr-controls-20261203',
                   {'swiglu_4x': 'swiglu-4x', 'linear_shell_4x': 'linear-4x-w1200'},
                   {'swiglu_4x': COUNTS['swiglu'], 'linear_shell_4x': COUNTS['linear_shell']},
                   run_date='20261203', screen_gate_gpu_hours=9, screen_cap_gpu_hours=10)
K14X = Study('k14x', ROOT / 'operations/celeba-k1-4x-20261203',
             {'isru_d_4x': 'isrud-4x-w1200-k1'}, {'isru_d_4x': 130_402_560},
             run_date='20261203', screen_gate_gpu_hours=4.5, screen_cap_gpu_hours=5)
# Addendum 11: N1i-4x at other projection rates, straight to epoch 160 with no screen.
STEPLR_ARMS = ('mlp_init_3x', 'mlp_init_12x')
STEPLR = Study('steplr', ROOT / 'operations/celeba-steplr-20261208',
               {a: a.replace('_', '-') + '-w1200' for a in STEPLR_ARMS},
               dict.fromkeys(STEPLR_ARMS, 95_842_560), run_date='20261208')
STUDIES = {s.name: s for s in (ABLATION, WIDTH, TWIN, TWIN2, GATE, N1, OVERPARAM, LRCONTROLS, K14X, STEPLR)}


NATIVE_FID_CSV = 'docs/celeba128-wide-20261114/continuation-160/matched-FID.csv'
N1I_4X_REF = LRCONTROLS.docs(Path('.')) / 'n1i-4x-reference.json'


def lr_screen_targets(code):
    with (code / NATIVE_FID_CSV).open() as stream:
        native, = [float(r['baseline']) for r in csv.DictReader(stream) if int(r['epoch']) == 100]
    receipt = json.loads((code / N1I_4X_REF).read_text())
    if (receipt['arm'], receipt['epoch']) != ('mlp_init_4x', 100):
        raise ValueError('Unexpected N1i-4x reference')
    return {'swiglu_4x': native, 'linear_shell_4x': receipt['fid'], 'isru_d_4x': receipt['fid']}


def lr_screen_decision(fid, target):
    return 'continue' if fid - target <= -1.0 else 'stop'


def recipe(arm):
    parent = LR_CONTROL_PARENTS.get(arm, arm)
    width = 1200 if parent in ('linear_shell', 'mlp', 'swiglu_narrow', 'isru_d', *MLP_INIT_ARMS) else WIDTHS.get(arm, 0)
    return get_args_parser().parse_args([
        '--dataset', 'celeba', '--model', 'JiT-B/16', '--img_size', '128', '--class_num', '1',
        '--ffn', arm, '--ode_hidden_dim', str(width), '--seed', '0',
        '--label_drop_prob', '1', '--cfg', '0', '--noise_scale', '0.5', '--P_mean', '-0.8', '--P_std', '0.8',
        '--batch_size', '256', '--num_workers', '4', '--epochs', '160', '--warmup_epochs', '5',
        '--blr', '0.00005', '--lr_schedule', 'constant', '--weight_decay', '0',
        '--ema_decay1', '0.9999', '--ema_decay2', '0.9996', '--save_last_freq', '1',
        '--eval_freq', '20', '--num_images', '50000', '--gen_bsz', '256', '--sampling_method', 'heun',
        '--ode_order', '1' if parent == 'isru_d' or arm in WIDTHS else '8',
    ])
