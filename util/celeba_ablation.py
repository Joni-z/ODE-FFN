"""Shared model identities and the fixed CelebA128 recipe."""
from dataclasses import dataclass
from pathlib import Path

from ffn import MLP_INIT_ARMS, WIDTHS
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
OVERPARAM = Study('overparam', ROOT / 'operations/celeba-overparam-20261203',
                  {**{a: a.replace('_', '-') + '-w1200' for a in MLP_INIT_ARMS},
                   'swiglu_linear': 'swiglu-linear'},
                  {**dict.fromkeys(MLP_INIT_ARMS, 95_842_560), 'swiglu_linear': 180_737_280},
                  run_date='20261203')
STUDIES = {s.name: s for s in (ABLATION, WIDTH, TWIN, TWIN2, GATE, N1, OVERPARAM)}


def recipe(arm):
    width = 1200 if arm in ('linear_shell', 'mlp', 'swiglu_narrow', 'isru_d', *MLP_INIT_ARMS) else WIDTHS.get(arm, 0)
    return get_args_parser().parse_args([
        '--dataset', 'celeba', '--model', 'JiT-B/16', '--img_size', '128', '--class_num', '1',
        '--ffn', arm, '--ode_hidden_dim', str(width), '--seed', '0',
        '--label_drop_prob', '1', '--cfg', '0', '--noise_scale', '0.5', '--P_mean', '-0.8', '--P_std', '0.8',
        '--batch_size', '256', '--num_workers', '4', '--epochs', '160', '--warmup_epochs', '5',
        '--blr', '0.00005', '--lr_schedule', 'constant', '--weight_decay', '0',
        '--ema_decay1', '0.9999', '--ema_decay2', '0.9996', '--save_last_freq', '1',
        '--eval_freq', '20', '--num_images', '50000', '--gen_bsz', '256', '--sampling_method', 'heun',
        '--ode_order', '1' if arm == 'isru_d' or arm in WIDTHS else '8',
    ])
