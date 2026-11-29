"""Shared model identities and the fixed CelebA128 recipe."""
from pathlib import Path

from main_jit import get_args_parser

ROOT = Path('/scratch/zz5070/ODE_FFN')
OPS = ROOT / 'operations/celeba-ablation-20261130'
RUNS = ROOT / 'runs/celeba'
ARMS = {'linear_shell': 'linear-w1200', 'swiglu_narrow': 'swiglu-w1200'}
HISTORICAL = {'swiglu': '20261114-b16-swiglu-s0-to160', 'isru_d': '20261114-b16-isrud-w1200-k1-s0'}
COUNTS = {'linear_shell': 130402560, 'swiglu_narrow': 106939776, 'swiglu': 130405632}


def recipe(arm):
    width = 1200 if arm in ('linear_shell', 'swiglu_narrow', 'isru_d') else 0
    return get_args_parser().parse_args([
        '--dataset', 'celeba', '--model', 'JiT-B/16', '--img_size', '128', '--class_num', '1',
        '--ffn', arm, '--ode_hidden_dim', str(width), '--seed', '0',
        '--label_drop_prob', '1', '--cfg', '0', '--noise_scale', '0.5', '--P_mean', '-0.8', '--P_std', '0.8',
        '--batch_size', '256', '--num_workers', '4', '--epochs', '160', '--warmup_epochs', '5',
        '--blr', '0.00005', '--lr_schedule', 'constant', '--weight_decay', '0',
        '--ema_decay1', '0.9999', '--ema_decay2', '0.9996', '--save_last_freq', '1',
        '--eval_freq', '20', '--num_images', '50000', '--gen_bsz', '256', '--sampling_method', 'heun',
        '--ode_order', '1' if arm == 'isru_d' else '8',
    ])
