"""One 20-epoch training stage or one detached FID50k measurement."""
import argparse
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_jit import evaluate
from main_jit import check_resume_ffn, main as train
from util.ablation_proof import eval_hashes
from ffn import WIDTHS
from util.celeba_ablation import ABLATION, HISTORICAL, RUNS, STUDIES, recipe
from util.midpoint_eval import atomic_json, ema_model, file_hash


def score(cfg, checkpoint, epoch, folder, study=ABLATION):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'fid.json'
    digest = file_hash(checkpoint)
    if receipt.exists():
        raise FileExistsError(receipt)
    started = time.monotonic()
    state = torch.load(checkpoint, mmap=True, weights_only=False, map_location='cpu')
    check_resume_ffn(state, cfg)
    del state
    model = ema_model(checkpoint, epoch, cfg.ffn, torch.device('cuda'), cfg, single_branch=True)
    with tempfile.TemporaryDirectory() as samples, SummaryWriter(str(folder)) as writer:
        cfg.output_dir = samples
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        fid = evaluate(model, cfg, epoch, batch_size=cfg.gen_bsz, log_writer=writer, preloaded_ema=True)
    if not math.isfinite(fid):
        raise ValueError('Nonfinite FID')
    row = dict(source_sha256=eval_hashes(Path(__file__).resolve().parents[1], study.name), fid=fid, epoch=epoch, arm=cfg.ffn, checkpoint=str(checkpoint), checkpoint_sha256=digest,
               seed=cfg.seed, num_images=cfg.num_images, ema=cfg.ema_decay1, batch=cfg.gen_bsz,
               sampler='single-branch Heun50', data_reference='official CelebA train split, deterministic 128px center crop',
               job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(), seconds=time.monotonic()-started)
    atomic_json(receipt, row)
    print(row, flush=True)


def train_stage(cfg, run, epoch):
    last = run / 'checkpoint-last.pth'
    milestone = run / f'checkpoint-{epoch:04d}.pth'
    if milestone.exists():
        raise FileExistsError(milestone)
    run.mkdir(parents=True, exist_ok=True)
    if last.exists():
        if cfg.ffn in WIDTHS and not (run / 'operators-0000.pt').is_file():
            raise FileNotFoundError(run / 'operators-0000.pt')
        state = torch.load(last, weights_only=False, mmap=True, map_location='cpu')
        completed = state['epoch'] + 1
        if not epoch - 20 <= completed <= epoch:
            raise ValueError(f'Invalid stage start {completed} for epoch {epoch}')
        for key in ('optimizer', 'model', 'model_ema1', 'model_ema2', 'rng_state'):
            if not state.get(key):
                raise ValueError(f'Missing {key}')
        check_resume_ffn(state, cfg)
        del state
        cfg.resume = str(last)
    else:
        if epoch != 20:
            raise FileNotFoundError(last)
        completed = 0
    cfg.epochs = epoch
    cfg.output_dir = str(run)
    if completed < epoch:
        train(cfg)
    state = torch.load(last, weights_only=False, mmap=True, map_location='cpu')
    if state['epoch'] + 1 != epoch:
        raise RuntimeError('Training did not reach milestone')
    os.link(last, milestone)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train','fid','e0'))
    parser.add_argument('--study', choices=STUDIES, default='ablation')
    parser.add_argument('arm')
    parser.add_argument('epoch', type=int, choices=range(20, 161, 20))
    parser.add_argument('--data', required=True)
    args = parser.parse_args()
    study = STUDIES[args.study]
    allowed = HISTORICAL if args.phase == 'e0' else study.arms
    if args.arm not in allowed:
        parser.error(f'{args.phase} for {study.name} requires an arm in {list(allowed)}')
    cfg = recipe(args.arm)
    cfg.data_path = args.data
    if args.phase == 'e0':
        if args.epoch != 160 or args.arm not in HISTORICAL:
            parser.error('E0 requires a historical epoch-160 checkpoint')
        score(cfg, RUNS / HISTORICAL[args.arm] / 'checkpoint-0160.pth', 160, study.ops / 'e0' / args.arm, study)
    else:
        run = RUNS / ('20261201-' + study.arms[args.arm] + '-s0')
        if args.phase == 'train':
            train_stage(cfg, run, args.epoch)
        else:
            score(cfg, run / f'checkpoint-{args.epoch:04d}.pth', args.epoch, run / 'fid' / f'epoch-{args.epoch:04d}', study)


if __name__ == '__main__':
    main()
