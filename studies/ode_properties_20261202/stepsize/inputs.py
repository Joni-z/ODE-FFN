"""Disjoint readout images and seeded recipe draws common to every arm."""
import io
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torchvision.transforms.functional import hflip, pil_to_tensor

from bank import load_bank
from common import DATA, OPS, file_hash, publish, read
from denoiser import Denoiser
from generative import digest_tensor
from util.crop import center_crop_arr

OUT = OPS.parent / 'ode-properties-20261203/stepsize'
BATCH = 256
STEPS = 8


def stream_draws(n_batches=STEPS):
    """Record both the actual tensors and the CUDA state for native forward replay."""
    cfg = SimpleNamespace(label_drop_prob=1., num_classes=1, P_std=.8, P_mean=-.8)
    labels = torch.zeros(BATCH, dtype=torch.long, device='cuda')
    shape = (BATCH, 3, 128, 128)
    states, hashes = [], []
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(0)
        for _ in range(n_batches):
            states.append(torch.cuda.get_rng_state())
            dropped = Denoiser.drop_labels(cfg, labels)
            t = Denoiser.sample_t(cfg, BATCH, device='cuda')
            e = torch.randn(shape, device='cuda') * .5
            hashes.append(dict(t=digest_tensor(t), scaled_noise=digest_tensor(e),
                               labels=digest_tensor(dropped), rng_before=digest_tensor(states[-1]),
                               rng_after=digest_tensor(torch.cuda.get_rng_state())))
    return states, hashes


def crop_images(data, names, indices, flips):
    images = torch.empty(len(indices), 3, 128, 128, dtype=torch.uint8)
    with zipfile.ZipFile(data / 'img_align_celeba.zip') as archive:
        for i, (idx, flip) in enumerate(zip(indices, flips, strict=True)):
            with Image.open(io.BytesIO(archive.read('img_align_celeba/' + names[idx]))) as im:
                crop = center_crop_arr(im.convert('RGB'), image_size=128)
                images[i] = pil_to_tensor(hflip(crop) if flip else crop)
    return images


def prepare():
    part = read(OPS / 'bank/manifest.json')
    part_bank = load_bank()
    held = part['samples'][:BATCH]
    exclude = {r['train_index'] for r in held}
    data = DATA / 'celeba'
    partition = data / 'list_eval_partition.txt'
    if file_hash(partition) != part['partition_sha256']:
        raise ValueError('CelebA partition differs from Part B')
    names = [name for line in partition.read_text().splitlines()
             for name, split in [line.split()] if split == '0']
    gen = torch.Generator().manual_seed(0)
    indices = [i for i in torch.randperm(len(names), generator=gen).tolist() if i not in exclude][:BATCH*STEPS]
    flips = (torch.rand(len(indices), generator=gen) < .5).tolist()
    images = crop_images(data, names, indices, flips)
    with (OUT / 'images.pt').open('xb') as f:
        torch.save(images, f)
    _, hashes = stream_draws()
    for step, r in enumerate(hashes):
        sl = slice(step*BATCH, (step+1)*BATCH)
        r.update(batch=step+1, images=digest_tensor(images[sl]), indices=indices[sl], flips=flips[sl])
    publish(OUT / 'stream.json', dict(job=os.environ['SLURM_JOB_ID'], seed=0,
            source_partition=str(partition), partition_sha256=part['partition_sha256'],
            training_count=len(names), batches=hashes, images_file_sha256=file_hash(OUT/'images.pt'),
            part_b_file_sha256=part['sha256'], held_indices=[r['train_index'] for r in held],
            held_images=digest_tensor(part_bank['images'][:BATCH]), held_noise=digest_tensor(part_bank['noise'][:BATCH])))


class Stream:
    def __init__(self):
        manifest = read(OUT/'stream.json')
        self.bank = load_bank()
        self.images = torch.load(OUT/'images.pt', weights_only=True, mmap=True)
        self.states, draws = stream_draws()
        self.rows = manifest['batches']
        used = set(manifest['held_indices'])
        for i, (draw, row) in enumerate(zip(draws, self.rows, strict=True)):
            ids = set(row['indices'])
            if (len(ids) != BATCH or used & ids or any(row[k] != v for k,v in draw.items())
                    or digest_tensor(self.images[i*BATCH:(i+1)*BATCH]) != row['images']):
                raise ValueError(f'Update stream mismatch in batch {i+1}')
            used |= ids
        if (digest_tensor(self.bank['images'][:BATCH]) != manifest['held_images']
                or digest_tensor(self.bank['noise'][:BATCH]) != manifest['held_noise']):
            raise ValueError('Readout bank mismatch')
        self.sha = file_hash(OUT/'stream.json')

    def batch(self, i):
        return self.images[i*BATCH:(i+1)*BATCH], torch.zeros(BATCH, dtype=torch.long)
