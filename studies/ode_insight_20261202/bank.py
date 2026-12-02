"""Build one reproducible training-input bank, including the training flip."""
import os
from functools import lru_cache
import io
import hashlib
import time
import zipfile
from pathlib import Path
from PIL import Image
import torch
from torchvision.transforms.functional import pil_to_tensor, hflip
from util.crop import center_crop_arr
from common import DATA, OPS, publish, file_hash, read


def main():
    started=time.monotonic()
    place=OPS/'bank'
    place.mkdir(exist_ok=True)
    target=place/'bank.pt'
    if target.exists():
        raise FileExistsError(target)
    root=DATA/'celeba'
    partition=root/'list_eval_partition.txt'
    names=[name for line in partition.read_text().splitlines() for name,split in [line.split()] if split=='0']
    # Dedicated CPU generators keep the chosen images and orientation independent of batch shape.
    gen=torch.Generator().manual_seed(0)
    indices=torch.randperm(len(names),generator=gen)[:2048].tolist()
    flips=(torch.rand(2048,generator=gen)<0.5).tolist()
    x=torch.empty(2048,3,128,128,dtype=torch.uint8)
    entries=[]
    with zipfile.ZipFile(root/'img_align_celeba.zip') as archive:
        for i,(idx,flip) in enumerate(zip(indices,flips)):
            name=names[idx]
            raw=archive.read('img_align_celeba/'+name)
            with Image.open(io.BytesIO(raw)) as image:
                crop=center_crop_arr(image.convert('RGB'),128)
                x[i]=pil_to_tensor(hflip(crop) if flip else crop)
            entries.append(dict(train_index=idx,file=name,flip=flip,sha256=hashlib.sha256(raw).hexdigest()))
    noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(0),dtype=torch.float32)
    tmp=place/'bank.tmp'
    with tmp.open('xb') as f:
        torch.save(dict(images=x,noise=noise),f)
    os.link(tmp,target)
    tmp.unlink()
    publish(place/'manifest.json',dict(samples=entries,sha256=file_hash(target),partition_sha256=file_hash(partition),
            train_count=len(names),selection_seed=0,noise_seed=0,job=os.environ['SLURM_JOB_ID'],
            elapsed_s=time.monotonic()-started))


@lru_cache(None)
def bank_sha256():
    digest=file_hash(OPS/'bank/bank.pt')
    manifest=read(OPS/'bank/manifest.json')
    if digest!=manifest['sha256'] or len({e['file'] for e in manifest['samples']})!=2048:
        raise ValueError('Input bank identity mismatch')
    return digest


def load_bank():
    bank_sha256()
    return torch.load(OPS/'bank/bank.pt',map_location='cpu',mmap=True,weights_only=True)


def batches(bank,t,count=2048,batch=32):
    if count % batch:
        raise ValueError('Expected complete batches')
    for i in range(0,count,batch):
        x=bank['images'][i:i+batch].cuda().float().div_(255)*2-1
        e=bank['noise'][i:i+batch].cuda()*0.5
        timevec=torch.full((batch,1,1,1),t,device=x.device)
        yield timevec*x+(1-timevec)*e,timevec,torch.zeros(batch,dtype=torch.long,device=x.device)


if __name__=='__main__':
    main()
