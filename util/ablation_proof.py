"""Hash repository source used for the CelebA M0 checks."""
from hashlib import sha256
from pathlib import Path


def source_hashes(root, study='ablation'):
    patterns = ('*.py', 'util/*.py', 'tests/check_celeba_ablation.py',
                'scripts/celeba_ablation_stage.py', 'scripts/activate_torch.sh', 'slurm/celeba_ablation.slurm')
    if study == 'width':
        patterns += ('tests/check_celeba_width.py', 'scripts/submit_celeba_ablation.py',
                     'scripts/collect_celeba_ablation.py', 'scripts/monitor_slurm.py', 'slurm/celeba_width.slurm')
        if any(not Path(root, name).is_file() for name in patterns if '*' not in name):
            raise FileNotFoundError('Incomplete width-study source')
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for pattern in patterns for p in sorted(Path(root).glob(pattern))}


def eval_hashes(root, study='ablation'):
    return {name: digest for name, digest in source_hashes(root, study).items() if not name.startswith('tests/')}
