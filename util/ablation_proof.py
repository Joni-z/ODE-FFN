"""Hash repository source used for the CelebA M0 checks."""
from hashlib import sha256
from pathlib import Path


def source_hashes(root):
    patterns = ('*.py', 'util/*.py', 'tests/check_celeba_ablation.py',
                'scripts/celeba_ablation_stage.py', 'scripts/activate_torch.sh', 'slurm/celeba_ablation.slurm')
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for pattern in patterns for p in sorted(Path(root).glob(pattern))}


def eval_hashes(root):
    return {name: digest for name, digest in source_hashes(root).items() if not name.startswith('tests/')}
