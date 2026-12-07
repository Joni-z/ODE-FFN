"""Hash repository source used for the CelebA M0 checks."""
import json
import math
import subprocess
from hashlib import sha256
from pathlib import Path


def source_hashes(root, study='ablation'):
    patterns = ('*.py', 'util/*.py', 'tests/check_celeba_ablation.py',
                'scripts/celeba_ablation_stage.py', 'scripts/activate_torch.sh', 'slurm/celeba_ablation.slurm')
    if study in ('width', 'twin', 'twin2', 'gate', 'n1', 'overparam', 'lrcontrols', 'k14x', 'steplr'):
        patterns += ('tests/check_celeba_width.py', 'scripts/submit_celeba_ablation.py',
                     'scripts/collect_celeba_ablation.py', 'scripts/monitor_slurm.py', f'slurm/celeba_{study}.slurm')
        if study in ('twin', 'twin2', 'gate', 'n1', 'overparam', 'lrcontrols', 'k14x', 'steplr'):
            patterns += ('tests/check_celeba_twin.py', 'tests/check_celeba_twin_results.py',
                         'tests/check_celeba_width_results.py')
        if study in ('twin2', 'gate', 'n1', 'overparam', 'lrcontrols', 'k14x', 'steplr'):
            patterns += ('tests/check_celeba_twin2.py', 'tests/check_celeba_twin2_results.py')
        if study in ('gate', 'n1', 'overparam', 'lrcontrols', 'k14x', 'steplr'):
            patterns += ('tests/check_celeba_gate.py', 'tests/check_celeba_gate_results.py')
        if study in ('n1', 'overparam', 'lrcontrols', 'k14x', 'steplr'):
            patterns += ('tests/check_celeba_n1.py', 'tests/check_celeba_n1_results.py')
        if study in ('overparam', 'lrcontrols', 'k14x', 'steplr'):
            patterns += ('tests/check_celeba_overparam.py', 'tests/check_celeba_overparam_results.py')
        if study in ('lrcontrols', 'k14x', 'steplr'):
            patterns += ('tests/check_celeba_lrcontrols.py', 'tests/check_celeba_lrcontrols_results.py')
        if study in ('k14x', 'steplr'):
            patterns += ('tests/check_celeba_k14x.py', 'tests/check_celeba_k14x_results.py')
        if study == 'steplr':
            patterns += ('tests/check_celeba_steplr.py', 'tests/check_celeba_steplr_results.py')
        if any(not Path(root, name).is_file() for name in patterns if '*' not in name):
            raise FileNotFoundError(f'Incomplete {study}-study source')
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for pattern in patterns for p in sorted(Path(root).glob(pattern))}


def validate_preflight_losses(row):
    losses = row['losses']
    if not 0 < len(losses) == row['optimizer_steps'] <= 50 or not all(math.isfinite(x) for x in losses):
        raise ValueError(f"Incomplete or nonfinite preflight losses for {row['arm']}")


def validate_screen_cost(timing, arms, limit=15):
    empirical = timing['empirical_screen']
    costs = {arm: row['projected_gpu_hours'] for arm, row in empirical['arms'].items()}
    if (costs.keys() != arms.keys() or not all(math.isfinite(v) and v > 0 for v in costs.values())
            or not math.isclose(sum(costs.values()), empirical['total_gpu_hours'], abs_tol=1e-10)
            or sum(costs.values()) > limit):
        raise ValueError(f'PI stop: empirical screen projection {sum(costs.values()):.3f} GPU-h; limit {limit}')


def validate_gate_probe(row):
    n = row['optimizer_steps']
    losses = row['losses']
    peak = row['max_abs_hidden']
    if (not 0 < n <= 50 or len(losses) != n or row['every_step_loss_finite'] is not True
            or not all(isinstance(x, (float, int)) and math.isfinite(x) for x in losses)
            or row['hidden_observations_per_block'] != [n] * 12
            or not isinstance(peak, (float, int)) or not math.isfinite(peak) or peak < 0):
        raise ValueError(f'Incomplete or nonfinite gate preflight: {row["arm"]}')


def eval_hashes(root, study='ablation'):
    return {name: digest for name, digest in source_hashes(root, study).items() if not name.startswith('tests/')}


def launch_eval_hashes(root, commit, study):
    """Use the launch's recorded source file set and hash the actual Git blobs."""
    def blob(name):
        return subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=root)

    if subprocess.run(['git', 'cat-file', '-e', f'{commit}^{{commit}}'], cwd=root,
                      stderr=subprocess.DEVNULL).returncode:
        raise ValueError(f'Launch commit {commit} is unavailable in the local repository')
    # The launch gate checked this inventory against source_hashes at that commit.
    # eval_hashes excludes tests for both generations of the evaluator.
    from util.celeba_ablation import STUDIES
    proof = json.loads(blob(str(STUDIES[study].docs(Path('.')) / 'cpu.json')))
    files = {k: v for k, v in proof['source_sha256'].items() if not k.startswith('tests/')}
    actual = {name: sha256(blob(name)).hexdigest() for name in files}
    if not files or actual != files:
        raise ValueError(f'Evaluator sources at {commit} differ from its CPU proof')
    return actual
