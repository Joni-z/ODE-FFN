"""Exercise Addendum 8's screen decisions, budget and Slurm continuation locally."""
import contextlib
import io
import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector, launcher
from util.ablation_proof import eval_hashes, validate_screen_cost
from util.celeba_ablation import LRCONTROLS, lr_screen_targets


class LRControls(ResultsFixture):
    registered = LRCONTROLS

    def setUp(self):
        super().setUp()
        ledger = json.loads((self.study.ops / 'training/launch.json').read_text())
        patcher = patch.dict(collector.ADDENDUM10_LEDGERS, {self.study.name: (collector.ledger_digest(ledger),)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def launch_identity(self):
        hashes = eval_hashes(ROOT, 'lrcontrols')
        commit = 'a' * 40
        for patcher in (patch.dict(collector.COMMITS, lrcontrols=commit),
                        patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            patcher.start()
            self.addCleanup(patcher.stop)
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        target = lr_screen_targets(ROOT)[arm]
        return target - (1. if arm == 'swiglu_4x' else .9999)

    def test_contrasts(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        out = buf.getvalue()
        self.assertIn('1.672 GPU-h; unknown jobs: 0', out)
        self.assertEqual(out.count('S4 - native'), 1)
        self.assertEqual(out.count('R1-4x - R1'), 5)
        self.assertEqual(out.count('R1-4x - N1i-4x'), 1)
        self.assertEqual(out.count('Epoch-100 screen: continue'), 1)
        self.assertEqual(out.count('Epoch-100 screen: stop'), 1)
        collector.results(self.study)
        decision = json.loads((self.docs/'results.json').read_text())['decision']
        self.assertEqual(decision['S4']['screen_at_100'], 'continue')
        self.assertEqual(decision['R1-4x']['screen_at_100'], 'stop')
        self.paths['swiglu_4x', 100].unlink()
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            collector.status(self.study)
        self.assertIn('Epoch-100 screen: pending', buf.getvalue())

    def test_continuation(self):
        arm = 'swiglu_4x'
        ledger_path = self.study.ops/'training/launch.json'
        ledger = json.loads(ledger_path.read_text())
        original = ledger['jobs']
        self.assertEqual(len(original), 20)
        selected = self.runs[arm]
        parent, = [j['job_id'] for j in original if j['name'] == arm+'-train-100']
        (selected/'source-commit.txt').write_text(self.commit)
        ledger['monitor_pid'] = 1234
        ledger_path.write_text(json.dumps(ledger))
        times = {'arms': {arm: {'train_stage_seconds': 1200, 'fid_stage_seconds': 600}}}
        submitted = []

        def command(cmd, text):
            if cmd[0] == 'sacct':
                self.assertEqual(cmd, ['sacct', '-X', '-nP', '-j', parent, '-o', 'JobID,State,ExitCode'])
                return f'{parent}|COMPLETED|0:0\n'
            if cmd[0] == 'ps':
                return str(ledger_path)
            self.assertEqual(cmd[0], 'sbatch')
            submitted.append(cmd)
            return str(100 + len(submitted))

        purged = subprocess.CompletedProcess([], 1, '', 'slurm_load_jobs error: Invalid job id specified')
        with patch.object(launcher, 'validate', return_value=(self.commit, times)), \
                patch.object(launcher.subprocess, 'run', return_value=purged) as controller, \
                patch.object(launcher.subprocess, 'check_output', side_effect=command):
            with self.assertRaisesRegex(ValueError, 'did not pass'):
                launcher.submit(self.study, 'linear_shell_4x')
            with self.assertRaises(FileNotFoundError):
                launcher.submit(self.study, arm)
            self.assertEqual(submitted, [])
            for filename in ('checkpoint-last.pth', 'checkpoint-0100.pth'):
                (selected/filename).touch()
            launcher.submit(self.study, arm)
            launcher.submit(self.study, arm)
            controller.assert_called_with(['scontrol', 'show', 'job', parent], capture_output=True, text=True)
        self.assertEqual(len(submitted), 6)
        self.assertFalse(any(c.startswith('--dependency') for c in submitted[0]))
        extended = json.loads(ledger_path.read_text())['jobs']
        self.assertEqual(extended[:20], original)
        self.assertEqual([j['afterok'] for j in extended[20:]], [None, '101', '101', '103', '103', '105'])
        for j in extended[21:]:
            self.assertIn('--dependency=afterok:'+j['afterok'], j['command'])
        for j in extended[20:]:
            self.rows[j['job_id']] = [j['job_id'], 'PENDING', '0:0', '0', '', 'torch_pr_637_tandon_advanced']
        self.accounting()
        # The launcher can simulate a passing S4 screen, but this published
        # study's ledger permits only the six registered R1-4x jobs.
        for phase in (collector.status, collector.results):
            with self.assertRaisesRegex(ValueError, 'frozen screen and Addendum 10'):
                phase(self.study)
        self.assertFalse(list(self.docs.iterdir()))

    def test_published_continuation(self):
        result = json.loads((LRCONTROLS.docs(ROOT) / 'results.json').read_text())
        jobs = result['arms']['linear_shell_4x']['jobs']
        late = [j for j in jobs if j['target'] in collector.JUDGED]
        self.assertEqual([int(j['job_id']) for j in late], [25683282, 25683283, 25683286, 25683288, 25683290, 25683294])
        self.assertTrue(all(j['partition'] == 'a100_tandon' and j['gpu_hours'] == j['elapsed_seconds'] / 3600 for j in late))
        self.assertEqual(max(j['target'] for j in result['arms']['swiglu_4x']['jobs']), 100)
        self.assertEqual(result['decision']['R1-4x']['screen_at_100'], 'stop')
        contrasts = result['addendum10']['contrasts']
        self.assertEqual(contrasts['R1-4x - N1i-4x']['better'], 'R1-4x')
        self.assertEqual(contrasts['R1-4x - native']['verdict'], 'negligible')

    def test_dependency_guards(self):
        with patch.object(launcher.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '', '')):
            self.assertEqual(launcher.continuation_dependency('83', Path('.')), '83')
        fail = subprocess.CompletedProcess([], 1, '', 'scheduler unavailable')
        with patch.object(launcher.subprocess, 'run', return_value=fail), self.assertRaises(subprocess.CalledProcessError):
            launcher.continuation_dependency('83', Path('.'))
        fail.stderr = 'Invalid job id specified'
        with patch.object(launcher.subprocess, 'run', return_value=fail), \
                patch.object(launcher.subprocess, 'check_output', return_value='83|FAILED|1:0\n'), \
                self.assertRaisesRegex(ValueError, 'lacks successful accounting'):
            launcher.continuation_dependency('83', Path('.'))

    def test_budget_and_registration(self):
        for total, allowed in [(9., True), (9.00001, False)]:
            cost = dict(total_gpu_hours=total, arms={a: dict(projected_gpu_hours=total/2) for a in self.study.arms})
            if allowed:
                validate_screen_cost({'empirical_screen': cost}, self.study.arms, self.study.screen_gate_gpu_hours)
            else:
                with self.assertRaisesRegex(ValueError, 'limit 9'):
                    validate_screen_cost({'empirical_screen': cost}, self.study.arms, self.study.screen_gate_gpu_hours)
        with patch.dict(collector.COMMITS, lrcontrols=None), patch.object(collector, 'remote') as remote:
            with self.assertRaisesRegex(ValueError, 'not registered'):
                collector.status(self.study)
            remote.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
