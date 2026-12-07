"""Exercise the steplr schedule, contrasts, timing reuse and registration gate against local receipts."""
import contextlib
import copy
import csv
import io
import json
import unittest
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector, launcher
from util.ablation_proof import eval_hashes
from util.celeba_ablation import STEPLR


class SteplrResults(ResultsFixture):
    registered = STEPLR

    def launch_identity(self):
        hashes = eval_hashes(ROOT, 'steplr')
        commit = 'a' * 40
        for p in (patch.dict(collector.COMMITS, steplr=commit),
                  patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            p.start()
            self.addCleanup(p.stop)
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        # D negligible (12x within 0.5 of R1-4x); E a difference (3x 2.0 above R1).
        controls = collector.steplr_references()
        if arm == 'mlp_init_12x':
            return controls['R1-4x'][epoch] + .5
        return controls['R1'][epoch] + 2

    def test_contrasts(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        lines = buf.getvalue()
        self.assertIn('Slurm allocations so far: 2.676 of 14 GPU-h; unknown jobs: 0', lines)
        self.assertEqual(lines.count('160/160 epochs'), 2)
        self.assertEqual(lines.count('D = N1i-12x - R1-4x +0.500'), 8)
        self.assertEqual(lines.count('E = N1i-3x - R1 +2.000'), 8)
        self.assertEqual(lines.count(' - N1i-4x '), 16)
        self.assertIn('D = N1i-12x - R1-4x: negligible', lines)
        self.assertIn('E = N1i-3x - R1: difference', lines)
        self.assertNotIn(' - K1 ', lines)
        self.assertNotIn(' - native ', lines)
        collector.results(self.study)
        result = json.loads((self.docs/'results.json').read_text())
        decision = result['decision']
        self.assertEqual(decision['N1i-12x']['D']['verdict'], 'negligible')
        self.assertEqual(decision['N1i-12x']['D']['contrast'], 'N1i-12x - R1-4x')
        self.assertEqual(decision['N1i-3x']['E']['verdict'], 'difference')
        self.assertEqual(decision['N1i-3x']['E']['contrast'], 'N1i-3x - R1')
        self.assertEqual(set(decision['N1i-12x']), {'D', 'versus_N1i-4x'})
        self.assertNotIn('screen_epoch', decision)
        self.assertEqual(result['account'], 'torch_pr_637_tandon_advanced')
        self.assertEqual({a: r['trainable_params'] + r['frozen_position_params'] for a, r in result['arms'].items()},
                         dict.fromkeys(STEPLR.arms, 95_842_560))
        with (self.docs/'results.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(list(rows[0]), ['epoch', 'R1', 'R1-4x', 'N1i-4x', 'N1i-3x', 'N1i-12x'])
        self.assertEqual([int(r['epoch']) for r in rows], list(range(20, 161, 20)))
        self.paths['mlp_init_12x', 160].unlink()
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        self.assertNotIn('D = N1i-12x - R1-4x: ', buf.getvalue())


class Schedule(unittest.TestCase):
    def test_graph(self):
        preview = list(launcher.schedule(STEPLR))
        self.assertEqual(len(preview), 32)
        for arm in STEPLR.arms:
            rows = [r for r in preview if r[2] == arm]
            self.assertEqual([(r[3], r[4]) for r in rows],
                             [(phase, e) for e in range(20, 161, 20) for phase in ('train', 'fid')])
            deps = [None] + [f'{arm}-train-{e}' for e in range(20, 141, 20)]
            self.assertEqual([r[1] for r in rows if r[3] == 'train'], deps)
            self.assertEqual([r[1] for r in rows if r[3] == 'fid'], [f'{arm}-train-{e}' for e in range(20, 161, 20)])
            self.assertEqual(str(rows[0][5]), f'/scratch/zz5070/ODE_FFN/runs/celeba/20261208-{STEPLR.arms[arm]}-s0')
        self.assertEqual(STEPLR.arms, {'mlp_init_3x': 'mlp-init-3x-w1200', 'mlp_init_12x': 'mlp-init-12x-w1200'})
        with self.assertRaisesRegex(ValueError, 'Continuation'):
            list(launcher.schedule(STEPLR, 'mlp_init_3x'))

    def test_unregistered(self):
        self.assertIsNone(collector.COMMITS['steplr'])
        with patch.object(collector, 'remote') as remote:
            with self.assertRaisesRegex(ValueError, 'not registered'):
                collector.status(STEPLR)
            remote.assert_not_called()


class Preflight(unittest.TestCase):
    def test_rates(self):
        for arm, scale in (('mlp_init_3x', 3), ('mlp_init_12x', 12)):
            row = dict(group_lrs=[dict(lr=5e-5, lr_scale=1, tensors=90), dict(lr=5e-5, lr_scale=1, tensors=44),
                                  dict(lr=5e-5 * scale, lr_scale=scale, tensors=24)])
            collector.validate_steplr_rates(arm, row)
            wrong = copy.deepcopy(row)
            wrong['group_lrs'][2]['lr'] = 2e-4
            with self.assertRaisesRegex(ValueError, 'rates mismatch'):
                collector.validate_steplr_rates(arm, wrong)

    def test_timing_reuse(self):
        ref = json.loads((ROOT/'docs/celeba128-overparam-20261203/timing.json').read_text())['arms']['mlp_init_4x']
        derived = ('train_stage_seconds', 'fid_stage_seconds', 'train_limit_minutes', 'fid_limit_minutes',
                   'projected_gpu_hours')
        own = dict(train_stage_seconds=1., fid_stage_seconds=2., train_limit_minutes=1, fid_limit_minutes=1,
                   projected_gpu_hours=.01)
        arms = {'mlp_init_3x': dict(own, gpu=ref['gpu'], steady_step_seconds=ref['steady_step_seconds'] * 1.09,
                                    heun50_batch_seconds=ref['heun50_batch_seconds'] * .95),
                'mlp_init_12x': dict(own, gpu=ref['gpu'], steady_step_seconds=ref['steady_step_seconds'] * 1.11,
                                     heun50_batch_seconds=ref['heun50_batch_seconds'])}
        timing = collector.steplr_timing(arms)
        self.assertTrue(timing['arms']['mlp_init_3x']['reused'])
        self.assertEqual({k: arms['mlp_init_3x'][k] for k in derived}, {k: ref[k] for k in derived})
        self.assertEqual(arms['mlp_init_3x']['stage_seconds_source'], 'N1i-4x')
        self.assertFalse(timing['arms']['mlp_init_12x']['reused'])
        self.assertEqual({k: arms['mlp_init_12x'][k] for k in derived}, own)
        self.assertEqual(timing['arms']['mlp_init_3x']['computed'], own)
        self.assertEqual(timing['n1i_4x_allocations']['jobs'], 16)
        self.assertAlmostEqual(timing['n1i_4x_allocations']['gpu_hours'], 3.8133333333)
        self.assertAlmostEqual(timing['projected_gpu_hours'], 2 * 3.8133333333)
        self.assertEqual(timing['cap_gpu_hours'], 14)
        other = {'mlp_init_3x': dict(arms['mlp_init_12x'], gpu='NVIDIA H100 80GB HBM3',
                                     steady_step_seconds=ref['steady_step_seconds'])}
        self.assertFalse(collector.steplr_timing(other)['arms']['mlp_init_3x']['reused'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
