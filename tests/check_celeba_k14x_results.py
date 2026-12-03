"""Verify Addendum 9's screen, continuation and snapshots through the collector."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector, launcher
from util.ablation_proof import eval_hashes, validate_screen_cost
from util.celeba_ablation import K14X, lr_screen_targets

ARM = 'isru_d_4x'


class K1Screen(ResultsFixture):
    registered = K14X

    def launch_identity(self):
        hashes = eval_hashes(ROOT, 'k14x')
        commit = 'a' * 40
        for patcher in (patch.dict(collector.COMMITS, k14x=commit),
                        patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            patcher.start()
            self.addCleanup(patcher.stop)
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        return lr_screen_targets(ROOT)[arm] - 1.

    def test_screen_and_contrasts(self):
        self.assertEqual(len(list(launcher.schedule(self.study))), 10)
        self.assertEqual([r[4] for r in launcher.schedule(self.study, ARM)], [120, 120, 140, 140, 160, 160])
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        out = buf.getvalue()
        self.assertIn('0.836 GPU-h; unknown jobs: 0', out)
        self.assertEqual(out.count('K1-4x - K1'), 5)
        self.assertEqual(out.count('K1-4x - R1'), 5)
        self.assertEqual(out.count('K1-4x - N1i-4x'), 1)
        self.assertIn('Epoch-100 screen: continue', out)
        collector.results(self.study)
        results = json.loads((self.docs/'results.json').read_text())
        decision = results['decision']['K1-4x']
        self.assertEqual(decision['screen_at_100'], 'continue')
        self.assertEqual(decision['N1i-4x']['delta'], {'100': -1.0})
        self.assertEqual(len(decision['K1']['delta']), 5)
        self.assertTrue(results['arms'][ARM]['operators_0000']['path'].endswith('/operators/epoch-0000.pth'))
        p = self.paths[ARM, 100]
        row = json.loads(p.read_text())
        row['fid'] += .0001
        p.write_text(json.dumps(row))
        with patch.object(launcher, 'validate', return_value=(self.commit, {})), \
                self.assertRaisesRegex(ValueError, 'did not pass'):
            launcher.submit(self.study, ARM)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            collector.status(self.study)
            p.unlink()
            collector.status(self.study)
        self.assertIn('Epoch-100 screen: stop', buf.getvalue())
        self.assertIn('Epoch-100 screen: pending', buf.getvalue())

    def test_budget_and_registration(self):
        for cost in (4.5, 4.50001):
            timing = dict(empirical_screen=dict(total_gpu_hours=cost, arms={ARM: dict(projected_gpu_hours=cost)}))
            if cost == 4.5:
                validate_screen_cost(timing, self.study.arms, self.study.screen_gate_gpu_hours)
            else:
                with self.assertRaisesRegex(ValueError, 'limit 4.5'):
                    validate_screen_cost(timing, self.study.arms, self.study.screen_gate_gpu_hours)
        for phase in (collector.status, collector.results):
            with patch.dict(collector.COMMITS, k14x=None), patch.object(collector, 'remote') as read:
                with self.assertRaisesRegex(ValueError, 'not registered'):
                    phase(self.study)
                read.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
