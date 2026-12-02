"""Exercise the budget, four screens, and one-arm continuation against local receipts."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector, launcher
from util.ablation_proof import eval_hashes, validate_screen_cost
from util.celeba_ablation import OVERPARAM


class OverparamResults(ResultsFixture):
    registered = OVERPARAM

    def launch_identity(self):
        hashes = eval_hashes(ROOT, 'overparam')
        commit = 'a' * 40
        for p in (patch.dict(collector.COMMITS, overparam=commit),
                  patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            p.start()
            self.addCleanup(p.stop)
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        if arm == 'swiglu_linear':
            return self.ref['baseline'].get(epoch, 80.) - 1
        diff = 1 + (0.01 if arm == 'mlp_init_2x' and epoch == 80 else 0)
        return collector.r1_reference()[epoch] + diff

    def test_decisions(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        lines = buf.getvalue()
        self.assertIn('3.344 GPU-h; unknown jobs: 0', lines)
        self.assertEqual(lines.count('/100 epochs'), 4)
        self.assertEqual(lines.count(' - R1 '), 15)
        self.assertEqual(lines.count(' - N1 '), 15)
        self.assertEqual(lines.count('N2 - native -1.000'), 1)
        self.assertEqual(lines.count('Epoch-100 screen: continue'), 3)
        self.assertEqual(lines.count('Epoch-100 screen: stop'), 1)
        collector.results(self.study)
        result = json.loads((self.docs/'results.json').read_text())
        self.assertEqual(result['decision']['N1i-2x']['screen_at_100'], 'stop')
        self.assertEqual(result['decision']['N2']['screen_at_100'], 'continue')
        self.paths['mlp_init', 80].unlink()
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        self.assertIn('Epoch-100 screen: pending', buf.getvalue())

    def test_graph(self):
        preview = list(launcher.schedule(self.study))
        self.assertEqual(len(preview), 40)
        for arm in self.study.arms:
            stages = list(launcher.schedule(self.study, arm))
            self.assertEqual(len(stages), 6)
            self.assertEqual(stages[0][1], f'{arm}-train-100')
            self.assertTrue(all(r[2] == arm and r[4] in (120, 140, 160) for r in stages))
            self.assertFalse({r[0] for r in stages} & {r[0] for r in preview})
            self.assertEqual([r[1] for r in stages],
                             [f'{arm}-train-{e}' for e in (100, 120, 120, 140, 140, 160)])

    def test_continued_ledger(self):
        path = self.study.ops/'training/launch.json'
        ledger = json.loads(path.read_text())
        for n, (name, dep, arm, phase, epoch, output) in enumerate(launcher.schedule(self.study, 'mlp_init'), 41):
            job = str(n)
            self.rows[job] = [job, 'PENDING', '0:0', '0', '', 'torch_pr_637_tandon_advanced']
            ledger['jobs'].append(dict(name=name, job_id=job, arm=arm, phase=phase, target=epoch, output=str(output)))
        self.accounting()
        path.write_text(json.dumps(ledger))
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        self.assertEqual(buf.getvalue().count('/160 epochs'), 1)
        self.assertEqual(buf.getvalue().count('/100 epochs'), 3)


class Timing(unittest.TestCase):
    def test_historical_replay(self):
        from util.celeba_ablation import GATE, N1
        n1 = json.loads((N1.docs(ROOT)/'readiness.json').read_text())['cuda']['mlp']
        g2 = json.loads((GATE.docs(ROOT)/'readiness.json').read_text())['cuda']['swiglu_ode2']
        cuda = {a: g2 if a == 'swiglu_linear' else n1 for a in OVERPARAM.arms}
        cost = collector.empirical_screen(cuda)
        validate_screen_cost({'empirical_screen': cost}, OVERPARAM.arms)
        for arm, r in cost['arms'].items():
            self.assertTrue(all(v['matched_gpu'] and v['speed_ratio'] == 1 for v in r['stages'].values()))
            if arm != 'swiglu_linear':
                self.assertAlmostEqual(r['projected_gpu_hours'], 3.2327777778)
        cost['arms']['swiglu_linear']['projected_gpu_hours'] += 15
        cost['total_gpu_hours'] += 15
        with self.assertRaisesRegex(ValueError, 'limit 15'):
            validate_screen_cost({'empirical_screen': cost}, OVERPARAM.arms)

    def test_unregistered(self):
        with patch.dict(collector.COMMITS, overparam=None), patch.object(collector, 'remote') as remote:
            with self.assertRaisesRegex(ValueError, 'not registered'):
                collector.status(OVERPARAM)
            remote.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
