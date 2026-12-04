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

    def setUp(self):
        super().setUp()
        ledger = json.loads((self.study.ops / 'training/launch.json').read_text())
        patcher = patch.dict(collector.ADDENDUM10_LEDGERS, {self.study.name: (collector.ledger_digest(ledger),)})
        patcher.start()
        self.addCleanup(patcher.stop)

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

    def test_reject_edited_ledger(self):
        path = self.study.ops / 'training/launch.json'
        ledger = json.loads(path.read_text())
        ledger['jobs'][0]['command'].append('--requeue')
        path.write_text(json.dumps(ledger))
        for phase in (collector.status, collector.results):
            with self.assertRaisesRegex(ValueError, 'frozen screen and Addendum 10'):
                phase(self.study)
        self.assertFalse(list(self.docs.iterdir()))

    def test_published_continuation(self):
        result = json.loads((K14X.docs(ROOT) / 'results.json').read_text())
        peer = json.loads((collector.STUDIES['lrcontrols'].docs(ROOT) / 'results.json').read_text())
        own = result['arms'][ARM]
        other = peer['arms']['linear_shell_4x']
        late = [j for j in own['jobs'] if j['target'] in collector.JUDGED]
        self.assertEqual([int(j['job_id']) for j in late], [25683200, 25683203, 25683205, 25683207, 25683209, 25683211])
        self.assertEqual(result['decision']['K1-4x']['screen_at_100'], 'stop')
        info = result['addendum10']
        self.assertEqual(info, peer['addendum10'])
        self.assertEqual(info['budget']['gpu_hours'], sum(j['elapsed_seconds'] for arm in (own, other)
                                                          for j in arm['jobs'] if j['target'] > 100) / 3600)
        self.assertEqual(round(info['budget']['gpu_hours'], 3), 4.480)
        scores = {'K1-4x': {e: r['fid'] for e, r in own['fid'].items()},
                  'R1-4x': {e: r['fid'] for e, r in other['fid'].items()},
                  'native': {str(e): v for e, v in collector.references()['baseline'].items()},
                  'N1i-4x': {r['epoch']: float(r['N1i-4x']) for r in collector.control_rows(collector.OVERPARAM)}}
        expected = {'K1-4x - R1-4x': None, 'K1-4x - N1i-4x': 'K1-4x', 'K1-4x - native': None,
                    'R1-4x - N1i-4x': 'R1-4x', 'R1-4x - native': None}
        self.assertEqual(info['contrasts'].keys(), expected.keys())
        for name, winner in expected.items():
            a, b = name.split(' - ')
            entry = info['contrasts'][name]
            self.assertEqual(entry['delta'], {str(e): scores[a][str(e)] - scores[b][str(e)]
                                              for e in (100, *collector.JUDGED)})
            self.assertEqual(entry['better'], winner)
            self.assertEqual(entry['verdict'], 'difference' if winner else 'negligible')

    def test_joint_collection_from_receipts(self):
        result = json.loads((K14X.docs(ROOT) / 'results.json').read_text())
        peer = json.loads((collector.STUDIES['lrcontrols'].docs(ROOT) / 'results.json').read_text())
        own, other = result['arms'][ARM], peer['arms']['linear_shell_4x']
        own['fid'] = {int(e): r for e, r in own['fid'].items()}
        raw = {'linear_shell_4x': {'fid': other['fid']}}
        allocations = ''.join(f"{j['job_id']}|a100_tandon|gres/gpu=1\n" for a in (own, other)
                              for j in a['jobs'] if j['target'] > 100)
        ref = {int(r['epoch']): float(r['N1i-4x']) for r in collector.control_rows(collector.OVERPARAM)}
        args = K14X, {ARM: own}, self.ref['baseline'], ref
        with patch.object(collector, 'ledger_jobs', return_value={'jobs': other['jobs'], 'source_commit': peer['source_commit']}), \
                patch.object(collector, 'run_files', return_value=raw), \
                patch.object(collector, 'launch_eval_hashes', return_value=other['fid']['100']['source_sha256']), \
                patch.object(collector, 'remote', return_value=allocations) as read:
            replayed = json.loads(json.dumps(collector.addendum10_evidence(*args)))
            self.assertEqual(replayed, result['addendum10'])
            # A changed measurement must flow through the rule; a missing device allocation must fail.
            for epoch in collector.JUDGED:
                own['fid'][epoch]['fid'] = other['fid'][str(epoch)]['fid'] - 2
            compared = collector.addendum10_evidence(*args)['contrasts']['K1-4x - R1-4x']
            self.assertEqual((compared['verdict'], compared['better']), ('difference', 'K1-4x'))
            read.return_value = allocations.split('\n', 1)[1]
            with self.assertRaisesRegex(ValueError, 'allocation IDs'):
                collector.addendum10_evidence(*args)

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
