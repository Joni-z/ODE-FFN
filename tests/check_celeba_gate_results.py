"""Exercise both gate arms, including the single-epoch screen, with local job receipts."""
import contextlib
import csv
import io
import json
import unittest
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector
from util.ablation_proof import eval_hashes, validate_gate_probe
from util.celeba_ablation import GATE


class GateResults(ResultsFixture):
    registered = GATE

    def launch_identity(self):
        commit, hashes = 'e'*40, eval_hashes(ROOT, 'gate')
        for p in (patch.dict(collector.COMMITS, gate=commit),
                  patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            p.start()
            self.addCleanup(p.stop)
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        if epoch in self.ref['baseline']:
            return self.ref['baseline'][epoch] + (-1 if arm=='swiglu_ode2' else .125)
        return 100 + epoch/256

    def test_status_and_results(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study),0)
        lines = [s for s in buf.getvalue().splitlines() if 'FID ' in s]
        self.assertEqual(len(lines),16)
        for i, arm in enumerate(GATE.arms):
            for e,line in zip(collector.MILESTONES,lines[8*i:8*i+8],strict=True):
                self.assertIn(f'{self.fixture_fid(arm,e):.3f}', line)
                self.assertEqual('X - native' in line, e in self.ref['baseline'])
                self.assertNotIn(' - K1',line)
                if e==100:
                    self.assertIn('(continue)' if arm=='swiglu_ode2' else '(stop)',line)
        collector.results(self.study)
        report = json.loads((self.docs/'results.json').read_text())
        for arm,label,delta,screen,verdict in [('swiglu_ode2','G2',-1,'continue','difference'),
                                                ('swiglu_exp','Gexp',.125,'stop','negligible')]:
            g = report['decision'][label]['G']
            self.assertEqual(g['contrast'],label+' - native')
            self.assertEqual(g['screen_at_100'],screen)
            self.assertEqual(g['verdict'],verdict)
            self.assertEqual(g['delta'],{str(e):delta for e in self.ref['baseline']})
            self.assertEqual(report['arms'][arm]['params'],130405632)
            self.assertNotIn('operators_0000',report['arms'][arm])
        with (self.docs/'results.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]),['epoch','baseline','G2','Gexp'])
        self.assertEqual([int(r['epoch']) for r in rows],list(collector.MILESTONES))
        self.assertEqual(rows[0]['baseline'],'')
        self.assertEqual(list(report['references']),['file','baseline'])

    def test_bad_receipt(self):
        p = self.paths['swiglu_exp',100]
        row = json.loads(p.read_text())
        row['source_sha256'] = {}
        p.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError,'source_sha256'):
            collector.results(self.study)
        self.assertEqual(list(self.docs.iterdir()),[])


class Gates(unittest.TestCase):
    def test_unregistered(self):
        with patch.dict(collector.COMMITS,gate=None), patch.object(collector,'remote') as read:
            for phase in (collector.status,collector.results):
                with self.assertRaisesRegex(ValueError,'launch commit is not registered'):
                    phase(GATE)
            read.assert_not_called()

    def test_preflight_diagnostics(self):
        row = dict(arm='swiglu_exp',optimizer_steps=2,losses=[1.,.5],every_step_loss_finite=True,
                   hidden_observations_per_block=[2]*12,max_abs_hidden=3.5)
        validate_gate_probe(row)
        for bad in (dict(losses=[1.,float('inf')]),dict(every_step_loss_finite=False),
                    dict(hidden_observations_per_block=[1]*12),dict(max_abs_hidden=float('nan'))):
            with self.assertRaises(ValueError):
                validate_gate_probe(dict(row,**bad))


if __name__=='__main__':
    unittest.main(verbosity=2)
