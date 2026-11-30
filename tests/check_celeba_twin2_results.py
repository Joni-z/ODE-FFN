"""Check T2's contrasts and registration gate with local Slurm and FID fixtures."""
import contextlib
import csv
import io
import json
import unittest
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector, launcher
from util.ablation_proof import eval_hashes
from util.celeba_ablation import TWIN2, WIDTH


class Twin2Results(ResultsFixture):
    registered = TWIN2

    def launch_identity(self):
        commit, hashes = 'f'*40, eval_hashes(ROOT, 'twin2')
        for mock in (patch.dict(collector.COMMITS, twin2=commit),
                     patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            mock.start()
            self.addCleanup(mock.stop)
        with (WIDTH.docs(ROOT)/'results.csv').open() as f:
            self.w2 = {int(r['epoch']): float(r['W2']) for r in csv.DictReader(f)}
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        return self.w2[epoch] + .125

    def test_receipts_and_deltas(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study), 0)
        lines = [s for s in buf.getvalue().splitlines() if 'FID ' in s]
        self.assertEqual(len(lines), 8)
        for e, line in zip(collector.MILESTONES, lines, strict=True):
            self.assertIn(f'epoch {e}:', line)
            self.assertIn('T2 - W2 +0.125', line)
            self.assertEqual('T2 - native' in line, e in self.ref['baseline'])
        collector.results(self.study)
        raw = json.loads((self.docs/'results.json').read_bytes())
        j, g = [raw['decision']['T2'][k] for k in ('J2','G2')]
        self.assertEqual((j['contrast'],g['contrast']),('T2 - W2','T2 - native'))
        self.assertEqual((j['verdict'],g['verdict'],g['sign_at_160']),('negligible','difference','positive'))
        self.assertEqual(j['delta'],{str(e):.125 for e in collector.MILESTONES})
        self.assertEqual(g['delta'],{str(e):self.w2[e]+.125-b for e,b in self.ref['baseline'].items()})
        with (self.docs/'results.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), ['epoch','baseline','W2','T2'])
        self.assertEqual([(int(r['epoch']),float(r['W2']),float(r['T2'])) for r in rows],
                         [(e,self.w2[e],self.w2[e]+.125) for e in collector.MILESTONES])

    def test_refusals(self):
        p = self.paths['lowrank_linear',120]
        original = p.read_bytes()
        for key in ('job_id','source_sha256','missing'):
            with self.subTest(key=key):
                if key=='missing':
                    p.unlink()
                else:
                    r=json.loads(original)
                    r[key]='wrong'
                    p.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError,'Incomplete run' if key=='missing' else key):
                    collector.results(self.study)
                self.assertEqual(list(self.docs.iterdir()),[])
                p.write_bytes(original)

    def test_chain(self):
        jobs = list(launcher.schedule(self.study))
        self.assertEqual(len(jobs),16)
        previous = None
        for e, train, fid in zip(collector.MILESTONES,jobs[::2],jobs[1::2],strict=True):
            self.assertEqual(train[1:5],(previous,'lowrank_linear','train',e))
            self.assertEqual(fid[1:5],(train[0],'lowrank_linear','fid',e))
            self.assertEqual(train[5].name,'20261201-lowrank-linear-w2048-r192-s0')
            self.assertEqual(fid[5],train[5]/'fid'/f'epoch-{e:04d}')
            previous=train[0]


class Registration(unittest.TestCase):
    def test_unregistered(self):
        with patch.dict(collector.COMMITS, twin2=None), patch.object(collector, 'remote') as read:
            for phase in (collector.status, collector.results):
                with self.assertRaisesRegex(ValueError, 'launch commit is not registered'):
                    phase(TWIN2)
            read.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
