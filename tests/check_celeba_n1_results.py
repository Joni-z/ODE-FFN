"""N1 uses the unrounded R1 and K1 references and has no epoch-100 decision."""
import contextlib
import csv
import io
import json
import unittest
from unittest.mock import patch

from check_celeba_width_results import ROOT, ResultsFixture, collector
from util.ablation_proof import eval_hashes
from util.celeba_ablation import N1


class N1Results(ResultsFixture):
    registered = N1

    def launch_identity(self):
        commit, hashes = 'a' * 40, eval_hashes(ROOT, 'n1')
        for p in (patch.dict(collector.COMMITS, n1=commit),
                  patch.object(collector, 'launch_eval_hashes', return_value=hashes)):
            p.start()
            self.addCleanup(p.stop)
        return commit, hashes

    def fixture_fid(self, arm, epoch):
        return collector.r1_reference()[epoch] + 1.25

    def test_registered_contrasts(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(collector.status(self.study), 0)
        lines = [line for line in output.getvalue().splitlines() if 'FID ' in line]
        self.assertEqual(len(lines), 8)
        for epoch, line in zip(collector.MILESTONES, lines, strict=True):
            self.assertIn('N1 - R1 +1.250', line)
            self.assertEqual('N1 - K1' in line, epoch in self.ref['K1'])
        collector.results(self.study)
        report = json.loads((self.docs/'results.json').read_text())
        self.assertNotIn('screen_epoch', report['decision'])
        decision = report['decision']['N1']
        self.assertEqual(set(decision), {'D', 'N1_minus_K1'})
        for key, ref, expected in [('D', 'R1', 'difference'), ('N1_minus_K1', 'K1', 'negligible')]:
            row = decision[key]
            self.assertEqual(row['contrast'], 'N1 - ' + ref)
            self.assertEqual(row['verdict'], expected)
            values = report['references'][ref]
            self.assertEqual(row['delta'], {e: self.fixture_fid('mlp', int(e)) - x for e, x in values.items()})
        self.assertNotIn('operators_0000', report['arms']['mlp'])
        with (self.docs/'results.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(list(rows[0]), ['epoch', 'R1', 'K1', 'N1'])
        self.assertEqual(len(rows), 8)


class Unregistered(unittest.TestCase):
    def test_refusal(self):
        with patch.dict(collector.COMMITS, n1=None), patch.object(collector, 'remote') as remote:
            for phase in (collector.results, collector.status):
                with self.assertRaisesRegex(ValueError, 'launch commit is not registered'):
                    phase(N1)
            remote.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
