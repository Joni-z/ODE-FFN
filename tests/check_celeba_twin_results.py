"""Run the twin collector with local fixtures and replay both published result files."""
import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_celeba_width_results import ResultsFixture, ROOT, collector, launcher
from util.ablation_proof import eval_hashes, launch_eval_hashes
from util.celeba_ablation import ABLATION, TWIN, WIDTH, Study


class TwinResults(ResultsFixture):
    registered = TWIN

    def launch_identity(self):
        # Production has no twin launch commit. Simulate the future verified Git receipt.
        commit, proof = 'f'*40, eval_hashes(ROOT,'twin')
        for mock in (patch.dict(collector.COMMITS,twin=commit),
                     patch.object(collector,'launch_eval_hashes',return_value=proof)):
            mock.start()
            self.addCleanup(mock.stop)
        self.w3 = {int(r['epoch']):float(r['W3']) for r in
                   csv.DictReader((WIDTH.docs(ROOT)/'results.csv').read_text().splitlines())}
        return commit, proof

    def fixture_fid(self, arm, epoch):
        return self.w3[epoch]+.125

    def test_contrasts_and_status(self):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(collector.status(self.study),0)
        self.assertIn('T diag_linear: 160/160',buf.getvalue())
        self.assertIn('X - W3 +0.125, X - native +1.145',buf.getvalue())
        self.assertEqual(list(self.docs.iterdir()),[])
        collector.results(self.study)
        raw=json.loads((self.docs/'results.json').read_bytes())
        j,g=[raw['decision']['T'][key] for key in ('J','G')]
        self.assertEqual((j['verdict'],g['verdict'],g['sign_at_160']),('negligible','difference','positive'))
        self.assertEqual(set(j['delta']),{str(e) for e in collector.MILESTONES})
        self.assertEqual(set(g['delta']),{str(e) for e in (100,120,140,160)})
        for e in collector.MILESTONES:
            self.assertEqual(j['delta'][str(e)],.125)
            if e>=100:
                self.assertEqual(g['delta'][str(e)],self.w3[e]+.125-self.ref['baseline'][e])
        self.assertEqual(raw['arms']['diag_linear']['operators_0000']['size_bytes'],len('diag_linear'))
        with (self.docs/'results.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(list(rows[0]),['epoch','baseline','W3','T'])
        self.assertEqual([int(r['epoch']) for r in rows],list(collector.MILESTONES))
        for r in rows:
            self.assertEqual(float(r['W3']),self.w3[int(r['epoch'])])
            self.assertEqual(float(r['T']),self.fixture_fid('diag_linear',int(r['epoch'])))

    def test_refusals(self):
        path=self.paths['diag_linear',120]
        original=path.read_bytes()
        for fault, message in [('missing','Incomplete run'),('job_id','job_id'),('source_sha256','source_sha256')]:
            with self.subTest(fault=fault):
                if fault=='missing':
                    path.unlink()
                else:
                    row=json.loads(original)
                    row[fault]='999' if fault=='job_id' else {'ffn.py':'wrong'}
                    path.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError,message):
                    collector.results(self.study)
                self.assertEqual(list(self.docs.iterdir()),[])
                path.write_bytes(original)
        epochs=self.runs['diag_linear']/'epochs.jsonl'
        epochs.write_text(''.join(epochs.read_text().splitlines(keepends=True)[1:]))
        with self.assertRaisesRegex(ValueError,'Incomplete run'):
            collector.results(self.study)
        self.assertEqual(list(self.docs.iterdir()),[])

    def test_dependencies(self):
        jobs=list(launcher.schedule(self.study))
        self.assertEqual(len(jobs),16)
        previous=None
        for e,(train,fid) in zip(collector.MILESTONES,zip(jobs[::2],jobs[1::2]),strict=True):
            self.assertEqual(train[1:5],(previous,'diag_linear','train',e))
            self.assertEqual(fid[1:5],(train[0],'diag_linear','fid',e))
            self.assertEqual(train[5].name,'20261201-diag-linear-w3071-s0')
            self.assertEqual(fid[5],train[5]/'fid'/f'epoch-{e:04d}')
            previous=train[0]


class ArchiveReplay(unittest.TestCase):
    def test_unregistered(self):
        # The launch commit is registered after launch; check the refusal without it.
        with patch.dict(collector.COMMITS, twin=None), patch.object(collector,'remote') as remote:
            for phase in (collector.status,collector.results):
                with self.assertRaisesRegex(ValueError,'launch commit is not registered'):
                    phase(TWIN)
            remote.assert_not_called()

    def test_published_bytes(self):
        # Reconstruct the two remote replies using published per-arm receipts only.
        # Decisions and table cells are recalculated by the production collector.
        for study in (ABLATION,WIDTH,TWIN):
            with self.subTest(study=study.name), tempfile.TemporaryDirectory() as tmp:
                doc=study.docs(ROOT)
                archive=json.loads((doc/'results.json').read_bytes())
                commit=archive['source_commit']
                hashes=launch_eval_hashes(ROOT,commit,study.name)
                jobs,accounting,runs=[],[],{}
                for arm,record in archive['arms'].items():
                    for job in record['jobs']:
                        jobs.append({k:v for k,v in job.items() if k not in
                                     ('state','exit','elapsed_seconds','node','account')})
                        accounting.append('|'.join(str(v) for v in (job['job_id'],job['state'],job['exit'],
                            job['elapsed_seconds'],job['node'],job.get('account','fixture'))))
                    epochs=[dict(epoch=e,ffn=arm) for e in range(1,160)]+[record['final_epoch']]
                    runs[arm]=dict(progress=record['progress'],epochs=epochs,fid=record['fid'])
                    if study==ABLATION:
                        for row in record['fid'].values():
                            row['source_sha256']=hashes
                    else:
                        runs[arm].update(trainable_params=record['trainable_params'],operators_0000=record['operators_0000'])
                replies=[json.dumps([dict(source_commit=commit,jobs=jobs),'\n'.join(accounting)]), json.dumps(runs)]
                original_docs=Study.docs
                def docs(s, root):
                    return Path(tmp) if s==study and root==ROOT else original_docs(s,root)
                with patch.object(Study,'docs',docs), patch.object(collector,'remote',side_effect=replies) as remote:
                    collector.results(study)
                    self.assertEqual(remote.call_count,2)
                for file in ('results.json','results.csv'):
                    self.assertEqual((Path(tmp)/file).read_bytes(),(doc/file).read_bytes(),file)
                print(study.name,'published JSON and CSV byte-identical')


if __name__=='__main__':
    unittest.main(verbosity=2)
