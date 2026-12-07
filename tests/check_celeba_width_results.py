"""Exercise the results CLI's two remote reads locally, with artifacts from a fake Slurm allocation."""
import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import collect_celeba_ablation as collector
from scripts import submit_celeba_ablation as launcher
from util.ablation_proof import launch_eval_hashes
from util.celeba_ablation import ABLATION, WIDTH, Study


class ResultsFixture(unittest.TestCase):
    registered = WIDTH

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.docs = self.root/'docs'
        self.docs.mkdir()
        self.study = replace(self.registered, ops=self.root/self.registered.ops.name)
        self.commit, self.proof = self.launch_identity()
        self.ref = collector.references()
        self.calls = []
        self.rows = {}
        self.paths = {}
        self.runs = {}

        def local(*args, input):
            self.assertEqual(args[:3], ('python3', '-B', '-'))
            self.calls.append(args)
            env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ['PATH'])
            return subprocess.check_output([sys.executable, *args[1:]], input=input, text=True, env=env)

        # Execute the actual remote Python snippets, including their sacct invocation.
        sacct = self.root/'sacct'
        sacct.write_text(f'#!{sys.executable}\n' + """
import sys
from pathlib import Path
rows = (Path(__file__).parent / 'accounting').read_text()
assert sys.argv[1:4] == ['-X', '-nP', '-j']
assert set(sys.argv[4].split(',')) == {r.split('|')[0] for r in rows.splitlines()}
assert sys.argv[5:] == ['-o', 'JobID,State,ExitCode,ElapsedRaw,NodeList,Account']
print(rows, end='')
""")
        sacct.chmod(0o755)
        docs = Study.docs
        for patcher in (patch.object(collector, 'remote', local),
                        patch.object(launcher, 'RUNS', self.root/'runs'),
                        patch.object(Study, 'docs', lambda s, root: self.docs if s == self.study else docs(s, root))):
            patcher.start()
            self.addCleanup(patcher.stop)

        ledger = []
        ids = {}
        for n, (name, dep, arm, phase, epoch, folder) in enumerate(launcher.schedule(self.study), 1):
            job = ids[name] = str(n)
            folder.mkdir(parents=True, exist_ok=True)
            ledger.append(dict(name=name, job_id=job, arm=arm, phase=phase, target=epoch,
                               output=str(folder), afterok=ids.get(dep), command=['fixture']))
            self.rows[job] = [job, 'COMPLETED', '0:0', '301', 'gpu01', 'torch_pr_637_tandon_advanced']
            if phase == 'train' and epoch == 20:
                self.runs[arm] = folder
                end = 100 if self.study.screen_gate_gpu_hours else 160
                (folder/'epochs.jsonl').write_text(''.join(json.dumps(dict(epoch=i, ffn=arm))+'\n' for i in range(1, end + 1)))
                (folder/'progress.json').write_text(json.dumps(dict(status='complete', completed_epochs=end)))
                if self.study.name not in ('gate', 'n1', 'overparam', 'lrcontrols', 'steplr'):
                    snapshot = folder / ('operators/epoch-0000.pth' if self.study.name == 'k14x' else 'operators-0000.pt')
                    snapshot.parent.mkdir(exist_ok=True)
                    snapshot.write_bytes(arm.encode())
                count = {'shared_flow': 130298112, 'lowrank_flow': 130298112, 'diag_flow': 130353384, 'diag_linear': 130353384, 'lowrank_linear': 130298112, 'swiglu_ode2': 130356480, 'swiglu_exp': 130356480, 'mlp': 95793408, 'mlp_init': 95793408, 'mlp_init_2x': 95793408, 'mlp_init_4x': 95793408, 'mlp_init_3x': 95793408, 'mlp_init_12x': 95793408, 'swiglu_linear': 180688128, 'swiglu_4x': 130356480, 'linear_shell_4x': 130353408, 'isru_d_4x': 130353408}[arm]
                log = self.study.ops/f'{name}-{n}.out'
                log.parent.mkdir(exist_ok=True)
                log.write_text(f'Number of trainable parameters: {count/1e6:.6f}M\n')
            if phase == 'fid':
                value = self.fixture_fid(arm, epoch)
                p = self.paths[arm,epoch] = folder/'fid.json'
                p.write_text(json.dumps(dict(arm=arm, epoch=epoch, job_id=job, fid=value, gpu='fixture H200',
                    seed=0, ema=.9999, num_images=50000, batch=256, sampler='single-branch Heun50',
                    checkpoint=str(self.runs[arm]/f'checkpoint-{epoch:04d}.pth'),
                    checkpoint_sha256=hashlib.sha256(name.encode()).hexdigest(), source_sha256=self.proof)))
        folder = self.study.ops/'training'
        folder.mkdir()
        (folder/'launch.json').write_text(json.dumps(dict(source_commit=self.commit, jobs=ledger)))
        self.accounting()

    def launch_identity(self):
        return (collector.COMMITS['width'],
                json.loads((WIDTH.docs(ROOT)/'E0.json').read_text())['arms']['swiglu']['source_sha256'])

    def fixture_fid(self, arm, epoch):
        value = 100.12345678912345
        if epoch in self.ref['K1']:
            if arm == 'shared_flow':
                value = self.ref['baseline'][epoch] + 0.125
            elif arm == 'lowrank_flow':
                value = self.ref['K1'][epoch] + 0.25
            else:
                value = self.ref['K1'][epoch] + (2 if epoch == 120 else -2)
        return value

    def accounting(self):
        (self.root/'accounting').write_text(''.join('|'.join(r)+'\n' for r in self.rows.values()))


class WidthResults(ResultsFixture):
    def test_verdicts_and_tables(self):
        self.assertEqual(collector.verdict({120: 0, 140: -1, 160: -1}), 'inconclusive')
        self.assertEqual(collector.verdict({120: -0.1, 140: -0.2, 160: -1}), 'difference')
        collector.results(self.study)
        self.assertEqual(len(self.calls), 2)
        value = json.loads((self.docs/'results.json').read_bytes())
        self.assertEqual((value['source_commit'],value['account']), (self.commit,'torch_pr_637_tandon_advanced'))
        dec = value['decision']
        self.assertEqual((dec['W1']['I']['verdict'], dec['W1']['I']['sign_at_160']), ('difference','negative'))
        self.assertEqual(dec['W1']['G']['verdict'], 'negligible')
        self.assertEqual(dec['W2']['I']['verdict'], 'negligible')
        self.assertEqual(dec['W3']['I']['verdict'], 'inconclusive')
        self.assertEqual([dec['W3']['I']['delta'][str(e)] for e in collector.JUDGED], [2,-2,-2])
        for arm, record in value['arms'].items():
            self.assertEqual(record['params'], self.study.counts[arm])
            self.assertEqual(record['trainable_params'] + record['frozen_position_params'], record['params'])
            self.assertEqual(record['frozen_position_params'], 49152)
            self.assertEqual(record['operators_0000']['sha256'], hashlib.sha256(arm.encode()).hexdigest())
            self.assertEqual(record['operators_0000']['size_bytes'], len(arm))
            self.assertEqual(len(record['jobs']), 16)
            self.assertTrue(all('command' not in j for j in record['jobs']))
            for e in collector.MILESTONES:
                self.assertEqual(record['fid'][str(e)], json.loads(self.paths[arm,e].read_text()))
        with (self.docs/'results.csv').open() as f:
            csv_rows = list(csv.DictReader(f))
        self.assertEqual(list(csv_rows[0]), ['epoch','baseline','K1','R1','R4','W1','W2','W3'])
        controls = list(csv.DictReader((ABLATION.docs(ROOT)/'results.csv').read_text().splitlines()))
        self.assertEqual(len(csv_rows), 8)
        for row, old in zip(csv_rows, controls, strict=True):
            self.assertEqual({k:row[k] for k in old}, old)
        self.assertEqual(float(csv_rows[0]['W1']), 100.12345678912345)

    def test_refusals_write_nothing(self):
        p = self.paths['shared_flow',20]
        initial = p.read_bytes()
        for fault, message in [('job', 'Not every job'), ('job_id', 'job_id'), ('source_sha256', 'source_sha256'),
                               ('missing', 'Incomplete run'), ('params','Parameter count')]:
            with self.subTest(fault=fault):
                p.write_bytes(initial)
                self.rows['1'][1] = 'RUNNING' if fault == 'job' else 'COMPLETED'
                self.accounting()
                if fault == 'missing':
                    p.unlink()
                elif fault == 'params':
                    (self.study.ops/'shared_flow-train-20-1.out').write_text('Number of trainable parameters: 1.000000M\n')
                elif fault != 'job':
                    r = json.loads(initial)
                    r[fault] = {} if fault == 'source_sha256' else '999'
                    p.write_text(json.dumps(r))
                with self.assertRaisesRegex(ValueError, message):
                    collector.results(self.study)
                self.assertEqual(list(self.docs.iterdir()), [])

    def test_launch_sources(self):
        for study in (WIDTH, ABLATION):
            hashes = launch_eval_hashes(ROOT, collector.COMMITS[study.name], study.name)
            e0 = json.loads((study.docs(ROOT)/'E0.json').read_text())
            self.assertFalse(any(name.startswith('tests/') for name in hashes))
            for replay in e0['arms'].values():
                self.assertEqual(hashes,replay['source_sha256'])
        with self.assertRaisesRegex(ValueError,'unavailable in the local repository'):
            launch_eval_hashes(ROOT,'0'*40,'width')

    def test_partial_status(self):
        for (arm, epoch), p in self.paths.items():
            if arm != 'shared_flow' or epoch not in (20,100):
                p.unlink()
        for arm, run in self.runs.items():
            (run/'epochs.jsonl').unlink()
            (run/'progress.json').unlink()
            if arm == 'shared_flow':
                (run/'progress.json').write_text('{"completed_epochs":100}')
            elif arm == 'lowrank_flow':
                (run/'epochs.jsonl').write_text('{"epoch":1}\n{"epoch":2}\n{"ep')
        self.rows['16'][1] = 'TIMEOUT'
        self.rows['16'][2] = '1:0'
        self.accounting()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(collector.status(self.study), 3)
        self.assertEqual(len(self.calls), 2)
        for text in ('W1 shared_flow: 100/160', 'W2 lowrank_flow: 2/160', 'W3 diag_flow: 0/160',
                     'epoch 20: FID 100.123 (fixture H200)', 'epoch 100: FID 36.043 (fixture H200)',
                     'X - K1 -1.882, X - native +0.125', 'TIMEOUT: shared_flow-fid-160 (job 16)'):
            self.assertIn(text, buf.getvalue())
        self.assertEqual(list(self.docs.iterdir()), [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
