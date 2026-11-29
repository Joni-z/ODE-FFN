"""Check the detached stage boundary and preview graph without an allocation."""
import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import celeba_ablation_stage as stage
from scripts import submit_celeba_ablation as launcher
from scripts.submit_celeba_ablation import schedule
from util.celeba_ablation import ARMS, recipe


class DetachedTest(unittest.TestCase):
    def test_graph(self):
        jobs = list(schedule())
        self.assertEqual(len(jobs), 32)
        self.assertEqual(len({j[0] for j in jobs}), 32)
        for arm in ARMS:
            rows = [j for j in jobs if j[2] == arm]
            for i in range(8):
                train, fid = rows[2*i:2*i+2]
                self.assertEqual((train[3],fid[3]), ('train','fid'))
                self.assertEqual((train[4],fid[4]), (20*(i+1),)*2)
                self.assertEqual(train[1], rows[2*i-2][0] if i else None)
                self.assertEqual(fid[1], train[0])

    def test_proof_gates(self):
        hashes = {'ffn.py': 'fixture'}
        ready = dict(status='PASS', cpu=dict(status='PASS', source_sha256=hashes),
                     cuda={arm:dict(status='PASS', source_sha256=hashes, params=count)
                           for arm,count in launcher.COUNTS.items()})
        e0 = dict(status='PASS', arms={arm:dict(fid=fid, epoch=160, num_images=50000, source_sha256=hashes)
                                      for arm,fid in [('swiglu',24.304),('isru_d',27.789)]})
        timing = dict(arms={a:dict(projected_gpu_hours=10) for a in launcher.COUNTS})
        files = {'readiness.json':ready, 'E0.json':e0, 'timing.json':timing}

        def git(*args):
            if args[:2] == ('rev-parse','--show-toplevel'):
                return str(ROOT)
            return 'fixture-commit' if args[:2] == ('rev-parse','HEAD') else ''

        with patch.object(launcher,'git',git), patch.object(launcher,'source_hashes',return_value=hashes), \
                patch.object(launcher,'eval_hashes',return_value=hashes), \
                patch.object(launcher,'read',side_effect=lambda p: files[p.name]):
            self.assertEqual(launcher.validate()[0], 'fixture-commit')
            for path, edit in [
                    ('readiness.json', lambda r: r['cpu'].update(status='FAIL')),
                    ('readiness.json', lambda r: r['cuda']['linear_shell'].update(source_sha256={})),
                    ('E0.json', lambda r: r.update(status='PENDING')),
                    ('E0.json', lambda r: r['arms']['isru_d'].update(fid=30)),
                    ('timing.json', lambda r: r['arms']['swiglu_narrow'].update(projected_gpu_hours=16))]:
                altered = copy.deepcopy(files[path])
                edit(altered)
                with self.subTest(path=path), patch.dict(files,{path:altered}), self.assertRaises(ValueError):
                    launcher.validate()

    def test_immutable_stage(self):
        def fixture(cfg):
            out = Path(cfg.output_dir)
            marker = {'epoch': cfg.epochs}
            # Simulate the actual writer's atomic replacement of checkpoint-last.
            state = dict(args=cfg, epoch=cfg.epochs-1, model=marker,
                         model_ema1=marker, model_ema2=marker, optimizer=marker, rng_state=marker)
            if cfg.epochs == 20:
                self.assertEqual(cfg.resume, '')
            else:
                self.assertEqual(torch.load(cfg.resume, weights_only=False)['epoch'], 19)
            tmp = out/'test.tmp'
            torch.save(state, tmp)
            tmp.replace(out/'checkpoint-last.pth')
        with tempfile.TemporaryDirectory() as temp, patch.object(stage,'train', fixture):
            out = Path(temp)
            with self.assertRaises(FileNotFoundError):
                stage.train_stage(recipe('linear_shell'), out, 40)
            for epoch in (20,40):
                stage.train_stage(recipe('linear_shell'), out, epoch)
            self.assertEqual(torch.load(out/'checkpoint-0020.pth', weights_only=False)['epoch'],19)
            self.assertTrue((out/'checkpoint-0040.pth').samefile(out/'checkpoint-last.pth'))
            with self.assertRaises(FileExistsError):
                stage.train_stage(recipe('linear_shell'), out, 40)


if __name__ == '__main__':
    unittest.main()
