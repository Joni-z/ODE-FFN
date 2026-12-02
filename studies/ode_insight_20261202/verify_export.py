"""Verify the portable tables without Torch or access to the raw workspace."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / 'docs/report4/ode-insight'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(name):
    with (DOC / (name + '.csv')).open() as file:
        return list(csv.DictReader(file))


def verify_precision(report, accepted, identities):
    control = report['precision_control']
    assert control['times'] == [0.1, 0.3, 0.5, 0.7, 0.9] and control['images'] == 2048
    assert set(control['models']) == {'K1', 'W3'} and len(control['jobs']) == 3
    for model, receipt in control['models'].items():
        assert receipt['epoch'] == 160 and receipt['model'] == model
        assert receipt['bank_sha256'] == report['input_bank']['sha256']
        assert receipt['identity']['sha256'] == identities[model, 160]
        assert receipt['images'] == 2048 and receipt['batch'] == 32 and receipt['batches'] == 320
        assert all(receipt[k] is False for k in ('compiled','fp32_autocast','fp32_matmul_tf32','fp32_cudnn_tf32'))
        assert control['jobs'][receipt['job']]['exit'] == '0:0'
    bf = {(r['model'],r['t'],r['method'],r['steps'],r['block']):r
          for r in accepted if r['output'] != 'FID10k'}
    rows = read_table('consistency-fp32')
    assert len(rows) == report['counts']['consistency_fp32'] == 936
    methods = {('euler',str(k)) for k in (1,2,4,8)} | {('rk4','8'),('bf16_native','1')}
    times = {str(t) for t in control['times']} | {'pooled'}
    expected = {(m,t,method,k,b) for m in ('K1','W3') for t in times for method,k in methods
                for b in [*map(str,range(12)),'']}
    grouped = defaultdict(list)
    denominators = defaultdict(dict)
    base = {}
    for r in rows:
        m,t,method,k,b = (r[f] for f in ('model','t','method','steps','block'))
        expected.remove((m,t,method,k,b))
        assert r['checkpoint_sha256'] == identities[m,160] and r['epoch'] == '160'
        assert r['output'] == ('velocity' if b=='' else 'FFN')
        norm = float(r['fp32_base_squared_sum'])
        assert norm > 0 and base.setdefault((m,t,b),norm) == norm
        err = float(r['difference_squared_sum'])
        relative = math.sqrt(err/norm)
        pure = method == 'bf16_native'
        old = bf[m,t,'euler' if pure else method,k,b]
        settings = control['denominator_checks'][m]
        assert r['accepted_bf16_gpu']==settings['accepted_bf16_gpu'] and 'A100' in r['accepted_bf16_gpu'].upper()
        assert r['control_gpu']==control['models'][m]['gpu']==settings['control_gpu']
        assert r['control_job']==control['models'][m]['job']==settings['control_job']
        assert settings['accepted_job']==report['jobs'][f'C-{m}-160']['job']
        native = float(old['base_squared_sum'])
        assert native == float(r['accepted_bf16_base_squared_sum']) and native > 0
        gap = abs(float(r['bf16_base_squared_sum'])-native)/native
        limit = 0.0 if 'A100' in r['control_gpu'].upper() else 1e-2
        assert settings['tolerance']==limit and gap==float(r['bf16_denominator_relative_difference']) and gap<=limit
        assert denominators[m].setdefault((t,b),gap)==gap
        if pure:
            assert r['comparison']=='precision_only' and r['bf16_relative_l2']==r['fp32_relative_l2']==''
            assert float(r['bf16_vs_fp32_relative_l2']) == relative
        else:
            assert r['comparison']=='solver' and r['bf16_vs_fp32_relative_l2']==''
            assert r['bf16_relative_l2']==old['relative_l2'] and float(r['fp32_relative_l2'])==relative
            if k=='1':
                assert err==float(r['max_abs'])==0
        grouped[m,method,k,b].append(r)
    assert not expected
    for group in grouped.values():
        pooled, = (r for r in group if r['t']=='pooled')
        per_time = [r for r in group if r['t']!='pooled']
        for col in ('fp32_base_squared_sum','bf16_base_squared_sum','difference_squared_sum'):
            assert math.isclose(float(pooled[col]), math.fsum(float(r[col]) for r in per_time),rel_tol=5e-15)
        assert float(pooled['max_abs']) == max(float(r['max_abs']) for r in per_time)
    for m, gaps in denominators.items():
        d = control['denominator_checks'][m]
        assert len(gaps)==d['compared']==78 and max(gaps.values())==d['max_relative_difference']
        pos = d['location']
        assert gaps[pos['t'], '' if pos['block'] is None else str(pos['block'])] == max(gaps.values())
        print(f"{m}: {d['control_gpu']} vs {d['accepted_bf16_gpu']}, max BF16 denominator difference {max(gaps.values()):.9g}, limit {d['tolerance']}")
    print('PASS 780 paired BF16/FP32 solver rows, 156 pure-precision rows, both FP32 K=1 exact')


def verify_midpoint(report):
    control = report['midpoint_control']
    field, fids, jobs = control['field'], control['fid10k'], control['jobs']
    budget, pilot = control['budget'], control['timing_probe']
    assert set(fids) == {'2','4','8','16'} and len(jobs) == 6
    assert all(j['state']=='COMPLETED' and j['exit']=='0:0' and
               j['account']=='torch_pr_637_tandon_advanced' and 'gres/gpu=1' in j['allocation']
               for j in jobs.values())
    assert all(value is False for value in
               (field['compiled'],field['fp32_autocast'],field['matmul_tf32'],field['cudnn_tf32']))
    assert field['images']==2048 and field['batch']==32 and field['bank_sha256']==report['input_bank']['sha256']
    protocol = (ROOT/control['protocol']).read_bytes()
    if 'part2' in report:
        assert hashlib.sha256(protocol).hexdigest()==report['part2']['evidence_sha256'][control['protocol']]
        protocol, marker, _ = protocol.partition(b'\n## Amendment 2,')
        assert marker, 'Expected the registered Amendment 2 after the Part 1 protocol'
    assert hashlib.sha256(protocol).hexdigest()==control['protocol_sha256']
    assert digest(ROOT/control['paired_record'])==control['paired_record_sha256']
    paired, = (r for r in json.loads((ROOT/control['paired_record']).read_text()) if r['epoch']==160)
    ck = control['checkpoint']
    assert ck['path']==paired['checkpoint'] and ck['sha256']==paired['checkpoint_sha256']
    assert ck['weights']=='model_ema1' and ck['ema']==paired['ema']==.9999 and ck['training_substeps']==4
    assert field['identity']==pilot['identity']==ck and field['gpu']==pilot['gpu']==budget['gpu']
    assert pilot['job']==budget['probe_job'] and budget['probe_gpu_seconds']==int(jobs[pilot['job']]['seconds'])
    sec = budget['projected_seconds']
    assert sec['field']==budget['probe_gpu_seconds']+320*max(pilot['batch_seconds'][1:])
    for k in fids:
        samples = pilot['fid_probe'][k]
        assert sec['FID-'+k]==40*(49*max(samples['heun'])+max(samples['euler']))+budget['fid_fixed_seconds']
    assert math.isclose((sum(sec.values())+budget['probe_gpu_seconds'])/3600,budget['total_projected_gpu_hours'])
    assert budget['total_projected_gpu_hours']<=5 and all(
        math.ceil(1.5*v/60)==budget['time_limit_minutes'][n] for n,v in sec.items())
    assert len({r['job'] for r in control['ledger'].values()} | {pilot['job']})==6
    for k, f in fids.items():
        assert f['gpu']==field['gpu'] and f['identity']==ck and f['job']==control['ledger']['FID-'+k]['job']
        assert f['steps']==int(k) and f['reference_train_images']==report['input_bank']['train_count']
        for key in ('seed','images','batch','sampler','reference','autocast','cuda_rng_start_sha256','compiled'):
            assert f[key]==report['fid10k']['1'][key]==report['fid10k']['8'][key]
    assert field['job']==control['ledger']['field']['job']
    rows = read_table('midpoint-consistency')
    assert len(rows)==report['counts']['midpoint_consistency']==394
    modes = {('midpoint',k) for k in fids} | {('rk4','8')}
    times = [str(t) for t in report['config']['times']]
    expected = {(meth,k,b,t) for meth,k in modes for b in [*map(str,range(12)),''] for t in [*times,'pooled']}
    base, grouped, scores = {}, defaultdict(list), {}
    for r in rows:
        meth,k,b,t = (r[key] for key in ('method','steps','block','t'))
        assert r['epoch']=='160' and r['checkpoint_sha256']==ck['sha256'] and r['gpu']==field['gpu']
        if r['output']=='FID10k':
            assert meth=='midpoint' and k not in scores and r['job']==fids[k]['job'] and r['precision']=='bf16'
            scores[k]=float(r['fid10k'])
            assert math.isfinite(scores[k]) and scores[k]==fids[k]['fid10k']
            continue
        expected.remove((meth,k,b,t))
        assert r['precision']=='fp32' and r['job']==field['job'] and r['output']==('FFN' if b else 'velocity')
        norm,err,peak,rel = (float(r[col]) for col in ('base_squared_sum','difference_squared_sum','max_abs','relative_l2'))
        assert all(map(math.isfinite,(norm,err,peak,rel))) and norm>0 and peak>=0
        assert math.sqrt(err/norm)==rel and base.setdefault((b,t),norm)==norm
        if k=='4':
            assert err==peak==rel==0
        grouped[meth,k,b].append(r)
    assert not expected and set(scores)==set(fids)
    for group in grouped.values():
        pooled, = (r for r in group if r['t']=='pooled')
        parts = [r for r in group if r['t']!='pooled']
        for key in ('base_squared_sum','difference_squared_sum'):
            assert math.isclose(float(pooled[key]),math.fsum(float(r[key]) for r in parts),rel_tol=2e-15)
        assert float(pooled['max_abs'])==max(float(r['max_abs']) for r in parts)
    inputs = control['reading_inputs']
    v16, = (r for r in grouped['midpoint','16',''] if r['t']=='pooled')
    assert inputs['pooled_midpoint4_to_16_velocity']==float(v16['relative_l2'])
    assert inputs['fid10k_16_minus_4']==scores['16']-scores['4']
    print('PASS midpoint EMA, budget, 390 strict FP32 comparisons, exact midpoint4, four paired FID10k on '+field['gpu'])


def main():
    report = json.loads((DOC / 'results.json').read_text())
    assert report['status'] == 'PASS' and report['config']['compiled'] is False
    for name, expected in report['table_sha256'].items():
        assert digest(DOC / name) == expected, name
    for name, expected in report['source_sha256'].items():
        assert digest(ROOT / name) == expected, name
    identities = {(r['model'], r['epoch']): r['sha256'] for r in report['checkpoints']}
    operators, flow, consistency = map(read_table, ('operators', 'flow', 'consistency'))
    assert len(identities) == 61 and len(operators) == 1356
    assert len(flow) == 2161 and len(consistency) == 782
    missing = [r for r in flow if not r['checkpoint_sha256']]
    assert len(missing) == 1 and (missing[0]['model'], missing[0]['epoch'], missing[0]['epoch_role']) == (
        'T2', '160', 'N/A — run ended at epoch 120')
    for row in operators + flow + consistency:
        if row['checkpoint_sha256']:
            assert row['checkpoint_sha256'] == identities[row['model'], int(row['epoch'])]
    groups = defaultdict(dict)
    for row in flow:
        if row['checkpoint_sha256']:
            key = row['model'], int(row['epoch']), int(row['block']), int(row['flow'])
            groups[key][row['t']] = row
    for key, rows in groups.items():
        part = rows.pop('pooled')
        assert len(rows) == 5, key
        for col in ('tokens', 'entries', 'abs_gt1_count', 'y_squared_sum', 'q_minus_y_squared_sum'):
            assert math.isclose(float(part[col]), sum(float(r[col]) for r in rows.values()), rel_tol=2e-14), (key, col)
        expected = math.sqrt(float(part['q_minus_y_squared_sum']) / float(part['y_squared_sum']))
        assert math.isclose(expected, float(part['q_minus_y_over_y']), rel_tol=2e-14)
    assert len(groups) == 15 * 24
    eager = [r for r in consistency if r['steps'] == '1' and r['output'] != 'FID10k']
    assert len(eager) == 2 * 6 * 13
    assert all(float(r['max_abs']) == float(r['relative_l2']) == 0 for r in eager)
    verify_precision(report, consistency, identities)
    verify_midpoint(report)
    if 'part2' in report:
        verify_part2(report, DOC)
    scores = {r['steps']: float(r['fid10k']) for r in consistency if r['output'] == 'FID10k'}
    assert set(scores) == {'1', '8'}
    for k, score in scores.items():
        receipt = report['fid10k'][k]
        assert math.isfinite(score) and score == receipt['fid10k']
        assert receipt['compiled'] is False and receipt['images'] == 10000
    assert report['fid10k']['1']['cuda_rng_start_sha256'] == report['fid10k']['8']['cuda_rng_start_sha256']
    print('PASS 61 identities, 1356 operator rows, 2160 measured flow rows + 1 N/A, 780 solver rows + 2 FIDs')
    print('PASS eager K=1 equality for K1 and W3, all source and table SHA256, paired FID RNG')
    print(f"FID10k K=1 {scores['1']:.3f}, K=8 {scores['8']:.3f}, delta {scores['8'] - scores['1']:+.3f}")




def verify_part2(report, directory, raw=None):
    """Check portable rows; with the raw directory, reconstruct every pooled number."""
    import contextlib
    import statistics

    p = report['part2']
    labels = ('native','K1','W3','T','G2','M4')
    times = (.1,.3,.5,.7,.9)
    refs = {'K1':report['fid10k']['1'],'M4':report['midpoint_control']['fid10k']['4']}
    identities = p['probe']['identities']
    assert set(labels)==set(identities) and p['budget']['total_gpu_hours']<=8
    assert all(j['state']=='COMPLETED' and j['exit']=='0:0' and j['account']=='torch_pr_637_tandon_advanced'
               and 'gres/gpu=1' in j['allocation'] for j in p['jobs'].values())
    assert p['probe']['bank_sha256']==report['input_bank']['sha256']
    for path,checksum in p['evidence_sha256'].items():
        assert digest(ROOT/path)==checksum, path
    for name in p['counts']:
        assert digest(directory/name)==report['table_sha256'][name], name
    def rows(name):
        with (directory/name).open() as f:
            result = list(csv.DictReader(f))
        assert len(result)==p['counts'][name]
        return result
    def close(x,y):
        assert math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-13), (x,y)
    def receipt(name):
        return json.loads((raw/(name+'.json')).read_bytes())

    if raw is not None:
        import numpy as np
        for path,checksum in p['raw_sha256'].items():
            assert digest(raw/path)==checksum, path

    fids = rows('generative-fid.csv')
    assert len(fids)==24
    assert {(r['model'],int(r['outer_steps'])) for r in fids}=={(m,n) for m in labels for n in (5,10,20,50)}
    for r in fids:
        m,n = r['model'],r['outer_steps']
        f = p['fid_receipts'][m][n]
        if raw is not None:
            assert f==receipt(f'fid-{m}-{n}')
        assert f['identity']==identities[m] and f['identity']['sha256']==r['checkpoint_sha256']
        assert f['job']==r['job'] and f['gpu']==r['gpu']==p['probe']['gpu'] and f['outer_steps']==int(n)
        assert f['compiled'] is False and f['precision']=='bf16' and f['seed']==0 and f['batch']==256 and f['images']==10000
        assert f['cuda_rng_start_sha256']==refs['K1']['cuda_rng_start_sha256'] and f['reference']==refs['K1']['reference']
        assert float(r['fid10k'])==f['fid10k'] and float(r['D'])==f['fid10k']-p['fid_receipts'][m]['50']['fid10k']
    for m,ref in refs.items():
        assert abs(p['fid_receipts'][m]['50']['fid10k']-ref['fid10k'])<=.1

    traj = rows('generative-trajectory.csv')
    assert len(traj)==6*513
    for m in labels:
        parts = {r['sample']:r for r in traj if r['model']==m}
        pooled = parts.pop('pooled')
        assert set(parts)==set(map(str,range(512))) and pooled['checkpoint_sha256']==identities[m]['sha256']
        keys = ('straightness','turning_radians','jacobian_frobenius_rms')
        for k in keys:
            close(statistics.mean(float(r[k]) for r in parts.values()),pooled[k])
        if raw is not None:
            rec=receipt('trajectory-'+m)
            assert rec['identity']==identities[m] and rec['latents_sha256']==p['probe']['trajectory_latents_sha256']
            with np.load(raw/rec['file']) as z:
                assert z['chord'].shape==z['jac2'].shape==(512,50) and z['angle'].shape==(512,49)
                assert z['distance'].shape==(512,) and np.all(z['chord']>0) and np.all(z['jac2']>=0)
                assert np.all((z['angle']>=0)&(z['angle']<=math.pi))
                values=(z['distance']/np.sum(z['chord'],axis=1), np.sum(z['angle'],axis=1)/49,
                        np.sqrt(np.sum(z['jac2'],axis=1)/50))
            for k,v in zip(keys,values):
                np.testing.assert_allclose(v,[float(parts[str(i)][k]) for i in range(512)],rtol=1e-12,atol=1e-13)
                close(math.fsum(v)/512,pooled[k])

    hidden = rows('m4-flow.csv')
    def subset(kind):
        return [r for r in hidden if r['kind']==kind]
    ops = subset('operator')
    milestones = {r['epoch']:r for r in p['m4_milestones']}
    assert set(milestones) == set(range(0,161,20))-set(p['missing_m4_milestones'])
    assert len(ops)==24*len(milestones)
    assert {(int(r['epoch']),int(r['block']),int(r['flow'])) for r in ops}=={
        (e,b,f) for e in milestones for b in range(12) for f in (1,2)}
    assert all(r['sha256']==milestones[int(r['epoch'])]['sha256'] for r in ops)
    choices={tuple(row) for row in p['roundtrip_tokens']}
    assert len(choices)==256 and {(b,f,t) for b,f,t,im,tok in choices}=={
        (b,f,t) for b in range(12) for f in (1,2) for t in times}
    trips={(int(r['block']),int(r['flow']),float(r['t']),int(r['image']),int(r['token']),int(r['steps'])):
           float(r['relative_error']) for r in subset('roundtrip')}
    assert len(trips)==len(subset('roundtrip'))==768 and set(trips)=={(*x,k) for x in choices for k in (4,16,64)}
    medians=subset('roundtrip_summary')
    assert len(medians)==75
    for r in medians:
        errs=[v for (b,f,t,im,tok,k),v in trips.items() if str(k)==r['steps'] and
              (r['block']=='all' or (str(b),str(f))==(r['block'],r['flow']))]
        assert len(errs)==int(r['tokens'])
        close(statistics.median(errs),r['relative_error_median'])
    fields={(int(r['block']),int(r['flow']),r['t']):r for r in subset('hidden')}
    assert len(fields)==len(subset('hidden'))==144
    for b in range(12):
        for f in (1,2):
            parts=[fields[b,f,str(t)] for t in times]
            pooled=fields[b,f,'pooled']
            for k in ('tokens','entries','abs_gt1_count','y_squared_sum','q_minus_y_squared_sum'):
                close(math.fsum(float(r[k]) for r in parts),pooled[k])
            for r in [*parts,pooled]:
                close(math.sqrt(float(r['q_minus_y_squared_sum'])/float(r['y_squared_sum'])),r['q_minus_y_over_y'])
                close(int(r['abs_gt1_count'])/int(r['entries']),r['fraction_abs_gt1'])
    if raw is not None:
        h=receipt('hidden')
        assert h['identity']==identities['M4'] and h['tokens']==p['roundtrip_tokens']
        assert {tuple(row[:-1]):row[-1] for row in h['roundtrip']}==trips
        rawops={(r['epoch'],r['block'],r['flow']):r for r in receipt('operators')['rows']}
        for row in ops:
            for key,val in rawops[int(row['epoch']),int(row['block']),int(row['flow'])].items():
                assert float(row[key])==val
        with contextlib.ExitStack() as stack:
            banks=[stack.enter_context(np.load(raw/item['file'])) for item in sorted(h['files'],key=lambda d:d['t'])]
            assert len(banks)==5
            for b in range(12):
                for f in (1,2):
                    prefix=f'b{b}f{f}_'
                    points=[d[prefix+'tokens'] for d in banks]
                    energies=[d[prefix+'energy'] for d in banks]
                    vals=[d[prefix+'values'] for d in banks]
                    counts=[d[prefix+'counts'] for d in banks]
                    for i,t in enumerate([*map(str,times),'pooled']):
                        inds=list(range(5)) if t=='pooled' else [i]
                        r=fields[b,f,t]
                        points_i=np.vstack([points[j] for j in inds])
                        assert points_i.shape==(2048*(64 if b<4 else 96)*len(inds),3)
                        assert len(points_i)==int(r['tokens'])
                        for col,metric in enumerate(['displacement','straightness','integrated_divergence']):
                            ordered=np.sort(points_i[:,col])
                            for q,suffix in ((.5,'median'),(.9,'p90')):
                                at=(len(ordered)-1)*q
                                lo,hi=math.floor(at),math.ceil(at)
                                close(ordered[lo]+(at-lo)*(ordered[hi]-ordered[lo]),r[metric+'_'+suffix])
                        close(np.mean(points_i[:,2]),r['integrated_divergence_mean'])
                        energy=np.vstack([energies[j] for j in inds])
                        for col,k in enumerate(('y_squared_sum','q_minus_y_squared_sum','abs_gt1_count')):
                            close(math.fsum(energy[:,col]),r[k])
                        values=np.concatenate([vals[j] for j in inds])
                        weights=np.concatenate([counts[j] for j in inds])
                        ix=values.argsort()
                        cumulative=weights[ix].cumsum()
                        n=int(cumulative[-1])
                        assert n==int(r['entries'])==len(points_i)*1200
                        mid=[values[ix[np.searchsorted(cumulative,pos,side='left')]] for pos in ((n+1)//2,n//2+1)]
                        close(sum(map(float,mid))/2,r['median_abs_y'])
        print('PASS recomputation from raw token, round-trip, trajectory and FID records')
    print('PASS M4 milestones and 256 paired tokens, six 512-sample trajectories, 24 FIDs and D(N), both Heun50 replays')


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--part2-raw',type=Path)
    parser.add_argument('--part2-tables',type=Path)
    args=parser.parse_args()
    if args.part2_raw or args.part2_tables:
        directory=args.part2_tables or DOC
        verify_part2(json.loads((directory/'results.json').read_bytes()),directory,args.part2_raw)
    else:
        main()
