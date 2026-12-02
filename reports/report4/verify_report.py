"""Independently audit Report 4 against committed receipts and a clean temporary build."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from decimal import Decimal
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SH = 'docs/report4/sharing-equivariance/'
SH_LATE = 'docs/report4/sharing-late/'
EC = 'docs/report4/equal-compute/results.json'
TR = 'docs/report4/tied-residual/trained-results.json'
RED = 'docs/report4/reduced-state/results.json'
CTRL = 'docs/report4/midpoint-refresh/'
W = 'docs/celeba128-width-20261130/'
R = 'docs/celeba128-ablation-20261130/'
TWIN = 'docs/celeba128-twin-20261201/'
SCREEN = TWIN+'screen.json'
GATE = 'docs/celeba128-gate-20261202/'
GATE_SCREEN = GATE+'screen.json'
G2_FINAL = GATE+'results-g2.json'
T2_SCREEN = 'docs/celeba128-twin2-20261201/screen.json'
TWIN_RESULT = TWIN+'results.json'
INSIGHT = 'docs/report4/ode-insight/'
LATE = 'docs/report4/late-checkpoints/'
LATE_MODELS = ('state_midpoint4', 'free_isru', 'swiglu64')
CHECKPOINT = 'reports/report4/data/twin-checkpoint.json'
H = 'docs/celeba128-wide-20261114/continuation-160/matched-FID.csv'
EARLY_FID = 'docs/celeba128-wide-20261114/FID-curve.csv'
MID = 'docs/report4/celeba128-midpoint/paired-results.json'
OLD = 'docs/research-assessments/2026-11-16-ode-mechanism/coordinate-control/comparison.json'
R3 = 'reports/report3/data/evidence.json'
SHARED = 'state_midpoint4'
STAGE = 'stage_operator_midpoint4'
RING = 'gmm_ring8_2d'
PROD = 'rotated_product_bimodal_16d'
ARMS = dict(R1='linear_shell', R4='swiglu_narrow', W1='shared_flow', W2='lowrank_flow', W3='diag_flow')
NAMES = dict(Stage='Independent stages', Stage0='Zero-sum stages', FreeISRU='Free ISRU', SwiGLU='SwiGLU')
WORDS = dict(none=0, no=0, zero=0, both=2, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, single=1)
SKIPS = {
    'preamble, layout and document metadata': 'Entire preamble, report number/date, 11pt, 0.85in/0.65in, 1.0 line spread, 1.14, 1.5em, other TeX spacing, and title block.',
    'identifiers': 'Ring8, Product16, C8, W25, W50, G30, JiT-B/16, CelebA128, SW2, FID50k, Heun50, K1/K8, R1/R4, W1/W2/W3.',
    'definitions': 'ISRU 1.2; law constants 0.25, 0.5, 0.3; equation constants, subscripts, exponents, zero-sum offsets, and algebraic ones in the ISRU, linear twin and target laws.',
    'cross-references': 'Section/Report numbers, labels and references; powers of ten are parsed with their mantissas.',
    'non-numeric idioms': 'The hypothesis uses no more than as a comparison, not a count. Single-branch is a sampler name.',
    'editorial enumeration': 'Section headings, three enumerated findings, ordinals, and the two-week planning horizon.',
}
TOKEN = re.compile(r'(?<![A-Za-z0-9])(?:[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\\times10\^\{-?\d+\}|k)?(?:\\%)?|\b(?:none|no|zero|both|one|two|three|four|five|six|seven|eight|single)\b(?!-branch))', re.I)


def inventory():
    body = (HERE/'report4.tex').read_text().split(r'\clearpage', 1)[0].split(r'\end{center}', 1)[1]
    body = re.sub(r'\\vspace\{[^}]*\}|\\(?:main)?section\{[^}]*\}', '\n\n', body)
    body = re.sub(r'\\begin\{equation\}.*?\\end\{equation\}', '\n\n', body, flags=re.S)
    sentences = re.split(r'(?<=[.?!])\s+|\n\s*\n', body)
    for line in sentences:
        sentence = ' '.join(line.split())
        scan = re.sub(r'(?:Report|Section)~\d+|\\ref\{[^}]*\}', ' ', sentence)
        scan = re.sub(r'(?:Ring8|Product16|C8|W25|W50|G30|JiT-B/16|CelebA128|SW2|FID50k|Heun50|[KRW][1-8])\b', ' ', scan)
        scan = re.sub(r'\$1\+0\.(?:25|5)\\cos\\varphi_k\$|\$\\varphi_k\+0\.3\\sin\\varphi_k\$|\$\(1\+p_i\)\\odot y\$', ' ', scan)
        scan = scan.replace('FID10k', 'FID 10k')
        scan = scan.replace('zero-sum offsets', 'mean-preserving offsets')
        scan = scan.replace('There are three findings', 'There are findings').replace('--', ' ').replace(r'\ge', ' ')
        scan = scan.replace('computes no more than', 'computes at most')
        tokens = [m.group() for m in TOKEN.finditer(scan)]
        if tokens:
            yield sentence, tokens


@cache
def data(path):
    p = ROOT/path
    if p.suffix == '.csv':
        with p.open(newline='') as f:
            return list(csv.DictReader(f))
    return json.loads(p.read_text())


def source(path, *keys):
    val = data(path)
    for k in keys:
        val = val[k]
    key = '/' + '/'.join(str(k) for k in keys)
    return dict(source_file=path, key_path=key, value=val)


def selected(path, array, **where):
    rows = data(path)[array] if array else data(path)
    i, = [i for i,r in enumerate(rows) if all(str(r[k]) == str(v) for k,v in where.items())]
    return ((array, i) if array else (i,))


def field(path, array, key, **where):
    return source(path, *selected(path, array, **where), key)


def calc(formula, func, *inputs):
    return dict(source_file=inputs[0]['source_file'], key_path=inputs[0]['key_path'],
                formula=formula, inputs=list(inputs), value=func(*(x['value'] for x in inputs)))


def subtract(a, b):
    return calc('a - b', lambda x,y: float(x)-float(y), a,b)


def literal(path, pattern, group=1):
    text = (ROOT/path).read_text()
    m = re.search(pattern, text, re.M)
    if not m:
        raise ValueError(f'Missing source pattern {path}: {pattern}')
    value = m[group]
    return dict(source_file=path, key_path='line '+str(text.count('\n',0,m.start())+1),
                excerpt=m[0], value=float(value) if '.' in value else int(value))


def csv_metric(model, step, key, law='Ring8'):
    return field(SH+'results.csv', None, key, law=law, model=model, step=step)


def fid(model, epoch):
    if model == 'G2':
        return source(G2_FINAL,'fid',str(epoch),'fid')
    if model == 'Gexp':
        return source(GATE_SCREEN,'arms','swiglu_exp','fid',str(epoch),'receipt','fid')
    if model == 'T2':
        return source(T2_SCREEN,'fid',str(epoch),'receipt','fid')
    if model == 'midpoint4':
        return source(MID,*selected(MID,None,epoch=epoch),'results',model,'fid')
    if model == 'T':
        return source(TWIN_RESULT,'arms','diag_linear','fid',str(epoch),'fid')
    if model in ('baseline', 'K1', 'K8'):
        return field(H, None, model, epoch=epoch)
    return source((W if model.startswith('W') else R)+'results.json', 'arms',ARMS[model],'fid',str(epoch),'fid')


def ec(model, dataset, key='pooled_sw2'):
    return field(EC, 'rows', key, dataset=dataset, family=model)


def printed_value(text):
    token = text.lower().replace(',', '').removesuffix(r'\%')
    if token in WORDS:
        return Decimal(WORDS[token])
    token = re.sub(r'\\times10\^\{(-?\d+)\}', r'e\1', token)
    return Decimal(token[:-1])*1000 if token.endswith('k') else Decimal(token)


def excerpt(path, needle):
    lines = (ROOT/path).read_text().splitlines()
    i = next(i for i,line in enumerate(lines) if needle in line)
    return dict(source_file=path, key_path=f'line {i+1}', value=lines[i].strip())


def length(ref):
    return calc('number of entries', len, ref)


def count_items(*refs):
    return calc('count listed items', lambda *x: len(x), *refs)


def joint(ref, *others):
    """A single printed number about multiple settings must hold for every setting."""
    return dict(ref, also_check=list(others))


def ring8_leads():
    path = SH+'results.csv'
    comparators = list(data(SH+'decision.json')['comparators'].values())
    steps = sorted({int(row['step']) for row in data(path)
                    if row['law']=='Ring8' and row['original_pooled_sw2']})
    grid = data(SH+'results.json')['grid']
    if steps != list(range(grid['generation_every'], grid['steps']+1, grid['generation_every'])):
        raise ValueError(f'Incomplete Ring8 sampling grid: {steps}')
    votes, winners = [], []
    for step in steps:
        counts = []
        for model in comparators:
            reported = csv_metric(model,step,'original_banks_above_shared')
            bank_values = [float(csv_metric(model,step,f'original_bank{i}_sw2')['value'])
                           > float(csv_metric(SHARED,step,f'original_bank{i}_sw2')['value']) for i in range(4)]
            if sum(bank_values) != int(reported['value']):
                raise ValueError(f'Ring8 bank count disagrees with individual SW2 cells: {model}, {step}')
            counts.append(reported)
        vote = calc('number of comparators with original_banks_above_shared = 4',
                    lambda *v:sum(int(x)==4 for x in v), *counts)
        votes.append(dict(step=step,**vote))
        if vote['value']==len(comparators):
            winners.append(calc('sampled step at which every comparator has original_banks_above_shared = 4',
                                lambda s,*counts:int(s) if all(int(n)==4 for n in counts) else None,
                                csv_metric(SHARED,step,'step'),*counts))
    number = count_items(*(csv_metric(m,steps[0],'model') for m in comparators))
    number['all_sampled_steps'] = votes
    # Include every qualifying step, so an extra or missing one also fails coverage.
    return number, winners


@cache
def sharing_followup():
    decision = data(SH_LATE+'decision.json')
    odd_path, even_path = SH_LATE+'results.csv', SH+'results.csv'
    laws = ('Ring8', 'W25', 'W50', 'G30')
    models = data(SH+'decision.json')['comparators']
    if set(models) != set(NAMES) or set(decision['decision']) != set(NAMES) or decision['shared'] != SHARED:
        raise ValueError('Unexpected comparators in sharing follow-up')
    odd_steps, even_steps = decision['decisive_steps'], decision['descriptive_steps']
    expected = {(law, model, step) for law in laws for model in [SHARED, *models.values()] for step in odd_steps}
    actual = [(r['law'], r['model'], int(r['step'])) for r in data(odd_path)]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Missing, duplicated or unexpected follow-up SW2 row')
    for law, model, step in actual:
        if csv_metric(model,step,'original_pooled_sw2',law)['value'] != '':
            raise ValueError(f'Odd checkpoint was already sampled: {law}, {model}, {step}')

    def medians(path, steps):
        values = {}
        for model in [SHARED, *models.values()]:
            for law in laws:
                refs = [field(path,None,'original_pooled_sw2',law=law,model=model,step=s) for s in steps]
                values[model,law] = calc('median original-field pooled SW2 over the selected checkpoints',
                                         lambda *v:statistics.median(map(float,v)),*refs)
        return {name:{law:subtract(values[model,law],values[SHARED,law]) for law in laws}
                for name,model in models.items()}

    odd, even = medians(odd_path,odd_steps), medians(even_path,even_steps)
    rows = [['Comparator', *laws, 'Mass breaking', 'Placement breaking']]
    for name in NAMES:
        record = decision['decision'][name]
        gaps = {law:ref['value'] for law,ref in odd[name].items()}
        descriptive = {law:ref['value'] for law,ref in even[name].items()}
        if gaps != record['advantage'] or descriptive != record['even_descriptive']:
            raise ValueError(f'Sharing follow-up medians disagree with the decision for {name}')
        ring, w25, w50, g30 = (gaps[law] for law in laws)
        mass = placement = 'not applicable'
        if ring > 0:
            if ring > w25 > w50 and w50 <= 0.25*ring:
                mass = 'confirms H'
            elif w50 >= 0.75*ring:
                mass = 'contradicts H (general)'
            else:
                mass = 'not confirmed'
            placement = 'confirms H' if g30 <= 0.25*ring else 'not confirmed'
        if (mass,placement) != (record['mass'],record['placement']):
            raise ValueError(f'Sharing follow-up verdicts disagree with the registered rule for {name}')
        rows.append([NAMES[name], ring, w25, w50, g30, mass, placement])
        if name != 'SwiGLU' and not descriptive['Ring8'] > descriptive['W25'] > descriptive['W50']:
            raise ValueError(f'Descriptive checkpoints do not show mass shrinkage for {name}')
    if not all(ref['value'] > 0 for ref in odd['SwiGLU'].values()):
        raise ValueError('Shared does not lead SwiGLU on every law at the odd checkpoints')

    def step_refs(path, key):
        return [joint(field(path,None,'step',law='Ring8',model=SHARED,step=s),
                      source(SH_LATE+'decision.json',key,i)) for i,s in enumerate(decision[key])]
    return step_refs(even_path,'descriptive_steps') + step_refs(odd_path,'decisive_steps'), odd, rows


def sharing_bank_layout():
    path = SH+'results.json'
    # Bind the counts to actual generated samples and check each scored distribution.
    groups = [(i,field,obs['banks']) for i,row in enumerate(data(path)['checkpoint_evaluations'])
              for field,obs in row['sampling'].items()]
    i, field, banks = groups[0]
    prefix = ('checkpoint_evaluations', i, 'sampling', field, 'banks')
    number = count_items(*(source(path,*prefix,b,'bank') for b in range(len(banks))))
    size = calc('sum nearest-mode counts for generated samples in a bank',sum,
                source(path,*prefix,0,'nearest_counts'))
    for idx,kind,raw in groups:
        if (sorted(b['bank'] for b in raw) != list(range(number['value']))
                or any(sum(b['nearest_counts'])!=size['value'] for b in raw)):
            raise ValueError(f'Inconsistent sharing bank layout: checkpoint_evaluations/{idx}/sampling/{kind}')
    number['sampling_groups_verified'] = size['sampling_groups_verified'] = len(groups)
    return number, size


SNAPSHOT_ARMS = ('R1','W1','W2','W3')
MILESTONES = tuple(range(20,161,20))


def arm_result(label):
    path = (R if label=='R1' else W)+'results.json'
    return path, data(path)['arms'][ARMS[label]]


def screen_rule(path, contrast):
    rule = source(path,'rule')
    pattern = r'^stop if \|' + re.escape(contrast) + r'\| < ([\d.]+) at epochs (\d+) and (\d+);'
    if not re.match(pattern,rule['value']):
        raise ValueError(f'Unexpected registered rule in {path}')
    def threshold(group, kind):
        return calc(f'registered stop rule, capture {group}: {pattern}',
                    lambda text:kind(re.match(pattern,text)[group]),rule)
    return threshold(1,float), threshold(2,int), threshold(3,int)


def twin_evidence():
    screen = data(SCREEN)
    margin, first, last = screen_rule(SCREEN,'T - W3')
    if sorted(map(int,screen['fid'])) != list(range(20,last['value']+1,20)):
        raise ValueError('Incomplete twin screen receipts')
    for milestone in (first,last):
        epoch = milestone['value']
        measured = subtract(fid('T',epoch),fid('W3',epoch))['value']
        stored = screen['fid'][str(epoch)]['J_twin_minus_W3']
        if not (measured == stored == screen[f'J{epoch}'] and abs(measured) < margin['value']):
            raise ValueError(f'Twin stop rule or recorded delta disagrees at epoch {epoch}')
    if screen['decision'] != 'negligible: stop':
        raise ValueError('Twin screen did not record the reported stop')
    saved = data(CHECKPOINT)
    job = saved['job']
    ledger = screen['jobs_at_record']
    if (job['name'] != 'diag_linear-train-120' or job['id'] != ledger[job['name']][0]
            or (job['state'],job['exit_code']) != ('COMPLETED','0:0') or saved['size_bytes'] <= 0):
        raise ValueError('Invalid Torch checkpoint receipt')
    parent = Path(screen['fid'][str(last['value'])]['receipt']['checkpoint']).parent
    if Path(saved['path']) != parent/'checkpoint-0120.pth':
        raise ValueError('Epoch-120 checkpoint path disagrees with twin run')
    saved_epoch = calc('epoch in filename of saved Torch checkpoint',lambda p:int(Path(p).stem.split('-')[1]),
                       source(CHECKPOINT,'path'))
    saved_epoch['torch_observation'] = saved
    final = data(TWIN_RESULT)
    arm = final['arms']['diag_linear']
    if (final['source_commit'] != screen['source_commit'] or sorted(map(int,arm['fid'])) != list(MILESTONES)
            or arm['progress']['status'] != 'complete' or arm['progress']['completed_epochs'] != 160
            or arm['fid']['120']['checkpoint'] != saved['path']):
        raise ValueError('Twin final receipts do not match the screen and saved checkpoint')
    for e, receipt in screen['fid'].items():
        original = receipt['receipt']
        if any(arm['fid'][e].get(k) != v for k,v in original.items()):
            raise ValueError('Twin final results disagree with the original screen at epoch '+e)
    if abs(subtract(fid('W3',100),fid('baseline',100))['value']) >= margin['value']:
        raise ValueError('W3 was outside the native screen margin')
    judged = final['decision']['judged_epochs']
    for key, control, expected in [('J','W3','negligible'),('G','baseline','difference')]:
        rec = final['decision']['T'][key]
        ds = [subtract(fid('T',e),fid(control,e))['value'] for e in judged]
        if any(d != rec['delta'][str(e)] for d,e in zip(ds,judged,strict=True)):
            raise ValueError('Twin contrast disagrees with raw FIDs: '+key)
        m = final['decision']['margin']
        verdict = ('negligible' if all(abs(d)<m for d in ds) else
                   'difference' if abs(ds[-1])>=m and all(d*ds[-1]>0 for d in ds) else 'inconclusive')
        if judged != [120,140,160] or m != margin['value'] or verdict != rec['verdict'] or verdict != expected:
            raise ValueError('Twin verdict disagrees with the registered comparison: '+key)
    return first, last, margin, saved_epoch


@cache
def twin2_evidence():
    screen = data(T2_SCREEN)
    margin, first, last = screen_rule(T2_SCREEN,'T2 - W2')
    epochs = sorted(map(int,screen['fid']))
    if epochs != [e for e in MILESTONES if e <= last['value']] or screen['decision'] != 'negligible: stop':
        raise ValueError('T2 screen decision or milestone inventory disagrees with the registered stop')
    deltas = {}
    for e in epochs:
        entry = screen['fid'][str(e)]
        receipt = entry['receipt']
        delta = subtract(fid('T2',e), field(W+'results.csv',None,'W2',epoch=e))
        if (receipt['epoch'] != e or receipt['arm'] != 'lowrank_linear'
                or screen['jobs_at_record'][f'lowrank_linear-fid-{e}'] != [receipt['job_id'],'COMPLETED']
                or delta['value'] != entry['J2_twin2_minus_W2']):
            raise ValueError(f'Inconsistent T2 receipt or FID difference at epoch {e}')
        if e in (first['value'],last['value']):
            recorded = source(T2_SCREEN,f'J2_{e}')
            if delta['value'] != recorded['value'] or abs(delta['value']) >= margin['value']:
                raise ValueError(f'T2 did not satisfy the recorded screen at epoch {e}')
            deltas[e] = joint(delta,recorded)
    return margin,first,last,deltas


@cache
def gate_evidence():
    screen, final = data(GATE_SCREEN), data(G2_FINAL)
    launch = run('git','rev-parse','--verify','8937d3a^{commit}').strip()
    if not (screen['source_commit'] == final['source_commit'] == launch and screen['plan'] == final['plan']):
        raise ValueError('Gate evidence disagrees on the launch commit or registered plan')
    rule = source(GATE_SCREEN,'rule')
    pattern = r'X - native <= (-[\d.]+) at epoch (\d+)'
    cutoff = calc('registered continuation threshold',lambda s:float(re.search(pattern,s)[1]),rule)
    stop = calc('registered screening epoch',lambda s:int(re.search(pattern,s)[2]),rule)
    early = [e for e in MILESTONES if e <= stop['value']]
    jobs = {j['name']:j for j in final['jobs']+final['gexp_jobs']}
    deltas = {}
    for arm,label in [('swiglu_ode2','G2'),('swiglu_exp','Gexp')]:
        records = screen['arms'][arm]
        all_epochs = MILESTONES if label=='G2' else early
        if sorted(map(int,records['fid'])) != early or records['screen'] != 'stop':
            raise ValueError(f'{label}: unexpected screen disposition or epochs')
        for e in all_epochs:
            key = str(e)
            receipt = final['fid'][key] if label=='G2' else records['fid'][key]['receipt']
            job_name = f'{arm}-fid-{e}'
            job = jobs[job_name]
            if (receipt['arm'] != arm or receipt['epoch'] != e or job['job_id'] != receipt['job_id']
                    or job['state'] != 'COMPLETED' or not re.fullmatch('[0-9a-f]{64}',receipt['checkpoint_sha256'])):
                raise ValueError(f'{job_name}: inconsistent FID receipt')
            if e in early and (records['fid'][key]['receipt'] != receipt
                               or screen['jobs_at_record'][job_name] != [receipt['job_id'],'COMPLETED']):
                raise ValueError(f'{job_name}: conflicting screen and continuation records')
            if key not in final['references']['baseline']:
                continue
            measured = subtract(fid(label,e),fid('baseline',e))
            if final['references']['baseline'][key] != float(fid('baseline',e)['value']):
                raise ValueError(f'{job_name}: native reference differs from the matched FID')
            refs = []
            if e == stop['value']:
                refs.extend([source(GATE_SCREEN,'arms',arm,'X_minus_native_100'),
                             source(GATE_SCREEN,'arms',arm,'fid',key,'X_minus_native')])
            if label == 'G2':
                refs.append(source(G2_FINAL,'decision','delta',key))
            if any(ref['value'] != measured['value'] for ref in refs):
                raise ValueError(f'{job_name}: difference from native disagrees with receipt')
            deltas[label,e] = joint(measured,*refs)
    judged = [source(G2_FINAL,'decision','judged_epochs',i) for i in range(3)]
    margin = final['decision']['margin']
    if (sorted(map(int,final['fid'])) != list(MILESTONES)
            or [e['value'] for e in judged] != [120,140,160]
            or margin != -cutoff['value']
            or not all(abs(deltas['G2',e['value']]['value']) < margin for e in judged)
            or final['decision']['verdict'] != 'negligible'
            or any(deltas[label,stop['value']]['value'] <= cutoff['value'] for label in ('G2','Gexp'))
            or any(jobs[f'swiglu_exp-fid-{e}']['state']!='CANCELLED' for e in MILESTONES if e not in early)
            or 'deviation recorded before any later FID' not in final['note']):
        raise ValueError('Gate verdict, screen or continuation conflicts with the registered record')
    return stop,cutoff,subtract(deltas['G2',stop['value']],cutoff),judged,deltas


@cache
def gate_design():
    # Subscripts, constants and Euler step counts come from the registered derivation
    # at the commit identified by the receipts, not from the LaTeX being checked.
    import unicodedata
    path = source(GATE_SCREEN,'plan')['value'].split('#')[0]
    commit = source(G2_FINAL,'source_commit')
    text = run('git','show',commit['value']+':'+path).split('### Derivation')[-1].split('### Screen')[0]
    def number(pattern):
        match = re.search(pattern,unicodedata.normalize('NFKC',text))
        if match is None:
            raise ValueError(f'Gate derivation at launch lacks {pattern}')
        return dict(source_file=GATE_SCREEN,key_path='/plan',value=int(match[1]),
                    formula='Read '+pattern+' from the registered derivation at the launch commit',
                    inputs=[source(GATE_SCREEN,'plan'),commit],excerpt=match[0])
    return (number(r'a = W(\d)x'), number(r'v = W(\d)x'),
            number(r'\x60swiglu\x60 \| Euler, (\d) step'), number(r'z′\(t\) = \(g − (\d)\)'),
            number(r'z\((\d)\) = v'), number(r'\x60swiglu_ode2\x60 \| Euler, (\d) steps'),
            number(r'\(\(g \+ (\d)\)/2\)'), number(r'\(\(g \+ 1\)/(\d)\)'),
            number(r'\(\(g \+ 1\)/2\)(\d)'), number(r'exact \| exp\(g − (\d)\)'))


@cache
def late_evidence():
    path = LATE+'results.csv'
    raw = data(LATE+'results.json')
    decision = data(LATE+'decision.json')
    registered = raw['registered_steps']
    if set(registered) != set(LATE_MODELS):
        raise ValueError('Unexpected models in late checkpoint records')
    by_model = {}
    for model in LATE_MODELS:
        values = []
        for step in registered[model]:
            ref = field(path,None,'pooled_sw2',model=model,step=step)
            raw_ref = field(LATE+'results.json','rows','pooled_sw2',model=model,step=step)
            if float(ref['value']) != raw_ref['value'] or raw_ref['value'] != decision['scores'][model][str(step)]:
                raise ValueError(f'Inconsistent late SW2 for {model} at {step}')
            values.append(ref)
        by_model[model] = values
    if sum(map(len,by_model.values())) != len(data(path)) or len(data(path)) != 12 or len(raw['rows']) != 12:
        raise ValueError('Incomplete late checkpoint inventory')
    medians = {model:calc('median of the late checkpoint pooled SW2 values',
                          lambda *v:statistics.median(map(float,v)),*refs)
               for model,refs in by_model.items()}
    mid = by_model[SHARED]
    counts, verdicts = {}, {}
    for control in LATE_MODELS[1:]:
        counts[control] = calc('count midpoint checkpoints below the control median',
                               lambda m,*v:sum(float(x)<m for x in v),medians[control],*mid)
        n = counts[control]['value']
        m, c = medians[SHARED]['value'], medians[control]['value']
        verdict = 'holds' if m<c and n>=4 else 'reverses' if m>c and n<=1 else 'mixed'
        expected = dict(control_median=c,midpoint_median=m,midpoint_checkpoints=len(mid),
                        midpoint_checkpoints_below_control_median=n,verdict=verdict)
        if expected != decision['decision'][control]:
            raise ValueError('Late checkpoint decision disagrees with raw scores: '+control)
        verdicts[control] = verdict
    return by_model, medians, counts, verdicts


def percent(ref):
    return calc('100 times relative change', lambda x: 100 * float(x), ref)


def median(refs):
    return calc('median', lambda *v: statistics.median(map(float, v)), *refs)


def trained_update(model, *, pool_times):
    path = INSIGHT + 'flow.csv'
    flows = {}
    for i, row in enumerate(data(path)):
        if row['model'] == model and row['epoch'] == '160' and (row['t'] == 'pooled') == pool_times:
            flows.setdefault((row['block'], row['flow']), []).append(source(path, i, 'r_median'))
    times = data(INSIGHT + 'results.json')['config']['times']
    if len(flows) != 24 or any(len(rows) != (1 if pool_times else len(times)) for rows in flows.values()):
        raise ValueError(f'{model}: incomplete trained update series')
    return median([rows[0] if pool_times else median(rows) for rows in flows.values()])


def insight_claims():
    results = INSIGHT + 'results.json'
    controls = INSIGHT + 'controls.csv'
    midpoint = INSIGHT + 'midpoint-consistency.csv'

    def control(model, epoch, metric, key='value'):
        return field(controls, None, key, model=model, input_epoch=epoch, p_epoch=epoch,
                     scope='model', metric=metric)

    def euler(steps, key):
        return field(INSIGHT + 'consistency.csv', None, key, model='K1', epoch=160,
                     method='euler', steps=steps, output='FID10k')

    yield 'K1 depends', [euler(1, 'steps')]
    yield 'Eight Euler steps', [euler(8, 'steps'), joint(*(source(results, 'fid10k', k, 'images') for k in ('1','8'))),
                                euler(1, 'fid10k'), euler(8, 'fid10k')]

    def velocity(steps, key):
        return field(midpoint, None, key, method='midpoint', precision='fp32', epoch=160,
                     steps=steps, t='pooled', output='velocity')

    trained_steps = joint(source(results, 'midpoint_control', 'checkpoint', 'training_substeps'), velocity(4, 'steps'))
    yield 'M4 was trained', [trained_steps]
    yield 'Refining to', [velocity(16, 'steps'), percent(velocity(16, 'relative_l2'))]
    k1, m4 = (control(m, 160, 'midpoint4_to_16') for m in ('K1', 'M4'))
    if float(k1['value']) > 2 * float(m4['value']):
        raise ValueError('Registered generic midpoint-consistency criterion failed')
    yield 'Four midpoint steps', [trained_steps, percent(k1), percent(m4)]

    growth = []
    for model in ('K1', 'R1', 'M4'):
        metric = 'displacement' if model == 'M4' else 'update_size'
        trained = control(model, 160, metric) if model == 'M4' else trained_update(model, pool_times=True)
        growth.append(calc('trained / initial median update', lambda x,y: float(x)/float(y),
                           trained, control(model, 0, metric)))
        if not float(control(model, 160, 'logabsdet')['value']) < float(control(model, 0, 'logabsdet')['value']) <= 0:
            raise ValueError(f'{model}: median log absolute determinant did not become more negative')
    yield 'In K1, R1 and M4 alike', [joint(*growth)]

    reversals = [source(controls, i, 'negative_count') for i, row in enumerate(data(controls))
                 if row['model'] == 'K1' and row['input_epoch'] == row['p_epoch'] == '160'
                 and row['scope'] == 'flow' and row['metric'] == 'logabsdet']
    yield 'At least', [calc('count maps with a negative determinant at any sampled token',
                            lambda *counts: sum(int(n) > 0 for n in counts), *reversals),
                       joint(count_items(*reversals), control('K1', 160, 'logabsdet', 'n'))]
    yield 'None of M4', [control('M4', 160, 'logabsdet', 'negative_count'),
                         control('M4', 160, 'logabsdet', 'token_count')]

    def degradation(model, steps):
        path = INSIGHT + 'generative-fid.csv'
        return subtract(*(field(path, None, 'fid10k', model=model, epoch=160, outer_steps=n)
                          for n in (steps, 50)))

    easier = []
    for model in ('K1', 'W3', 'T', 'G2', 'M4'):
        deltas = [subtract(degradation(model,n), degradation('native',n)) for n in (10,20)]
        easier.append(calc(f'{model} meets both registered differences in FID degradation',
                           lambda d10,d20: d10 <= -1.0 and d20 < 0, *deltas))
    yield 'No tested ODE block', [calc('count models meeting the easier-to-integrate criterion', lambda *v: sum(v), *easier)]


def catalog():
    sh = SH+'results.json'
    dec = SH+'decision.json'
    models = data(sh)['grid']['models']
    grid = lambda k: source(sh,'grid',k)
    judged = [source(W+'results.json','decision','judged_epochs',i) for i in range(3)]
    end = judged[-1]
    margin = source(W+'results.json','decision','margin')
    def gap(w, control, e=160):
        return subtract(fid(w,e),fid(control,e))
    def recovered(w):
        return calc('100 * (K1 - X) / (K1 - native)', lambda a,b: 100*float(a)/float(b),
                    gap('K1',w), gap('K1','baseline'))
    def adv(law='Ring8', mode='original', step=20000):
        k = mode+'_pooled_sw2'
        return subtract(csv_metric(STAGE,step,k,law),csv_metric(SHARED,step,k,law))
    def scored(model,law=RING):
        return ec(model,law)
    ring_field = lambda m: [csv_metric(m,step,'model_asymmetry') for step in range(5000,20001,1000)]
    shared_field, stage_field = ring_field(SHARED), ring_field(STAGE)
    stage = calc('count checkpoints where comparator minus Shared asymmetry > 0',lambda *vs:sum(v>0 for v in vs),
                 *[subtract(b,a) for a,b in zip(shared_field,stage_field)])
    def mean_field(refs):
        return calc('arithmetic mean across 16 checkpoint asymmetries', lambda *v:sum(map(float,v))/len(v), *refs)
    series = [source(dec,'decision','Stage','q2','trajectory',i,'step') for i in range(6)]
    late_gaps = [adv(step=e['value']) for e in series[:4]]
    orig = [csv_metric(m,20000,'original_pooled_sw2') for m in models]
    proj = [csv_metric(m,20000,'projected_pooled_sw2') for m in models]
    ratios = [calc('original / projected',lambda a,b: float(a)/float(b), a,b) for a,b in zip(orig,proj)]
    def extrema(refs,kind):
        return calc(kind.__name__, lambda *v:kind(map(float,v)), *refs)
    late = [csv_metric(m,e['value'],'original_pooled_sw2') for m in models for e in series]
    limits = literal('studies/muon_pd_20261102/sharing_trajectory_20261130/decide.py', r'if lower >= (\d+)')
    counts = length(grid('models'))
    steps = grid('steps')
    cfg = 'docs/celeba128-wide-20261114/configuration.json'
    w0 = source(cfg,'common','ode_hidden_dim')
    widths = {m:literal('ffn.py', rf"'{ARMS[m]}': (\d+)") for m in ('W1','W2','W3')}
    dim = source('docs/celeba128-20261112/configuration.json','model','hidden_size')
    native = calc('int(dim * mlp_ratio * numerator / denominator)',lambda d,r,n,b:int(d*r*n/b),
                  dim,literal('model_jit.py',r'^        mlp_ratio=(\d+\.\d+),'),
                  literal('model_jit.py',r'hidden_dim \* (\d+) / \d+'),
                  literal('model_jit.py',r'hidden_dim \* \d+ / (\d+)'))
    def width_gain():
        return calc('(2*d*w1+2*w1**2)/(2*d*w0+2*w0**2)',lambda d,a,b:(d*a+a*a)/(d*b+b*b), dim,widths['W1'],w0)
    layers = excerpt('ffn.py','return self.output_proj(self.ode2(F.silu(self.ode1(x))))')
    nflow = calc('count flow applications in TwoFlowFFN.forward',lambda t:len(re.findall(r'self\.ode\d+\(',t)),layers)
    single = calc('count operators evaluated before midpoint loop',lambda t:t.count('self.operator()'),
                  excerpt('studies/muon_pd_20261102/coefficient_20261116/state_trial.py','p=self.operator();dt='))
    substeps = literal('studies/muon_pd_20261102/coefficient_20261116/state_trial.py',r'^    substeps=(\d+)')
    scalar = source(cfg,'arms',0,'ode_order')
    sw = 'swiglu64'
    seed = joint(grid('seed'),source(EC,'seed'),source(W+'results.json','arms','diag_flow','fid','160','seed'))
    free = 'free_isru'
    def wins(m):
        return calc('count eight paired banks with Shared SW2 < comparator SW2',
                    lambda a,b:sum(x<y for x,y in zip(a,b,strict=True)),ec(SHARED,RING,'bank_sw2'),ec(m,RING,'bank_sw2'))
    ntests = calc('number of distinct Q indices',lambda *v:len({s.split('_')[0] for s in v}),
                  *[dict(source_file=dec,key_path='/decision/Stage/'+k,value=k) for k in data(dec)['decision']['Stage'] if k.startswith('q')])
    laws = grid('laws')
    broken = calc('count laws other than Ring8',lambda v:len(set(v)-{'Ring8'}),laws)
    def different(attr):
        refs=[source(sh,'inputs','laws',law,'distribution','distribution',attr) for law in laws['value']]
        return calc('count laws differing from Ring8 in '+attr, lambda ring,*v:sum(x!=ring for x in v), *refs)
    old_scores = [field(OLD,'rows','pooled_sw2',family=m,dataset=RING) for m in (STAGE,SHARED)]
    for ref,i in zip(old_scores,(1,0)):
        ref['report3_table'] = source(R3,'sharing_rows',i,1)
    design_count = count_items(*(source(W+'results.json','arms',a,'params') for a in list(ARMS.values())[2:]))
    r_count = count_items(*(source(R+'results.json','arms',a,'params') for a in list(ARMS.values())[:2]))
    midpoint = source(MID,*selected(MID,None,epoch=160),'results','midpoint4','fid')
    degree = source(MID,*selected(MID,None,epoch=160),'results','midpoint4','internal_steps')
    other = count_items(midpoint,fid('K8',160))
    gpu_files=[source(folder+'E0.json','arms','isru_d','checkpoint_sha256') for folder in (W,R)]
    gpu_diff = calc('abs(H200 FID - L40S FID), same K1 checkpoint',lambda a,b,x,y:abs(a-b) if x==y else float('nan'),
                    *(source(folder+'E0.json','arms','isru_d','fid') for folder in (W,R)),*gpu_files)
    first_screen, last_screen, screen_margin, saved_epoch = twin_evidence()
    receipts=[source(W+'results.json','decision',m,k,'delta','160') for m in ('W1','W2','W3') for k in ('I','G')]
    near = calc('count endpoint contrasts within measured card spread of absolute margin',
                lambda m,d,*v:sum(abs(abs(x)-m)<=d for x in v), margin,gpu_diff,*receipts)
    stator=source(sh,'inputs','laws','Ring8','distribution','distribution','weights')
    weak = [source(dec,'decision',k,'combined_mass') for k in NAMES]
    abstain=calc('count comparators recorded as not supported',lambda *v:sum('not supported' in x for x in v),*weak)
    shared_p=calc('unique dense operators per block = initial snapshot tensor count / block count',
                  lambda n,k:n//k,source(W+'cpu.json','arms','shared_flow','snapshot_tensors'),
                  source('docs/celeba128-20261112/configuration.json','model','depth'))
    r4=literal('ffn.py',r"if name in \('linear_shell', 'swiglu_narrow'\) and hidden_dim != (\d+)")
    code='studies/muon_pd_20261102/reference/synthetic/models.py'
    source_steps=[csv_metric(SHARED,e,'step') for e in range(5000,20001,1000)]
    banks=source(EC,'banks')
    comparators, winning_steps = ring8_leads()
    sharing_banks, samples = sharing_bank_layout()
    twin_width = joint(literal('ffn.py',r"'diag_linear': (\d+)"),widths['W3'])
    yield 'Spending operator', [recovered('W2'),recovered('W3')]
    lowrank_width = joint(literal('ffn.py',r"'lowrank_linear': (\d+)"),widths['W2'],native)
    t2_margin, first, last, deltas = twin2_evidence()
    update = trained_update('W3', pool_times=False)
    def operator(model, epoch, key):
        return field(INSIGHT+'operators.csv', None, key, model=model, epoch=epoch, block=0, flow=1)
    yield 'Removing the nonlinear', [joint(operator('R1',160,'width'),w0),joint(operator('R1',160,'epoch'),end),
                                     joint(operator('T2',100,'width'),lowrank_width),joint(operator('T2',100,'epoch'),last)]
    yield 'At width 3071', [joint(operator('W3',160,'width'),twin_width),percent(update)]
    yield 'Synthetic tests', [literal(code,r'dim,kind,width=64,depth=(\d+)'),literal(code,r'dim,kind,width=(\d+),depth=3'),grid('batch_size')]
    reference = joint(ec(SHARED,RING,'steps'),ec(SHARED,PROD,'steps'))
    controls_at_budget = [ec(m,ds,'steps') for ds,m in ((RING,free),(RING,sw),(PROD,free),(PROD,'swiglu192'))]
    if any(r['value'] <= reference['value'] for r in controls_at_budget):
        raise ValueError('An equal-compute ordinary control did not train longer than the midpoint reference')
    reference['longer_control_endpoints'] = controls_at_budget
    yield 'The midpoint reference', [reference]
    yield 'Sliced Wasserstein', [joint(banks,source(RED,'banks'),source(TR,'banks')),
                                joint(source(EC,'samples_per_bank'),source(RED,'samples_per_bank'),source(TR,'samples_per_bank')),
                                sharing_banks,samples]
    yield 'Image tests', [source(W+'results.json','arms','diag_flow','fid','160','batch'),source(cfg,'common','eval_freq')]
    yield 'All runs', [seed]
    yield 'In Report', [single,substeps,*old_scores]
    yield 'The professor proposed', [single,length(stator)]
    yield 'Three tests were suggested', [ntests]
    yield 'We trained', [counts,broken]
    yield 'Two break', [different('weights'),different('means')]
    yield 'Every model kept', [grid('field_every')]
    yield 'Against independent stages,', [ntests]
    yield 'Model asymmetry', [stage,calc('count scheduled steps from 5k through 20k',lambda *v:len(v),*source_steps),
                              source_steps[0],source_steps[-1],limits]
    yield 'Its mean', [mean_field(shared_field),mean_field(stage_field)]
    yield 'At 20k', [steps,adv(),adv(mode='projected'),counts,subtract(extrema(proj,max),extrema(proj,min))]
    yield 'Projection, however', [extrema(ratios,min),extrema(ratios,max)]
    yield 'The 20k advantage', [steps]
    yield 'Against independent stages it', [extrema(late_gaps,min),extrema(late_gaps,max),series[0],series[3],comparators,*winning_steps]
    yield "Each model's SW2", [extrema(late,min),extrema(late,max)]
    yield 'With broken masses', [adv('W25'),adv('W50')]
    yield 'With moved modes', [calc('100 * G30 gap / Ring8 gap',lambda a,b:100*a/b,adv('G30'),adv()),
                               csv_metric(SHARED,20000,'breaking_error','G30'),csv_metric(STAGE,20000,'breaking_error','G30')]
    yield 'Under the registered', [abstain]
    yield 'Sharing is associated', [length(source(sh,'inputs','models',SHARED,'config','seeds'))]
    followup_steps, odd, _ = sharing_followup()
    yield 'Medians over', followup_steps
    ring_gap = odd['Stage']['Ring8']
    advantage = calc('1 if the comparator median exceeds the Shared median, otherwise 0',
                     lambda gap:int(gap > 0),ring_gap)
    yield 'There the shared model', [advantage,dict(ring_gap, swiglu_advantages_by_law=odd['SwiGLU'])]
    yield 'Report~3 proposed', [ec(SHARED,RING,'steps')]
    yield 'At that budget', [scored(SHARED),scored(sw),scored(free),joint(wins(sw),wins(free)),banks]
    yield 'On Product16', [calc('count ordinary controls below midpoint',lambda a,b,m:int(a<m)+int(b<m),
        scored(free,PROD),scored('swiglu192',PROD),scored(SHARED,PROD)),scored(free,PROD),scored('swiglu192',PROD),scored(SHARED,PROD)]
    yield 'On Ring8 the ordinary', [joint(ec(free,RING,'field_mse'),ec(sw,RING,'field_mse')),ec(SHARED,RING,'field_mse')]
    late_refs, medians, below, verdicts = late_evidence()
    mid = late_refs[SHARED]
    one_endpoint = count_items(scored(SHARED))
    yield 'The endpoint, however', [one_endpoint]
    yield 'Scored on the same banks', [literal(LATE+'protocol.md',r'"Late" is the last (\d+)%'),
                                       extrema(mid,min),extrema(mid,max),*(medians[m] for m in LATE_MODELS)]
    if (verdicts[free],verdicts[sw]) != ('mixed','reverses'):
        raise ValueError('Prose verdicts disagree with the late-checkpoint evidence')
    yield 'Under a rule fixed', [below[free],count_items(*mid),below[sw],count_items(*mid)]
    yield 'In JiT', [dim,nflow]
    yield 'Each flow is', [scalar]
    yield 'With two dense', [nflow,native,w0]
    yield 'This block', [fid('K1',160),end,fid('baseline',160),gap('K1','baseline')]
    three=[fid('K1',160),midpoint,fid('K8',160)]
    yield 'K1 and two', [other,degree,subtract(extrema(three,max),extrema(three,min))]
    yield 'Every contrast', [*judged,margin,margin,end,*judged[:2],margin,count_items(*judged)]
    narrow=excerpt('ffn.py','narrow = type(native)(')
    yield 'Two controls', [r_count,joint(calc('R1 removes its one ISRU response type',lambda t:int('self.proj(y)' in t),excerpt('ffn.py','return y + self.proj(y)')),
        calc('R4 changes internal width while preserving native SwiGLUFFN, dropout and backbone initialization',
             lambda ctor,w,base,a,b:int(w!=base and 'type(native)' in ctor and 'native.ffn_dropout.p' in ctor and a==b),
             narrow,r4,native,source(R+'cpu.json','models','swiglu','backbone'),source(R+'cpu.json','models','swiglu_narrow','backbone')))]
    yield 'The difference from K1', [gap('R1','K1',e) for e in (120,140,160)]
    yield 'R4 is', [r4]
    yield 'It loses', [gap('R4','baseline'),end]
    yield 'Three restrictions', [joint(design_count, calc('count width arms at or below the K1 parameter budget', lambda k,*vs:sum(v<=k for v in vs),
        source(R+'cpu.json','models','isru_d','total'),*design_count['inputs']))]
    yield 'W1 shares', [shared_p,nflow,widths['W1']]
    yield 'W2 factors', [literal('ffn.py',r'factors = nn.Sequential\(nn.Linear\(width, (\d+)'),joint(widths['W2'],native)]
    yield 'W3 makes', [widths['W3']]
    yield 'W2 and W3 beat', [gap('W2','K1'),gap('W3','K1'),end,gap('W2','baseline'),gap('W3','baseline')]
    yield 'W3 closes', [recovered('W3'),joint(operator('W3',160,'width'),twin_width)]
    yield 'W2 closes', [recovered('W2')]
    yield 'W1 is worse', [*[gap('W1','K1',e) for e in (120,140,160)],width_gain()]
    yield 'This sharing', [nflow,single]
    yield 'The prediction of matching', [native,near,gap('W1','K1'),gap('W3','baseline'),gpu_diff]
    yield 'Its screen stopped', [last_screen,screen_margin,first_screen,last_screen,
                                *(joint(source(SCREEN,f'J{e}'),gap('T','W3',e)) for e in (80,100))]
    yield 'Because W3 had', [last_screen,saved_epoch,source(TWIN_RESULT,'arms','diag_linear','progress','completed_epochs')]
    twin_judged = [source(TWIN_RESULT,'decision','judged_epochs',i) for i in range(3)]
    def twin_delta(control,key,e):
        return joint(gap('T',control,e),source(TWIN_RESULT,'decision','T',key,'delta',str(e)))
    yield 'Against W3 the twin', [*twin_judged,*(twin_delta('W3','J',e) for e in (120,140,160))]
    yield "W3's median relative", [update]
    yield 'Against SwiGLU the twin', [twin_delta('baseline','G',e) for e in (120,140,160)]
    screen_deltas = [deltas[e['value']] for e in (first,last)]
    yield "W2's response-removed", [lowrank_width,t2_margin,first,last,*screen_deltas]
    stop, _, _, gate_epochs, gate_deltas = gate_evidence()
    w1,w2,one,drift,start,two,offset,denominator,power,exp_shift = gate_design()
    yield "SwiGLU's $g", [w1,w2,one,drift,start]
    yield "With native parameters", [two,offset,denominator,power,stop,gate_deltas['G2',stop['value']],
                                   *gate_epochs,*(gate_deltas['G2',e['value']] for e in gate_epochs)]
    yield 'The exact solution', [exp_shift,stop,gate_deltas['Gexp',stop['value']],source(G2_FINAL,'decision','margin')]
    yield from insight_claims()
    def upper_tenth(refs):
        return calc('smallest one-decimal bound strictly above all absolute FID differences',
                    lambda *x:(int(max(map(abs,x))*10)+1)/10,*refs)
    yield 'At epoch 160, K1', [end,gap('R4','K1'),twin_delta('W3','J',160),
                               upper_tenth([gap('R1','K1',e) for e in (120,140,160)]),w0,
                               upper_tenth(screen_deltas),first,last,lowrank_width]
    one_lead = calc('count datasets where the native midpoint endpoint beats both matched-compute controls',
                    lambda *v:sum(v[i]<min(v[i+1:i+3]) for i in (0,3)),
                    scored(SHARED),scored(free),scored(sw),
                    scored(SHARED,PROD),scored(free,PROD),scored('swiglu192',PROD))
    yield 'On Ring8 the shared', [one_lead]
    # Evaluate completed width-matched comparisons only. W1 lacks a width-1536
    # ordinary control; T2 has no judged-epoch receipts. W2 has native at all three.
    same_width = [(ode,control) for ode in ('K1','K8','midpoint4') for control in ('R1','R4')]
    same_width.extend([('W2','baseline'),('W3','T')])
    wins_at_width = [calc(f'{ode} minus {control}: negative difference at the registered judged epochs',
                          lambda m,a,b,c:int(c <= -m and a < 0 and b < 0),margin,
                          *(gap(ode,control,e['value']) for e in judged)) for ode,control in same_width]
    yield 'The hypothesis would', [margin,judged[0],end,calc('count favorable judged width-matched comparisons',
                                                            lambda *wins:sum(wins),*wins_at_width)]
    yield r'\textbf{Limitations', [length(source(sh,'inputs','models',SHARED,'config','seeds'))]


def equal_at_precision(token, value):
    target = printed_value(token)
    actual = Decimal(str(value))
    return actual.is_finite() and actual.quantize(Decimal(1).scaleb(target.as_tuple().exponent)) == target


def check_claims():
    try:
        bindings = dict(catalog())
    except (ValueError, IndexError, KeyError) as error:
        return [], [f'Could not bind the raw evidence: {error}']
    claims, errors = [], []
    for sentence, tokens in inventory():
        prefixes = [p for p in bindings if sentence.startswith(p)]
        if len(prefixes) != 1:
            errors.append(f'Unmapped sentence: {sentence}')
            continue
        refs = bindings.pop(prefixes[0])
        if len(refs) != len(tokens):
            errors.append(f'Unmapped number(s) in {sentence}: {tokens}')
            continue
        for token, ref in zip(tokens, refs):
            primary = dict(ref)
            alternatives = primary.pop('also_check', [])
            comparisons = [primary, *alternatives]
            results = [equal_at_precision(token, x['value']) for x in comparisons]
            category = primary.pop('category', 'derived' if 'formula' in ref else 'direct')
            record = dict(printed=token, sentence=sentence, category=category, **primary)
            record['full_precision_source_value'] = record.pop('value')
            record['equals_source_at_printed_precision'] = results[0]
            record['additional_settings'] = [
                dict(x, equals_source_at_printed_precision=passed)
                for x, passed in zip(alternatives, results[1:])]
            record['matches'] = all(results)
            claims.append(record)
    errors.extend('Missing sentence binding: '+p for p in bindings)
    return claims, errors


def audit_sharing_table():
    rows = [['Comparator','Q1 (of 16)','$D_o$','$D_p$','W25','W50','G30','Combined']]
    for alias, model in data(SH+'decision.json')['comparators'].items():
        def val(law, m, key, step=20000):
            return float(csv_metric(m,step,key,law)['value'])
        def diff(law, key):
            return val(law,model,key) - val(law,SHARED,key)
        def sw(law, field='original'):
            return diff(law,field+'_pooled_sw2')
        def all_positive(law, field='original'):
            return all(diff(law,f'{field}_bank{i}_sw2')>0 for i in range(4))
        trajectory = [val('Ring8',model,'model_asymmetry',s)-val('Ring8',SHARED,'model_asymmetry',s)
                      for s in range(5000,20001,1000)]
        count = sum(x>0 for x in trajectory)
        average = statistics.mean(trajectory)
        q1 = 'mixed'
        if count>=13 and average>0:
            q1='supported'
        elif sum(x<0 for x in trajectory)>=13 and average<0:
            q1='reversed'
        ring, projected = sw('Ring8'), sw('Ring8','projected')
        def combined(laws):
            if q1 != 'supported':
                return 'not supported'
            if not (all_positive('Ring8') and projected <= 0.25*ring):
                return 'generation not explained'
            gaps = [sw(law) for law in laws]
            end = gaps[-1]
            if (end <= 0.25*ring or end < 0) and all(a>b for a,b in zip(gaps,gaps[1:])) and diff(laws[-1],'breaking_error')<0:
                return 'equivariance-specific'
            if end>=0.75*ring and all_positive(laws[-1]):
                return 'one route'
            return 'not covered'
        mass = combined(['Ring8','W25','W50'])
        placement = combined(['Ring8','G30'])
        joint_verdict = mass if mass==placement else f'W: {mass}; G: {placement}'
        rows.append([NAMES[alias],f'{q1} ({count})',ring,projected,sw('W25'),sw('W50'),sw('G30'),joint_verdict])
    return rows


def audit_compute_table():
    rows = [['Model','Ring8 SW2','Ring8 updates','Product16 SW2','Product16 updates']]
    for label, ring, prod in [('Four-step midpoint',SHARED,SHARED),
                              ('Midpoint, two steps at sampling','midpoint4_train_midpoint2_sample','midpoint4_train_midpoint2_sample'),
                              ('Free ISRU','free_isru','free_isru'), ('SwiGLU','swiglu64','swiglu192')]:
        row = [label]
        for ds, model in [(RING,ring),(PROD,prod)]:
            row.extend([ec(model,ds)['value'],f"{ec(model,ds,'steps')['value']:,}"])
        rows.append(row)
    return rows


def audit_control_table():
    tied_steps = source('studies/muon_pd_20261102/tied_residual_20261121/grid.json','cells',0,'substeps')['value']
    mid2 = field(RED,'rows','family',family='state_midpoint2',dataset=PROD)['value']
    mid4 = ec(SHARED,PROD,'family')['value']
    rows = [['Task',f'Euler ({tied_steps})',f'Midpoint ({mid4.removeprefix("state_midpoint")})',
             f'Midpoint ({mid2.removeprefix("state_midpoint")})','Midpoint + readout','SwiGLU + readout']]
    for ds,label in ((RING,'Ring8'),(PROD,'Product16')):
        rows.append([label,field(TR,'models','pooled_sw2',family='tied_euler8',dataset=ds)['value'],
                     ec(SHARED,ds)['value'],
                     source(RED,*selected(RED,'rows',dataset=ds,family=mid2),'scores','confirmation','matched','pooled_sw2')['value'],
                     field(CTRL+'archived-confirmation.json',None,'pooled_sw2',family='bounded_odd_state_midpoint4',dataset=ds)['value'],
                     field(CTRL+'same-readout-swiglu.json',None,'confirmation_sw2',dataset=ds)['value']])
    return rows


def audit_late_table():
    _, _, _, verdicts = late_evidence()
    raw = data(LATE+'results.json')
    steps = [sorted(raw['registered_steps'][m]) for m in LATE_MODELS]
    def span(label):
        return r'\multicolumn{2}{c}{'+label+'}'
    rows = [[span(x) for x in ('Four-step midpoint','Free ISRU','SwiGLU64')],
            ['Update','Pooled SW2'] * 3]
    for i in range(max(map(len,steps))):
        cells = []
        for model, sequence in zip(LATE_MODELS,steps,strict=True):
            if i < len(sequence):
                step = sequence[i]
                cells.extend([f'{step:,}', field(LATE+'results.json','rows','pooled_sw2',model=model,step=step)['value']])
            else:
                cells.extend(['',''])
        rows.append(cells)
    rows.append([span('Verdict'),*(span(verdicts[m].capitalize()) for m in LATE_MODELS[1:])])
    return rows


def celeba_tables():
    cols = ['baseline','K1',*ARMS]
    fids = [['Model / epoch',*map(str,MILESTONES)]]
    rows = {arm:[{'baseline':'Native'}.get(arm,arm)] for arm in cols}
    twin_row = ['W3 twin']
    t2_row = ['T2 (W2 twin)']
    checks = []
    available = {int(r['epoch']) for r in data(H)}
    for epoch in range(20,161,20):
        for model in cols:
            recorded = field(W+'results.csv',None,model,epoch=epoch)['value']
            historical = model in ('baseline','K1') and epoch not in available
            expected = None if historical else float(fid(model,epoch)['value'])
            if (float(recorded) if recorded else None) != expected:
                checks.append(f'{W}results.csv epoch {epoch}, {model}: {recorded!r} vs {expected}')
            rows[model].append('--' if historical else expected)
        twin = fid('T',epoch)['value']
        record = data(TWIN+'results.csv')[selected(TWIN+'results.csv',None,epoch=epoch)[0]]
        for label,expected in [('T',twin),('W3',float(fid('W3',epoch)['value'])),
                               ('baseline',float(fid('baseline',epoch)['value']) if epoch in available else None)]:
            if (float(record[label]) if record[label] else None) != expected:
                checks.append(f'Twin results.csv epoch {epoch}, {label}: inconsistent with FID receipt')
        twin_row.append(twin)
        t2_row.append(fid('T2',epoch)['value'] if str(epoch) in data(T2_SCREEN)['fid'] else '--')
    fids.extend([*rows.values(),twin_row,t2_row])
    stop = gate_evidence()[0]['value']
    for arm in ('G2','Gexp'):
        fids.append([arm,*(fid(arm,e)['value'] if arm=='G2' or e<=stop else '--' for e in MILESTONES)])

    arms = ('W1','W2','W3')
    controls = ('K1','baseline')
    pairs = [(a,c) for c in controls for a in arms]
    contrasts = [['Epoch',*[a+'$-$'+('native' if c=='baseline' else c) for a,c in pairs]]]
    def delta(a,c,e):
        return float(fid(a,e)['value']) - float(fid(c,e)['value'])
    for e in (100,120,140,160):
        contrasts.append([str(e),*[delta(a,c,e) for a,c in pairs]])
    conclusions = []
    for a,c in pairs:
        vals = [delta(a,c,e) for e in (120,140,160)]
        if all(abs(x)<1 for x in vals):
            verdict = 'negligible'
        elif abs(vals[-1])>=1 and all(x*vals[-1]>0 for x in vals):
            verdict = 'difference'
        else:
            verdict = 'inconclusive'
        direction = ('gap' if c=='baseline' else 'worse') if vals[-1]>0 else 'better'
        conclusions.append(f'{verdict}, {direction}')
    contrasts.append(['Verdict',*conclusions])
    return fids, contrasts, checks


def table_rows(text):
    groups = re.findall(r'\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}',text,re.S)
    return [[[s.strip() for s in line.strip()[:-2].split('&')]
             for line in group.splitlines() if line.strip().endswith(r'\\')] for group in groups]


def check_captions():
    """Capture every printed quantity in the table captions (excluding model and law names)."""
    decision = data(W+'results.json')['decision']
    steps = list(range(5000,20001,1000))
    threshold = literal('studies/muon_pd_20261102/sharing_trajectory_20261130/decide.py',r'if lower >= (\d+)')['value']
    native_ratio = literal('model_jit.py',r'^        mlp_ratio=(\d+\.\d+),')['value']
    dim = data('docs/celeba128-20261112/configuration.json')['model']['hidden_size']
    native = int(dim*native_ratio*2/3)
    registered = [literal('ffn.py',rf"'{ARMS[m]}': (\d+)")['value'] for m in ('W1','W2','W3')]
    stop,cutoff,miss,judged,_ = gate_evidence()
    gate_caption = [stop['value'],Decimal(str(cutoff['value'])),Decimal(format(miss['value'],'.3f')),judged[-1]['value']]
    expected = {
        'sharing-table.tex': [[threshold,len(steps),data(SH+'results.json')['grid']['steps'],20000],
                              data(SH_LATE+'decision.json')['decisive_steps']],
        'compute-table.tex': [[data(EC)['banks']*data(EC)['samples_per_bank'],data(EC)['outer_heun_steps'],data(EC)['seed']], [], []],
        'celeba-tables.tex': [[native,data('docs/celeba128-wide-20261114/configuration.json')['common']['ode_hidden_dim'],
                               *registered,twin2_evidence()[2]['value'],twin_evidence()[3]['value'],*gate_caption],
                              [decision['margin'],*decision['judged_epochs']]]}
    issues = []
    for name, refs in expected.items():
        lines = [line for line in (HERE/'data'/name).read_text().splitlines() if line.startswith(r'\caption{')]
        actual = []
        for line in lines:
            line = re.sub(r'Report~\d+|CelebA128|FID50k|SW2|C8|[QKRW][0-9]+|G30', ' ', line)
            actual.append([printed_value(t) for t in re.findall(r'(?<![A-Za-z0-9])[+-]?\d+(?:,\d{3})*(?:\.\d+)?k?',line.replace('Heun',' '))])
        if actual != refs:
            issues.append(f'{name} caption values: {actual} vs {refs}')
    figure = ' '.join((HERE/'report4.tex').read_text().split())
    phrase = (f"Gexp stopped at its epoch-{stop['value']} screen. G2 missed the "
              + '$' + f"{cutoff['value']:.1f}$ threshold by {miss['value']:.3f} and continued to "
              f"{judged[-1]['value']} under a deviation recorded in the plan before any later FID.")
    for name,text in [('figure',figure),('table',(HERE/'data/celeba-tables.tex').read_text())]:
        if phrase not in text:
            issues.append(f'FID {name}: screen or continuation caption disagrees with receipts')
    return issues


def check_tables():
    fids, contrasts, problems = celeba_tables()
    layout = {'sharing-table.tex':[audit_sharing_table(),sharing_followup()[2]], 'compute-table.tex':[audit_compute_table(),audit_late_table(),audit_control_table()],
              'celeba-tables.tex':[fids, contrasts]}
    counts = {}
    for filename, expected in layout.items():
        actual = table_rows((HERE/'data'/filename).read_text())
        counts[filename] = sum(len(row) for table in actual for row in table)
        if [[len(r) for r in t] for t in actual] != [[len(r) for r in t] for t in expected]:
            problems.append(f'{filename}: table / row / column count differs')
            continue
        for table_index,(a,b) in enumerate(zip(actual,expected),1):
            for row_index,(row,refs) in enumerate(zip(a,b),1):
                for column,(cell,ref) in enumerate(zip(row,refs),1):
                    if isinstance(ref,str):
                        match = cell == ref
                    else:
                        token = cell.replace('$','')
                        # Guard printed precision as well as its value (e.g. 0 cannot replace 0.024).
                        expected_places = 3 if not 0<abs(ref)<0.0005 else 1
                        mantissa = token.split(r'\times')[0].lstrip('+-')
                        match = bool(re.fullmatch(r'\d+\.\d{'+str(expected_places)+'}',mantissa)) and equal_at_precision(token,ref)
                    if not match:
                        problems.append(f'{filename} table {table_index} row {row_index} col {column}: {cell!r} vs {ref}')
    caption_errors = check_captions()
    return dict(passed=not problems and not caption_errors, cells=counts, errors=problems, caption_errors=caption_errors)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, cwd=ROOT, **kwargs).stdout


def check_pdf(path):
    pages = run('pdftotext','-layout',str(path),'-').rstrip('\f\n').split('\f')
    info = run('pdfinfo',str(path))
    fonts = run('pdffonts',str(path)).splitlines()[2:]
    author = re.search(r'^Author:\s*(.*)$',info,re.M)
    checks = dict(six_pages=len(pages)==6 and bool(re.search(r'^Pages:\s*6\s*$',info,re.M)),
                  hypothesis_on_page_3=len(pages)>=3 and 'Hypothesis for the next two weeks' in pages[2],
                  sharing_starts_page_4=len(pages)>=4 and bool(re.match(r'^\s*(?:\d+\s+)?The sharing question\b',pages[3])),
                  sharing_followup_on_page_4=len(pages)>=4 and 'Registered odd-checkpoint follow-up' in pages[3],
                  no_main_table_caption=not re.search(r'\bTable\s+\d+\s*:', '\n'.join(pages[:3])),
                  references_resolved=not re.search(r'\?\?|\[\?\]|undefined reference','\n'.join(pages),re.I),
                  author=bool(author and author[1].strip()=='Zhizhe Zhang'),
                  embedded_fonts=bool(fonts) and all(f.split()[-5]=='yes' for f in fonts))
    return dict(passed=all(checks.values()),pages=len(pages),pdf_author=author[1].strip() if author else None,
                font_count=len(fonts),checks=checks), pages


def claim_source_paths(node):
    if isinstance(node, dict):
        if 'source_file' in node:
            yield node['source_file']
        for value in node.values():
            yield from claim_source_paths(value)
    elif isinstance(node, list):
        for value in node:
            yield from claim_source_paths(value)


def missing_build_inputs(missing):
    if not missing:
        return []
    # Report code, data and artifacts are required. A Markdown note participates
    # when it is cited by the evidence, just like a source elsewhere in the tree.
    report = HERE.relative_to(ROOT)
    required = {p for p in missing if Path(p).is_relative_to(report) and Path(p).suffix != '.md'}
    required.add(EARLY_FID)  # Historical scores read directly when writing the verification record.
    evidence = report/'data/evidence.json'
    claims = report/'data/claims.json'
    if evidence.as_posix() not in missing:
        required.update(item['path'] for item in data(evidence)['sources'].values())
    if claims.as_posix() not in missing:
        required.update(claim_source_paths(data(claims)['claims']))
    return sorted(missing.intersection(required))


def clean_build(tracked, missing):
    from PIL import Image
    with tempfile.TemporaryDirectory(prefix='report4-verify-') as tmp:
        temp = Path(tmp)
        tree = temp/'checkout'
        # Copy tracked working files, including a potential in-scope build fix. Exclude all untracked
        # files, auxiliary build products and .git internals.
        for name in tracked:
            if name in missing:
                continue
            src, dest = ROOT/name, tree/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if src.is_symlink():
                dest.symlink_to(os.readlink(src))
            else:
                shutil.copy2(src,dest)
        fresh = tree/'reports/report4'
        tables = sorted((HERE/'data').glob('*.tex'))
        products = [*(fresh/'data'/p.name for p in tables), fresh/'data/evidence.json',fresh/'report4.pdf',
                    *[fresh/'figures'/p.name for p in (HERE/'figures').iterdir()]]
        for product in products:
            product.unlink(missing_ok=True)
        env = dict(os.environ, REPORT_PYTHON=sys.executable,MPLCONFIGDIR=str(temp/'matplotlib'))
        build = subprocess.run(['bash',str(fresh/'build.sh')],cwd=ROOT,env=env,text=True,capture_output=True)
        if build.returncode:
            return dict(passed=False, exit_code=build.returncode,output=(build.stdout+build.stderr)[-4000:])
        log = (fresh/'report4.log').read_text(errors='replace')
        warnings = [line for line in (log+'\n'+build.stderr).splitlines()
                    if re.search(r'(Over|Under)full\\?[ \t]+\\?[hv]box|undefined (references?|citations?)|(?:reference|citation).* undefined',line,re.I)]
        same = {p.name:p.read_bytes()==(fresh/'data'/p.name).read_bytes() for p in tables}
        evidence_same = (HERE/'data/evidence.json').read_bytes()==(fresh/'data/evidence.json').read_bytes()
        figures = {}
        for path in sorted((ROOT/SH/'figures').glob('*.png')):
            if path.name in ('asymmetry.png','ring8-sw2.png'):
                figures[path.name]=dict(source=sha(path),worktree=sha(HERE/'figures'/path.name),
                                        rebuilt=sha(fresh/'figures'/path.name))
        image_hashes = {}
        for name,folder in [('worktree',HERE),('rebuilt',fresh)]:
            run('pdftoppm','-r','144','-singlefile','-png',str(folder/'figures/celeba-fid.pdf'),str(temp/name))
            with Image.open(temp/(name+'.png')) as image:
                image_hashes[name] = dict(size=list(image.size),rgb_sha256=hashlib.sha256(image.convert('RGB').tobytes()).hexdigest())
        original,pages = check_pdf(HERE/'report4.pdf')
        rebuilt,pages2 = check_pdf(fresh/'report4.pdf')
        same_pages = pages==pages2
        passed = (all(same.values()) and evidence_same and not warnings and original['passed'] and rebuilt['passed']
                  and same_pages and len(figures)==2 and all(len(set(v.values()))==1 for v in figures.values())
                  and image_hashes['worktree']==image_hashes['rebuilt'])
        return dict(passed=passed,exit_code=0,byte_identical_tables=same,evidence_identical=evidence_same,
                    warnings=warnings,png_bindings=figures,celeba_figure_144dpi=image_hashes,worktree_pdf=original,
                    rebuilt_pdf=rebuilt,page_text_identical=same_pages)


def evidence_checks():
    document = data('reports/report4/data/evidence.json')
    expected = {W+'results.csv',W+'results.json',R+'results.json',TWIN_RESULT,T2_SCREEN,TWIN+'results.csv',EC,SH+'decision.json',
                LATE+'results.csv',LATE+'results.json',LATE+'decision.json',GATE_SCREEN,G2_FINAL,
                TR,RED,CTRL+'archived-confirmation.json',CTRL+'same-readout-swiglu.json',
                SH+'results.csv',SH_LATE+'results.csv',SH_LATE+'decision.json',
                SH+'figures/asymmetry.png', SH+'figures/ring8-sw2.png'}
    expected.update(INSIGHT + name for name in ('consistency.csv', 'controls.csv', 'flow.csv', 'generative-fid.csv',
                                                'midpoint-consistency.csv', 'operators.csv', 'results.json'))
    hashes = {r['path']:sha(ROOT/r['path']) == r['sha256'] for r in document['sources'].values()}
    scores = {r['epoch']:{k:float(v) for k,v in r.items() if k!='epoch' and v}
              for r in data(W+'results.csv')}
    for e in data(TWIN_RESULT)['arms']['diag_linear']['fid']:
        scores[e]['T'] = fid('T',int(e))['value']
    for e, entry in data(T2_SCREEN)['fid'].items():
        scores[e]['T2'] = entry['receipt']['fid']
    for e,receipt in data(G2_FINAL)['fid'].items():
        scores[e]['G2'] = receipt['fid']
    for e,entry in data(GATE_SCREEN)['arms']['swiglu_exp']['fid'].items():
        scores[e]['Gexp'] = entry['receipt']['fid']
    fields = dict(gate_launch_commit=document['gate_source_commit']==data(GATE_SCREEN)['source_commit']==data(G2_FINAL)['source_commit']
                                     ==run('git','rev-parse','--verify','8937d3a^{commit}').strip(),
                  source_set=set(hashes)==expected,
                  twin2_launch_commit=document['twin2_source_commit']==data(T2_SCREEN)['source_commit']
                                     ==run('git','rev-parse','--verify','2911e0d^{commit}').strip(),
                  twin_launch_commit=document['twin_source_commit']==data(TWIN_RESULT)['source_commit']==data(SCREEN)['source_commit'],
                  all_fids=scores==document['celeba_fid'],
                  decision=document['celeba_decision']==data(W+'results.json')['decision'],
                  launch_commit=document['celeba_source_commit']==data(W+'results.json')['source_commit'])
    return dict(passed=all(hashes.values()) and all(fields.values()),source_sha256=hashes,fields=fields)


def operator_snapshots():
    errors, initial, milestones = [], {}, {}
    for label in SNAPSHOT_ARMS:
        path, arm = arm_result(label)
        run_dir = Path(arm['run'])
        name = ARMS[label]
        snapshot = arm.get('operators_0000')
        if snapshot is not None:
            if (snapshot['path'] != str(run_dir/'operators-0000.pt') or snapshot['size_bytes']<=0
                    or not re.fullmatch('[0-9a-f]{64}',snapshot['sha256'])):
                errors.append(f'{label}: invalid operators-0000.pt receipt')
            initial[label] = dict(source_file=path,key_path=f'/arms/{name}/operators_0000',**snapshot)
        epochs = sorted(map(int,arm['fid']))
        if epochs != list(MILESTONES):
            errors.append(f'{label}: expected epochs {MILESTONES}, found {epochs}')
        milestones[label] = {}
        for e in epochs:
            receipt = arm['fid'][str(e)]
            if (receipt['epoch']!=e or receipt['arm']!=name or receipt['checkpoint']!=str(run_dir/f'checkpoint-{e:04d}.pth')
                    or not re.fullmatch('[0-9a-f]{64}',receipt['checkpoint_sha256'])):
                errors.append(f'{label}: invalid checkpoint receipt at epoch {e}')
            milestones[label][str(e)] = dict(source_file=path,key_path=f'/arms/{name}/fid/{e}',
                                              path=receipt['checkpoint'],sha256=receipt['checkpoint_sha256'])
    if sorted(initial)!=['W1','W2','W3']:
        errors.append(f'Unexpected initialization receipts: {list(initial)}')
    # R1 predates the width study. Its historical writer skipped this arm at epoch zero.
    commit = data(R+'results.json')['source_commit']
    writer = run('git','show',commit+':util/misc.py').split('def save_operators(',1)[1].split('\ndef ',1)[0]
    gate = re.search(r"not in \(([^)]+)\):\s*return",writer)
    stage = run('git','show',commit+':scripts/celeba_ablation_stage.py')
    if gate is None or "'linear_shell'" in gate[1] or 'operators-0000' in stage:
        errors.append('Historical R1 writer no longer corroborates milestone-only coverage')
    return dict(passed=not errors,errors=errors,initial=initial,milestones=milestones,
                r1_historical_writer=commit+':util/misc.py:save_operators')


def write_json(path, doc):
    path.write_text(json.dumps(doc,indent=2,allow_nan=False,ensure_ascii=False)+'\n')


def main():
    tracked = run('git','ls-files','-z').split('\0')[:-1]
    # Snapshot deletions before the verifier reads evidence or regenerates claims.json.
    # lexists keeps symlinks in the copy even if their targets are absent.
    missing = {name for name in tracked if not os.path.lexists(ROOT/name)}
    skipped = sorted(missing)
    required = missing_build_inputs(missing)
    print('missing_tracked', json.dumps(skipped, ensure_ascii=False))
    if required:
        error = 'Missing required report input(s): ' + ', '.join(required)
        write_json(HERE/'verification.json', dict(date=datetime.now().astimezone().isoformat(timespec='seconds'),
                   commit_checked=run('git','rev-parse','HEAD').strip(),status='FAIL',
                   checks={'temporary_build':dict(passed=False,missing_tracked=skipped,error=error)}))
        print('temporary_build FAIL', error)
        print('RESULT FAIL')
        return 1
    claims, gaps = check_claims()
    failures = []
    exceptions = []
    for i, c in enumerate(claims,1):
        c['id'] = f'M{i:03d}'
        if c['category'] in ('estimate','readme_only'):
            exceptions.append({k:c[k] for k in ('id','category','printed','sentence','source_file','key_path','full_precision_source_value')})
        if c['matches']:
            continue
        failed_sources = []
        if not c['equals_source_at_printed_precision']:
            failed_sources.append(dict(source_file=c['source_file'],key_path=c['key_path'],value=c['full_precision_source_value']))
        failed_sources.extend({k:a[k] for k in ('source_file','key_path','value')} for a in c['additional_settings']
                              if not a['equals_source_at_printed_precision'])
        failures.append(dict(id=c['id'],printed=c['printed'],sentence=c['sentence'],sources=failed_sources))
    index = HERE/'data/claims.json'
    write_json(index,dict(main_text='report4.tex, end of title through first \\clearpage',skipped=SKIPS,
                          source_paths='Relative to the repository root. CSV row indices exclude the header and are zero-based.',
                          precision='Decimal nearest, ties to even, at the displayed decimal place. k denotes 1000.',
                          claims=claims,coverage_errors=gaps))
    counts = dict(checked=len(claims),matched=sum(c['matches'] for c in claims),
                  derived=sum('formula' in c for c in claims),readme_only=sum(c['category']=='readme_only' for c in claims),
                  estimates=sum(c['category']=='estimate' for c in claims),mismatched=len(failures))
    claims_ok = not gaps and not any(c['category'] not in ('estimate','readme_only') and not c['matches'] for c in claims)
    checks = dict(main_text=dict(passed=claims_ok,coverage_errors=gaps))
    for name, function in [('table_cells',check_tables),('evidence_manifest',evidence_checks),
                           ('operator_snapshots',operator_snapshots),('temporary_build',lambda: clean_build(tracked,missing))]:
        try:
            checks[name] = function()
        except (ValueError,KeyError,IndexError,OSError,subprocess.CalledProcessError) as err:
            checks[name]=dict(passed=False,error=str(err))
    checks['temporary_build']['missing_tracked'] = skipped
    # A dash in the width-study table means no entry in its matched reference. The original
    # training receipts for dense K1 nonetheless have scores at these epochs.
    omissions = [field(EARLY_FID,None,'FID50k',epoch=e,order=1) for e in (20,40,60,80)]
    passed=all(c['passed'] for c in checks.values())
    verification=dict(date=datetime.now().astimezone().isoformat(timespec='seconds'),
                      commit_checked=run('git','rev-parse','HEAD').strip(),
                      draft_base_commit=run('git','log','-1','--format=%H','--','reports/report4/report4.tex').strip(),
                      checked_draft_sha256={name:sha(HERE/name) for name in
                                            ('report4.tex','report4.pdf','make_artifacts.py','data/celeba-tables.tex','figures/celeba-fid.pdf')},
                      status='PASS' if passed else 'FAIL',counts=counts,claims_sha256=sha(index),checks=checks,
                      numeric_mismatches=failures,readme_only_and_estimates=exceptions,
                      dense_K1_available_outside_matched_table=omissions)
    write_json(HERE/'verification.json',verification)
    print('MAIN', 'PASS' if claims_ok else 'FAIL', ' '.join(f'{k}={v}' for k,v in counts.items()))
    for g in gaps:
        print('COVERAGE',g)
    for c in failures:
        print('MISMATCH',c['id'],c['printed'],'|','; '.join(f"{x['value']} @ {x['source_file']}{':' if x['key_path'].startswith('line') else '#'}{x['key_path']}" for x in c['sources']))
    for c in exceptions:
        print(c['category'].upper(),c['id'],c['printed'],f"({c['full_precision_source_value']})",c['source_file'])
    for name in ('table_cells','evidence_manifest','operator_snapshots','temporary_build'):
        item=checks[name]
        print(name, 'PASS' if item['passed'] else 'FAIL', item.get('error',''))
        if name=='table_cells' and 'cells' in item:
            print(' ',item['cells'],item['errors'], 'caption errors',item['caption_errors'])
        if name=='temporary_build' and 'byte_identical_tables' in item:
            print('  tables',sum(item['byte_identical_tables'].values()),'/ 3 byte-identical; warnings',item['warnings'])
            print('  PDF pages',item['worktree_pdf']['pages'],'embedded fonts',item['worktree_pdf']['font_count'],
                  'identical figure pixels',item['celeba_figure_144dpi']['worktree']==item['celeba_figure_144dpi']['rebuilt'])
        if name=='operator_snapshots' and 'initial' in item:
            print('  initialization', ', '.join(item['initial']), '| milestone checkpoints',
                  ', '.join(f'{arm}={len(rows)}' for arm,rows in item['milestones'].items()))
            for error in item['errors']:
                print(' ',error)
    print(f"RESULT {verification['status']} ({counts['matched']}/{counts['checked']} main-text numbers matched)")
    return 0 if passed else 1


if __name__=='__main__':
    sys.exit(main())
