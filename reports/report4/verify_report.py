"""Check printed values against committed measurements and rebuild the PDF in isolation."""
import json
import hashlib
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from decimal import Decimal
from pathlib import Path

from report_data import (
    ABLATION, GATE, HERE, INIT, K4, LR, M4, MODELS, N1, PROP, ROOT,
    TWIN, TWIN2, USED, WIDE, WIDTH, fold_pairs, groups, image_scores,
    ladder, matches, rate_grid, read as data, sha, tuned_ratios,
)

SH = 'docs/report4/sharing-equivariance/'
SH_LATE = 'docs/report4/sharing-late/'
EC = 'docs/report4/equal-compute/results.json'
LATE = 'docs/report4/late-checkpoints/'
LATE_MODELS = ('state_midpoint4', 'free_isru', 'swiglu64')
SHARED = 'state_midpoint4'
RING = 'gmm_ring8_2d'
PROD = 'rotated_product_bimodal_16d'
NAMES = dict(Stage='Independent stages', Stage0='Zero-sum stages', FreeISRU='Free ISRU', SwiGLU='SwiGLU')
EXAMPLES = 'docs/report4/report4-figures/'
BRIEF = 'handoffs/20261205-report4-requirements/BRIEF.md'
REFERENCES = dict(arora='1802.06509', guo='1811.10495', ding='2101.03697',
                  zhang='2411.09339', xu='2505.21847', ott='2007.15386',
                  behrmann='1811.00995', rousseau='1805.09585', shazeer='2002.05202')
WORDS = dict(zero=0, one=1, two=2, twice=2, three=3, four=4, five=5, six=6, seven=7, eight=8)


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


def csv_metric(model, step, key, law='Ring8'):
    return field(SH+'results.csv', None, key, law=law, model=model, step=step)


def ec(model, dataset, key='pooled_sw2'):
    return field(EC, 'rows', key, dataset=dataset, family=model)


def printed_value(text):
    token = text.lower().replace(',', '').removesuffix(r'\%')
    if token in WORDS:
        return Decimal(WORDS[token])
    token = re.sub(r'\\times10\^\{(-?\d+)\}', r'e\1', token)
    power = re.fullmatch(r'10\^\{(-?\d+)\}', token)
    if power:
        return Decimal(10) ** int(power[1])
    return Decimal(token[:-1])*1000 if token.endswith('k') else Decimal(token)


def joint(ref, *others):
    """A single printed number about multiple settings must hold for every setting."""
    return dict(ref, also_check=list(others))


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


def equal_at_precision(token, value):
    target = printed_value(token)
    actual = Decimal(str(value))
    return actual.is_finite() and actual.quantize(Decimal(1).scaleb(target.as_tuple().exponent)) == target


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
        joint_verdict = mass if mass==placement else f'W: {mass}; G: open' if placement == 'not covered' else f'W: {mass}; G: {placement}'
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


def table_rows(text):
    groups = re.findall(r'\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}',text,re.S)
    return [[[s.strip() for s in line.strip()[:-2].split('&')]
             for line in group.splitlines() if line.strip().endswith(r'\\')] for group in groups]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def receipt_scores():
    """Independent of the plotting CSVs. Prefer per-checkpoint FID receipts."""
    receipts = {}
    for directory, arms in [
        (ABLATION, {"R1": "linear_shell", "R4": "swiglu_narrow"}),
        (WIDTH, {"W1": "shared_flow", "W2": "lowrank_flow", "W3": "diag_flow"}),
        (TWIN, {"T": "diag_linear"}), (N1, {"N1": "mlp"}),
        (INIT, {"N1i": "mlp_init", "N1i-2x": "mlp_init_2x", "N1i-4x": "mlp_init_4x", "N2": "swiglu_linear"}),
        (LR, {"S4": "swiglu_4x", "R1-4x": "linear_shell_4x"}), (K4, {"K1-4x": "isru_d_4x"})]:
        arms_data = data(directory + "results.json")["arms"]
        for name, arm in arms.items():
            receipts[name] = {int(e): r["fid"] for e, r in arms_data[arm]["fid"].items()}
    for name, subkey in [("native", "swiglu"), ("M4", "midpoint4")]:
        receipts[name] = {r["epoch"]: r["results"][subkey]["fid"] for r in data(M4) if r["results"][subkey]}
    late = data(WIDE + "continuation-160/matched-FID.csv")
    early = data(WIDE + "FID-curve.csv")
    for name in ["K1", "K8"]:
        receipts[name] = {int(r["epoch"]): float(r["FID50k"]) for r in early if "K" + r["order"] == name}
        receipts[name].update({int(r["epoch"]): float(r[name]) for r in late})
    receipts["G2"] = {int(e): r["fid"] for e, r in data(GATE + "results-g2.json")["fid"].items()}
    for name, history in [("Gexp", data(GATE + "screen.json")["arms"]["swiglu_exp"]["fid"]),
                          ("T2", data(TWIN2 + "screen.json")["fid"])]:
        receipts[name] = {int(e): r["receipt"]["fid"] for e, r in history.items()}
    scores = image_scores()
    for e, row in scores.items():
        for name, score in row.items():
            require(score == receipts[name][e], f"Image FID sources disagree: {name} {e}")
    require(set(receipts) == set(scores[100]) == set(MODELS), "Epoch-100 arm inventory")
    require({m for m in receipts if 160 in receipts[m]} == set(scores[160]), "Epoch-160 arm inventory")
    return receipts


def main_values():
    """Return values, their source paths and how each was derived at full precision."""
    values = {}

    def add(path, method, numbers):
        for key, number in numbers.items():
            require(key not in values, f"Duplicate claim {key}")
            values[key] = dict(value=number, sources=path if isinstance(path, list) else [path], method=method)

    recipe_path = WIDE + "configuration.json"
    recipe = data(recipe_path)["common"]
    require(recipe["dataset"] == "celeba" and recipe["sampling_method"] == "heun", "Image recipe")
    require(recipe["num_sampling_steps"] == data(M4)[-1]["outer_steps"]
            and recipe["ema_decay1"] == data(M4)[-1]["ema"]
            and recipe["batch_size"] == data(M4)[-1]["results"]["midpoint4"]["batch"], "FID recipe binding")
    add(recipe_path, "CelebA base recipe and Heun sampler", {
        "jit-patch": int(recipe["model"].removeprefix("JiT-B/")), "image-size": recipe["img_size"],
        "batch": recipe["batch_size"], "weight-decay": recipe["weight_decay"], "ema-decay": recipe["ema_decay1"],
        "heun-steps": recipe["num_sampling_steps"], "fid-interval": recipe["eval_freq"], "model-seed": recipe["seed"],
    })
    review_path = "handoffs/20261202-odeprop-proofcheck/REVIEW.md"
    review = (ROOT / review_path).read_text()
    reviewers = set(re.findall(r"Reviewer: ([^ (]+) \(Orca", review))
    require(reviewers == {"Antigravity"} and "one independent reviewer" in review, "Proof review attribution")
    add(review_path, "Distinct independent reviewers named by the proof-check coordinator",
        {"proof-reviewers": len(reviewers)})

    fid = receipt_scores()
    image_sources = {"native": M4, "M4": M4, "K8": WIDE + "continuation-160/matched-FID.csv",
                     "K1": WIDE + "continuation-160/matched-FID.csv", "G2": GATE + "results-g2.json", "T": TWIN + "results.json"}
    for directory, arms in [(N1, ["N1"]), (INIT, ["N1i", "N1i-4x"]), (ABLATION, ["R1", "R4"]),
                            (WIDTH, ["W1", "W2", "W3"]), (K4, ["K1-4x"]), (LR, ["R1-4x"])]:
        image_sources.update(dict.fromkeys(arms, directory + "results.json"))
    for name, history in fid.items():
        if 160 in history:
            add(image_sources[name], f"{name}, measured FID50k", {f"{name}-160": history[160]})
        if name in ["native", "N1", "N1i", "K1-4x"]:
            add(image_sources[name], f"{name}, measured FID50k", {f"{name}-100": history[100]})
    for key, a, b, e, paths in [
        ("base-linear-gain", "N1", "R1", 160, [N1, ABLATION]),
        ("gain", "R1", "N1i-4x", 160, [ABLATION, INIT]),
        ("linear-gain-late", "N1i-4x", "R1-4x", 160, [INIT, LR]),
        ("linear-native-late", "R1-4x", "native", 160, [LR, WIDE]),
        ("linear-gap", "R1-4x", "N1i-4x", 100, [LR, INIT]),
        ("gate-gap", "S4", "native", 100, [LR, WIDE]),
        ("screen-gain", "N1i-4x", "K1-4x", 100, [INIT, K4]),
        ("posthoc-gain", "R1-4x", "K1-4x", 100, [LR, K4]),
        ("twin-gap", "T", "native", 160, [TWIN, WIDE])]:
        add([p + "results.json" if p != WIDE else M4 for p in paths],
            f"{a} minus {b} at {e}", {key: fid[a][e] - fid[b][e]})
    plan = data(K4 + "results.json")["decision"]
    add(K4 + "results.json", "Registered decision fields",
        dict(zip(["ep120", "ep140", "final"], plan["judged_epochs"])) |
        {"screen": plan["screen_epoch"], "margin": plan["margin"]})
    require(min(fid, key=lambda m: fid[m][100]) == "K1-4x", "Lowest FID at screen")
    base_rate = {m for m in fid if 160 in fid[m]} - {"K1-4x", "R1-4x", "N1i-4x"}
    require(min(base_rate, key=lambda m: fid[m][160]) == "native", "Lowest base-rate FID at 160")
    require(0 < values["screen-gain"]["value"] < plan["margin"] and plan["K1-4x"]["screen_at_100"] == "stop",
            "Registered K1-4x stopping rule")
    require(all(data(LR + "results.json")["decision"][m]["screen_at_100"] == "stop" for m in ["S4", "R1-4x"])
            and max(fid["R1-4x"]) == max(fid["K1-4x"]) == 160, "Continued after failed screens")
    stopped = {m for m in fid if max(fid[m]) == 100}
    require(stopped == {"N1i", "N1i-2x", "N2", "S4", "T2", "Gexp"}, "Unmeasured epoch-160 arms")
    add(sorted({INIT + "results.json", LR + "results.json", GATE + "screen.json", TWIN2 + "screen.json"}),
        "Count of arms with a screen FID and no later FID", {"stopped-arms": len(stopped)})
    addendum = data(K4 + "results.json")["addendum10"]
    require(addendum == data(LR + "results.json")["addendum10"], "Joint evidence differs across studies")
    joined = [K4 + "results.json", LR + "results.json"]
    comparisons = [("K1-4x", "R1-4x", None), ("K1-4x", "N1i-4x", "K1-4x"),
                   ("K1-4x", "native", None), ("R1-4x", "N1i-4x", "R1-4x"), ("R1-4x", "native", None)]
    for a, b, winner in comparisons:
        delta = {e: fid[a][e] - fid[b][e] for e in (100, *plan["judged_epochs"])}
        record = addendum["contrasts"][a + " - " + b]
        require(record["delta"] == {str(e): d for e, d in delta.items()}, f"Addendum 10 gaps: {a} vs {b}")
        late = [delta[e] for e in plan["judged_epochs"]]
        if winner:
            require(all(d < 0 for d in late) and late[-1] <= -plan["margin"] and record["better"] == winner
                    and record["verdict"] == "difference", f"Registered difference: {a} vs {b}")
        else:
            require(all(abs(d) < plan["margin"] for d in late) and record["better"] is None
                    and record["verdict"] == "negligible", f"Registered negligible contrast: {a} vs {b}")
        if b != "native":
            epochs = (80, 100, *plan["judged_epochs"]) if b == "R1-4x" else plan["judged_epochs"]
            add([image_sources[a], image_sources[b]], f"Independent milestone FIDs, {a} minus {b}",
                {f"{a}-minus-{b}-{e}": fid[a][e] - fid[b][e] for e in epochs})
    allocated = 0
    for directory, arm, expected_ids in [(K4, "isru_d_4x", [25683200, 25683203, 25683205, 25683207, 25683209, 25683211]),
                                         (LR, "linear_shell_4x", [25683282, 25683283, 25683286, 25683288, 25683290, 25683294])]:
        entry = data(directory + "results.json")["arms"][arm]
        jobs = [j for j in entry["jobs"] if j["target"] > 100]
        require([int(j["job_id"]) for j in jobs] == expected_ids, "Registered continuation jobs")
        csv_table = {int(r["epoch"]): r for r in data(directory + "results.csv")}
        for j in jobs:
            epoch, phase = j["target"], j["phase"]
            row = csv_table[epoch]
            require((j["state"], j["exit"], j["partition"]) == ("COMPLETED", "0:0", "a100_tandon") and
                    row[phase + "_job_id"] == j["job_id"] and row[phase + "_gpu_type"] == j["gpu_type"] == "A100"
                    and float(row[phase + "_gpu_hours"]) == j["gpu_hours"] == j["elapsed_seconds"] / 3600,
                    "Continuation job accounting")
            if phase == "fid":
                receipt = entry["fid"][str(epoch)]
                require("A100" in receipt["gpu"] and receipt["job_id"] == j["job_id"], "Late evaluator hardware")
            allocated += j["elapsed_seconds"]
        require("H100" in entry["fid"]["100"]["gpu"], "Screen evaluator hardware")
    require(addendum["budget"]["gpu_hours"] == allocated / 3600, "Joint allocation")
    add(joined, "Sum of elapsed seconds from twelve single-GPU training and FID allocations, in hours",
        {"continuation-hours": allocated / 3600})
    plan_path = "refine-logs/EXPERIMENT_PLAN.md"
    amendment = (ROOT / plan_path).read_text().split("**Budget amendment, 5 December", 1)[1].split("**Outcome", 1)[0]
    original = float(re.search(r"above the cap of ([\d.]+)\.", amendment)[1])
    amended = float(re.search(r"cap is raised to ([\d.]+) GPU-h", amendment)[1])
    require("before the coordinator read any FID after epoch 100" in amendment and
            (original, amended) == (addendum["budget"]["original_cap_gpu_hours"], addendum["budget"]["amended_cap_gpu_hours"]),
            "Budget amendment and timing")
    add(plan_path, "Original and amended continuation caps in the dated budget amendment",
        {"cap-original": original, "cap-amended": amended})
    margin = plan["margin"]
    for a, b in [("R1", "K1"), ("T", "W3")]:
        require(all(abs(fid[a][e] - fid[b][e]) < margin for e in plan["judged_epochs"]), f"{a} - {b} negligible")
    require(all(fid["T"][e] > fid["native"][e] for e in plan["judged_epochs"]) and
            fid["T"][160] - fid["native"][160] >= margin, "T - native is a registered difference")
    twin_rule = (ROOT / "refine-logs/EXPERIMENT_PLAN.md").read_text()
    twin_screen = re.search(r"Let J₈₀ and J₁₀₀ be T − W3 at epochs (\d+) and (\d+)", twin_rule)
    require("Registered before any FID after epoch 100 exists" in twin_rule and max(fid["T"]) == 160
            and all(abs(fid["T"][int(e)] - fid["W3"][int(e)]) < margin for e in twin_screen.groups()),
            "T stopped at its screen and continued under Addendum 3")
    add("refine-logs/EXPERIMENT_PLAN.md", "First epoch of the T and N1i-2x screens", {"ep80": int(twin_screen[1])})
    g2_screen = data(GATE + "screen.json")["arms"]["swiglu_ode2"]
    g2_record = data(GATE + "results-g2.json")
    require(g2_screen["screen"] == "stop" and "continued to 160" in g2_screen["action"]
            and "before any later FID" in g2_record["note"] and max(fid["G2"]) == 160, "G2 screen exception")
    add([GATE + "screen.json", GATE + "results-g2.json", M4], "Shortfall against the G2 minus native FID ceiling",
        {"g2-miss": fid["G2"][100] - fid["native"][100] + g2_record["decision"]["margin"]})
    init = data(INIT + "results.json")
    require(init["decision"]["N1i-2x"]["screen_at_100"] == "stop" and max(fid["N1i-2x"]) == 100,
            "N1i-2x stopped at its screen")
    add([INIT + "results.json", ABLATION + "results.json"], "Worse of the two required N1i-2x gaps minus its ceiling",
        {"n1i2-miss": max(fid["N1i-2x"][e] - fid["R1"][e] for e in [80, 100]) - init["decision"]["margin"]})
    add([K4 + "results.json", INIT + "results.json"], "K1-4x required improvement minus observed improvement",
        {"k14-miss": margin - (fid["N1i-4x"][100] - fid["K1-4x"][100])})
    fast_params = data(K4 + "results.json")["arms"]["isru_d_4x"]["params"]
    plain_params = init["arms"]["mlp_init_4x"]["params"]
    require(plain_params == data(N1 + "results.json")["arms"]["mlp"]["params"], "N1 and N1i-4x parameter counts")
    # The grouped caption is approximate. W1 and W2 vary slightly from the dense parameter count.
    parameter_sources = [K4 + "results.json", ABLATION + "regression-wide.json", ABLATION + "results.json",
                         WIDTH + "results.json", GATE + "cpu.json", TWIN + "results.json",
                         "docs/report4/celeba128-midpoint/README.md"]
    counts = [m["parameters"] for m in data(parameter_sources[1])["models"].values()]
    counts.extend(m["params"] for m in data(WIDTH + "results.json")["arms"].values())
    counts.extend([data(ABLATION + "results.json")["arms"]["linear_shell"]["params"],
                   data(GATE + "cpu.json")["arms"]["swiglu_ode2"]["params"],
                   data(TWIN + "results.json")["arms"]["diag_linear"]["params"]])
    midpoint_summary = (ROOT / parameter_sources[-1]).read_text()
    counts.append(float(re.search(r"The midpoint has ([\d.]+)M parameters", midpoint_summary)[1]) * 1e6)
    require(all(abs(count / 1e6 - fast_params / 1e6) < 0.1 for count in counts), "Approximate parameter band in Table 1")
    add(parameter_sources, "K1-4x inference parameters in millions; all grouped models within one displayed tenth",
        {"params-common": fast_params / 1e6})
    blocks = matches(data(PROP + "function.csv"), experiment="E1", model="R1", metric="parameters")
    train_block, = matches(blocks, form="original")
    inference_block, = matches(blocks, form="collapsed")
    saved = int(train_block["n"]) * (int(train_block["value"]) - int(inference_block["value"]))
    for directory, arm in [(ABLATION, "linear_shell"), (LR, "linear_shell_4x")]:
        require(data(directory + "results.json")["arms"][arm]["params"] - saved == plain_params,
                "Collapsed inference parameter count for " + arm)
    add([INIT + "results.json", N1 + "results.json", LR + "results.json", ABLATION + "results.json", PROP + "function.csv"],
        "Plain MLP count, also recomputed by subtracting the E1 per-block savings from both linear models",
        {"params-mlp": plain_params / 1e6})
    add(ABLATION + "results.json", "R4 total parameter count in millions",
        {"params-narrow": data(ABLATION + "results.json")["arms"]["swiglu_narrow"]["params"] / 1e6})
    replay_paths = [ABLATION + "E0.json", WIDTH + "E0.json"]
    replays = [data(path)["arms"]["isru_d"] for path in replay_paths]
    require(replays[0]["checkpoint_sha256"] == replays[1]["checkpoint_sha256"] and replays[0]["gpu"] != replays[1]["gpu"],
            "Evaluator spread is measured on the same K1 checkpoint across GPU types")
    add(replay_paths, "Absolute FID50k spread in the same-checkpoint E0 evaluations",
        {"gpu-spread": abs(replays[0]["fid"] - replays[1]["fid"])})
    base_decision = data(N1 + "results.json")["decision"]
    contrast = base_decision["N1"]["D"]
    require(contrast["contrast"] == "N1 - R1" and contrast["verdict"] == "difference"
            and contrast["sign_at_160"] == "positive" and base_decision["judged_epochs"] == plan["judged_epochs"]
            and all(contrast["delta"][str(e)] == fid["N1"][e] - fid["R1"][e] for e in plan["judged_epochs"]),
            "Registered base-rate N1/R1 verdict does not match the independent FIDs")
    for a, b in [("N1", "R1"), ("R1", "N1i-4x")]:
        require(all(fid[a][e] > fid[b][e] for e in plan["judged_epochs"]) and
                fid[a][160] - fid[b][160] >= plan["margin"], "Registered difference " + a + " / " + b)
    directories = [INIT, LR, K4]
    add([p + "results.json" for p in directories], "Arms screened in the three learning-rate studies",
        {"arms": sum(len(data(p + "results.json")["arms"]) for p in directories)})
    paired = data(INIT + "cpu.json")
    require(paired["pairing"]["versus_r1"]["torch.float32"]["init_velocity_relative_inf"] == 0,
            "N1i initial velocity pairing")
    rate_groups = paired["arms"]["mlp_init_4x"]["groups"]
    add(INIT + "cpu.json", "Optimizer groups after warmup",
        {"scale": max(g["scale"] for g in rate_groups), "base-rate": min(g["lr"] for g in rate_groups)})
    rate_factors = sorted({g["scale"] for arm in ["mlp_init", "mlp_init_2x", "mlp_init_4x"]
                           for g in paired["arms"][arm]["groups"]})
    require(len(rate_factors) == 3 and rate_factors[-1] == values["scale"]["value"], "Tested FFN rate factors")
    add(INIT + "cpu.json", "Distinct optimizer-group scales for the image MLP rate controls",
        {"rate-one": rate_factors[0], "rate-two": rate_factors[1]})
    training_seed_sources = [PROP + "ladder.json", PROP + "lrgrid-extended.json", EC,
                             WIDE + "launch.json", N1 + "cpu.json", SH + "results.json"]
    seeds = {data(p)["seed"] for p in training_seed_sources[:4]}
    seeds.update([data(N1 + "cpu.json")["arms"]["mlp"]["seed"], data(SH + "results.json")["grid"]["seed"]])
    # The image run directory records the training seed, independent of the FID noise seed.
    for directory in [ABLATION, WIDTH, TWIN, N1, INIT, LR, K4]:
        path = directory + "results.json"
        training_seed_sources.append(path)
        for r in data(path)["arms"].values():
            seeds.add(int(re.search(r"-s(\d+)(?:-|$)", r["run"])[1]))
    require(seeds == {0}, "Training seed binding")
    add(training_seed_sources, "Distinct training seeds in the image and synthetic protocols", {"seed-count": len(seeds)})
    add(M4, "Recorded image count and midpoint depth",
        {"fid-count": data(M4)[-1]["num_images"], "midpoint": data(M4)[-1]["results"]["midpoint4"]["internal_steps"]})
    gate_name = data(GATE + "results-g2.json")["arm"]
    add(GATE + "results-g2.json", "Euler depth in integrated-gate arm identifier", {"gate-steps": int(gate_name.removeprefix("swiglu_ode"))})

    sh = data(SH + "results.csv")
    counts = groups([r for r in sh if r["law"] == "Ring8" and r["model"] in [SHARED, "stage_operator_midpoint4"]
                     and 5000 <= int(r["step"]) <= 20000 and int(r["step"]) % 1000 == 0], "step")
    def asym(rows, model):
        row, = matches(rows, model=model)
        return float(row["model_asymmetry"])
    add(SH + "results.csv", "Paired asymmetry for independent and shared stages at registered checkpoints",
        {"lower": sum(asym(rows, SHARED) < asym(rows, "stage_operator_midpoint4") for rows in counts.values()),
         "checkpoints": len(counts)})
    sharing_protocol = SH + "protocol.md"
    lower_rule = re.search(r"Supported against c: Shared is lower at ≥ (\d+) of the (\d+) checkpoints",
                           (ROOT / sharing_protocol).read_text())
    require(lower_rule and int(lower_rule[2]) == len(counts), "Registered sharing denominator")
    stage = data(SH + "decision.json")["decision"]["Stage"]
    require(values["lower"]["value"] < int(lower_rule[1]) and stage["q1"]["verdict"] == "mixed"
            and all("not supported" in stage[k] for k in ["combined_mass", "combined_placement"]),
            "Registered sharing verdict")
    add([sharing_protocol, SH + "results.csv"], "Minimum checkpoint count in the registered Q1 rule",
        {"sharing-threshold": int(lower_rule[1])})
    ring = data(SH + "results.json")["inputs"]["laws"]["Ring8"]["distribution"]
    means = ring["distribution"]["means"]
    require(ring["family"] == "gaussian_mixture" and all(len(m) == ring["dim"] for m in means), "Ring8 Gaussian law")
    add(SH + "results.json", "Coordinates per Gaussian center and number of Gaussian components",
        {"ring-dim": ring["dim"], "ring-modes": len(means)})
    ring_control, = matches(data(EC)["rows"], dataset=RING, optimizer="muon")
    width = int(ring_control["family"].removeprefix("swiglu"))
    require(f"width-{width}, depth-" in (ROOT / sharing_protocol).read_text(), "Width of the Ring8 velocity models")
    add([EC, sharing_protocol], "Ring8 control width and the shared width in the sharing protocol", {"syn-width": width})
    func_path = PROP + "function.csv"
    func = data(func_path)
    def field_value(**where):
        row, = matches(func, **where)
        return float(row["value"])
    for name, key in [("original", "original-params"), ("collapsed", "collapsed-params")]:
        add(func_path, "R1 E1 FFN parameters per block, " + name,
            {key: field_value(experiment="E1", model="R1", metric="parameters", form=name)})
    maximum, = matches(func, experiment="E1", model="R1", metric="max_relative_velocity", precision="fp32")
    add(func_path, "sqrt(diff_sq / base_sq) at the largest relative velocity change",
        {"max-velocity": math.sqrt(float(maximum["diff_sq"]) / float(maximum["base_sq"]))})
    for arm, experiment, key in [("R1", "E1", "collapse-delta"), ("K1", "E2", "K1-fit"), ("M4", "E2", "M4-fit")]:
        f = {r["form"]: float(r["value"]) for r in matches(func, model=arm, experiment=experiment, metric="FID10k")}
        add(func_path, f"{experiment} {arm}, replacement minus original FID10k", {key: f["replacement"] - f["original"]})
    for arm in ["native", "M4"]:
        blocks = matches(func, experiment="E6", model=arm, metric="FID10k")
        add(func_path, f"{arm}, sample standard deviation across disjoint FID10k blocks",
            {"noise-" + arm: statistics.stdev(float(r["value"]) for r in blocks)})
        intervals = sorted((int(r["first"]), int(r["stop"])) for r in blocks)
        require(intervals[0][0] == 0 and intervals[-1][1] == values["fid-count"]["value"]
                and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])), "Contiguous E6 sampling blocks")
    native_blocks = matches(func, experiment="E6", model="native", metric="FID10k")
    require(len(blocks) == len(native_blocks), "E6 block counts")
    add(func_path, "Count of disjoint E6 FID10k blocks for each model", {"noise-blocks": len(blocks)})
    execution = PROP + "function-execution.md"
    require("five blocks of a single noise stream" in (ROOT / execution).read_text(), "E6 noise stream provenance")
    add([func_path, execution], "Count of continuous index ranges covering the E6 noise stream for each model",
        {"noise-streams": sum(int(r["first"]) == 0 for r in blocks)})
    add(func_path, "Sample size of a disjoint E6 block", {"fid-mini": int(blocks[0]["n"])})

    geo_path = PROP + "geometry.csv"
    geo = data(geo_path)
    flow_rows = matches(geo, experiment="E3", scope="flow")
    for (model, epoch), rows in groups(flow_rows, "model", "epoch").items():
        count = sum(int(r["negative_step_tokens"]) > 0 for r in rows)
        e = int(epoch)
        if model in ["M4", "W1"] or model == "K1" and e < 100:
            require(count == 0, f"Unexpected fold for {model} at {e}")
        elif model == "K1":
            add(geo_path, f"Count K1 maps with any negative step, epoch {e}", {"fold" + epoch: count})
        elif model == "W2" and e == 160:
            add(geo_path, "W2 epoch-160 maps with a negative step determinant", {"w2-folds": count})
    w1 = groups(matches(flow_rows, model="W1", epoch="160"), "block")
    maps_per_block, = {len(rows) for rows in w1.values()}
    require(len(w1) == data(WIDTH + "cpu.json")["arms"]["shared_flow"]["snapshot_tensors"],
            "Single W1 operator for each block")
    add([geo_path, WIDTH + "cpu.json"], "Distinct hidden maps in each block sharing a W1 operator",
        {"w1-maps": maps_per_block})
    w2run = data(WIDTH + "results.json")["arms"]["lowrank_flow"]["run"]
    add(WIDTH + "results.json", "Low-rank operator rank in the W2 run record",
        {"w2-rank": int(re.search(r"-r(\d+)-s", w2run)[1])})
    derivations = PROP + "derivations.md"
    bound = re.search(r"Corollary \(sufficient step size\).*?`h‖P‖ < (\d+)`", (ROOT / derivations).read_text())
    require(bound, "P3 sufficient step-size condition")
    add(derivations, "Sufficient strict upper bound in the residual-map invertibility corollary",
        {"invertibility-bound": int(bound[1])})
    unit = re.search(r"κ can be below (\d+)", (ROOT / derivations).read_text())
    add(derivations, "Comparison with the unit gain of a direct sign step in P9", {"kappa-unit": int(unit[1])})
    definitions = (ROOT / derivations).read_text()
    entry_norm = re.search(r"‖·‖(.)` is the sum of absolute entries", definitions)[1]
    norm_path = PROP + "ladder-execution.md"
    spectral_norm = re.search(r"Max ‖P‖(.)", (ROOT / norm_path).read_text())[1]
    add(derivations, "Entrywise norm subscript in the P9 definition", {"entry-norm": unicodedata.digit(entry_norm)})
    add([derivations, norm_path], "Spectral norm subscript in the solver diagnostics",
        {"spectral-norm": unicodedata.digit(spectral_norm)})
    pair_path = PROP + "geometry-k14x.json"
    checkpoints = groups(data(pair_path)["checkpoints"], "model")
    require(set(checkpoints) == {("K1",), ("K1-4x",)}, "E3b model pair")
    compared_runs = [{str(Path(r["path"]).parent) for r in checkpoints[(m,)]} for m in ["K1", "K1-4x"]]
    require(all(len(runs) == 1 for runs in compared_runs), "Each E3b arm must have a single trajectory")
    add(pair_path, "Number of run-directory pairs in the paired K1 and K1-4x fold study",
        {"fold-pairs": len(compared_runs[0]) * len(compared_runs[1])})
    fast = fold_pairs()[100]["k14x"]
    for (model,), rows in groups(matches(flow_rows, epoch="100"), "model").items():
        require(sum(int(r["negative_step_tokens"]) > 0 for r in rows) < fast["flows"],
                f"Epoch-100 K1-4x fold count relative to {model}")
    add(PROP + "geometry-k14x.csv", "Epoch 100 per-flow counts and token totals for K1-4x",
        {"fast-flows": fast["flows"], "flows": fast["total"], "fast-tokens": fast["folded"], "tokens": fast["tokens"]})
    for r in matches(geo, experiment="E4", scope="fid", intervention="remove"):
        require(float(r["fid10k"]) - float(r["original_fid10k"]) <= plan["margin"], "E4 FID ceiling")
        add(geo_path, "E4 removal of diag(P) minus original FID10k",
            {"volume-" + r["model"]: float(r["fid10k"]) - float(r["original_fid10k"])})
    orders = groups(matches(geo, experiment="E5", scope="order"), "method", "model", "epoch")
    med_orders = {k: statistics.median(float(r["fitted_order"]) for r in rows) for k, rows in orders.items()}
    for method, key in [("euler", "euler-order"), ("midpoint", "mid-order"), ("rk4", "rk-order")]:
        observed = [v for (m, _, _), v in med_orders.items() if m == method]
        (integer,) = {round(v) for v in observed}
        add(geo_path, "Nearest integer to each per-model, per-epoch median for " + method, {key: integer})
    worst_error = max(abs(v - round(v)) for v in med_orders.values())
    # This is a registered upper bound, not a measured error. Check both sources.
    protocol_path = PROP + "protocol.md"
    protocol = (ROOT / protocol_path).read_text()
    tolerance = float(re.search(r"median fitted orders are within ([\d.]+) of", protocol)[1])
    require(worst_error <= tolerance, "E5 observed order outside tolerance")
    add([geo_path, protocol_path], f"Upper bound on measured maximum order error {worst_error}", {"order-tolerance": tolerance})

    for method, order_key, key in [("midpoint", "mid-order", "out-mid"), ("rk4", "rk-order", "out-rk")]:
        rows = orders[method, "M4", "160"]
        require(len(rows) == fast["total"], "E5 flow denominator")
        add([geo_path, protocol_path], f"M4 epoch-160 {method} flows outside the registered order tolerance",
            {key: sum(abs(float(r["fitted_order"]) - values[order_key]["value"]) > tolerance for r in rows)})
    sweep = ladder()
    within = int(re.search(r"median SW2 at N = 32 is within (\d+)%", protocol)[1])
    worse = int(re.search(r"SW2 at N = 32 is at least (\d+)% worse", protocol)[1])
    add(protocol_path, "Registered S1 tolerances for solver consistency and worsening",
        {"ladder-within": within, "ladder-worse": worse})
    preds = []
    for (task, train, n), (native, folds) in sweep.items():
        if n != int(train[-1]) or train == "midpoint2":
            continue
        ratio = sweep[task, train, 32][0] / native
        refined_folds = sweep[task, train, 32][1]
        preds.append(100 * (ratio - 1) > worse if n == 1 else 100 * abs(ratio - 1) <= within and refined_folds == folds == 0)
    require(all(preds), "S1 prediction failed")
    depths = {r["train"]: int(r["inference_n"]) for r in data(PROP + "ladder.csv") if r["native"] == "True"}
    add(PROP + "ladder.csv", "Native depths and predictions satisfied at the refined depth",
        {"euler": depths["euler1"], "mid-two": depths["midpoint2"], "mid-eight": depths["midpoint8"], "predictions": sum(preds)})
    most_steps = max(n for _, _, n in sweep)
    add(PROP + "ladder.csv", "Ring8 Euler SW2 medians at native and maximum inference depth",
        {"refined": most_steps, "ring-euler-native": sweep["Ring8", "euler1", depths["euler1"]][0],
         "ring-euler-fine": sweep["Ring8", "euler1", most_steps][0]})
    updates = data(PROP + "ladder.json")["updates"]
    add(PROP + "ladder.json", "Checkpoints contributing to each S1 median", dict(zip(
        ["ladder-first", "ladder-middle", "ladder-last"], updates, strict=True)))
    grid = rate_grid()
    ratios = tuned_ratios(grid)
    cutoffs = re.search(r"O ≤ ([\d.]+) C.*?O > ([\d.]+) C", protocol)
    add(protocol_path, "Registered S2/S2b ODE-to-ordinary ratio thresholds",
        {"grid-low": float(cutoffs[1]), "grid-high": float(cutoffs[2])})
    for task, key in [("Ring8", "shell-ring"), ("Product16", "shell-product")]:
        add(PROP + "lrgrid-extended.csv", f"Base-rate S-R1/S-N1 confirmation median SW2 on {task}",
            {key: grid[task, "S-R1", 1]["confirmation"] / grid[task, "S-N1", 1]["confirmation"]})
    ring_swiglu = {f: v["selection"] for (t, m, f), v in grid.items() if (t, m) == ("Ring8", "swiglu64")}
    require(min(ring_swiglu, key=ring_swiglu.get) == min(ring_swiglu), "Ring8 SwiGLU at the lower rate boundary")
    add(PROP + "lrgrid-extended.csv", "Select each rate by selection median; choose models with indicated stream; compare confirmation medians",
        {label + "-" + key: ratios[task, stream] for task, label in [("Ring8", "ring"), ("Product16", "product")]
         for stream, key in [("confirmation", "confirm"), ("selection", "select")]})

    step_path = PROP + "stepsize.csv"
    step = data(step_path)
    gaussian = {k: statistics.median(float(r["kappa"]) for r in rows) for k, rows in
                groups(matches(step, experiment="Gaussian"), "epoch", "block", "side").items()}
    observations = matches(step, experiment="E7a")
    measured = statistics.median((float(r["w_grad_l1"]) + float(r["p_grad_l1"])) / float(r["g_l1"])
                                 for r in observations)
    random = statistics.median(gaussian[r["epoch"], r["block"], r["side"]] for r in observations)
    pooled, = matches(data(PROP + "stepsize.json")["a"], epoch="pooled")
    require(math.isclose(measured, pooled["kappa"]) and math.isclose(random, pooled["kappa0"]),
            "E7a pooled measured and same-weight Gaussian medians")
    add(step_path, "Median sign-step loss-decrease ratio recomputed from per-observation gradient L1 sums",
        {"kappa-measured": measured})
    add(step_path, "Median of matching same-weight Gaussian medians over the E7a observations",
        {"kappa-gaussian": random})
    kappa_ratios = [float(r["kappa"]) / gaussian[r["epoch"], r["block"], r["side"]]
                    for r in matches(step, experiment="E7a")]
    add(step_path, "Median of measured kappa / same-weight median Gaussian kappa", {"kappa": statistics.median(kappa_ratios)})
    def norms(part, step_count):
        return {k: statistics.median(math.sqrt(float(r["delta_sq"]) / float(r["base_sq"])) for r in rows)
                for k, rows in groups(matches(step, experiment=part, step=str(step_count), time="pooled"), "epoch", "model").items()}
    c_steps = sorted({int(r["step"]) for r in matches(step, experiment="E7c")})
    probe = c_steps[1]
    paired_u = norms("E7c", probe)
    ratios, multipliers = [], []
    for e in sorted({e for e, _ in paired_u}):
        f, d1, d2, d4 = [paired_u[e, m] for m in ["F", "D1", "D2", "D4"]]
        require(d1 <= f <= d4 and d1 < d2 < d4, "Interpolation bracket")
        ratios.append(f / d1)
        low, high, factor = (d1, d2, 1) if f <= d2 else (d2, d4, 2)
        multipliers.append(factor * 2 ** (math.log(f / low) / math.log(high / low)))
    b = norms("E7b", probe)
    dense = [v / b[e, "native"] for (e, m), v in b.items() if m in ["K1", "M4", "R1", "K8", "W1"] and (e, "native") in b]
    diagonal = [v / b[e, "native"] for (e, m), v in b.items() if m in ["W3", "T"] and (e, "native") in b]
    require(max(abs(x - 1) for x in diagonal) < min(abs(x - 1) for x in dense), "Diagonal versus dense E7b updates")
    add(step_path, "Median blockwise relative-output change, paired ratios and log-log rate interpolation",
        {"probe-step": probe, "amp-low": min(ratios), "amp-high": max(ratios), "equivalent": statistics.median(multipliers),
         "restart": c_steps[-1], "dense-low": min(dense), "dense-high": max(dense)})
    multiplier = statistics.median(multipliers)
    factor = values["scale"]["value"]
    names = ["N1", "R1", "N1i-4x", "R1-4x"]
    require(1 < multiplier < factor < multiplier * factor and
            all([fid[m][e] for m in names] == sorted((fid[m][e] for m in names), reverse=True)
                for e in plan["judged_epochs"]), "Observed FID order and E7c effective-step order")
    for r in data(PROP + "stepsize.json")["c"]:
        loss = {m: v["before"] - v["after"] for m, v in r["held"].items()}
        require(loss["F"] < loss["D1"], f"Held-out loss after restart from {r['epoch']}")
    changes = [abs(v["after"] - v["before"]) for r in data(PROP + "stepsize.json")["c"] for v in r["held"].values()]
    add(PROP + "stepsize.json", "Nearest power of ten to the median absolute post-reset held-out loss change",
        {"reset-order": 10 ** round(math.log10(statistics.median(changes)))})
    add([PROP + "stepsize.json", K4 + "results.json"], "Rounded E7c multiplier and planned nominal rate times it",
        {"approx-step": round(values["equivalent"]["value"]), "effective-target": round(values["equivalent"]["value"] * values["scale"]["value"])})
    brief = (ROOT / BRIEF).read_text()
    for key, pattern in [("prior-report", r"Response to the comments on Report (\d+)"),
                         ("horizon", r"Hypothesis planned to test over the next (\w+) weeks")]:
        token = re.search(pattern, brief)[1]
        add(BRIEF, "Report metadata in the professor's brief", {key: int(printed_value(token))})
    sharing = data(SH + "results.csv")
    add(SH + "results.csv", "Final update in the rotation study", {"sharing-end": max(int(r["step"]) for r in sharing)})
    add(SH_LATE + "decision.json", "Prespecified follow-up updates", dict(zip(
        ["odd-first", "odd-middle", "odd-last"], data(SH_LATE + "decision.json")["decisive_steps"], strict=True)))
    equal = data(EC)
    add(EC, "Matched-compute sampler and pooled bank size",
        {"compute-samples": equal["banks"] * equal["samples_per_bank"], "compute-heun": equal["outer_heun_steps"], "compute-seed": equal["seed"]})
    ring = data(EXAMPLES + "ring-examples.json")
    add(EXAMPLES + "ring-examples.json", "Size of the plotted consecutive slice of bank zero",
        {"ring-cloud": ring["slice_stop"] - ring["slice_start"]})
    add(EXAMPLES + "celeba-examples.json", "Images per row of the matched-noise panel",
        {"face-count": data(EXAMPLES + "celeba-examples.json")["samples_per_model"]})
    literature = (ROOT / (PROP + "literature.md")).read_text().split("## Not verified")[0]
    for name, arxiv in REFERENCES.items():
        url = "https://arxiv.org/abs/" + arxiv
        line, = [line for line in literature.splitlines() if url in line]
        # Cite the publication/preprint year recorded first, before any venue note in parentheses.
        year = re.search(r"\b((?:19|20)\d{2})\b", line.split(url)[0])[1]
        add(PROP + "literature.md", url, {name + "-year": int(year)})
    return values


# The second argument remains ordinary printable LaTeX and is independently checked.
CLAIM = re.compile(r"\\ev\{([^{}]+)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
IDENTIFIERS = re.compile(r"\b(?:S2b?|E[1-7][abc]?|P[1-9]|S1|Ring8|Product16|CelebA128|float32|"
                         r"FID(?:10|50)k|SW2|N1i?-(?:2|4)x|[RK]1-4x|N1i?|S4|[GM]?[KMGRWT][1248]|T)\b")
NUMBER = re.compile(r"(?<![\w])(?:\d+(?:\.\d+)?k?|one|two|three|four|five|six|seven|eight|nine|ten|twice)\b", re.I)


def verify_text(values):
    manuscript = (HERE / "report4.tex").read_text().split(r"\end{center}", 1)[1]
    main, support = manuscript.split(r"\appendix")
    def expand(match):
        return (HERE / match[1]).read_text()
    main = re.sub(r"\\input\{([^}]+)\}", expand, main)
    support = re.sub(r"\\input\{([^}]+)\}", expand, support)
    entries = []
    supporting_entries = []
    score_keys = {k for k in values if re.fullmatch(r".+-(?:100|160)", k)}
    three_places = score_keys | set("gain linear-gap gate-gap screen-gain posthoc-gain margin collapse-delta "
                                    "K1-fit M4-fit noise-native noise-M4 ring-confirm ring-select product-confirm "
                                    "product-select kappa kappa-measured kappa-gaussian equivalent ring-euler-native "
                                    "ring-euler-fine shell-ring shell-product g2-miss n1i2-miss k14-miss amp-low "
                                    "amp-high volume-K1 volume-M4 twin-gap".split())
    three_places.update(k for k in values if "-minus-" in k)
    three_places.update({"base-linear-gain", "linear-gain-late", "linear-native-late", "continuation-hours"})
    for area, bucket in [(main, entries), (support, supporting_entries)]:
        for key, token in CLAIM.findall(area):
            require(key in values, f"Unknown numeric claim {key}")
            if key in {"jit-patch", "image-size", "batch", "ema-decay", "model-seed", "weight-decay", "heun-steps",
                       "fid-interval", "sharing-threshold", "proof-reviewers", "invertibility-bound", "fold-pairs"}:
                require(printed_value(token) == Decimal(str(values[key]["value"])), f"Exact protocol or count: {key}")
            if key in three_places:
                require(re.fullmatch(r"[+-]?\d+\.\d{3}", token), f"Print {key} to three decimals")
            require(equal_at_precision(token, values[key]["value"]), f"{key}: printed {token}, measured {values[key]['value']}")
            bucket.append({"claim": key, "printed": token})
    cited = set(re.findall(r"\\ref\{((?:tab|fig):[^}]+)\}", main + support))
    objects = re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", main + support)
    require(len(objects) == len(set(objects)) and cited == set(objects), "Uncited or unresolved table or figure")
    # A lost measurement must fail even if its entire sentence or caption was removed.
    main_keys = set("""K1-4x-160 R1-4x-160 approx-step base-linear-gain checkpoints collapse-delta
        collapsed-params effective-target ep120 ep140 equivalent fast-flows fid-count fid-interval fid-mini
        final flows fold-pairs fold160 gain gpu-spread horizon image-size jit-patch linear-gain-late lower
        margin max-velocity midpoint model-seed native-160 original-params prior-report product-confirm
        proof-reviewers refined ring-confirm ring-euler-fine ring-euler-native ring-modes ring-select scale
        screen seed-count sharing-end sharing-threshold stopped-arms twin-gap w2-folds gate-gap grid-high euler ladder-within grid-low""".split())
    support_keys = {k for k in values if "-minus-" in k or k.endswith("-year")}
    support_keys.update(f"{name}-160" for name in image_scores()[160])
    support_keys.update("base-rate ep120 ep140 face-count final heun-steps margin ring-cloud lower screen checkpoints w1-maps sharing-end invertibility-bound".split())
    for name, expected, group in (("main", main_keys, entries), ("appendix", support_keys, supporting_entries)):
        actual = {e["claim"] for e in group}
        require(actual == expected, f"Changed {name} claim inventory: {sorted(actual ^ expected)}")
    # Formula constants and subscripts are definitions in P1/P3/P8/P9. Metadata,
    # report/experiment/model names, labels and layout do not express measurements.
    for text, name in ((main, "main"), (support, "appendix")):
        # Printed table cells have their own source-level checks.
        scan = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", text, flags=re.S)
        scan = CLAIM.sub("", scan)
        scan = re.sub(r"\\(?:ref|label|vspace|texttt)\{[^{}]+\}", "", scan)
        scan = re.sub(r"\\includegraphics\[[^\]]*\]\{[^}]+\}|\\setlength\{[^}]+\}\{[^}]+\}", "", scan)
        scan = re.sub(r"\\href\{[^}]+\}", "", scan)
        scan = re.sub(r"p\{[.\d]+\\linewidth\}", "", scan)
        scan = scan.replace(r"q(u)=u/\sqrt{1+cu^2}", "").replace("time-one", "")
        formulae = {r"P_i=0", r"[0,1]", "-1"}
        scan = re.sub(r"\$([^$]*)\$", lambda m: "" if m[1] in formulae else m[0], scan)
        scan = IDENTIFIERS.sub("", scan)
        stray = NUMBER.findall(scan)
        require(not stray, f"Unbound {name} number(s): {stray}")
    require(not re.search(r"\\(?:begin\{(?:table|figure|tabularx?|longtable)\*?\}|includegraphics|caption)", main),
            "Table or figure in main text")
    experiments = main.split(r"\section{Experiments}", 1)[1].split(r"\section{Limitations}", 1)[0]
    blocks = experiments.split(r"\subsection{")[1:]
    require(len(blocks) == 4 and all(all(b.count(label) == 1 for label in
            (r"\textbf{Purpose.}", r"\textbf{What we did.}", r"\textbf{Observation.}"))
            and r"\ref{fig:" in b for b in blocks), "Every experiment needs purpose, method, observation and a figure")
    require(all(r"\ref{" + label + "}" in main for label in ("fig:rank", "fig:fold")),
            "Main text must cite the ranking and fold scan")
    for kind, obj in re.findall(r"\\begin\{(table|figure)\}(.*?)\\end\{\1\}", support, re.S):
        content = r"\end{tabular" if kind == "table" else r"\includegraphics"
        require(content in obj and obj.count(r"\caption{") == 1 and obj.rfind(content) < obj.index(r"\caption{"),
                f"Missing or misplaced {kind} caption")
        data_body, caption = obj.split(r"\caption{", 1)
        data_body = re.sub(r"\\(?:centering|small)\b|\[H\]", "", data_body).strip()
        data_pattern = (r"\\includegraphics\[[^\]]*\]\{[^{}]*\}" if kind == "figure"
                        else r"\\begin\{tabular\}.*\\end\{tabular\}")
        require(re.fullmatch(data_pattern, data_body, re.S), f"Extra text in {kind} outside its caption")
        require(re.fullmatch(r".*?\}\\label\{(?:fig|tab):[^}]+\}\s*", caption, re.S),
                f"Unexpected material after {kind} caption")
    before_refs, refs = support.split(r"\section{References}")
    plain = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", "", before_refs, flags=re.S)
    plain = re.sub(r"\\section\{[^{}]*\}|\\clearpage", "", plain)
    require(not plain.strip(), "Appendix material outside a data exhibit: " + plain.strip()[:100])
    reference_text = refs.strip().removesuffix(r"\end{document}").strip()
    require(reference_text == (HERE / "data/references.tex").read_text().strip(),
            "Unexpected material after the references heading")
    require(refs.count(r"\evidenceindex{") == 1 and r"\evidenceindex{" not in main + before_refs
            and r"\texttt{docs/report4/ode-properties/}" in refs, "Project evidence reference must appear once")
    return entries, supporting_entries


def verify_tables():
    """Check old registered decisions from individual rows; check new tables by cell."""
    expected = {"sharing-table.tex": [audit_sharing_table(), sharing_followup()[2]],
                "compute-table.tex": [audit_compute_table(), audit_late_table()]}
    receipt = receipt_scores()
    all_images = [["Model", "FFN", "Epoch 100", "Epoch 160"]]
    for model, description in MODELS.items():
        all_images.append([model, description, *[receipt[model].get(e, "---") for e in [100, 160]]])
    deltas = [["Arm", "Reference", "80", "100", "120", "140", "160"]]
    for arm, ref in [("N1", "R1"), ("N1i", "R1"), ("N1i-2x", "R1"), ("N1i-4x", "R1"),
                     ("S4", "native"), ("R1-4x", "N1i-4x"), ("N2", "native"), ("K1-4x", "N1i-4x"), ("K1-4x", "R1-4x")]:
        deltas.append([arm, ref, *[receipt[arm][e] - receipt[ref][e] if e in receipt[arm] and e in receipt[ref]
                                   else "---" for e in [80, 100, 120, 140, 160]]])
    expected["celeba-tables.tex"] = [all_images]
    expected["lr-table.tex"] = [deltas]

    folds = [["Model", "Epoch", "Folded maps", "Maps tested"]]
    geo = data(PROP + "geometry.csv")
    for name in ("K1", "M4", "W1", "W2"):
        summary, = matches(geo, experiment="E3", scope="model", model=name, epoch="160")
        inputs_per_map = data(PROP + "geometry.json")["sampling"]["tokens_per_flow"]
        tested, remainder = divmod(int(summary["n"]), inputs_per_map)
        require(not remainder, f"Unexpected fold scan sample count for {name}")
        folds.append([name, "160", summary["negative_step_flows"], str(tested)])
    fast, = matches(data(PROP + "geometry-k14x.csv"), scope="epoch", epoch="100")
    per_map = data(PROP + "geometry-k14x.json")["sampling"]["tokens_per_flow"]
    tested, remainder = divmod(int(fast["tokens"]), per_map)
    require(not remainder, "Unexpected higher-rate fold scan sample count")
    folds.append(["K1-4x", "100", fast["k14x_folded_flows"], str(tested)])
    expected["folds-table.tex"] = [folds]

    ratio_rows = [["Ring8 solver", "Trained to refined depth", "Effect on median SW2"]]
    legend = data(PROP + "ladder.json")
    protocol = (ROOT / (PROP + "protocol.md")).read_text()
    within = int(re.search(r"median SW2 at N = 32 is within (\d+)%", protocol)[1])
    worse = int(re.search(r"SW2 at N = 32 is at least (\d+)% worse", protocol)[1])
    for model, label in (("euler1", "Euler"), ("midpoint4", "Midpoint")):
        records = [r for r in legend["rows"] if (r["task"], r["train"]) == ("Ring8", model)]
        native, = [r for r in records if r["native"]]
        refined = max(records, key=lambda r: r["inference_n"])
        def score(row):
            return statistics.median(row["sw2_" + str(e)] for e in legend["updates"])
        percent = 100 * (score(refined) / score(native) - 1)
        if label == "Euler":
            require(percent >= worse, "Measured Ring8 Euler deterioration bound")
            bound = f"{score(native):.3f}" + r" $\to$ " + f"{score(refined):.3f}"
        else:
            require(abs(percent) <= within, "Measured Ring8 midpoint consistency bound")
            bound = rf"Within {within}\% of trained-depth SW2"
        ratio_rows.append([label, rf"$ {native['inference_n']}\to {refined['inference_n']}$", bound])
    ratio_rows.append(["Task", "Winner on selection", "Winner on confirmation"])
    for task in ("Ring8", "Product16"):
        chosen = {r["cell"]: r for r in data(PROP + "lrgrid-extended.json")["rows"]
                  if r["task"] == task and r["chosen"]}
        row = [task]
        for stream in ("selection_median", "confirmation_median"):
            ode = min((chosen[m] for m in ("midpoint4", "euler1")), key=lambda r: r[stream])
            ordinary = min((chosen[m] for m in ("plain", "linear", "swiglu64")), key=lambda r: r[stream])
            row.append(ode["confirmation_median"] / ordinary["confirmation_median"])
        ratio_rows.append(row)
    expected["ratios-table.tex"] = [ratio_rows]

    depth_headers = sorted({r["inference_n"] for r in data(PROP + "ladder.json")["rows"]})
    ladder_rows = [["Task", "Training", *map(str, depth_headers)]]
    grid_meta = data(PROP + "lrgrid-extended.json")
    factors = grid_meta["factors"]
    grid_rows = [["Task", "Model", *[f"{f:g}" for f in factors]]]
    for task in ["Ring8", "Product16"]:
        for i, train in enumerate(["euler1", "midpoint1", "midpoint2", "midpoint4", "midpoint8"]):
            records = {r["inference_n"]: r for r in data(PROP + "ladder.json")["rows"] if
                       r["train"] == train and r["task"] == task}
            cells = []
            for n in depth_headers:
                r = records[n]
                val = statistics.median(r["sw2_" + str(t)] for t in data(PROP + "ladder.json")["updates"])
                cell = f"{val:.3f}"
                cells.append(r"\textbf{" + cell + "}" if r["native"] else cell)
            ladder_rows.append([task if not i else "", train[:-1].capitalize() + " " + train[-1], *cells])
        for i, (name, label) in enumerate([("S-N1", "S-N1"), ("S-R1", "S-R1"), ("midpoint4", "Midpoint 4"),
                                           ("euler1", "Euler 1"), ("linear", "Linear"), ("plain", "Plain"), ("swiglu64", "SwiGLU")]):
            raw = {r["factor"]: r for r in grid_meta["rows"] if r["task"] == task and r["cell"] == name}
            cells = []
            for factor in factors:
                r = raw[factor]
                value = f"{r['confirmation_median']:.3f}"
                cells.append(r"\textbf{" + value + "}" if r["chosen"] else value)
            grid_rows.append([task if not i else "", label, *cells])
    expected["synthetic-tables.tex"] = [ladder_rows, grid_rows]

    counts = {}
    for file, tables in expected.items():
        actual = table_rows((HERE / "data" / file).read_text())
        count = 0
        for aa, bb in zip(actual, tables, strict=True):
            for row, refs in zip(aa, bb, strict=True):
                for cell, ref in zip(row, refs, strict=True):
                    count += 1
                    if isinstance(ref, str):
                        require(cell == ref, f"{file}: {cell!r} vs {ref!r}")
                    else:
                        token = cell.replace("$", "")
                        bound = CLAIM.fullmatch(token)
                        if bound:
                            token = bound[2]
                        require(equal_at_precision(token, ref), f"{file}: {cell} vs {ref}")
                        places = 1 if 0 < abs(ref) < .0005 else 3
                        require(re.fullmatch(r"[+-]?\d+\.\d{" + str(places) + "}", token.split(r"\times")[0]),
                                f"{file}: score precision for {cell}")
        counts[file] = count
    includes = re.findall(r"\\input\{data/([^}]+)\}", (HERE / "report4.tex").read_text())
    printed = set(includes) - {"references.tex"}
    require(printed == {"celeba-tables.tex", "lr-table.tex", "folds-table.tex", "ratios-table.tex"},
            "Unexpected printed data table inventory")
    return ({name: counts[name] for name in includes if name in printed},
            {name: n for name, n in counts.items() if name not in printed})


def output(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def verify_figures():
    """Read plotting artists before saving and compare them to the underlying run records."""
    from unittest.mock import patch
    import numpy as np
    from matplotlib import pyplot as plt
    from PIL import Image
    import make_artifacts as art

    counts = {}
    histories = receipt_scores()
    image = image_scores()
    def series(line, x, y):
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_allclose(line.get_ydata(), y, rtol=0, atol=1e-12)
        return len(x)

    def committed_clouds():
        receipt = data(EXAMPLES + "ring-examples.json")
        ledger = data(PROP + "ladder.json")
        require((receipt["task"], receipt["update"], receipt["bank"], receipt["slice_start"], receipt["slice_stop"]) ==
                ("Ring8", max(ledger["updates"]), 0, 0, 1024), "Ring8 example slice")
        require(receipt["weights"] == ledger["weights"] and receipt["outer_heun_steps"] == ledger["outer_heun_steps"], "S1 sampler")
        paths = ROOT / EXAMPLES / "ring-examples.csv"
        require(sha(paths) == receipt["csv_sha256"], "Ring8 evidence checksum")
        table = np.genfromtxt(paths, names=True, delimiter=",", dtype=np.float32)
        np.testing.assert_array_equal(table["source_index"], np.arange(receipt["slice_stop"]))
        require(receipt["replay_bank_size"] == ledger["samples_per_bank"], "Size of replayed S1 bank")
        for row in receipt["rows"]:
            original, = (r for r in ledger["checkpoints"] if (r["task"], r["train"], r["step"], r["inference_n"]) ==
                         ("Ring8", row["cell"], receipt["update"], row["depth"]))
            require(all(row[k] == original[k] for k in ("arrays", "arrays_sha256","checkpoint_sha256","confirmation_sha256")),
                    "Ring8 checkpoint, bank and raw array provenance")
            pts = np.column_stack([table[row["key"] + "_" + axis] for axis in ("x","y")])
            require(pts.shape == (receipt["slice_stop"], 2) and np.isfinite(pts).all()
                    and hashlib.sha256(pts.tobytes()).hexdigest() == row["coordinates_sha256"], "Ring8 coordinates")
            yield pts

    def audit(fig, out, name):
        axes = fig.axes
        count = 0
        if name == "rank":
            ax, = axes
            final = {n: h[160] for n,h in histories.items() if 160 in h}
            ordered = sorted(final, key=final.get)
            require([t.get_text() for t in ax.get_yticklabels()] == ordered, "Sorted ranking model labels")
            np.testing.assert_allclose([b.get_width() for b in ax.patches], [final[k] for k in ordered], rtol=0, atol=1e-12)
            require([t.get_text() for t in ax.texts] == [f"{final[k]:.3f}" for k in ordered], "Visible ranking scores")
            for line, delta in zip(ax.lines, (0, data(K4 + "results.json")["decision"]["margin"]), strict=True):
                np.testing.assert_allclose(line.get_xdata(), final["native"] + delta, rtol=0, atol=1e-12)
            count = len(final) + 2
        elif name == "rate":
            for line, pair in zip(axes[0].lines, [("N1","N1i-4x"), ("R1","R1-4x")], strict=True):
                count += series(line, [1,4], [histories[m][160] for m in pair])
            require(axes[0].lines[0].get_linestyle() == "None" and axes[0].lines[1].get_linestyle() == "-",
                    "Only the same-initialization factor pair should have a joining line")
            labels = {t.get_text(): t.xy for t in axes[0].texts}
            require(labels == {"N1": (1, histories["N1"][160]), "N1i-4x": (4, histories["N1i-4x"][160])},
                    "Label the two MLP points at their observed rate and FID")
            for line in axes[1].lines:
                h = histories[line.get_label()]
                epochs = sorted(e for e in h if line.get_label() in image.get(e, {}))
                count += series(line, epochs, [h[e] for e in epochs])
        elif name == "folded-flows":
            scan = matches(data(PROP + "geometry.csv"), experiment="E3", scope="flow", model="K1")
            fast = matches(data(PROP + "geometry-k14x.csv"), scope="flow")
            for i, rows, norm, neg in [(0, scan, "norm", "negative_step_tokens"), (1, fast, "k14x_norm", "k14x_folded_tokens")]:
                by_epoch = {int(e): batch for (e,), batch in groups(rows, "epoch").items()}
                epochs = sorted(by_epoch)
                count += series(axes[0].lines[i], epochs, [sum(int(r[neg]) > 0 for r in by_epoch[e]) for e in epochs])
                count += series(axes[1].lines[i], epochs, [statistics.median(float(r[norm]) for r in by_epoch[e]) for e in epochs])
            cells = {(int(r["block"]), int(r["flow"])): int(r["negative_step_tokens"]) for r in scan if r["epoch"] == "160"}
            for model_rows in (scan, fast):
                by_block = groups(model_rows, "epoch", "block")
                require(all({int(r["flow"]) for r in block} == {1, 2} for block in by_block.values()),
                        "Every scanned block must have both hidden maps")
            require(len(cells) == 24 and len(axes[2].texts) == 24, "Fold grid size")
            np.testing.assert_array_equal(axes[2].images[0].get_array(),
                    [[cells[b,f] > 0 for b in range(12)] for f in (1,2)])
            for txt in axes[2].texts:
                block, row = txt.get_position()
                require(int(txt.get_text()) == cells[block,row + 1], "Per-block fold count")
            count += len(cells)
        elif name == "solver":
            for ax, pts in zip(axes[:4], committed_clouds(), strict=True):
                np.testing.assert_array_equal(ax.collections[0].get_offsets(), pts)
                count += len(pts)
            for task, ax in zip(("Ring8","Product16"), axes[4:], strict=True):
                for cell, line in zip(("euler1","midpoint1","midpoint2","midpoint4","midpoint8"), ax.lines, strict=True):
                    records = [r for r in data(PROP + "ladder.json")["checkpoints"] if (r["task"],r["train"]) == (task,cell)]
                    depths = sorted({r["inference_n"] for r in records})
                    count += series(line, depths, [statistics.median(r["pooled_sw2"] for r in records if r["inference_n"] == n) for n in depths])
        elif name == "sharing":
            rows = [r for r in data(SH + "results.csv") if r["law"] == "Ring8"]
            for model, line in zip((SHARED, "stage_operator_midpoint4", "swiglu64"), axes[0].lines, strict=True):
                tail = sorted((r for r in rows if r["model"] == model and int(r["step"]) >= 5000), key=lambda r: int(r["step"]))
                count += series(line, [int(r["step"])/1000 for r in tail], [float(r["model_asymmetry"]) for r in tail])
            projected = []
            for i, model in enumerate((SHARED, "stage_operator_midpoint4","contrast_operator_midpoint4","free_isru","swiglu64")):
                r, = [r for r in rows if r["model"] == model and r["step"] == "20000"]
                original, proj = (float(r[k + "_pooled_sw2"]) for k in ("original","projected"))
                require(proj < original, "Projection should improve every model")
                projected.append(proj)
                for j, val in enumerate((original, proj)):
                    np.testing.assert_allclose(axes[1].collections[2*i+j].get_offsets(), [[val,i]], rtol=0, atol=1e-12)
                    count += 1
            require(max(projected) - min(projected) < .005, "Projected endpoint spread")
            endpoints = data(SH + "results.json")["checkpoint_evaluations"]
            laws = ("Ring8", "W25", "W50", "G30")
            require([t.get_text().split(" ")[0] for t in axes[2].get_xticklabels()] == list(laws),
                    "Broken-symmetry target labels")
            for law, bar in zip(laws, axes[2].patches, strict=True):
                scores = {r["model"]: r["sampling"]["original"]["pooled_sw2"] for r in endpoints
                          if (r["law"], r["step"]) == (law, 20000)}
                require(math.isclose(bar.get_height(), scores[SHARED] - scores["stage_operator_midpoint4"],
                                     rel_tol=0, abs_tol=1e-12), "Shared minus independent endpoint SW2 on " + law)
                count += 1
        elif name == "rate-grid":
            meta = data(PROP + "lrgrid-extended.json")
            for task, ax in zip(("Ring8","Product16"), axes, strict=True):
                for i, (cell, line) in enumerate(zip(("midpoint4","euler1","swiglu64","plain","linear","S-N1","S-R1"), ax.lines, strict=True)):
                    rows = sorted((r for r in meta["rows"] if (r["task"], r["cell"]) == (task, cell)), key=lambda r:r["factor"])
                    ys = [statistics.median(r["confirmation_" + str(e)] for e in meta["updates"]) for r in rows]
                    count += series(line, [r["factor"] for r in rows], ys)
                    best, = [r for r in rows if r["chosen"]]
                    np.testing.assert_allclose(ax.collections[i].get_offsets(), [[best["factor"], best["confirmation_median"]]], rtol=0, atol=1e-12)
        elif name == "faces":
            receipt = data(EXAMPLES + "celeba-examples.json")
            allocation = receipt["slurm_allocations"]
            script = "scripts/report4_celeba_examples.py"
            USED.add(script)
            require(sha(ROOT / script) == receipt["sampling_script_sha256"], "Frozen sampling script")
            require(1 <= len(allocation) <= 2 and len({r["JobIDRaw"] for r in allocation}) == len(allocation)
                    and all(r["Account"] == "torch_pr_637_tandon_advanced" for r in allocation), "Sampling allocation count and account")
            finished, = [r for r in allocation if r["State"] == "COMPLETED"]
            require(finished["JobIDRaw"] == receipt["job_id"] and finished["ExitCode"] == "0:0", "Completed sampling job")
            seconds = 0
            for r in allocation:
                count_gpu = sum(int(n) for n in re.findall(r"(?:^|,)gres/gpu=(\d+)", r["AllocTRES"]))
                require(count_gpu == r["gpu_count"], "Allocated GPU count")
                seconds += r["ElapsedRaw"] * count_gpu
            require(0 < seconds / 3600 == receipt["total_gpu_hours"] <= .5, "Sampling GPU-hour cap")
            require([r["model"] for r in receipt["rows"]] == ["native","K1-4x","R1-4x","N1"], "Face model inventory")
            require(len({r["noise_sha256"] for r in receipt["rows"]}) == 1 and (receipt["seed"],receipt["samples_per_model"],
                    receipt["epoch"],receipt["ema_key"],receipt["ema_decay"],receipt["heun_steps"],receipt["sampler"]) ==
                    (0,8,160,"model_ema1",.9999,50,"Denoiser.generate"), "Common noise and image sampling recipe")
            for ax,row in zip(axes, receipt["rows"], strict=True):
                src = data(row["evidence"])["arms"][row["arm"]]
                if "fid" in src and isinstance(src["fid"], dict):
                    src = src["fid"]["160"]
                require(all(row[k] == src[k] for k in ("checkpoint","checkpoint_sha256")), "Face checkpoint binding")
                require(all(d == src["source_sha256"][p] for p,d in row["source_sha256"].items()), "Face runtime bindings")
                path = ROOT / EXAMPLES / row["strip"]
                require(sha(path) == row["strip_sha256"] and ax.get_ylabel() == row["model"], "Matched-noise row")
                with Image.open(path) as im:
                    require(im.size == (8*128,128) and im.mode == "RGB", "Matched-noise strip shape")
                    np.testing.assert_array_equal(np.rint(np.asarray(ax.images[0].get_array()) * 255).astype(np.uint8), np.asarray(im))
                count += receipt["samples_per_model"]
        elif name == "celeba-fid":
            for ax in axes:
                for line in ax.lines:
                    model = line.get_label()
                    epochs = sorted(e for e in histories[model] if e >= 80 and model in image.get(e, {}))
                    count += series(line, epochs, [histories[model][e] for e in epochs])
        else:
            raise ValueError("Figure has no independent check: " + name)
        counts[name] = count
        plt.close(fig)

    with patch.object(art, "finish", audit):
        art.figures(image, None)
    return counts


def check_pdf(path):
    pages = output("pdftotext", "-layout", path, "-").strip().split("\f")
    sections = [
        ("1 Project and final conclusion", "2 Response to the comments on Report 3"),
        ("3 Experiments", "3.1 Image quality against SwiGLU", "3.2 What the linear operator does"),
        ("3.3 Is the trained hidden map an ODE flow?", "3.4 Synthetic tasks with tuned learning rates",
         "4 Limitations", "5 Hypotheses for the next two weeks"),
    ]
    exhibits = [
        ("A Image quality and learning rate", ["Figure 1", "Figure 2"]),
        ("B Folds in image models and solver refinement on Ring8", ["Figure 3", "Figure 4"]),
        ("C Rotational symmetry and synthetic learning rates", ["Figure 5", "Figure 6"]),
        ("D Image generation at matched checkpoints", ["Figure 7", "Figure 8"]),
        ("E Image model glossary and complete scores", ["Table 1"]),
        ("F Training contrasts, folded maps and tuned scores", ["Table 2", "Table 3", "Table 4"]),
        ("G References", []),
    ]
    require(len(pages) == len(sections) + len(exhibits), "Expected three text pages, exhibits, then references")
    lines = [[" ".join(line.split()) for line in page.splitlines() if line.strip()] for page in pages]
    require(lines[0][:4] == ["ODE-FFN: Progress Report 4", "What does a hidden ODE add to an FFN?",
                             "Zhizhe Zhang | NYU Shanghai", "5 December 2026"], "PDF title block")
    for i, headings in enumerate(sections):
        require(all(heading in lines[i] for heading in headings), f"Missing section on main page {i + 1}")
        require(not any(re.match(r"(?:Figure|Table) \d+:", line) for line in lines[i]), f"Caption on main page {i + 1}")
    final_prose = " ".join(lines[2][:-1])
    require(final_prose.endswith("would refute this and show the ties were a learning-rate effect.")
            and "H2. We hypothesize" in final_prose, "Falsifiable H2 must end the narrative")
    require(len(exhibits) <= 8, "Too many supporting pages")
    caption_lines = {}
    for i, (heading, expected) in enumerate(exhibits, len(sections)):
        require(lines[i][0] == heading, f"Expected {heading!r} at top of page {i + 1}")
        captions = re.findall(r"^\s*((?:Figure|Table) \d+):", pages[i], re.M)
        require(captions == expected, f"Captions on page {i + 1}: {captions}")
        for label in captions:
            match = re.search(rf"^[ \t]*{label}:[^\n]*(?:\n[ \t]*\S[^\n]*)*", pages[i], re.M)
            caption_lines[label] = len(match[0].splitlines())
            require(caption_lines[label] <= 3, f"{label} caption exceeds three lines")
    require(not any("??" in p or "\ufffd" in p for p in pages), "Unresolved PDF text")
    info = output("pdfinfo", path)
    for key, value in [("Title", "ODE-FFN: Progress Report 4"), ("Author", "Zhizhe Zhang")]:
        require(re.search(rf"^{key}:\s*{re.escape(value)}\s*$", info, re.M), "PDF metadata " + key)
    fonts = output("pdffonts", path).splitlines()[2:]
    require(fonts and all(line.split()[-5] == "yes" for line in fonts), "Unembedded PDF font")
    # Vertical extent of content in the geometry text area, excluding the page-number footer.
    margin = 0.85 * 72
    bbox_pages = ET.fromstring(output("pdftotext", "-bbox", path, "-")).findall(".//{*}page")
    fill = []
    for page in bbox_pages[:3]:
        height = float(page.get("height"))
        body = [w for w in page.findall(".//{*}word") if float(w.get("yMin")) < height - margin]
        top = max(margin, min(float(w.get("yMin")) for w in body))
        bottom = min(height - margin, max(float(w.get("yMax")) for w in body))
        fill.append(round(100 * (bottom - top) / (height - 2 * margin), 1))
    require(all(p >= 85 for p in fill[:2]), "Main pages before the last must be at least 85% full")

    return {"main_pages": 3, "supporting_pages": len(exhibits), "embedded_fonts": len(fonts), "main_page_fill_percent": fill,
            "caption_lines": caption_lines}


def clean_build(page_count):
    """Rerun the normal build with fresh report outputs and compare all rendered pages."""
    proc = {"REPORT_PYTHON": sys.executable, "PYTHONDONTWRITEBYTECODE": "1"}
    generated = [*(Path("data") / name for name in ["celeba-tables.tex", "lr-table.tex", "synthetic-tables.tex", "sharing-table.tex",
                                                    "compute-table.tex", "folds-table.tex", "ratios-table.tex", "evidence.json"]),
                 *(Path("figures") / name for name in ["celeba-fid.png", "celeba-fid.pdf", "folded-flows.pdf"])]
    charts = ["rank", "rate", "solver", "sharing", "rate-grid", "faces"]
    generated.extend(Path("figures") / (name + ".pdf") for name in charts)
    with tempfile.TemporaryDirectory(prefix=".verify-", dir=HERE) as temp:
        root = Path(temp)
        copy = root / "reports" / "report4"
        (root / "docs").symlink_to(ROOT / "docs", target_is_directory=True)
        (copy / "data").mkdir(parents=True)
        (copy / "figures").mkdir()
        for src in ["build.sh", "report4.tex", "report_data.py", "make_artifacts.py", "data/references.tex"]:
            shutil.copy2(HERE / src, copy / src)
        rebuilt = subprocess.run(["bash", copy / "build.sh"], cwd=copy, env=os.environ | proc,
                                 capture_output=True, text=True)
        require(rebuilt.returncode == 0, "Clean build: " + rebuilt.stdout + rebuilt.stderr)
        log = (copy / "report4.log").read_text()
        require(not re.search(r"Overfull \\[hv]box|undefined references|Missing character:", log), "Clean TeX layout or reference warning")
        for p in generated:
            require(sha(HERE / p) == sha(copy / p), f"Generated file differs from clean build: {p}")
        for i, path in enumerate([HERE / "report4.pdf", copy / "report4.pdf"]):
            prefix = root / f"render-{i}"
            subprocess.run(["pdftoppm", "-r", "96", "-png", path, prefix], check=True, capture_output=True)
        digits = len(str(page_count))
        for page in range(1, page_count + 1):
            require(sha(root / f"render-0-{page:0{digits}d}.png") == sha(root / f"render-1-{page:0{digits}d}.png"),
                    f"Clean PDF differs on page {page}")
        require(output("pdftotext", "-layout", HERE / "report4.pdf", "-") ==
                output("pdftotext", "-layout", copy / "report4.pdf", "-"), "Clean PDF text differs")
    return {"matching_generated_files": len(generated), "matching_rendered_pages": page_count}


def main():
    for stem in ["function", "geometry", "geometry-k14x"]:
        require(sha(ROOT / (PROP + stem + ".csv")) == data(PROP + stem + ".json")["csv_sha256"],
                f"CSV checksum disagrees with its evidence receipt: {stem}")
    require(data(WIDE + "configuration.json")["common"]["lr"] == min(
        g["lr"] for g in data(INIT + "cpu.json")["arms"]["mlp_init_4x"]["groups"]), "Base recipe LR")
    literature = (ROOT / (PROP + "literature.md")).read_text()
    bibliography = (HERE / "data/references.tex").read_text()
    pin = data("UPSTREAM.json")
    jit_url = pin["repository"] + "/tree/" + pin["commit"]
    tex = (HERE / "report4.tex").read_text()
    template = (HERE.parent / "report3" / "report3.tex").read_text().partition(r"\newcommand")[0]
    require(tex.partition(r"\newcommand")[0] == template.replace("Progress Report 3", "Progress Report 4"),
            "Report3 page geometry, typography or caption setup differs")
    require(jit_url in (ROOT / "UPSTREAM.md").read_text()
            and r"\newcommand{\jitcode}[1]{\href{" + jit_url + "}" in tex
            and r"\jitcode{JiT-B/" in tex and r"\texttt{" + pin["commit"][:8] + "}" in bibliography,
            "Pinned JiT code reference")
    years = {key: year for key, year in CLAIM.findall(bibliography)}
    require(set(years) == {name + "-year" for name in REFERENCES}, "Reference-year inventory")
    for name, arxiv in REFERENCES.items():
        require("https://arxiv.org/abs/" + arxiv in bibliography, "Reference URL: " + name)
    for url in re.findall(r"\\href\{([^}]+)\}", bibliography):
        require(url in literature.split("## Not verified")[0], "Reference outside checked literature: " + url)
    require("Textbook sources, unverified" in bibliography, "Textbook verification labels")
    values = main_values()
    occurrences, supporting = verify_text(values)
    cells, archived_cells = verify_tables()
    pdf = check_pdf(HERE / "report4.pdf")
    plotted = verify_figures()
    rebuild = clean_build(pdf["main_pages"] + pdf["supporting_pages"])
    sources = sorted({PROP + "literature.md", "UPSTREAM.md"} | USED | {p for claim in values.values() for p in claim["sources"]})
    printed_keys = sorted({e["claim"] for e in occurrences + supporting})
    claims = {"scope": "Values include underlying measurements retained from earlier drafts. Printed claim keys identify all current narrative, caption, reference-year and explicitly bound table quantities. Table cells and plotted series have separate independent checks. Model names, section numbers, mathematical definitions and axis ticks are identifiers or scale markings.",
              "values": values, "printed_claim_keys": printed_keys, "occurrences": occurrences, "supporting_occurrences": supporting, "checked_reference_years": years}
    (HERE / "data/claims.json").write_text(json.dumps(claims, indent=2) + "\n")
    report = {"status": "passed", "main_numeric_occurrences": len(occurrences), "distinct_claim_keys": len(printed_keys), "underlying_claim_keys": len(values),
              "supporting_numeric_occurrences": len(supporting),
              "table_cells": cells, "repository_only_table_cells": archived_cells, "plotted_observations": plotted, "pdf": pdf, "clean_build": rebuild, "pdf_sha256": sha(HERE / "report4.pdf"),
              "sources": {p: sha(ROOT / p) for p in sources}}
    (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{pdf['main_pages']} main + {pdf['supporting_pages']} supporting pages; {pdf['embedded_fonts']} embedded fonts")
    print("Main-page vertical fill: " + ", ".join(f"{p:.1f}%" for p in pdf["main_page_fill_percent"]))
    print(f"{len(plotted)} figures checked against the underlying observations and sample coordinates")
    print(f"{len(supporting)} appendix numeric occurrences match; all {len(pdf['caption_lines'])} captions fit within three lines")
    print(f"{sum(cells.values())} supporting table cells match; {rebuild['matching_rendered_pages']} clean-build page renders match")
    print(f"{len(occurrences)} of {len(occurrences)} main-text numbers match.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        (HERE / "verification.json").write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2) + "\n")
        sys.exit(f"Verification failed: {error}")
