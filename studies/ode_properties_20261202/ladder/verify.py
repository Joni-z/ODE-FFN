"""Independently recompute S1 tables and check finite-difference Jacobians."""
import csv
import statistics
from collect import markdown
from ladder import (ARCHIVE, CELLS, DATASETS, DEPTHS, RAW, REPO, STEPS, banks, base, checkpoint,
                    np, read, reference, run_folder, torch, trained, write)
from folds import jacobian

DOC = REPO/"docs/report4/ode-properties"


def finite_differences(model, arrays, depth):
    layers = list(model.ode_layers())
    max_step, max_full, max_logdet = 0., 0., 0.
    eps = 1e-5
    for f, (_, layer) in enumerate(layers):
        layer.double()
        p = layer.operator().detach()
        eye = torch.eye(len(p), dtype=torch.float64)
        for token in (0, 511, 1023):
            y = torch.from_numpy(arrays["hidden_inputs"][f, token]).double()
            def numerical(func, y0):
                with torch.no_grad():
                    return ((func(y0 + eps*eye) - func(y0 - eps*eye)) / (2*eps)).T
            def step(z):
                def drift(v):
                    return torch.nn.functional.linear(v*layer.step_size(v), p)
                return z + drift(z + drift(z)/(2*depth))/depth
            full_fd = numerical(lambda z: layer.solve(z, depth), y)
            product = eye.clone()
            for i in range(depth):
                fd = numerical(step, y)
                jac, updated = jacobian(y[None], p, False, 1/depth)
                actual, exact = torch.linalg.slogdet(fd), torch.linalg.slogdet(jac[0])
                assert actual.sign == exact.sign == arrays["step_signs"][f, token, i]
                max_logdet = max(max_logdet, abs((actual.logabsdet-exact.logabsdet).item()))
                max_step = max(max_step, float((fd-jac[0]).abs().max()))
                product = jac[0] @ product
                y = updated[0]
            assert torch.linalg.slogdet(full_fd).sign == arrays["full_sign"][f, token]
            max_full = max(max_full, float((full_fd-product).abs().max()))
    assert max_step < 2e-8 and max_full < 2e-7 and max_logdet < 1e-6
    return dict(flows=len(layers), states_per_flow=3, substeps=depth, epsilon=eps,
                max_single_jacobian_abs_error=max_step, max_full_jacobian_abs_error=max_full,
                max_single_logabsdet_error=max_logdet)


def projections(x, dirs):
    return np.sort(dirs @ x.T, axis=1)


def verify():
    truth = read(DOC/"ladder.json")
    csv_rows = list(csv.DictReader((DOC/"ladder.csv").open()))
    assert len(truth["rows"]) == len(csv_rows) == 60 and len(truth["checkpoints"]) == 180
    assert truth["updates"] == list(STEPS)
    assert [truth[k] for k in ("seed","weights","banks","samples_per_bank","directions",
                               "outer_heun_steps","states_per_flow")] == [0,"live",8,4096,256,128,1024]
    delta = 0.
    fd = None
    checked_rows = []
    for task in DATASETS:
        a = banks(task)
        dirs = a["directions"].astype(float)
        target = np.concatenate([a[f"target_{i}"] for i in range(8)]).astype(float)
        ref_sorted = projections(target, dirs)
        original, ref = reference(task)
        trace = read(run_folder(task, "midpoint4")/"archive-check.json")
        assert trace["reference_sha256"] == ref["checkpoint_sha256"] and trace["model_and_buffers_bitwise_equal"]
        for cell, train_n in CELLS.items():
            for n in DEPTHS:
                scores, norms, negative, reversed_ = [], [], 0, 0
                for step in STEPS:
                    key = (task, cell, n, step)
                    r, = [t for t in truth["checkpoints"]
                          if (t["task"],t["train"],t["inference_n"],t["step"]) == key]
                    file = RAW/r["arrays"]
                    assert base.digest(file) == r["arrays_sha256"]
                    assert base.digest(checkpoint(run_folder(task, cell), step)) == r["checkpoint_sha256"]
                    assert r["confirmation_sha256"] == ref["assets_sha256"]
                    with np.load(file, allow_pickle=False) as z:
                        generated = z["samples"]
                        assert generated.shape == (8,4096,dirs.shape[1])
                        g = np.concatenate(generated).astype(float)
                        # Reconstruct pooled SW2 from sorted one-dimensional projections,
                        # with directions on rows and no call to the trainer's SW2.
                        ss = 0.
                        for i in range(0,256,16):
                            diff = projections(g, dirs[i:i+16])-ref_sorted[i:i+16]
                            ss += np.square(diff).sum()
                        score = float(np.sqrt(ss/(256*len(g))))
                        delta = max(delta, abs(score-r["pooled_sw2"]))
                        assert abs(score-r["pooled_sw2"]) < 1e-12
                        scores.append(score)
                        states, signs, full = z["hidden_inputs"], z["step_signs"], z["full_sign"]
                        assert states.shape == (6,1024,64) and signs.shape == (6,1024,n)
                        assert np.isfinite(states).all() and np.isin(signs, [-1,0,1]).all()
                        np.testing.assert_array_equal(full, np.prod(signs, axis=-1))
                        outer = z["outer_inputs"]
                        np.testing.assert_array_equal(outer[::128], np.stack([a[f"source_{i}"][0] for i in range(8)]))
                        ops = z["operators"].astype(float)
                        lengths = np.sqrt(np.linalg.eigvalsh(ops.transpose(0,2,1)@ops)[:,-1])
                        norms.extend(lengths)
                        assert z["flow_names"].tolist() == [f["name"] for f in r["flows"]]
                        for f, length, s, prod in zip(r["flows"],lengths,signs,full):
                            assert abs(f["norm"]-length)<1e-12 and abs(f["h_norm"]-length/n)<1e-12
                            hits = int((s.min(axis=-1)<0).sum())
                            flips = int(np.count_nonzero(prod<0))
                            assert [f[k] for k in ("any_negative_count","negative_full_count","singular_full_count")] == [
                                hits,flips,int(np.count_nonzero(prod==0))]
                            assert f["any_negative_fraction"]==hits/1024 and f["negative_full_fraction"]==flips/1024
                            negative += hits
                            reversed_ += flips
                        if key == ("Ring8","midpoint4",4,20000):
                            fd = finite_differences(trained(task, cell, step, n), {k:z[k] for k in
                                ("hidden_inputs","step_signs","full_sign")}, n)
                        if cell == "midpoint4" and n == 4 and step == 20000:
                            endpoint = ARCHIVE/"state-analysis/confirmation"/original.parent.name
                            for i, values in enumerate(generated):
                                np.testing.assert_array_equal(values, np.load(endpoint/f"20000-b{i}.npy"))
                            assert abs(score-ref["pooled_sw2"]) < 1e-12
                expected = dict(task=task,train=cell,inference_n=n,native=(n==train_n),
                                sw2_16000=scores[0],sw2_18000=scores[1],sw2_20000=scores[2],
                                median_sw2=statistics.median(scores),flow_inputs=6*1024*3,
                                any_negative_count=negative,any_negative_fraction=negative/(6*1024*3),
                                negative_full_count=reversed_,negative_full_fraction=reversed_/(6*1024*3),
                                max_norm=max(norms),max_h_norm=max(norms)/n)
                checked_rows.append(expected)
                j, = [v for v in truth["rows"] if (v["task"],v["train"],v["inference_n"]) == (task,cell,n)]
                c, = [v for v in csv_rows if (v["task"],v["train"],int(v["inference_n"])) == (task,cell,n)]
                assert j.keys() == c.keys() == expected.keys()
                for k, val in expected.items():
                    if isinstance(val, (str,bool)):
                        assert j[k] == val and c[k] == str(val)
                    else:
                        assert abs(j[k]-val) < 1e-12 and abs(float(c[k])-val) < 1e-12
    assert (DOC/"ladder-execution.md").read_text() == markdown(checked_rows)
    assert fd is not None
    return dict(passed=True, matrix_rows=60, checkpoint_scores=180, flow_records=1080,
                max_sw2_abs_difference=delta, finite_differences=fd,
                archived_midpoint4_endpoints_exact=2)


if __name__ == "__main__":
    result = verify()
    receipt = RAW/"verification.json"
    if receipt.exists():
        assert read(receipt) == result
    else:
        write(receipt, result)
    print(result)
