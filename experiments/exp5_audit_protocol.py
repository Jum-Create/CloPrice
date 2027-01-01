"""Shared deterministic protocol for the two Exp. 5 paired diagnostics."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import warnings
from unittest.mock import patch

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_keys = ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")
_parent = {k:os.environ.get(k) for k in _keys}
from experiments import exp10_qcsp_bridge_audit as a
# Some legacy entry points set defaults while importing. Restore the parent environment.
for _key,_value in _parent.items():
    if _value is None:
        os.environ.pop(_key, None)
    else:
        os.environ[_key] = _value
from code import baselines as baselines
from code import prism_solver as solver

SEEDS = tuple(a.SEEDS_10)
DATASETS = ("Syn-Equity", "UMLS", "Kinship", "FB15k-237")
NODES = 1200
CONFIG = dict(alpha=.58, rho=.15, anchor=1e-4, tv=1e-4, quantile=.85,
              guard=True, bin_width=.05, node_limit=NODES, mip_rel_gap=1e-4)
LOADED = {}


def digest(x):
    buf = x if isinstance(x, bytes) else json.dumps(
        x, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return sha256(buf).hexdigest()


def sample_digest(rows):
    return digest([(tuple(map(int, s.query_ids)), float(s.valuation), float(s.weight)) for s in rows])


def canonical(kg, train, bins):
    return solver._canonicalize_samples_for_sbms(
        kg, train, aggregate_bins=bins, bin_width=.05, objective_mode="surrogate")


def freeze(kg, raw, train):
    rows = canonical(kg, train, True)
    sep = a.augment_canonical_separating_cuts(kg, raw, rows)
    oc, stats = a.augment_order_preserving_cuts(kg, sep, rows, max_added_cuts=128)
    assert oc.num_samples - sep.num_samples == stats["added_order_cuts"]
    return sep, oc


def columns(idx):
    # Restrict only the decoding work to nonzero rows. Fact IDs stay global.
    active = np.flatnonzero(np.any(idx.masks, axis=1))
    block = idx.masks[active]
    return [tuple(map(int, active[(block[:, j >> 6] & np.uint64(1 << (j % 64))) != 0]))
            for j in range(idx.num_samples)]


def packed(kg, cols):
    arr = np.zeros((kg.num_facts, (len(cols)+63)//64), dtype=np.uint64)
    for j, h in enumerate(cols):
        assert len(h)
        arr[list(h), j >> 6] |= np.uint64(1 << (j % 64))
    return a.PRISMBitsetPricer(kg.fact_to_id, arr, np.ones(len(cols)))


def deficit(kg, index, rows):
    return a.measure_order_embedding_deficit(kg, index, [s.query_ids for s in rows])


def check_memory():
    p = Path("/sys/fs/cgroup")
    if (p/"memory.max").exists():
        m = (p/"memory.max").read_text().strip()
        if m.isdigit() and int((p/"memory.current").read_text()) >= .75 * int(m):
            raise MemoryError("Container at 75% of memory quota. Resume from completed tasks.")


def matrix_digest(problem):
    """Identity of the full optimizer input, independent of solver output."""
    con, b = problem["constraints"], problem["bounds"]
    a_mat = con.A.tocsc()
    return digest([digest(np.ascontiguousarray(x).tobytes()) for x in
                   (problem["c"],problem["integrality"],b.lb,b.ub,con.lb,con.ub,
                    a_mat.indptr,a_mat.indices,a_mat.data)])


@contextmanager
def one_fit(deployment=False, request=NODES):
    # Audit the unchanged solver at both import sites. Reject an unbudgeted
    # retry, lazy second master, missing incumbent, or wall-clock cutoff.
    log, lps, anchors, guards, dictionaries = [], [], [], [], []
    original = solver.milp
    orig_lp = baselines.linprog
    orig_anchor = solver.compute_edb_anchor_constraints
    orig_guard = solver.compute_deductive_synergy_caps
    orig_dict = solver.build_submodular_base_dictionary
    fit_gbr = baselines._fit_gbr_model

    def verified_gbr(*args, **kwargs):
        model = fit_gbr(*args, **kwargs)
        if not isinstance(model, GradientBoostingRegressor):
            raise RuntimeError("Unexpected tree backend in candidate extraction")
        return model

    def serial(call, args, kwargs):
        # SciPy forwards this HiGHS option. Limit parallelism to the worker level.
        kwargs["options"] = dict(kwargs.get("options") or {}, threads=1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Unrecognized options detected.*threads.*")
            return call(*args, **kwargs)

    def observed(*args, **kwargs):
        opts = kwargs["options"].copy()
        assert len(log) < (2 if deployment else 1) and opts.get("node_limit") == request and "time_limit" not in opts, (log, opts)
        assert opts["mip_rel_gap"] == CONFIG["mip_rel_gap"]
        r = serial(original, args, kwargs)
        if r.x is None or r.status not in (0, 1):
            raise RuntimeError(("missing incumbent", r.message))
        nodes = int(r.mip_node_count)
        assert nodes <= NODES and math.isfinite(r.mip_gap) and math.isfinite(r.mip_dual_bound), (nodes,r.mip_gap,r.mip_dual_bound)
        assert np.isfinite(r.x).all()
        con = kwargs["constraints"]
        activity = con.A @ r.x
        infeas = max(0., float(np.max(activity-con.ub)), float(np.max(con.lb-activity)),
                     float(np.max(r.x-kwargs["bounds"].ub)), float(np.max(kwargs["bounds"].lb-r.x)))
        integer = r.x[np.asarray(kwargs["integrality"]) != 0]
        frac = float(np.max(np.abs(integer-np.rint(integer)), initial=0.))
        assert frac <= 1.1e-5 and math.isfinite(infeas), (infeas, frac)
        # A solver status alone does not imply row feasibility. Keep and flag
        # numerical failures. Never use these primal values as lower bounds.
        # Retain numerical deviations before the pricer clips tiny negative weights.
        negative = np.minimum(0., r.x)
        log.append(dict(nodes=nodes, requested_nodes=request, status=int(r.status), gap=float(r.mip_gap),
                        row_warning=infeas>1.1e-5, matrix=matrix_digest(kwargs),
                        integer_choices=np.rint(integer).astype(int).tolist(),
                        negative_count=int(np.sum(negative < 0.)), neg_min=float(negative.min()),
                        max_clip_effect=float(np.max(np.abs(con.A @ negative))),
                        primal=float(-r.fun), dual=float(-r.mip_dual_bound),
                        variables=len(r.x), rows=len(activity), max_violation=infeas,
                        integrality_error=frac))
        return r

    def traced_lp(*args, **kwargs):
        assert "time_limit" not in (kwargs.get("options") or {})
        r = serial(orig_lp, args, kwargs)
        assert r.success, r.message
        lps.append(int(r.nit))
        return r

    def traced_anchor(*args, **kwargs):
        z, q = orig_anchor(*args, **kwargs)
        anchors.append(dict(q=float(q), rows=0 if z is None else len(z),
                            masks=None if z is None else digest(z.tobytes())))
        return z, q

    def traced_guard(*args, **kwargs):
        cap = orig_guard(*args, **kwargs)
        guards.append(digest(np.asarray(cap).tobytes()))
        return cap

    def traced_dict(*args, **kwargs):
        d = orig_dict(*args, **kwargs)
        dictionaries.append(digest([(tuple(map(int, g)), int(k)) for g, k in d]))
        return d

    with patch.object(solver, "milp", observed), patch.object(baselines, "milp", observed), \
         patch.object(solver, "linprog", traced_lp), patch.object(baselines, "linprog", traced_lp), \
         patch.object(solver, "compute_edb_anchor_constraints", traced_anchor), \
         patch.object(baselines, "compute_edb_anchor_constraints", traced_anchor), \
         patch.object(solver, "compute_deductive_synergy_caps", traced_guard), \
         patch.object(baselines, "compute_deductive_synergy_caps", traced_guard), \
         patch.object(baselines, "_fit_gbr_model", verified_gbr), \
         patch.object(solver, "build_submodular_base_dictionary", traced_dict):
        yield log, lps, anchors, guards, dictionaries
    assert 1 <= len(log) <= (2 if deployment else 1) and len(anchors) == len(log), (log, anchors)


def fit_once(kg, idx, train, eps, seed, name="ME", plain=False, request=NODES):
    check_memory()
    assert len(train) <= 320
    stats = {}
    kw = dict(kg=kg, revenue_weight=.58, splitter_rate=.15,
              enable_sepcut=False, enable_edb_prior=True, strict_edb_only=True,
              edb_quantile=.85, node_limit=request, stats_out=stats)
    if plain:
        assert name in ("ME", "Pos")
        kw.update(splitter_rate=0., aggregate_bins=False)
    with one_fit(request=request) as (log, lps, anchors, guards, dictionaries):
        if name == "XOS":
            assert eps == 0
            fit = a.learn_cdkt_xos(idx, train, **kw)
        else:
            kw.update(eps_arb=eps, enable_deductive_guard=True)
            if name == "Dual":
                fit = a.learn_dual_irls_mobius(idx, train, **kw)
            elif name == "Proxy":
                fit = a.learn_proxyspex_mobius(idx, train, seed=seed, **kw)
            else:
                kw.update(anchor_reg=0. if plain else 1e-4, enable_ordercut=False,
                          deterministic_work_budget=True, enforce_time_limit=False)
                if name == "ME":
                    fit = a.learn_sbms_me(idx, train, tv_reg=0. if plain else 1e-4, **kw)
                elif name == "Pos":
                    fit = a.learn_sbms_posiform(idx, train, **kw)
                else:
                    mode = {"Linear":"prism_1_eps0", "Pair":"prism_2", "Legacy":"prism_full"}[name]
                    fit = a.learn_prism(idx, train, mode=mode, **kw)
    assert fit.num_samples == idx.num_samples and np.array_equal(fit.masks, idx.masks)
    assert not lps or (name == "XOS" and len(lps) <= 64)
    if eps:
        assert len(guards) == 1 and abs(fit.syn_cap-eps) < 1e-10
    if name in ("Pos", "ME"):
        assert len(dictionaries) == 1
    info = dict(milp_calls=len(log), solver=log[0], lp_calls=len(lps), lp_iterations=sum(lps),
                anchor=anchors[0], guard=guards[0] if guards else None,
                dictionary=dictionaries[0] if dictionaries else None,
                n_features=stats.get("num_sub_features_cand", 0),
                regime=stats.get("regime_used",name).replace("prism_1_eps0","linear").replace("cloprice_1_eps0","linear"),
                extraction={k:int(stats[k]) for k in ("bnb_nodes_visited","extracted_coalitions",
                     "selected_max_depth","fourier_support_size","num_candidates","total_columns")
                     if k in stats},
                train_score=solver.eval_functional_surrogate(fit.price_ids, train, .58))
    # A zero score can be real even for a positive MILP incumbent when clipping
    # near-zero coefficients pushes all posted prices over deterministic ceilings.
    assert info["train_score"] >= 0 and math.isfinite(info["train_score"])
    info["zero_sales_score"] = info["train_score"] == 0.
    return fit, info


def sensitivity(p, rows):
    """Ties at the ceiling can affect the numerical score and posted revenue differently."""
    d = np.array([float(p.price_ids(s.query_ids))-float(s.valuation) for s in rows])
    w = np.asarray([s.weight for s in rows], dtype=float)
    w /= w.sum()
    v = np.asarray([s.valuation for s in rows])
    paid = np.minimum(v+d,v)
    return dict(threshold_changes=int(np.sum((d>1e-9)&(d<=1e-6))),
                score_tol_1em9=float(w @ ((.58*paid+.42*v)*(d<=1e-9))),
                posted_tol_1em6=float(w @ (paid*(d<=1e-6))),
                posted_exact=float(w @ (paid*(d<=0.))))


def fit_deployment(kg, raw, oc, train, eps):
    """Production ME path, logging both solves when the optional check is triggered."""
    check_memory()
    stats = {}
    with one_fit(deployment=True) as (logs, lps, anchors, guards, dictionaries):
        fit = a.learn_sbms_me(raw, train, kg=kg, eps_arb=eps, revenue_weight=.58,
            splitter_rate=.15, tv_reg=1e-4, anchor_reg=1e-4, enable_edb_prior=True,
            edb_quantile=.85, enable_deductive_guard=True, enable_sepcut=True,
            enable_ordercut=True, ordercut_budget=128, deterministic_work_budget=True,
            enforce_time_limit=False, node_limit=NODES, stats_out=stats)
    assert fit.num_samples == oc.num_samples and np.array_equal(fit.masks, oc.masks)
    assert len(dictionaries) == len(logs) and len(guards) == 1 and not lps
    assert len(logs) == 1 or (logs[0]["status"] == 1 and stats["added_ordercuts"] > 0)
    src = stats["incumbent_source"]
    j = 0 if src == "primary" else 1
    assert j == 0 or src == "sepcut_fallback_beats_capped_oc"
    return fit, dict(milp_calls=len(logs), solver=logs[j], auxiliary=logs[1-j] if len(logs)>1 else None,
                     source=src, anchor=anchors[j], guard=guards[0], dictionary=dictionaries[j],
                     train_score=solver.eval_functional_surrogate(fit.price_ids, train, .58))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def worker_init():
    a._worker_init()
    global _blas_limit
    _blas_limit = threadpool_limits(limits=1)


def timed(task):
    check_memory()
    t = time.monotonic()
    row = RUN(task)
    check_memory()
    return row, a.get_peak_rss_mb()/1024, time.monotonic()-t


def capacity(peak):
    cg = a.read_cgroup_v2_budget()
    cpu = cg["c_avail"]
    cpu_stat = Path("/sys/fs/cgroup/cpu.stat")
    if cpu_stat.exists():
        def usage():
            return int(dict(x.split() for x in cpu_stat.read_text().splitlines())["usage_usec"])
        start = usage()
        time.sleep(1)
        cpu = max(1, math.floor(.85*cg["c_quota"])-math.ceil((usage()-start)/1e6))
    check_memory()
    avail = min(cpu, int(cg["m_avail_gib"]/peak), 4 if peak > 6 else cpu)
    if avail <= 0:
        raise MemoryError("Insufficient memory for one worker.")
    return avail


def run_batch(script, run, tasks, probes, spec, shapes, probe_only=False):
    """On Linux fork immutable datasets. Save independent, source-keyed checkpoints."""
    if not __debug__:
        raise RuntimeError("Run without -O so the protocol assertions remain enabled")
    global RUN
    RUN = run
    check_memory()
    dest = ROOT/"experiments"/"results"
    lineage = a.build_run_lineage(shapes)
    lineage["audit_source_sha256"] = {
        p.name: digest(p.read_bytes()) for p in (Path(script), Path(__file__), Path(a.__file__),
             ROOT/'experiments'/'exp2_market_and_cq.py')}
    lineage["versions"] = {k:version(k) for k in ("numpy","scipy","scikit-learn","threadpoolctl")}
    lineage["tree_backend"] = "sklearn.ensemble.GradientBoostingRegressor"
    data = ROOT/"experiments"/"data"
    lineage["data_sha256"] = {str(p.relative_to(data)):digest(p.read_bytes())
        for d in ("fb15k237","umls","kinship") for name in ("train.txt","valid.txt","test.txt")
        for p in (data/d/name,)}
    sig = digest([spec, lineage["audit_source_sha256"], lineage["code_files"], shapes,
                  lineage["data_sha256"], lineage["versions"]])
    checkpoint = dest.parent/"runs"/(Path(script).stem+"-"+sig[:20])
    checkpoint.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    assert len(set(tasks)) == len(tasks) and set(probes) <= set(tasks)
    paths = {t: checkpoint/(digest(t)+".json") for t in tasks}
    with ctx.Pool(1, initializer=worker_init) as pool:
        probe = []
        for p in (probes if probe_only else probes[:1]):
            probe.append(pool.apply(timed, (p,)))
            print("Probe", p, probe[-1][1:], flush=True)
    if probe_only:
        return
    for task, (row, _, _) in zip(probes, probe):
        save(paths[task], row)
    remaining = [t for t in tasks if not paths[t].exists()]
    peak = max(p for _,p,_ in probe)
    workers = min(len(remaining), capacity(peak))
    print("Pending tasks:", len(remaining), "workers:", workers, flush=True)
    if remaining:
        with ctx.Pool(workers, initializer=worker_init, maxtasksperchild=1 if peak>6 else 10) as pool:
            for i, (task, result) in enumerate(pool.imap_unordered(tagged, remaining, chunksize=1), 1):
                save(paths[task], result[0])
                if i % 10 == 0 or i == len(remaining):
                    print(i, "/", len(remaining), task, flush=True)
    rows = [json.loads(paths[t].read_text()) for t in tasks]
    assert all(r["task"] == list(t) for r, t in zip(rows,tasks))
    save(dest/(Path(script).stem+".json"), dict(lineage=lineage, protocol=spec, runs=rows))


def tagged(task):
    try:
        return task, timed(task)
    except Exception as ex:
        raise RuntimeError(f"Failed at {task!r}") from ex
