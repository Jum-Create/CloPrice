"""Exp. 5. Paired deployment scores and one-factor sensitivity on fact bundles.

Use the same graph, requests, weights, cut indices, split alternatives and
friction distribution within each profile. Save each completed configuration
separately. The cut-free master never sees an index, fitted price or test row.
"""
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from importlib.metadata import version
import json
import math
import multiprocessing as mp
from pathlib import Path
from statistics import NormalDist
import sys
import time
from unittest.mock import patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import exp5_audit_protocol as proto, exp5_matched_controls as mc
from experiments.exp5_audit_protocol import a, solver, digest, sample_digest
from code import prism_index as index_module

REFERENCE = ROOT / "experiments" / "results"
DEST = REFERENCE
M0 = {**dict.fromkeys(proto.DATASETS, 256), mc.MULTI: 16}
DEFAULT = dict(alpha=.58, rho=.15, cap=.8, q=.85, reg=.0001, tv=.0001, ceilings="original", guard=True)
GRID = dict(alpha=[.25, .85], rho=[0., .5], cap=[0., .4, 1.2],
            q=[.5, .95, None], reg=[0., .01], tv=[0., .01],
            ceilings=["lognormal", "bimodal"])
ARMS = {"default": DEFAULT,
        "unregularized": dict(DEFAULT, rho=0., reg=0., tv=0., q=None, guard=False)}
for factor, levels in GRID.items():
    for value in levels:
        ARMS[f"{factor}={value}"] = {**DEFAULT, factor: value}
CERT = dict(objective_mode="surrogate", max_sep_rounds=12, time_limit_per_round=10.,
            node_limit=6000, use_exact_sep_milp=True)
FIT = dict(objective_mode="surrogate", enable_sepcut=True, enable_ordercut=True,
           ordercut_budget=128, strict_edb_only=True,
           enable_submodular_base=True, aggregate_bins=True, bin_width=.05,
           exact_zero_gap=False, deterministic_work_budget=True, enforce_time_limit=False,
           node_limit=1200)
SPEC = dict(settings=ARMS, seeds=proto.SEEDS, initial_cuts=M0, certificate=CERT,
            fit=FIT, mip_gap=solver.DEFAULT_MIP_REL_GAP, score_tolerance=1e-6,
            price_weight="request frequency in the original test rows",
            menu="common verified alternatives, 50% strategic, uniform friction from zero to twice the original cap",
            ceilings="training midranks, log sigma 0.75 or two equal log-scale components at 1 and 4 with sigma 0.18, weighted training mean fixed",
            indexing="freeze the original SepCut and OrderCut indices for ceiling shifts, permit the same fallback",
            q_reuse="no anchor rows on either candidate index",
            cost="concurrent elapsed seconds, including instrumentation, not isolated timing")
PAIRED, HIST = {}, {}
WORKERS = 1


def remap(train, test, mode):
    """Training-only monotone transport. Test rows use the same fitted map."""
    if mode == "original":
        return train, test
    v = np.sort([s.valuation for s in train])
    n = len(v)
    normal = NormalDist()

    def transform(x):
        lo = int(np.searchsorted(v, x, side="left"))
        hi = int(np.searchsorted(v, x, side="right"))
        p = max(.5/n, min(1. - .5/n, (lo + hi)/(2*n)))
        if mode == "lognormal":
            return math.exp(.75 * normal.inv_cdf(p))
        assert mode == "bimodal"
        # The inverse CDF of an equal mixture of two lognormals.
        left, right = -8., 8.
        for _ in range(60):
            t = (left + right)/2.
            if (normal.cdf(t/.18) + normal.cdf((t - math.log(4))/.18))/2. < p:
                left = t
            else:
                right = t
        return math.exp((left + right)/2.)

    scale = (math.fsum(s.weight*s.valuation for s in train) /
             math.fsum(s.weight*transform(s.valuation) for s in train))

    def convert(rows):
        return [a.BuyerDemandSample(s.query_ids, scale*transform(s.valuation), s.weight) for s in rows]

    return convert(train), convert(test)


def serial(original, args, kwargs):
    proto.check_memory()
    opts = dict(kwargs["options"], threads=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Unrecognized options detected.*threads.*")
        return original(*args, **dict(kwargs, options=opts))


def number(x):
    return float(x) if x is not None and math.isfinite(x) else None


def certificate(kg, train, alpha, eps):
    """Trace master duals separately from split separation, including limits."""
    master, separation = [], Counter()
    original = solver.milp

    def trace(*args, **kwargs):
        r = serial(original, args, kwargs)
        if "node_limit" in kwargs["options"]:
            assert kwargs["options"]["node_limit"] == CERT["node_limit"]
            dual = number(getattr(r, "mip_dual_bound", None))
            master.append(dict(status=int(r.status), dual=None if dual is None else -dual,
                               primal=None if r.x is None else -float(r.fun),
                               nodes=number(getattr(r, "mip_node_count", None))))
        else:
            separation[str(r.status)] += 1
        return r

    with patch.object(solver, "milp", trace):
        out = solver.compute_full_lattice_certificate(kg, train, eps_arb=eps,
                                                       revenue_weight=alpha, **CERT)
    assert len(master) == out["sep_rounds"] > 0
    duals = [r["dual"] for r in master if r["dual"] is not None and r["status"] in (0, 1)]
    # Never replace an absent dual with a primal incumbent.
    safe = sum(s.weight*s.valuation for s in train)/sum(s.weight for s in train)
    bound = min(duals) if duals else safe
    same = abs(out["ub_lat"] - bound) < 1e-9
    assert math.isfinite(bound) and bound > 0.
    return dict(ub=bound, source="solver_dual" if duals else "weighted_ceiling",
                tight=bool(duals and same and out["certified_exact"]),
                primal=out["primal_lat"], masters=master, separation=dict(separation),
                n_closures=out["num_unique_closures"], n_splits=out["num_split_cuts"],
                seconds=out["elapsed_sec"], train=sample_digest(train), alpha=alpha, eps=eps)


def anchor_info(z, threshold):
    return dict(rows=0 if z is None else len(z), q=float(threshold),
                masks=None if z is None else digest(z.tobytes()))


def anchors(kg, idx, rows):
    z = np.vstack([idx.hit_vector_ids(s.query_ids) for s in rows]) > .5
    return anchor_info(*solver.compute_edb_anchor_constraints(
        kg, idx, rows, z, edb_quantile=.85, strict_edb_only=True))


@lru_cache(maxsize=1)
def setup(ds, seed):
    """Validate exact samples and index against the frozen matched controls."""
    ref, old = PAIRED[ds, seed], HIST[ds, seed]
    kg, train, test, tiers, targets, eps = mc.cohorts(ds, seed)
    assert (sample_digest(train), sample_digest(test)) == (ref["train"], ref["test"])
    assert list(targets) == ref["targets"] and eps == ref["eps"] == old["eps_mid"]
    assert len(train) <= 320 and all(s.valuation > 0 and s.weight > 0 for s in train)
    idx = a.build_prism_index(kg, demand_samples=train, num_samples=M0[ds], seed=seed)[0]
    sep, oc = proto.freeze(kg, idx, train)
    order = proto.deficit(kg, oc, train)
    assert order == ref["targeted"]["order"]
    assert order["num_unique_closures"] == old["deficit_raw"]["num_unique_closures"]
    oc_hash = digest(proto.columns(oc))
    assert oc_hash == ref["targeted"]["index"]
    assert digest(proto.columns(sep)) == ref["shared"]["index"]
    pool = mc.menu(kg, targets, test)
    assert digest(list(pool.items())) == ref["menu_hash"]
    checks = [anchors(kg, cur, train) for cur in (oc, sep)]
    for check, name in zip(checks, ("targeted", "shared")):
        assert check == ref[name]["fits"]["ME"]["anchor"]
    diag = dict(added_order_cuts=oc.num_samples-sep.num_samples,
                initial_spurious=ref["sep_order"]["spurious_order_pairs"],
                remaining_spurious=order["spurious_order_pairs"])
    return kg, train, test, tiers, eps, idx, sep, oc, pool, checks, diag, oc_hash


def fitted(kg, train, idx, sep, oc, diag, settings, eps):
    calls, inputs, statistics = [], [], {}
    original, prior = solver.milp, solver.compute_edb_anchor_constraints

    def trace(*args, **kwargs):
        opts = kwargs["options"]
        assert "time_limit" not in opts and opts["node_limit"] == FIT["node_limit"]
        assert opts["mip_rel_gap"] == SPEC["mip_gap"]
        r = serial(original, args, kwargs)
        log = dict(presolve=opts.get("presolve", True), matrix=proto.matrix_digest(kwargs),
                   nodes=number(getattr(r, "mip_node_count", None)), status=int(r.status),
                   gap=number(getattr(r, "mip_gap", None)), incumbent=r.x is not None)
        if r.x is not None:
            assert r.status in (0, 1) and np.isfinite(r.x).all()
            con, box = kwargs["constraints"], kwargs["bounds"]
            activity = con.A @ r.x
            ix = r.x[np.asarray(kwargs["integrality"]) != 0]
            log.update(integrality_error=float(np.max(abs(ix-np.rint(ix)), initial=0.)),
                       primal=-float(r.fun), violation=float(max(
                0., max(activity-con.ub), max(con.lb-activity), max(r.x-box.ub), max(box.lb-r.x))))
            log.update(row_warning=log["violation"] > 1.1e-5 or log["integrality_error"] > 1.1e-5)
        log["overrun"] = log["nodes"] is not None and log["nodes"] > FIT["node_limit"]
        calls.append(log)
        return r

    def observed_anchor(*args, **kwargs):
        z, cap = prior(*args, **kwargs)
        inputs.append(anchor_info(z, cap))
        return z, cap

    cfg = settings
    prior_on = cfg["q"] is not None
    with ExitStack() as stack:
        stack.enter_context(patch.object(solver, "milp", trace))
        stack.enter_context(patch.object(solver, "compute_edb_anchor_constraints", observed_anchor))
        if cfg["ceilings"] != "original":
            # Only the cut selection is frozen, including the alternative
            # dictionary's cut prefix. All weights and priors are fitted anew.
            stack.enter_context(patch.object(solver, "augment_canonical_separating_cuts", return_value=sep))
            stack.enter_context(patch.object(solver, "augment_order_preserving_cuts", return_value=(oc, diag)))
        fit = solver.learn_sbms_me(idx, train, kg=kg, revenue_weight=cfg["alpha"],
            eps_arb=eps, splitter_rate=cfg["rho"], anchor_reg=cfg["reg"], tv_reg=cfg["tv"],
            enable_deductive_guard=cfg["guard"], enable_edb_prior=prior_on,
            edb_quantile=cfg["q"] if prior_on else .85,
            stats_out=statistics, **FIT)
    assert np.array_equal(fit.masks, oc.masks) and fit.num_samples == oc.num_samples
    assert statistics["spurious_pairs_after"] == diag["remaining_spurious"]
    assert statistics["spurious_pairs_before"] == diag["initial_spurious"]
    assert statistics["added_ordercuts"] == diag["added_order_cuts"]
    assert fit.syn_cap == eps and fit.price_ids(()) == 0.
    assert (fit.weights >= 0).all() and fit.synergy_mode == "maxitive"
    assert not fit._has_submodular or (fit.sub_betas >= 0).all()
    solves = [c for c in calls if c["presolve"]]
    assert len(solves) in (1, 2) and (len(solves) == 1 or diag["added_order_cuts"] > 0)
    assert len(inputs) == (len(solves) if prior_on else 0)
    assert all(c["incumbent"] or (c["presolve"] and i+1 < len(calls)
               and not calls[i+1]["presolve"]) for i, c in enumerate(calls))
    assert statistics["incumbent_source"] in ("primary", "sepcut_fallback_beats_capped_oc")
    chosen = int(statistics["incumbent_source"] != "primary")
    successful = [c for c in calls if c["incumbent"]]
    assert len(successful) == len(solves)
    assert abs(successful[chosen]["primal"] - statistics["objective"]) < 1e-8
    assert chosen == int(len(solves) == 2 and successful[1]["primal"] > successful[0]["primal"] + 1e-9)
    info = dict(calls=calls, anchors=inputs, selected=chosen, solves=len(solves),
                total_nodes=(sum(c["nodes"] for c in calls)
                             if all(c["nodes"] is not None for c in calls) else None),
                linear_active=int((fit.weights > 1e-11).sum()),
                **{k: statistics[k] for k in ("objective", "mip_gap", "stop_status",
                    "num_sub_features_act", "num_sub_features_cand", "num_jump_patterns",
                    "num_unique_sigs", "num_hasse_edges", "m_final", "total_sec")})
    return fit, info


def catalog(train, test, pool):
    queries = dict.fromkeys(tuple(map(int, s.query_ids)) for s in train+test)
    for q, candidates in pool.items():
        queries[q] = None
        for split in candidates:
            for part in split:
                queries[part] = None
    return list(queries)


def price_scores(kg, fit, train, test, tiers, pool, eps0, eps, alpha):
    # Keep the per-query prices and row weights to allow independent rescoring.
    queries = catalog(train, test, pool)
    p = {q: float(fit.price_ids(q)) for q in queries}
    padding = max(abs(v-fit.price_ids(tuple(sorted(kg.forward_closure_ids(q))))) for q, v in p.items())
    assert padding <= 1e-10 and min(p.values()) >= 0.
    score = solver.eval_functional_surrogate(fit.price_ids, train, alpha)
    weights = np.asarray([s.weight for s in train], float)
    weights /= weights.sum()
    v = np.asarray([s.valuation for s in train])
    posted = np.asarray([p[tuple(s.query_ids)] for s in train])
    scale = float(v.min()/(v.min()+1.e-6))

    def objective(tol, factor=1.):
        price = factor*posted
        return float(weights @ ((price <= v+tol)*(alpha*np.minimum(price,v)+(1.-alpha)*v)))

    assert abs(score - objective(1e-6)) < 1e-9
    assert objective(0., scale) >= scale*score - 1e-8
    hold = mc.score(fit, test, tiers, pool, eps0, eps)
    # The shared helper returns a supplementary test score at fixed alpha=.58.
    hold["test_score_alpha58"] = hold.pop("test_score")
    test_w = np.array([s.weight for s in test], float)
    hold["excluded_pct"] = float(100.*np.average(
        [p[tuple(s.query_ids)] > s.valuation+1e-9 for s in test], weights=test_w))
    return dict(j=score, strict=objective(0.), scaled=objective(0., scale),
                j_1em9=objective(1e-9), scale=scale, padding=padding,
                price=list(p.values()), test=hold)


def profile_rows(train, test, pool):
    queries = catalog(train, test, pool)
    numbers = {q:j for j,q in enumerate(queries)}
    splits = [[numbers[q], [[numbers[part] for part in split] for split in candidates]]
              for q, candidates in pool.items()]
    return dict(queries=queries, splits=splits, request=[numbers[tuple(s.query_ids)] for s in train+test],
                weights=[float(s.weight) for s in train+test], n_train=len(train))


def run(task):
    ds, seed, arm = task
    started = time.perf_counter()
    proto.check_memory()
    kg, original, holdout, tiers, eps0, idx, sep, oc, pool, checks, diag, index = setup(ds, seed)
    cfg = ARMS[arm]
    train, test = remap(original, holdout, cfg["ceilings"])
    eps = eps0 if cfg["cap"] == .8 else cfg["cap"]*(eps0/.8)
    reuses = all(DEFAULT[k] == cfg[k] for k in ("alpha", "cap", "ceilings")) and arm != "default"
    result = dict(task=task, train=sample_digest(train), test=sample_digest(test),
                  eps=eps, friction=eps0, index=index, workers=WORKERS)
    if arm == "default":
        result.update(profile=profile_rows(train, test, pool), order=diag, anchors=checks,
                      menu=PAIRED[ds, seed]["menu_hash"])
    if arm.startswith("q=") and not any(item["rows"] for item in checks):
        return dict(**result, reuse="default")
    if not reuses:
        result["certificate"] = certificate(kg, train, cfg["alpha"], eps)
    if cfg["ceilings"] != "original" or arm == "default":
        result["values"] = [float(s.valuation) for s in train+test]
    fit, info = fitted(kg, train, idx, sep, oc, diag, cfg, eps)
    if arm == "default":
        assert info["anchors"] == checks[:info["solves"]]
        assert info["calls"][0]["matrix"] == PAIRED[ds, seed]["targeted"]["fits"]["ME"]["solver"]["matrix"]
    result["fit"] = info
    result["metrics"] = price_scores(kg, fit, train, test, tiers, pool, eps0, eps, cfg["alpha"])
    if "certificate" in result:
        assert result["metrics"]["scale"]*result["metrics"]["j"] <= result["certificate"]["ub"] + 1e-5
    proto.check_memory()
    result.update(seconds=time.perf_counter()-started, peak_gib=a.get_peak_rss_mb()/1024)
    return result


def prepare():
    global PAIRED, HIST
    proto.check_memory()
    files = [REFERENCE / f"{stem}.json" for stem in ("exp5_matched_controls", "exp10_qcsp_bridge_audit")]
    matched, old = [json.loads(p.read_text()) for p in files]
    PAIRED = {(r["dataset"], r["seed"]): r for r in matched["runs"] if r["m"] == M0[r["dataset"]]}
    graphs = {**old["suite_b1_cut_budget_certificate"]["datasets"],
              mc.MULTI: old["suite_c_multihop_ordercut_ablation"]["multihop_3hop_kg"]}
    HIST = {(ds,r["seed"]):r for ds,g in graphs.items() for r in g[f"m={M0[ds]}"]["per_seed"]}
    assert len(PAIRED) == len(HIST) == 50
    for ds in proto.DATASETS:
        proto.LOADED[ds] = a.load_canonical_dataset(ds)
        proto.check_memory()
    graphs = {d:obj[0] for d,obj in proto.LOADED.items()}
    graphs[mc.MULTI] = a.build_multihop_blindspot_kg(8)[0]
    shapes = {d:(kg.num_facts,kg.num_derivations) for d,kg in graphs.items()}
    meta = a.build_run_lineage(shapes)
    native = index_module._C_LIB
    meta["backend"] = dict(implementation="C99" if native is not None else "NumPy",
                           sha256=digest(Path(native._name).read_bytes()) if native is not None else None)
    assert meta["datasets"] == matched["lineage"]["datasets"]
    meta["graph_sha256"] = {d:digest([kg.facts, [list(map(int,b)) for b in kg.deriv_bodies],
                                    [list(map(int,h)) for h in kg.head_to_derivs]]) for d,kg in graphs.items()}
    meta["reference_sha256"] = {p.name:digest(p.read_bytes()) for p in files}
    meta["audit_source_sha256"] = {p.name:digest(p.read_bytes()) for p in
           (Path(__file__), Path(a.__file__), Path(proto.__file__), Path(mc.__file__),
            ROOT / "experiments" / "exp2_market_and_cq.py")}
    meta["versions"] = {k:version(k) for k in ("numpy","scipy","scikit-learn","threadpoolctl")}
    meta["data_sha256"] = {name:digest((ROOT/"experiments"/"data"/name).read_bytes())
                           for name in matched["lineage"]["data_sha256"]}
    assert meta["data_sha256"] == matched["lineage"]["data_sha256"]
    return meta


def tagged(task):
    try:
        return task, run(task)
    except Exception as exc:
        raise RuntimeError(f"Failed at {task}") from exc


def validate_bounds(rows):
    profiles = {tuple(r["task"]):r for r in rows}
    for r in rows:
        ds, seed, arm = r["task"]
        base = profiles[ds, seed, "default"]
        cfg = ARMS[arm]
        reused = "reuse" in r
        assert reused == (arm.startswith("q=") and not any(x["rows"] for x in base["anchors"]))
        owner = r if "certificate" in r else base
        c = owner["certificate"]
        metrics = (base if reused else r)["metrics"]
        assert (r["train"],cfg["alpha"],r["eps"]) == (c["train"],c["alpha"],c["eps"])
        assert r["friction"] == base["eps"] and r["index"] == base["index"]
        assert max(metrics["strict"], metrics["scaled"], metrics["scale"]*metrics["j"]) <= c["ub"]+1e-5
        r["bound_arm"] = owner["task"][2]


def main():
    global WORKERS
    if not __debug__:
        raise RuntimeError("Protocol assertions must be enabled")
    meta = prepare()
    source = {k:v["sha256_12"] for k,v in meta["code_files"].items()}
    key = digest([SPEC, source, meta["backend"], meta["solver_defaults"], meta["versions"], meta["reference_sha256"],
                  meta["data_sha256"], meta["audit_source_sha256"], meta["graph_sha256"]])
    root = DEST.parent / "runs" / ("deployment-"+key[:20])
    root.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(exist_ok=True, parents=True)
    profiles = [(ds, s) for s in proto.SEEDS for ds in ("FB15k-237", "Syn-Equity", "UMLS", "Kinship", mc.MULTI)]
    tasks = [(ds,s,arm) for arm in ARMS for ds,s in profiles]
    paths = {t:root/(digest(t)+".json") for t in tasks}
    ctx = mp.get_context("fork")
    probe = tasks[0]
    if not paths[probe].exists():
        with ctx.Pool(1, initializer=proto.worker_init) as pool:
            result = pool.apply(run, (probe,))
        proto.save(paths[probe], result)
    first = json.loads(paths[probe].read_text())
    peak = first["peak_gib"]
    print("Probe",probe,"seconds",first["seconds"],"peak GiB",peak,
          "fit",first["fit"]["stop_status"],"UB",first["certificate"]["source"],
          "key",key[:20],flush=True)
    if "--probe" in sys.argv:
        return
    pending = [t for t in tasks if not paths[t].exists()]
    print("Tasks remaining",len(pending),flush=True)
    while pending:
        WORKERS = min(len(pending), proto.capacity(peak))
        wave, pending = pending[:3*WORKERS], pending[3*WORKERS:]
        print("Workers",WORKERS,"wave",len(wave),"from",wave[0],flush=True)
        with ctx.Pool(WORKERS, initializer=proto.worker_init, maxtasksperchild=1 if peak>6 else 8) as pool:
            for i, (task, result) in enumerate(pool.imap_unordered(tagged, wave), 1):
                proto.save(paths[task], result)
                peak = max(peak,result.get("peak_gib",0.))
                if i%10==0 or i==len(wave):
                    print("Completed",len(tasks)-len(pending)-len(wave)+i,task,"peak",peak,flush=True)
    rows = [json.loads(paths[t].read_text()) for t in tasks]
    assert all(row["task"] == list(t) for row,t in zip(rows,tasks))
    validate_bounds(rows)
    proto.save(DEST / (Path(__file__).stem+".json"), dict(protocol=SPEC, lineage=meta, runs=rows))


if __name__ == "__main__":
    main()
