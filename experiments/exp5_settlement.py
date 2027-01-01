"""Retain the exact coefficients of the 50 default fits for integer settlement.

This diagnostic scores the same training rows and verifies that every stored
cut is closed on the full ground graph. Evaluation reuses the deployment upper bounds. A separate check resolves
separation using only infeasibility or a sufficient finite dual for negatives.
The companion reader checks identity with the original default prices.
"""
from fractions import Fraction
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from code.settlement import ExactSettlement, retention_scale
from experiments import exp5_deployment as deploy
from experiments.exp5_audit_protocol import a, digest, sample_digest
from experiments import exp5_audit_protocol as proto

GRID = 100
ETA = Fraction(1, 10**6)
SPEC = dict(settings=deploy.DEFAULT, initial_cuts=deploy.M0, seeds=proto.SEEDS,
            fit=deploy.FIT, units_per_dollar=GRID, tolerance=[ETA.numerator,ETA.denominator],
            interpretation="exact rational value of each retained binary64 coefficient",
            charges="ceiling of scaled base plus floor of scaled premium")


def ratio(value):
    return [value.numerator, value.denominator]


def record(ds, seed):
    started = time.monotonic()
    proto.check_memory()
    kg, train, test, _, eps, idx, sep, oc, pool, checks, diag, index = deploy.setup(ds,seed)
    fit, info = deploy.fitted(kg,train,idx,sep,oc,diag,deploy.DEFAULT,eps)
    assert info["calls"][0]["matrix"] == deploy.PAIRED[ds,seed]["targeted"]["fits"]["ME"]["solver"]["matrix"]
    assert info["anchors"] == checks[:info["solves"]]
    # For every rule, every bit of the head must be present in its body.
    # A zero head mask needs no work. Check all other heads, including auxiliaries.
    inspected = 0
    for h in np.flatnonzero(np.any(fit.masks,axis=1)):
        for rule in kg.head_to_derivs[int(h)]:
            body = fit.hit_words_ids(kg.deriv_bodies[rule])
            assert not np.any(fit.masks[h] & ~body)
            inspected += 1
    columns = proto.columns(fit)
    assert digest(columns) == index
    queries = deploy.catalog(train,test,pool)
    scale = retention_scale((r.valuation for r in train), units_per_dollar=GRID, tolerance=ETA)
    full = ExactSettlement(fit,units_per_dollar=GRID)
    retained = ExactSettlement(fit,units_per_dollar=GRID,scale=scale)
    exact = [full.exact_ids(q) for q in queries]
    direct = [full.charge_ids(q) for q in queries]
    paid = [retained.charge_ids(q) for q in queries]
    for q,x,c,r in zip(queries,exact,direct,paid):
        closed = tuple(sorted(kg.forward_closure_ids(q)))
        assert full.exact_ids(closed) == x and retained.charge_ids(closed) == r
        assert abs(c - GRID*x)<1 and abs(r - GRID*scale*x)<1
    raw = [float(fit.price_ids(q)) for q in queries]
    # Independent check of the numerical stopping test, one bound per distinct
    # (training profile, objective, cap). The deployment comparison retains
    # its original upper bounds, scores, timing and stopping records.
    recheck = {}
    for arm,cfg in deploy.ARMS.items():
        if arm != "default" and cfg["alpha"] == .58 and cfg["cap"] == .8 and cfg["ceilings"] == "original":
            continue
        rows,_ = deploy.remap(train,test,cfg["ceilings"])
        cap = eps if cfg["cap"] == .8 else cfg["cap"]*(eps/.8)
        recheck[arm] = deploy.certificate(kg,rows,cfg["alpha"],cap)
    assert len(recheck) == 8
    proto.check_memory()
    return dict(dataset=ds,seed=seed,index=index,train=sample_digest(train),test=sample_digest(test),
                menu=digest(list(pool.items())),queries=digest(queries),eps=eps,fit=info,
                columns=columns,nonzero_head_checks=inspected,recheck=recheck,
                weights=list(map(float,fit.weights)),
                groups=[[list(map(int,group)),float(cap),float(beta)] for (group,cap),beta in
                        zip(fit.sub_features,fit.sub_betas,strict=True)],
                jumps=[[list(map(int,group)),float(val)] for group,val in
                       zip(fit.conjunctions,fit.gamma,strict=True)],
                raw=raw,exact=list(map(ratio,exact)),scale=ratio(scale),
                direct=direct,retained=paid,
                peak_gib=a.get_peak_rss_mb()/1024,seconds=time.monotonic()-started)


def call(task):
    return task,record(*task)


def main():
    if not __debug__:
        raise RuntimeError("Checks require Python assertions")
    meta = deploy.prepare()
    rel = "code/settlement.py"
    meta["code_files"][rel] = dict(sha256_12=digest((ROOT/rel).read_bytes())[:12])
    meta["audit_source_sha256"][Path(__file__).name] = digest(Path(__file__).read_bytes())
    inputs = {k:meta[k] for k in ("datasets","versions","backend","reference_sha256",
               "solver_defaults","audit_source_sha256","graph_sha256","data_sha256")}
    key = digest([SPEC,inputs,{k:v["sha256_12"] for k,v in meta["code_files"].items()}])
    root = deploy.DEST.parent / "runs" / ("settlement-"+key[:20])
    root.mkdir(parents=True, exist_ok=True)
    deploy.DEST.mkdir(parents=True, exist_ok=True)
    tasks = [(g,seed) for seed in proto.SEEDS for g in
             ("FB15k-237","Syn-Equity","UMLS","Kinship",deploy.mc.MULTI)]
    paths = {t:root/(digest(t)+".json") for t in tasks}
    first = tasks[0]
    ctx = mp.get_context("fork")
    if not paths[first].exists():
        with ctx.Pool(1,initializer=proto.worker_init) as pool:
            _,res = pool.apply(call,(first,))
        proto.save(paths[first],res)
    probe = json.loads(paths[first].read_text())
    peak = probe["peak_gib"]
    print("Probe",first,"seconds",probe["seconds"],"peak GiB",peak,"key",key[:20],flush=True)
    if "--probe" in sys.argv:
        return
    pending = [t for t in tasks if not paths[t].exists()]
    while pending:
        workers = min(len(pending),proto.capacity(peak))
        wave,pending = pending[:3*workers],pending[3*workers:]
        print("Workers",workers,"wave",len(wave),flush=True)
        with ctx.Pool(workers,initializer=proto.worker_init,maxtasksperchild=4) as pool:
            for t,res in pool.imap_unordered(call,wave):
                proto.save(paths[t],res)
                peak = max(peak,res["peak_gib"])
        print("Completed",len(tasks)-len(pending),"of",len(tasks),flush=True)
    rows = [json.loads(paths[t].read_text()) for t in tasks]
    assert [(r["dataset"],r["seed"]) for r in rows] == tasks
    proto.save(deploy.DEST/(Path(__file__).stem+".json"),
               dict(protocol=SPEC,lineage=meta,runs=rows))


if __name__ == "__main__":
    main()
