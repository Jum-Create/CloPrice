"""Paired index diagnostics and FB15k-237 player-pool sensitivity. Run from repository root."""
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import exp10_qcsp_bridge_audit as a
import numpy as np

GRAPHS = {
    "parallel": [("ab","g"), ("cd","g"), ("ef","g")],
    "chain": [("ab","e"), ("ec","f"), ("fd","g")],
    "diamond": [("ab","e"), ("cd","f"), ("e","g"), ("f","g")],
    "cycle": [("ab","e"), ("ec","f"), ("f","e"), ("fd","g"), ("bc","g")],
}
FB = "FB15k-237"


def enumerate_basis(kg):
    n = kg.num_facts
    worlds = []
    for mask in range(1 << n):
        x = frozenset(i for i in range(n) if mask >> i & 1)
        if x == set(kg.forward_closure_ids(tuple(sorted(x)))):
            worlds.append(x)
    top = frozenset(range(n))
    cuts = set()
    for f in top:
        avoiding = [x for x in worlds if f not in x]
        cuts.update(top-x for x in avoiding if not any(x < y for y in avoiding))
    # Independent characterization by a unique upper cover.
    assert cuts == {top-x for x in worlds if sum(
        not any(x < z < y for z in worlds) for y in worlds if x < y) == 1}
    return worlds, cuts


def basis(name, seed, m):
    triple = lambda c: (c, "r", "1")
    kg = a.HornKG(list(map(triple, "abcdef" if name=="parallel" else "abcd")), [
        (tuple(map(triple, b)), triple(h)) for b, h in GRAPHS[name]])
    assert kg.num_facts == 7
    worlds, cuts = enumerate_basis(kg)
    qs = [tuple(sorted(x)) for x in worlds]
    values = np.array([10 * sum(bool(x & h) for h in cuts) / len(cuts) for x in worlds])
    samples = [a.BuyerDemandSample(q, float(y), 1.) for q,y in zip(qs, values) if q]
    workload = [s for s in samples if len(s.query_ids)<=2]
    if m:
        idx = a.build_prism_index(kg, demand_samples=workload, num_samples=m, seed=seed)[0]
    else:
        mat = np.zeros((7, (len(cuts)+63)//64), dtype=np.uint64)
        for j,h in enumerate(sorted(map(sorted,cuts))):
            mat[h,j//64] |= np.uint64(1 << (j%64))
        idx = a.PRISMBitsetPricer(kg.fact_to_id, mat, np.ones(len(cuts)))

    def measure(p):
        cols = [frozenset(np.flatnonzero(p.masks[:,j//64] & np.uint64(1 << (j%64))))
                for j in range(p.num_samples)]
        assert set(cols) <= cuts
        stats = {}
        fit = a.learn_sbms_me(p, samples, kg=kg, eps_arb=0, objective_mode="mae",
                anchor_reg=0, tv_reg=0, enable_sepcut=False, enable_ordercut=False,
                enable_edb_prior=False, stats_out=stats)
        assert stats["stop_status"] == "optimal"
        err = np.abs([fit.price_ids(q) for q in qs] - values)
        assert abs(err[1:].mean()-stats["objective"]) < 1e-6
        local = a.measure_order_embedding_deficit(kg,p,[s.query_ids for s in workload])
        return dict(workload_spur=local["spurious_order_rate"], columns=len(cols), distinct=len(set(cols)), recall=len(set(cols))/len(cuts),
                    mae=float(err[1:].mean()), worst=float(err.max()), status=stats["stop_status"],
                    **a.measure_order_embedding_deficit(kg,p,qs))
    row = dict(graph=name, seed=seed, m=m, worlds=len(qs), full_size=len(cuts))
    if not m:
        row["full"] = measure(idx)
        assert row["full"]["mae"] < 1e-7 and not row["full"]["spurious_order_pairs"]
    else:
        row["raw"] = measure(idx)
        sep = a.augment_canonical_separating_cuts(kg,idx,workload)
        row["sep"] = measure(sep)
        oc,_ = a.augment_order_preserving_cuts(kg,sep,workload)
        row["oc"] = measure(oc)
    return row


def fgsv(seed):
    kg, _, _, meta = loaded[FB]
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    tr, _, te, tiers, delta, targets = a.generate_three_tier_market_cohorts(kg,tids,seed=seed)
    out = dict(seed=seed, eps=.8*delta)
    for label,limit in [("restricted",60),("uncapped",None),("all_stored",None)]:
        pool = set(targets)
        sizes = []
        for tid in targets:
            ids = kg.extract_backward_cone(tid, max_cone_size=limit)[0]
            sizes.append(len(ids))
            pool.update(ids)
        for s in tr:
            pool.update(s.query_ids)
        players = sorted(kg.base_ids if label=="all_stored" else pool & kg.base_ids)
        p = a.FGSVAdaptedPricer(kg, active_pool_ids=players, num_antithetic_pairs=40,
                seed=seed).calibrate_demand(tr, revenue_weight=.58,splitter_rate=.15)
        out[label] = dict(players=len(players), active=len(p.pool), cone_sizes=sizes,
                **a.evaluate_heldout_with_audit(kg,p,te,tiers,targets,.8*delta))
        del p
    return out


def worker(task):
    a._worker_init()
    a.check_memory_soft_fuse(fuse, "paired audit")
    t = time.monotonic()
    r = fgsv(task[0]) if len(task)==1 else basis(*task)
    a.check_memory_soft_fuse(fuse, "paired audit")
    return r, a.get_peak_rss_mb(), time.monotonic()-t


def usage():
    for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines():
        if line.startswith('usage_usec '):
            return int(line.split()[1])


if __name__ == "__main__":
    cg = a.read_cgroup_v2_budget()
    fuse = .75*cg["m_quota_gib"]
    loaded = {FB:a.load_canonical_dataset(FB)}
    assert loaded[FB][0].num_facts == 306156
    ctx = mp.get_context("fork")
    with ctx.Pool(1) as pool:
        probe = pool.map(worker, [(a.SEEDS_10[0],), ("cycle",101,16), ("cycle",0,0)])
    print([(p[1],p[2]) for p in probe],flush=True)
    if "--probe" in sys.argv:
        sys.exit()
    tasks = [(s,) for s in a.SEEDS_10[1:]] + [(g,0,0) for g in GRAPHS if g!="cycle"]
    tasks += [(g,s,m) for m in [4,8,16,32,64,128,256] for s in a.SEEDS_10
              for g in GRAPHS if (g,s,m)!=("cycle",101,16)]
    cg = a.read_cgroup_v2_budget()
    cpu = cg["c_avail"]
    if Path('/sys/fs/cgroup/cpu.stat').exists():
        u = usage()
        time.sleep(1)
        cpu = max(1, math.floor(.85*cg["c_quota"])-math.ceil((usage()-u)/1e6))
    peak = max(p[1] for p in probe)/1024
    w = min(cpu, int(cg["m_avail_gib"]/peak), 4 if peak>6 else cpu)
    assert w>0
    print(w,peak,flush=True)
    with ctx.Pool(w) as pool:
        rows = [p[0] for p in probe + pool.map(worker,tasks,chunksize=1)]
    kg = loaded[FB][0]
    lineage = a.build_run_lineage({FB:(kg.num_facts,kg.num_derivations)})
    lineage["audit_source_sha256"] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (Path(__file__),Path(a.__file__))}
    result = dict(lineage=lineage, rules=GRAPHS, fgsv=[r for r in rows if "eps" in r],
                  basis=[r for r in rows if "graph" in r])
    dest = ROOT/"experiments"/"results"/"exp5_basis_audit.json"
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
