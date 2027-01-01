"""Validate the default workload comparison with an exact upper bound.

The numerical LP proposes nonnegative multipliers on verified covers and
strict price implications. Only their rational evaluation is used as a
certificate. The inputs are the original, unbinned training requests,
ceilings, weights, rule sets and caps. No cut index, quote or solver bound
is used for multiplier selection. Supports need not be exhaustive.
"""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import exp5_audit_protocol as proto
from experiments import exp5_deployment as deploy
from experiments.exp5_audit_protocol import a, digest
from theory.workload_bound import upper_bound

ROUNDS = 32
GRID = 10**12
ALPHA = F(29,50)
SPEC = dict(alpha=[29,50], max_rounds=ROUNDS, multiplier_denominator=GRID,
            seeds=proto.SEEDS, source="default unbinned fact bundle training rows",
            components="exact rational value of each binary64 ceiling, weight and split cap",
            method="finite linear program with strict threshold implications and rational re-evaluation")
PROFILES = {}
GRAPHS = {}


def ratio(x):
    return [x.numerator,x.denominator]


def training(row):
    """Remove everything except the original grouped training data and policy cap."""
    pf = row["profile"]
    n = pf["n_train"]
    qs = [tuple(pf["queries"][j]) for j in pf["request"][:n]]
    rows = list(zip(qs,row["values"][:n],pf["weights"][:n],strict=True))
    assert digest(rows) == row["train"]
    groups = defaultdict(list)
    for query,v,w in rows:
        groups[query].append((F(v),F(w)))
    keys = sorted(groups)
    return row["train"],F(row["eps"]),keys,[groups[q] for q in keys]


def design(groups):
    mass = sum(w for obs in groups for v,w in obs)
    vmax = max(v for obs in groups for v,w in obs)
    return [[(v,ALPHA*w/mass,(1-ALPHA)*v*w/mass) for v,w in obs] for obs in groups],vmax


def constraints(kg,qs,ep):
    """All inclusions, nondominated pairs and a subset of direct rule covers."""
    X=[frozenset(kg.forward_closure_ids(r)) for r in qs]
    U=list(range(len(X)))
    cuts=set()
    for a in U:
        for b in U:
            if a!=b and X[a]<=X[b]:
                cuts.add((a,(b,)))
    for a,b in combinations(U,2):
        if X[a]<=X[b] or X[b]<=X[a]:
            continue
        join=frozenset(kg.forward_closure_ids(tuple(X[a]|X[b])))
        for u in U:
            if not X[u]<=X[a] and not X[u]<=X[b] and X[u]<=join:
                cuts.add((u,(a,b)))
    single={next(iter(s)):i for i,s in enumerate(X) if len(s)==1}
    for i,s in enumerate(X):
        for h in sorted(s):
            for rid in kg.head_to_derivs[h][:8]:
                B=kg.expand_visible_body(kg.deriv_bodies[rid])
                if any(b not in single for b in B):
                    continue
                I=tuple(sorted({single[b] for b in B}))
                if len(I)<3 or i in I:
                    continue
                if X[i]<=set(kg.forward_closure_ids(tuple(b for j in I for b in qs[j]))):
                    cuts.add((i,I))
    return [(q,I,F(0) if len(I)==1 else ep) for q,I in sorted(cuts)]


def triples(kg,qs,ep,hull):
    """Look for additional covers using mean prices from the LP relaxation."""
    prices = [sum(float(p)*mass for (p,_),mass in hull[u]) for u in range(len(qs))]
    X = [set(kg.forward_closure_ids(q)) for q in qs]
    extra = []
    for u,q in enumerate(qs):
        limit = prices[u]-float(ep)-1.e-7
        if limit <= 0:
            continue
        cone = set(q)
        for atom in q:
            if kg.head_to_derivs[atom]:
                cone.update(kg.extract_backward_cone(atom)[0])
        candidates = [j for j,x in enumerate(X) if j!=u and x & cone and not set(q)<=x and prices[j]<limit]
        for i,j,k in combinations(candidates,3):
            if prices[i]+prices[j]+prices[k]>=limit:
                continue
            if set(q)<=kg.forward_closure_ids(X[i]|X[j]|X[k]):
                extra.append((u,(i,j,k),ep))
                break
    return extra


def points(g,vmax,cs):
    """Yield breakpoints and admissible right limits of each local contribution."""
    levels=[{F(0),vmax}|{v for v,_,_ in obs} for obs in g]
    incidence=defaultdict(list)
    for i,(q,I,b,t) in enumerate(cs):
        T=b+sum(t) if t else None
        if t:
            levels[q].add(T)
        incidence[q].append((i,1,T))
        for j,v in enumerate(I):
            if t:
                levels[v].add(t[j])
            incidence[v].append((i,-1,t[j] if t else None))
    for q,obs in enumerate(g):
        for p in sorted(levels[q]):
            if p>vmax or p<0:
                continue
            for right in range(1 if p==vmax else 2):
                score=sum((a*p+c for v,a,c in obs if p<v or (p==v and not right)),F(0))
                coeff=[(i,s*(p if t is None else int((p,right)>(t,0)))) for i,s,t in incidence[q]]
                yield q,p,right,score,coeff

def getmul(g,vmax,cs):
    """Minimize the sum of local epigraph variables plus price-slack constants."""
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix
    m,n=len(cs),len(g)
    c=[0. if t else float(b) for u,I,b,t in cs]+[1.]*n
    rows,cols,vals=[],[],[]
    rhs=[]
    loc=[]
    for q,p,right,score,coeff in points(g,vmax,cs):
        r=len(rhs)
        for i,v in coeff:
            if v:
                rows.append(r)
                cols.append(i)
                vals.append(-float(v))
        rows.append(r)
        cols.append(m+q)
        vals.append(-1.)
        loc.append((q,p,right))
        rhs.append(-float(score))
    A=csc_matrix((vals,(rows,cols)),shape=(len(rhs),m+n))
    out=deploy.serial(linprog,(c,),dict(A_ub=A,b_ub=rhs,method="highs",options={},
                                             bounds=[(0,None)]*m+[(None,None)]*n))
    if not out.success:
        raise ArithmeticError(f"LP failed, no certificate emitted: {out.message}")
    mul=[(cs[i],F(int(round(x*GRID)),GRID)) for i,x in enumerate(out.x[:m]) if round(x*GRID)>0]
    hull=defaultdict(list)
    for (q,p,right),r in zip(loc,out.ineqlin.marginals):
        if r<-1.e-8:
            hull[q].append(((p,right),-r))
    return mul,hull,out.fun

def excess(U,cs,vmax):
    """Find threshold implications violated by the current mixture of endpoints."""
    new=[]
    levels={q:sorted({F(0)}|{x for (x,r),w in v}) for q,v in U.items()}
    def prob(q,t):
        return sum(w for z,w in U[q] if z>(t,0))
    rates={q:[(t,prob(q,t)) for t in Q] for q,Q in levels.items()}
    for q,I,b in cs:
        for combo in product(*(rates[i] for i in I)):
            r=sum(w for t,w in combo)
            if r>=1.-1.e-7:continue
            t=tuple(t for t,w in combo)
            T=b+sum(t)
            if T>=vmax:continue
            if prob(q,T)>r+1.e-7:
                new.append((q,I,b,t))
    return new


def search(kg,qs,ep,g,vmax):
    cs = constraints(kg,qs,ep)
    terms = [(*r,()) for r in cs]
    # When there is one supporting bundle its ceiling is a useful threshold.
    for q,I,b in cs:
        if len(I)==1:
            terms.extend((q,I,b,(v,)) for v in sorted({v for v,w,y in g[I[0]] if v<vmax}))
    seen = set(terms)
    complete = False
    for rid in range(ROUNDS):
        proto.check_memory()
        mul,hull,val = getmul(g,vmax,terms)
        if rid==ROUNDS-1:
            break
        extra = [row for row in excess(hull,cs,vmax) if row not in seen]
        if not extra:
            for q,I,b in triples(kg,qs,ep,hull):
                if (q,I,b,()) not in seen:
                    cs.append((q,I,b))
                    extra.append((q,I,b,()))
        if not extra:
            complete = True  # candidate search only, never an optimality claim
            break
        terms.extend(extra)
        seen.update(extra)
    return mul,val,dict(rounds=rid+1,search_stopped=complete,lp_terms=len(terms),covers=len(cs))


def proof(kg,target,seeds):
    """Topologically ordered Horn proof, with one ground rule per new head."""
    known = set(seeds)
    need = set(target)-known
    if not need:
        return []
    queue = sorted(known)
    derivation = {}
    for f in queue:
        for r in kg.prem_to_derivs[f]:
            h = int(kg.deriv_heads[r])
            if h in known:
                continue
            body = list(map(int,kg.deriv_bodies[r]))
            if all(i in known for i in body):
                known.add(h)
                queue.append(h)
                derivation[h] = [int(r),h,body]
        if need<=known:
            break
    if not need<=known:
        raise ValueError("A proposed cover has no Horn proof")
    out = []
    for h,row in reversed(list(derivation.items())):
        if h in need:
            out.append(row)
            need.update(row[2])
    return list(reversed(out))


def solve_profile(task):
    t0 = time.monotonic()
    proto.check_memory()
    ds,seed = task
    kg = GRAPHS[ds]
    train,ep,queries,groups = PROFILES[task]
    g,vmax = design(groups)
    mul,obj,diagnostics = search(kg,queries,ep,g,vmax)
    supports = sorted({(u,I) for (u,I,b,t),w in mul})
    covers = []
    for u,I in supports:
        steps = proof(kg,queries[u],set().union(*(queries[j] for j in I)))
        covers.append([u,list(I),steps])
    terms = [[u,list(I),list(map(ratio,t)),ratio(w)] for (u,I,b,t),w in mul]
    check = set(supports)
    value = upper_bound(groups,ALPHA,ep,terms,lambda u,I: (u,I) in check)
    # This agreement only checks the numerical search. Store the rational result.
    if abs(float(value)-obj)>1.e-6:
        raise ArithmeticError("Rational and numerical evaluation disagree")
    proto.check_memory()
    return task,dict(dataset=ds,seed=seed,train=train,cap=ratio(ep),upper=ratio(value),
                     terms=terms,proofs=covers,diagnostics=diagnostics,
                     elapsed=time.monotonic()-t0,peak_gib=a.get_peak_rss_mb()/1024)


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions for checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--inputs",type=Path,default=deploy.REFERENCE/"exp5_deployment.json",
                        help="deployment result or its directory of source-keyed checkpoints")
    args = parser.parse_args()
    meta = deploy.prepare()
    rel = "theory/workload_bound.py"
    meta["code_files"][rel] = dict(sha256_12=digest((ROOT/rel).read_bytes())[:12])
    meta["audit_source_sha256"][Path(__file__).name] = digest(Path(__file__).read_bytes())
    GRAPHS.update({ds:obj[0] for ds,obj in proto.LOADED.items()})
    GRAPHS[deploy.mc.MULTI] = a.build_multihop_blindspot_kg(8)[0]
    tasks = [(ds,s) for s in proto.SEEDS for ds in
             ("FB15k-237","Syn-Equity","UMLS","Kinship",deploy.mc.MULTI)]
    if args.inputs.is_dir():
        source = [json.loads((args.inputs/(digest([d,s,"default"])+".json")).read_text())
                  for d,s in tasks]
    else:
        raw = json.loads(args.inputs.read_text())
        assert meta["graph_sha256"] == raw["lineage"]["graph_sha256"]
        source = [r for r in raw["runs"] if r["task"][2]=="default"]
        del raw
    assert len(source)==len(tasks)
    for row in source:
        d,s,arm = row["task"]
        assert arm=="default" and (d,s) in tasks and (d,s) not in PROFILES
        PROFILES[d,s] = training(row)
    del source
    meta["profile_sha256"] = digest([[d,s,PROFILES[d,s][0],ratio(PROFILES[d,s][1])] for d,s in tasks])
    inputs = {k:meta[k] for k in ("datasets","versions","backend","reference_sha256",
               "solver_defaults","audit_source_sha256","graph_sha256","data_sha256","profile_sha256")}
    key = digest([SPEC,inputs,{k:v["sha256_12"] for k,v in meta["code_files"].items()}])
    root = deploy.DEST.parent / "runs" / ("rational-"+key[:20])
    root.mkdir(parents=True,exist_ok=True)
    deploy.DEST.mkdir(parents=True,exist_ok=True)
    paths = {t:root/(digest(t)+".json") for t in tasks}
    ctx = mp.get_context("fork")
    first = tasks[0]
    if not paths[first].exists():
        with ctx.Pool(1,initializer=proto.worker_init) as pool:
            _,result = pool.apply(solve_profile,(first,))
        proto.save(paths[first],result)
    probe = json.loads(paths[first].read_text())
    peak = probe["peak_gib"]
    print("Probe",first,"seconds",probe["elapsed"],"peak GiB",peak,
          "terms",len(probe["terms"]),"key",key[:20],flush=True)
    if args.probe:
        return
    pending = [t for t in tasks if not paths[t].exists()]
    while pending:
        workers = min(len(pending),proto.capacity(peak))
        wave,pending = pending[:6*workers],pending[6*workers:]
        print("Workers",workers,"wave",len(wave),flush=True)
        with ctx.Pool(workers,initializer=proto.worker_init,maxtasksperchild=8) as pool:
            for t,result in pool.imap_unordered(solve_profile,wave):
                proto.save(paths[t],result)
                peak = max(peak,result["peak_gib"])
        print("Completed",len(tasks)-len(pending),"of",len(tasks),flush=True)
    rows = [json.loads(paths[t].read_text()) for t in tasks]
    for t,row in zip(tasks,rows):
        assert (row["dataset"],row["seed"])==t
        assert row["train"]==PROFILES[t][0] and row["cap"]==ratio(PROFILES[t][1])
    proto.save(deploy.DEST/(Path(__file__).stem+".json"),dict(protocol=SPEC,lineage=meta,runs=rows))


if __name__ == "__main__":
    main()
