"""Exp. 5 uniform split menus and exact all-bundle optima for seven facts.

The large-graph diagnostic is separate from the matched calibration protocol.
All menus are generated from the graph and query identities alone. No menu
is used in training or in the construction of any index.
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys
from unittest.mock import patch
import warnings
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import exp5_matched_controls as mc
from experiments.exp5_basis_audit import GRAPHS
from experiments.exp5_matched_controls import a, proto

NATIVE = ("Linear-Tuple","QIRANA","ARIA","GQP")
ADAPTED = ("Closure-Sum","QIRANA-Cl","ARIA-Cl","OMQA-Shapley","FGSV")
INTERNAL = ("Legacy","ME")
TINY = {}


def diagnostic(kg,train,seed,m,name,pairs):
    """Use the three-tier diagnostic implementations. Supply every stored player."""
    focus = {ent for s in train for i in s.query_ids for ent in (kg.facts[i][0],kg.facts[i][2])}
    stored = kg.base_ids
    kw = dict(revenue_weight=.58,splitter_rate=.15)
    if name=="Linear-Tuple":
        return a.LinearTuplePricer(kg,active_pool_ids=stored).calibrate_demand(train)
    if name=="Closure-Sum":
        return a.ClosureSumPricer(kg).calibrate_demand(train)
    if name.startswith("QIRANA"):
        p=a.QIRANAPricer(kg,None,stored_ids=stored,support_size=m,closure_aware=name.endswith("-Cl"),
                         focus_entities=focus,seed=seed)
    elif name.startswith("ARIA"):
        p=a.ARIAPricer(kg,None,stored_ids=stored,closure_aware=name.endswith("-Cl"))
    elif name=="GQP":
        p=a.GQPPricer(kg,None,stored_ids=stored,num_cuts=m,seed=seed)
    elif name=="OMQA-Shapley":
        p=a.OMQAShapleyPricer(kg,None,stored_ids=stored,num_perms_per_target=48,max_targets=350,seed=seed)
    elif name=="FGSV":
        p=a.FGSVAdaptedPricer(kg,None,active_pool_ids=sorted(stored),
                               num_antithetic_pairs=pairs,seed=seed)
        assert p.raw_pool_set==set(stored)
    else:
        raise ValueError(name)
    return p.calibrate_demand(train,**kw)


def exact(prices,closure):
    """Shortest paths on unions of raw bundles, then minimum over entailing unions.

    Costs are nonnegative. A null bundle can pad any single purchase to two.
    Prices need not be monotone, subadditive or invariant under closure.
    """
    n=len(prices)
    assert n==len(closure) and prices[0]==0 and min(prices)>=0 and all(map(math.isfinite,prices))
    best=[math.inf]*n
    best[0]=0.
    chosen=[()]*n
    for x in range(n):
        for y in range(1,n):
            v=x|y
            cost=best[x]+prices[y]
            if cost<best[v]:
                best[v]=cost
                chosen[v]=chosen[x]+(y,)
    savings=[]
    for q in range(n):
        u=min((x for x in range(n) if q & ~closure[x]==0),key=best.__getitem__)
        savings.append(prices[q]-best[u])
    target=1+int(np.argmax(savings[1:]))
    u=min((x for x in range(n) if target & ~closure[x]==0),key=best.__getitem__)
    parts=chosen[u]+(0,)*max(0,2-len(chosen[u]))
    assert len(parts)>=2 and math.isclose(prices[target]-sum(prices[j] for j in parts),max(savings),abs_tol=1e-10)
    assert min(savings)>=-1e-10
    return dict(maximum=max(savings),savings=savings,witness=dict(target=target,parts=parts))


def unit_tests():
    # Empty padding, overlapping purchases, a cheaper strict superset, and
    # a three-purchase optimum that every two-purchase audit misses.
    for v in ([0.,1.,1.,6.,1.,6.,6.,9.],[0.,7.,8.,1.,4.,2.,3.,10.]):
        c=list(range(8))
        got=exact(v,c)
        gold=[v[q]-min(v[i]+v[j]+v[k] for i in c for j in c for k in c if q&~(i|j|k)==0)
              for q in c]
        assert gold==got["savings"]
    assert exact([0.,1.,1.,6.,1.,6.,6.,9.],list(range(8)))["maximum"]==6.
    # An indirect purchase establishes a target absent from the raw union.
    c=[0,1,2,7,4,5,6,7]
    assert exact([0.,1.,1.,5.,9.,6.,6.,9.],c)["savings"][4]==7.
    print("Exact split tests passed",flush=True)


def run(task):
    ds,seed=task
    tiny=ds in TINY
    if tiny:
        kg=TINY[ds]
        tr,_,te,tiers,delta,targets=a.generate_three_tier_market_cohorts(
            kg,sorted(kg.derivable_ids),n_train=300,n_test=600,seed=seed)
        eps=.8*delta
        m=128
        train=proto.canonical(kg,tr,False)
        raw=a.build_prism_index(kg,demand_samples=tr,num_samples=m,seed=seed)[0]
        sep,_=proto.freeze(kg,raw,train)
        queries=[tuple(i for i in range(7) if x>>i & 1) for x in range(128)]
        closure=[sum(1<<i for i in kg.forward_closure_ids(q)) for q in queries]
        assert all(not kg.is_internal_proj(i) for i in range(7))
    else:
        kg,tr,te,tiers,targets,eps=mc.cohorts(ds,seed)
        m=256
    candidates=mc.menu(kg,targets,te)
    out=dict(task=task,dataset=ds,seed=seed,eps=eps,m=m,stored=len(kg.base_ids),
             train=proto.sample_digest(tr),test=proto.sample_digest(te),
             menu_hash=proto.digest(list(candidates.items())),
             targets=list(map(int,targets)),menus=sum(map(len,candidates.values())),methods={})
    if tiny:
        out.update(closure=closure,index=proto.digest(proto.columns(sep)))
    pairs=40 if ds=="FB15k-237" else 48
    methods=(*NATIVE,*ADAPTED,*INTERNAL) if tiny else (*NATIVE,*ADAPTED,"FGSV-more")
    for name in methods:
        proto.check_memory()
        calls,mc_calls=[],[]
        fit={}
        orig=proto.baselines.milp
        fg=proto.baselines.compute_fgsv_group_score

        def observed(*args,**kwargs):
            opt=kwargs["options"].copy()
            assert "time_limit" not in opt
            opt["threads"]=1
            kwargs["options"]=opt.copy()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore",message=r"Unrecognized options detected.*threads.*")
                res=orig(*args,**kwargs)
            assert res.status in (0,1) and res.x is not None and np.all(np.isfinite(res.x)), res.message
            calls.append(dict(request=int(opt["node_limit"]),nodes=int(res.mip_node_count),
                              gap=float(res.mip_gap),status=int(res.status)))
            return res

        def observed_groups(*args,**kwargs):
            mc_calls.append((len(args[1]),int(kwargs["budget"])))
            return fg(*args,**kwargs)

        with patch.object(proto.baselines,"compute_fgsv_group_score",observed_groups):
            if name in INTERNAL:
                pr,fit=proto.fit_once(kg,sep,train,eps,seed,name,request=mc.REQUEST)
            else:
                with patch.object(proto.baselines,"milp",observed):
                    pr=diagnostic(kg,tr,seed,m,"FGSV" if name=="FGSV-more" else name,
                                  pairs*4 if name=="FGSV-more" else pairs)
            # Diagnostics have no enforced split bound. Compare each observation
            # with the same exogenous threshold below, allowing violations.
            r=mc.score(pr,te,tiers,candidates,eps,eps if name in INTERNAL else math.inf)
            r.update(calls=calls,exceeds=r["lb"]>eps+1e-6)
            if name.startswith("FGSV"):
                r.update(players=len(pr.raw_pool_set),active=len(pr.pool),
                         pairs=pr.num_antithetic_pairs,group_budget=pr.fgsv_budget)
            if tiny:
                p=[float(pr.price_ids(q)) for q in queries]
                assert all(p[i]==float(pr.price_ids(queries[i])) for i in reversed(range(128)))
                opt=exact(p,closure)
                target_savings=[opt["savings"][1<<i] for i in targets]
                same_targets=max(opt["savings"][sum(1<<i for i in q)] for q in candidates)
                assert opt["maximum"]>=same_targets>=r["lb"]-1e-8
                if name in INTERNAL:
                    assert opt["maximum"]<=eps+1e-6
                r.update(prices=p,exact=opt,exact_on_menu_targets=same_targets,max_inference=max(target_savings),
                         exact_exceeds=opt["maximum"]>eps+1e-6)
            if name.startswith("FGSV"):
                r.update(group_calls=len(mc_calls),largest_local=max([n for n,b in mc_calls],default=0),
                         effective_budgets=sorted({b for n,b in mc_calls}))
        if fit:
            r.update(fit)
        out["methods"][name]=r
        del pr
    return out


def load():
    shapes={}
    for ds in proto.DATASETS:
        proto.LOADED[ds]=a.load_canonical_dataset(ds)
        kg=proto.LOADED[ds][0]
        shapes[ds]=(kg.num_facts,kg.num_derivations)
    triple=lambda c:(c,"r","1")
    for name,rules in GRAPHS.items():
        kg=a.HornKG(list(map(triple,"abcdef" if name=="parallel" else "abcd")),
                    [(tuple(map(triple,b)),triple(h)) for b,h in rules])
        assert kg.num_facts==7
        TINY[name]=kg
        shapes[name]=(kg.num_facts,kg.num_derivations)
    return shapes


if __name__=="__main__":
    unit_tests()
    if "--unit" in sys.argv:
        sys.exit()
    proto.check_memory()
    shapes=load()
    spec=dict(config=proto.CONFIG,datasets=list(shapes),seeds=proto.SEEDS,rules=GRAPHS,
              native=NATIVE,adapted=ADAPTED,controls=INTERNAL,internal_request=mc.REQUEST,
              helpers=proto.digest([inspect.getsource(v) for v in (mc.cohorts,mc.menu,mc.score)]),
              small="128 initial cuts, SepCut for both internal fits. All purchases and all nonempty targets.",
              large="Same menu and friction as the fixed-index comparison. All stored FGSV players.",
              extra="FGSV-more uses four times the paired sample setting. Record actual local budgets.")
    tasks=[(ds,s) for s in proto.SEEDS for ds in shapes]
    probes=[("FB15k-237",101),("UMLS",101)]+[(g,101) for g in TINY]
    proto.run_batch(__file__,run,tasks,probes,spec,shapes,"--probe" in sys.argv)
