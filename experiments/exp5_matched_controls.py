"""Exp. 5 fixed-index calibration and equal-space OrderCut controls.

Run from the repository root. The controlled cohorts use existing fitted models.
No coefficient, solver outcome, test valuation, or split witness enters index selection.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import exp5_audit_protocol as proto
from experiments.exp5_audit_protocol import a, solver

MULTI = "3-Hop"
METHODS = ("Dual", "Proxy", "Pair", "Legacy", "Pos", "ME")
STRICT = ("XOS", "Linear", "ME")
M = (16, 32, 64, 128, 256)
# HiGHS can overrun its requested limit by a node at a restart. Apply the
# same headroom to every method and assert the actual count is <= 1200.
REQUEST = 1180


def cohorts(ds, seed):
    if ds == MULTI:
        kg, tops, partials, bases = a.build_multihop_blindspot_kg(8)
        tr, _, te, tiers, delta = a.generate_multihop_cohorts(kg, tops, partials, bases, seed)
        return kg, tr, te, tiers, tops, .8*delta
    kg, _, _, meta = proto.LOADED[ds]
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    tr, _, te, tiers, delta, targets = a.generate_three_tier_market_cohorts(
        kg, tids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed)
    return kg, tr, te, tiers, targets, .8*delta


def menu(kg, targets, test):
    """Common, price-independent, sound menu. Every split is closure checked."""
    questions = {(int(t),) for t in targets}
    questions.update(tuple(sorted(set(map(int, s.query_ids)))) for s in test)
    out = {}
    for q in sorted(questions):
        supports = {q}
        if len(q) == 1 and kg.head_to_derivs[q[0]]:
            for d in kg.head_to_derivs[q[0]]:
                supports.add(tuple(sorted(set(kg.expand_visible_body(kg.deriv_bodies[d])))))
            cone = set(kg.extract_backward_cone(q[0])[0])
            supports.add(tuple(sorted(i for i in cone & kg.base_ids
                                      if i != q[0] and not kg.is_internal_proj(i))))
        splits = set()
        for b in sorted(supports):
            if len(b)<2 or (len(q)==1 and q[0] in b):
                continue
            if not set(q).issubset(kg.forward_closure_ids(b)):
                continue
            assert not any(kg.is_internal_proj(i) for i in b)
            splits.add(tuple((i,) for i in b))
            splits.add(tuple(sorted((b[:len(b)//2], b[len(b)//2:]))))
            for j in range(len(b)):
                splits.add(tuple(sorted(((b[j],), b[:j]+b[j+1:]))))
        for split in splits:
            union = sorted({x for part in split for x in part})
            assert len(split) >= 2 and all(split) and set(q) <= kg.forward_closure_ids(union)
        out[q] = sorted(splits)
    return out


def score(pricer, test, tiers, candidates, friction, eps):
    @lru_cache(None)
    def price(q):
        return float(pricer.price_ids(q))
    cheapest = {}
    lower, witness = 0., None
    for q, pool in candidates.items():
        direct = price(q)
        cheapest[q] = direct
        for split in pool:
            cost = sum(price(part) for part in split)
            cheapest[q] = min(cheapest[q], cost)
            if direct-cost > lower:
                lower = direct-cost
                witness = dict(q=q, parts=split, direct=direct, cost=cost)
    assert lower <= eps + 1e-6, (lower, eps, witness)
    metrics = solver.evaluate_market_metrics(
        pricer.price_ids, test, eval_tiers=tiers, strategic_mix=.50,
        sybil_friction_eps=friction,
        split_cost_fn=lambda q,p: cheapest[tuple(sorted(set(q)))])
    return dict(test_score=solver.eval_functional_surrogate(pricer.price_ids, test, .58),
                posted=metrics["posted_revenue"], dwl=metrics["dwl_rate_pct"],
                menu_revenue=metrics["mixed_50_revenue"], lb=lower, witness=witness)


def fresh(kg, sep, train, k, seed):
    """Append exactly k previously absent distinct ConeCut columns, in draw order."""
    cols = proto.columns(sep)
    seen = set(cols)
    added, used = [], 0
    for j in range(1000):
        if len(added) == k:
            break
        proto.check_memory()
        batch = a.build_prism_index(kg, demand_samples=train,
            num_samples=max(64,4*k), seed=seed+1000000+1009*j)[0]
        used += batch.num_samples
        for h in proto.columns(batch):
            if h not in seen:
                added.append(h)
                seen.add(h)
                if len(added) == k:
                    break
    if len(added) != k:
        raise RuntimeError(("Could not fill the distinct-cut control", k, len(added)))
    return proto.packed(kg, cols+added), used


def run(task):
    ds, m, seed = task
    kg, tr, test, tiers, targets, eps = cohorts(ds, seed)
    train = proto.canonical(kg, tr, False)
    assert proto.sample_digest(proto.canonical(kg, tr, True)) == proto.sample_digest(
        solver.aggregate_demand_samples(train))
    assert eps > 0.
    raw = a.build_prism_index(kg, demand_samples=tr, num_samples=m, seed=seed)[0]
    sep, oc = proto.freeze(kg, raw, train)
    k = oc.num_samples-sep.num_samples
    candidates = menu(kg, targets, test)
    row = dict(task=task, dataset=ds, m=m, seed=seed, eps=eps,
               train=proto.sample_digest(tr), test=proto.sample_digest(test),
               n_train=len(tr), n_test=len(test), targets=list(map(int, targets)),
               menu_hash=proto.digest(list(candidates.items())),
               menus=sum(map(len, candidates.values())), sep_added=sep.num_samples-m, added=k)

    def evaluate(idx, methods, cap, plain=False):
        cols = proto.columns(idx)
        out = dict(cuts=len(cols), distinct=len(set(cols)), index=proto.digest(cols),
                   order=proto.deficit(kg,idx,train), fits={})
        for name in methods:
            try:
                pr, info = proto.fit_once(kg, idx, train, cap, seed, name, plain=plain, request=REQUEST)
                info.update(score(pr, test, tiers, candidates, eps, cap))
                info["sensitivity"] = proto.sensitivity(pr,test)
                if plain:
                    info["train_sensitivity"] = proto.sensitivity(pr,train)
                    info["score_minus_primal"] = info["train_score"]-info["solver"]["primal"]
                out["fits"][name] = info
            except Exception as exc:
                raise RuntimeError((task, name, cap, len(cols))) from exc
        results = list(out["fits"].values())
        assert all(r["anchor"] == results[0]["anchor"] and r["guard"] == results[0]["guard"]
                   for r in results)
        if "Pos" in methods:
            assert out["fits"]["Pos"]["dictionary"] == out["fits"]["ME"]["dictionary"]
        assert proto.digest(proto.columns(idx)) == out["index"]
        return out

    # Neutral shared dictionary (only SepCut), and separate strict-epsilon block.
    competition = (m==256 and ds!=MULTI) or (m==16 and ds==MULTI)
    if competition:
        row["shared"] = evaluate(sep, METHODS, eps)
        row["zero"] = evaluate(sep, STRICT, 0.)
        row["plain"] = evaluate(sep, ("Pos","ME"), eps, plain=True)
        assert row["shared"]["index"] == row["plain"]["index"]
        assert row["shared"]["index"] == row["zero"]["index"]
        assert row["shared"]["fits"]["ME"]["anchor"] == row["zero"]["fits"]["ME"]["anchor"]
    row["sep_order"] = proto.deficit(kg,sep,train)
    if k:
        other, draws = fresh(kg, sep, tr, k, seed)
        row["targeted"] = evaluate(oc, ("ME",), eps)
        row["random"] = evaluate(other, ("ME",), eps)
        assert row["targeted"]["cuts"] == row["random"]["cuts"]
        assert row["targeted"]["distinct"] == row["random"]["distinct"]
        assert row["targeted"]["fits"]["ME"]["anchor"]["q"] == row["random"]["fits"]["ME"]["anchor"]["q"]
        row["random_batch_draws"] = draws
    else:
        # Identity by construction. No second solve, no implicit exclusion of ties.
        assert np.array_equal(oc.masks, sep.masks)
        if competition:
            row["targeted"] = {**row["shared"], "fits":{"ME":row["shared"]["fits"]["ME"]}}
        else:
            row["targeted"] = evaluate(sep, ("ME",), eps)
        row["random"] = row["targeted"]
        row["random_batch_draws"] = 0
    return row


if __name__ == "__main__":
    proto.check_memory()
    for ds in proto.DATASETS:
        proto.LOADED[ds] = a.load_canonical_dataset(ds)
    shapes = {d:(kg.num_facts, kg.num_derivations) for d,(kg,*_) in proto.LOADED.items()}
    kg = a.build_multihop_blindspot_kg(8)[0]
    shapes[MULTI] = (kg.num_facts,kg.num_derivations)
    tasks = [(ds, m, s) for m in reversed(M) for s in proto.SEEDS for ds in (*proto.DATASETS,MULTI)]
    tasks.sort(key=lambda t: (0 if (t[0]==MULTI and t[1]==16) else 1 if t[1]==256 else 2))
    probes = [(d,256,101) for d in ("FB15k-237", "Syn-Equity")] + [(MULTI,16,101)]
    proto.run_batch(__file__, run, tasks, probes, dict(
            config=proto.CONFIG, common_node_request=REQUEST, datasets=list(shapes), m=M, seeds=proto.SEEDS,
            shared="same SepCut index, single deterministic MILP, no refinement or retry",
            positive=METHODS, zero=STRICT,
            plain="Pos vs ME uses the same unbinned score with rho and regularization zero, guard and anchor on",
            zero_note="XOS also runs LP searches (<=64), UBP cap and a 1e-5 MILP penalty",
            space="OrderCut or fresh distinct ConeCut draws after identical SepCut prefix",
            menu="same verified splits and friction uniform on [0,2*training_eps] in all arms, half strategic",
            eps="0.80 x training premium, except zero arm"), shapes, "--probe" in sys.argv)
