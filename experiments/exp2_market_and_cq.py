#!/usr/bin/env python3
"""
Experiment 2 (§7.3–7.4): 10-Seed Three-Tier Deductive Market Welfare, Strategic Revenue
(Explicit Friction vs. Zero-Friction), Pareto Frontier, Real Untruncated 1-3 Hop SPARQL BGP
(`DuckDB` Why-Provenance + Acyclic Yannakakis `uint64` DP + Multi-Account BGP Split Audit),
and Real-KG Ablation / Hyperparameter / Rule-Confidence Sensitivity Sweeps.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.baselines import (
    ARIAPricer,
    ClosureSumPricer,
    FGSVAdaptedPricer,
    GQPPricer,
    LinearTuplePricer,
    OMQAShapleyPricer,
    QIRANAPricer,
    learn_cdkt_xos,
    learn_dual_irls_mobius,
    learn_proxyspex_mobius,
)
from code.horn_engine import ConjunctiveQuery, HornKG, STAR_PROJ_PREFIX
from code.prism_index import (
    BuyerDemandSample,
    build_prism_index,
    check_memory_soft_fuse,
    evaluate_acyclic_bgp_cut_masks_yannakakis,
)
from code.prism_solver import evaluate_market_metrics, learn_prism
from code.redteam import audit_cq_split_attack, audit_target_split_attack
from experiments.datasets import build_run_lineage, build_syn_equity_benchmark, load_real_kg_benchmark


def generate_three_tier_market_cohorts(
    kg: HornKG,
    target_ids,
    n_train: int = 300,
    n_test: int = 600,
    wtp_dist: str = "uniform",
    seed: int = 42,
):
    """Generate realistic 3-tier market demand (`55% / 25% / 20%`):
      - 55% Tier-1 Local Buyers (single base fact {e_i}, valuation ~ v0);
      - 25% Tier-2 Partial-Subgraph Buyers (2..k-1 premise bundles without full entailment, valuation ~ |B|*v0);
      - 20% Tier-3 Inference Buyers (multi-hop target {f*}, valuation ~ k*v0 + Delta_inf, Delta_inf > 0).
    """
    rng = np.random.default_rng(seed)
    valid_targets = []
    premise_pool = []
    seen_p = set()
    partial_bundles = []

    # Prefer highest-arity (3-hop / multi-premise) visible targets when present so partial subgraph tier is richly exercised
    ranked_tids = sorted(
        [int(t) for t in target_ids if not kg.is_internal_proj(int(t))],
        key=lambda t: (-max((len(kg.deriv_bodies[d]) for d in kg.head_to_derivs[t]), default=0), t),
    )
    for tid in ranked_tids:
        multi_ds = [d for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2]
        if 1 <= len(multi_ds) <= 8:
            valid_targets.append(int(tid))
            for d in multi_ds[:3]:
                body = kg.expand_visible_body(kg.deriv_bodies[d])
                for p in body:
                    if p not in seen_p:
                        seen_p.add(p)
                        premise_pool.append(int(p))
                if len(body) >= 3:
                    for drop_i in range(len(body)):
                        sub = tuple(body[j] for j in range(len(body)) if j != drop_i)
                        if tid not in kg.forward_closure_ids(sub):
                            partial_bundles.append(sub)
            if len(valid_targets) >= 10:
                break

    if not valid_targets:
        valid_targets = [int(t) for t in ranked_tids[:8]]
        for tid in valid_targets:
            for d in kg.head_to_derivs[tid][:2]:
                for p in kg.expand_visible_body(kg.deriv_bodies[d]):
                    if p not in seen_p:
                        seen_p.add(p)
                        premise_pool.append(int(p))

    if not premise_pool:
        premise_pool = [i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)][:24]

    # Add non-entailing 2-fact base pairs if 3-hop partial bundles are scarce
    if len(partial_bundles) < 8 and len(premise_pool) >= 4:
        for _ in range(24):
            pair = tuple(sorted(rng.choice(premise_pool, size=2, replace=False).tolist()))
            cl_p = kg.forward_closure_ids(pair)
            if not any(t in cl_p for t in valid_targets):
                partial_bundles.append(pair)
    if not partial_bundles:
        partial_bundles = [(premise_pool[0],)]

    def draw_unit_and_delta():
        if wtp_dist == "uniform":
            v0 = float(rng.uniform(1.75, 2.35))
            delta = float(rng.uniform(5.2, 7.6))
        elif wtp_dist == "lognormal":
            v0 = float(np.clip(rng.lognormal(np.log(2.0), 0.22), 1.15, 3.6))
            delta = float(np.clip(rng.lognormal(np.log(6.2), 0.28), 3.0, 12.5))
        elif wtp_dist == "pareto_heavytail":
            v0 = float(np.clip(1.35 * (1.0 + rng.pareto(2.6) * 0.8), 1.35, 4.2))
            delta = float(np.clip(3.9 * (1.0 + rng.pareto(2.6) * 0.95), 3.9, 15.0))
        else:
            raise ValueError(wtp_dist)
        return v0, delta

    # Precompute min support arity for each valid target
    target_arity = {}
    for tid in valid_targets:
        ar = min(
            (len(kg.expand_visible_body(kg.deriv_bodies[d])) for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2),
            default=2,
        )
        target_arity[tid] = max(2, ar)

    def sample_split(n_samples: int):
        samples, tiers, deltas = [], [], []
        for _ in range(n_samples):
            u = rng.random()
            v0, delta = draw_unit_and_delta()
            if u < 0.55:
                pid = int(rng.choice(premise_pool))
                samples.append(BuyerDemandSample((pid,), v0, 1.0))
                tiers.append("local")
            elif u < 0.80:
                b_idx = int(rng.integers(0, len(partial_bundles)))
                sub = partial_bundles[b_idx]
                samples.append(BuyerDemandSample(sub, len(sub) * v0, 1.0))
                tiers.append("partial")
            else:
                tid = int(rng.choice(valid_targets))
                k_t = target_arity[tid]
                samples.append(BuyerDemandSample((tid,), k_t * 2.05 + delta, 1.0))
                tiers.append("inference")
                deltas.append(delta)
        return samples, tiers, (float(np.mean(deltas)) if deltas else 6.4)

    tr_s, tr_t, d_tr = sample_split(n_train)
    te_s, te_t, _d_te = sample_split(n_test)
    # Strictly training-only mean inference surplus `d_tr` (ZERO test-set leakage into eps_mid or calibration)
    return tr_s, tr_t, te_s, te_t, d_tr, valid_targets


_EXP2_CTX: dict = {}


def _market_seed_worker(args):
    wtp_dist, seed = args
    ds_name = _EXP2_CTX["ds_name"]
    kg = _EXP2_CTX["kg"]
    vals = _EXP2_CTX["vals"]
    target_ids = _EXP2_CTX["target_ids"]
    m_samples = _EXP2_CTX["m_samples"]
    tr_s, _tr_t, te_s, te_t, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=600, wtp_dist=wtp_dist, seed=seed
    )
    is_huge = kg.num_facts > 30_000
    focus_ents = {
        ent
        for s in tr_s
        for fid in s.query_ids
        for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
    }

    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_s, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    eps_mid = 0.80 * mean_delta
    rho_cal = 0.15
    rev_w = 0.58

    def eval_method(pricer_obj):
        split_cache = {}
        for tid in valid_targets:
            atk = audit_target_split_attack(kg, tid, pricer_obj, use_milp=True, num_bundles=2)
            split_cache[(tid,)] = atk.best_split_cost

        def split_fn(q_tup, p_dir):
            if q_tup in split_cache:
                return split_cache[q_tup]
            if len(q_tup) >= 2:
                return sum(float(pricer_obj.price_ids([x])) for x in q_tup)
            return p_dir

        m_res = evaluate_market_metrics(
            pricer_obj.price_ids, te_s, eval_tiers=te_t, split_cost_fn=split_fn, strategic_mix=0.50, sybil_friction_eps=eps_mid
        )
        max_lk = max((float(pricer_obj.price_ids([t])) - split_cache[(t,)] for t in valid_targets), default=0.0)
        m_res["max_target_leak"] = max(0.0, float(max_lk))
        return m_res

    check_memory_soft_fuse(48.0, f"exp2:market:{ds_name}:seed={seed}")
    methods_out = {}
    methods_out["Linear-Tuple"] = eval_method(LinearTuplePricer(kg, fact_values=None, active_pool_ids=kg.base_ids).calibrate_demand(tr_s))
    methods_out["Closure-Sum"] = eval_method(ClosureSumPricer(kg, fact_values=None).calibrate_demand(tr_s))
    methods_out["QIRANA"] = eval_method(
        QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods_out["QIRANA-Cl [Minimal Baseline Extension]"] = eval_method(
        QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods_out["ARIA"] = eval_method(
        ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods_out["ARIA-Cl [Minimal Baseline Extension]"] = eval_method(
        ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods_out["GQP"] = eval_method(
        GQPPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods_out["OMQA-Shapley [Minimal Baseline Extension]"] = eval_method(
        OMQAShapleyPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_perms_per_target=48, max_targets=350, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    if not is_huge:
        fgsv_p = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(kg.base_ids), num_antithetic_pairs=48, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    else:
        act_u = set(valid_targets)
        for tid in valid_targets:
            gids, _, _ = kg.extract_backward_cone(tid, max_cone_size=60)
            act_u.update(gids)
        for s in tr_s:
            act_u.update(s.query_ids)
        fgsv_p = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(act_u & kg.base_ids), num_antithetic_pairs=40, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    methods_out["FGSV [Minimal Baseline Extension]"] = eval_method(fgsv_p)

    methods_out["CDKT-XOS [Minimal Baseline Extension]"] = eval_method(
        learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    )
    methods_out["Dual-IRLS-Cap [Minimal Baseline Extension]"] = eval_method(
        learn_dual_irls_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods_out["ProxySPEX-Cap [Minimal Baseline Extension]"] = eval_method(
        learn_proxyspex_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=rho_cal, seed=seed)
    )
    methods_out["PRISM-1"] = eval_method(learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal))
    methods_out["PRISM-2"] = eval_method(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal))
    methods_out["PRISM"] = eval_method(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal))

    # Pareto curve sweep across normalized arbitrage budget eps / mean_delta in {0.0, 0.25, 0.50, 0.75, 1.0}
    pareto_sweep = {}
    if wtp_dist == "uniform":
        for ratio in [0.0, 0.25, 0.50, 0.75, 1.0]:
            eps_r = ratio * mean_delta
            p_r = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_r, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)
            pareto_sweep[f"{ratio:.2f}"] = {"eps_arb": float(eps_r), **eval_method(p_r)}

    return {"seed": seed, "mean_delta": mean_delta, "methods": methods_out, "pareto_sweep": pareto_sweep}


def benchmark_sparql_cq_workload(ds_name: str, kg: HornKG, vals: np.ndarray, target_ids, m_samples: int = 192, seed: int = 42) -> dict:
    """Evaluate genuine untruncated 1-hop selection, 2-hop join chain, and 3-hop star/chain SPARQL BGP /
    Conjunctive Queries via embedded `DuckDB` vectorized Why-Provenance + Acyclic Yannakakis `uint64` DP
    + Multi-Account BGP Decomposition Attacks across `UMLS`, `Kinship`, and `FB15k-237`!
    """
    rng = np.random.default_rng(seed)
    tr_s, _, _, _, mean_delta, valid_targets = generate_three_tier_market_cohorts(kg, target_ids, seed=seed)
    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_s, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    focus_ents = {
        ent
        for s in tr_s
        for fid in s.query_ids
        for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
    }
    eps_cq = 0.80 * mean_delta
    rev_w = 0.58
    rho_cal = 0.15
    is_huge = kg.num_facts > 30_000

    lin_p = LinearTuplePricer(kg, fact_values=None, active_pool_ids=kg.base_ids).calibrate_demand(tr_s)
    cs_p = ClosureSumPricer(kg, fact_values=None).calibrate_demand(tr_s)
    qirana_raw = QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    qirana_cl = QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    aria_raw = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    aria_cl = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    gqp_p = GQPPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    omqa_cal = OMQAShapleyPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_perms_per_target=48, max_targets=350, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    if not is_huge:
        fgsv_cal = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(kg.base_ids), num_antithetic_pairs=48, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    else:
        act_cq = set(valid_targets)
        for tid in valid_targets:
            gids, _, _ = kg.extract_backward_cone(tid, max_cone_size=60)
            act_cq.update(gids)
        for s in tr_s:
            act_cq.update(s.query_ids)
        fgsv_cal = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(act_cq & kg.base_ids), num_antithetic_pairs=40, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    xos_cal = learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    irls_cal = learn_dual_irls_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_cq, revenue_weight=rev_w, splitter_rate=rho_cal)
    spex_cal = learn_proxyspex_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_cq, revenue_weight=rev_w, splitter_rate=rho_cal, seed=seed)
    prism1_cal = learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    prism2_cal = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_cq, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    prism_cal = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_cq, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)

    # Construct 90 non-empty SPARQL BGP / CQ queries (30 1-hop, 30 2-hop join, 30 3-hop star/chain)
    # anchored on the active calibrated domain + background catalog with ZERO answer-count truncation via DuckDB!
    cqs_with_prov = []
    active_fids = list(dict.fromkeys(list(valid_targets) + [int(x) for s in tr_s for x in s.query_ids]))
    bg_fids = [int(t) for t in target_ids[:90] if not kg.is_internal_proj(int(t))] + [
        i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)
    ][:90]
    rng.shuffle(bg_fids)
    cand_fids = list(dict.fromkeys(active_fids + bg_fids))

    for fid in cand_fids:
        if sum(1 for x in cqs_with_prov if x[0] == "1-hop") >= 30:
            break
        s_c, r1, _ = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        cq = ConjunctiveQuery(("?o",), ((s_c, r1, "?o"),), name="bgp_1hop")
        res = kg.evaluate_cq_duckdb_provenance(cq)
        if len(res.answers) >= 1:
            cqs_with_prov.append(("1-hop", cq, res))

    for fid in cand_fids:
        if sum(1 for x in cqs_with_prov if x[0] == "2-hop") >= 30:
            break
        s_c, r1, y_c = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        for r2, mp_src in kg.rel_src_index.items():
            if r2.startswith(STAR_PROJ_PREFIX):
                continue
            if y_c in mp_src:
                cq2 = ConjunctiveQuery(("?z",), ((s_c, r1, "?y"), ("?y", r2, "?z")), name="bgp_2hop")
                res2 = kg.evaluate_cq_duckdb_provenance(cq2)
                if len(res2.answers) >= 1 and len(res2.union_fact_ids) <= 4000:
                    cqs_with_prov.append(("2-hop", cq2, res2))
                    break

    for fid in cand_fids:
        if sum(1 for x in cqs_with_prov if x[0] == "3-hop") >= 30:
            break
        s_c, r1, y_c = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        out_rels = [
            r_k
            for r_k, mp_s in kg.rel_src_index.items()
            if (not r_k.startswith(STAR_PROJ_PREFIX)) and (y_c in mp_s) and len(mp_s[y_c]) <= 40
        ]
        if len(out_rels) >= 2:
            cq3 = ConjunctiveQuery(
                ("?z", "?w"),
                ((s_c, r1, "?y"), ("?y", out_rels[0], "?z"), ("?y", out_rels[1], "?w")),
                name="bgp_3hop",
            )
            res3 = kg.evaluate_cq_duckdb_provenance(cq3)
            if len(res3.answers) >= 1 and len(res3.union_fact_ids) <= 4000:
                cqs_with_prov.append(("3-hop", cq3, res3))

    cq_vals = []
    for kind, _cq, res in cqs_with_prov:
        has_derived = any(len(kg.head_to_derivs[fid]) > 0 for fid in res.union_fact_ids)
        base_u = min(len(res.union_fact_ids), 8) * 2.05
        bonus = (mean_delta * 0.85) if (has_derived or kind in ("2-hop", "3-hop")) else 0.0
        cq_vals.append(base_u + bonus)

    subq_eval_cache = {}

    def eval_cq_pricer(p_obj):
        posted_rev, zf_rev, mix_rev, welf = 0.0, 0.0, 0.0, 0.0
        tot_v = float(np.sum(cq_vals))
        lats_us = []
        aprs = []
        leaks = []
        for (_kind, cq, res), v_q in zip(cqs_with_prov, cq_vals):
            t0_ns = time.perf_counter_ns()
            pr = float(p_obj.price_cq_provenance(res))
            lats_us.append((time.perf_counter_ns() - t0_ns) / 1000.0)

            atk = audit_cq_split_attack(kg, cq, res, p_obj, eval_cache=subq_eval_cache)
            sc = atk.best_split_cost
            aprs.append(atk.apr)
            leaks.append(atk.arbitrage_leak)

            honest_buy = pr <= v_q + 1e-9
            if honest_buy:
                posted_rev += pr
                welf += v_q

            # Zero-friction strategic buyer vs explicit-friction Uniform[0, 2*eps_cq] 50/50 mixed market
            zf_cost = min(pr, sc)
            if zf_cost <= v_q + 1e-9:
                zf_rev += zf_cost

            # Exact buyer-IR strategic split accounting matching `prism_solver.py:1744`, `exp8`, and `test_15`:
            # A strategic buyer splits iff `sc + tau <= v_q` AND `sc + tau < pr` (never crediting negative-utility splits).
            sav = max(0.0, pr - sc)
            tau_max = 2.0 * max(0.0, float(eps_cq))
            if sav <= 1e-9:
                strat_pay = pr if honest_buy else 0.0
            elif tau_max <= 1e-12:
                strat_pay = sc if (sc <= v_q + 1e-9) else 0.0
            else:
                upper_split_tau = max(0.0, min(tau_max, sav, max(0.0, v_q - sc)))
                prob_split_buy = upper_split_tau / tau_max
                prob_deterred = max(0.0, 1.0 - min(1.0, sav / tau_max))
                strat_pay = prob_deterred * (pr if honest_buy else 0.0) + prob_split_buy * sc
            mix_rev += 0.50 * (pr if honest_buy else 0.0) + 0.50 * strat_pay

        n_q = max(len(cqs_with_prov), 1)
        arr_lat = np.asarray(lats_us, dtype=np.float64) if lats_us else np.zeros(1)
        return {
            "cq_posted_revenue": float(posted_rev / n_q),
            "cq_mixed_50_revenue": float(mix_rev / n_q),
            "cq_zero_friction_strat_revenue": float(zf_rev / n_q),
            "cq_dwl_pct": float((tot_v - welf) / max(tot_v, 1e-9) * 100.0),
            "cq_mean_apr_pct": float(np.mean(aprs) * 100.0) if aprs else 0.0,
            "cq_max_leak": float(np.max(leaks)) if leaks else 0.0,
            "online_cq_price_us": float(np.mean(arr_lat)),
            "p50_us": float(np.percentile(arr_lat, 50)),
            "p95_us": float(np.percentile(arr_lat, 95)),
            "p99_us": float(np.percentile(arr_lat, 99)),
        }

    # Also benchmark Acyclic Yannakakis `uint64` Bit-Parallel Survival DP directly on PRISM!
    yan_lats = []
    yan_max_diff = 0.0
    for _kind, cq, res in cqs_with_prov:
        t_y0 = time.perf_counter_ns()
        yan_out = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq, prism_cal)
        if yan_out is not None:
            _ans_y, hw_yan = yan_out
            p_yan = prism_cal._price_from_hit_words(hw_yan)
        else:
            p_yan = float(prism_cal.price_cq_provenance(kg.evaluate_cq_duckdb_provenance(cq)))
        yan_lats.append((time.perf_counter_ns() - t_y0) / 1000.0)
        yan_max_diff = max(yan_max_diff, abs(p_yan - float(prism_cal.price_cq_provenance(res))))
    yan_arr = np.asarray(yan_lats, dtype=np.float64) if yan_lats else np.zeros(1)

    return {
        "num_cq_queries": len(cqs_with_prov),
        "max_answer_cardinality": int(max((len(x[2].answers) for x in cqs_with_prov), default=0)),
        "counts_by_shape": {
            k_sh: sum(1 for x in cqs_with_prov if x[0] == k_sh) for k_sh in ("1-hop", "2-hop", "3-hop")
        },
        "acyclic_yannakakis_dp": {
            "max_abs_price_diff_vs_duckdb_prov": float(yan_max_diff),
            "mean_us": float(np.mean(yan_arr)),
            "p50_us": float(np.percentile(yan_arr, 50)),
            "p95_us": float(np.percentile(yan_arr, 95)),
            "p99_us": float(np.percentile(yan_arr, 99)),
        },
        "methods": {
            "Linear-Tuple": eval_cq_pricer(lin_p),
            "Closure-Sum": eval_cq_pricer(cs_p),
            "QIRANA": eval_cq_pricer(qirana_raw),
            "QIRANA-Cl [Minimal Baseline Extension]": eval_cq_pricer(qirana_cl),
            "ARIA": eval_cq_pricer(aria_raw),
            "ARIA-Cl [Minimal Baseline Extension]": eval_cq_pricer(aria_cl),
            "GQP": eval_cq_pricer(gqp_p),
            "OMQA-Shapley [Minimal Baseline Extension]": eval_cq_pricer(omqa_cal),
            "FGSV [Minimal Baseline Extension]": eval_cq_pricer(fgsv_cal),
            "CDKT-XOS [Minimal Baseline Extension]": eval_cq_pricer(xos_cal),
            "Dual-IRLS-Cap [Minimal Baseline Extension]": eval_cq_pricer(irls_cal),
            "ProxySPEX-Cap [Minimal Baseline Extension]": eval_cq_pricer(spex_cal),
            "PRISM-1": eval_cq_pricer(prism1_cal),
            "PRISM-2": eval_cq_pricer(prism2_cal),
            "PRISM": eval_cq_pricer(prism_cal),
        },
    }


def aggregate_market_runs(runs):
    methods = list(runs[0]["methods"].keys())
    metrics = list(runs[0]["methods"][methods[0]].keys())
    summary = {}
    for m_name in methods:
        summary[m_name] = {}
        for k_met in metrics:
            arr = np.array([r["methods"][m_name][k_met] for r in runs], dtype=np.float64)
            summary[m_name][f"{k_met}_mean"] = float(np.mean(arr))
            summary[m_name][f"{k_met}_std"] = float(np.std(arr))

    pareto_agg = {}
    if runs[0]["pareto_sweep"]:
        for r_key in runs[0]["pareto_sweep"]:
            pareto_agg[r_key] = {}
            for k_met in runs[0]["pareto_sweep"][r_key]:
                arr = np.array([r["pareto_sweep"][r_key][k_met] for r in runs], dtype=np.float64)
                pareto_agg[r_key][f"{k_met}_mean"] = float(np.mean(arr))
                pareto_agg[r_key][f"{k_met}_std"] = float(np.std(arr))
    return summary, pareto_agg


def _noisy_wtp_seed_worker(s: int) -> dict:
    kg = _EXP2_CTX["kg"]
    tids = _EXP2_CTX["target_ids"]
    m_samp = _EXP2_CTX["m_samples"]
    tr_s, _tr_t, te_s, te_t, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, tids, n_train=300, n_test=600, wtp_dist="uniform", seed=s
    )
    rng_n = np.random.default_rng(9000 + s)
    noisy_tr = [
        BuyerDemandSample(q.query_ids, max(0.05, float(q.valuation * rng_n.uniform(0.85, 1.15))), q.weight)
        for q in tr_s
    ]
    focus_ents = {
        ent
        for q in noisy_tr
        for fid in q.query_ids
        for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
    }
    base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=noisy_tr, num_samples=m_samp, seed=s)
    eps_mid = 0.80 * mean_delta

    def eval_clean(pricer_obj):
        split_cache = {
            (tid,): audit_target_split_attack(kg, tid, pricer_obj, use_milp=True, num_bundles=2).best_split_cost
            for tid in valid_targets
        }
        def split_fn(q_tup, p_dir):
            if q_tup in split_cache:
                return split_cache[q_tup]
            if len(q_tup) >= 2:
                return sum(float(pricer_obj.price_ids([x])) for x in q_tup)
            return p_dir
        return evaluate_market_metrics(
            pricer_obj.price_ids, te_s, eval_tiers=te_t, split_cost_fn=split_fn, strategic_mix=0.50, sybil_friction_eps=eps_mid
        )

    m_out = {
        "Linear-Tuple": eval_clean(LinearTuplePricer(kg, fact_values=None, active_pool_ids=kg.base_ids).calibrate_demand(noisy_tr)),
        "Closure-Sum": eval_clean(ClosureSumPricer(kg, fact_values=None).calibrate_demand(noisy_tr)),
        "QIRANA": eval_clean(QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samp, closure_aware=False, focus_entities=focus_ents, seed=s).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "QIRANA-Cl [Minimal Baseline Extension]": eval_clean(QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samp, closure_aware=True, focus_entities=focus_ents, seed=s).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "ARIA": eval_clean(ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "ARIA-Cl [Minimal Baseline Extension]": eval_clean(ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "GQP": eval_clean(GQPPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_cuts=m_samp, seed=s).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "OMQA-Shapley [Minimal Baseline Extension]": eval_clean(OMQAShapleyPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_perms_per_target=48, max_targets=350, seed=s).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "FGSV [Minimal Baseline Extension]": eval_clean(FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(kg.base_ids), num_antithetic_pairs=48, seed=s).calibrate_demand(noisy_tr, revenue_weight=0.58, splitter_rate=0.15)),
        "CDKT-XOS [Minimal Baseline Extension]": eval_clean(learn_cdkt_xos(base_idx, noisy_tr, kg=kg, revenue_weight=0.58, enable_edb_prior=True, splitter_rate=0.15)),
        "Dual-IRLS-Cap [Minimal Baseline Extension]": eval_clean(learn_dual_irls_mobius(base_idx, noisy_tr, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, splitter_rate=0.15)),
        "ProxySPEX-Cap [Minimal Baseline Extension]": eval_clean(learn_proxyspex_mobius(base_idx, noisy_tr, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, splitter_rate=0.15, seed=s)),
        "PRISM-1": eval_clean(learn_prism(base_idx, noisy_tr, kg=kg, eps_arb=0.0, revenue_weight=0.58, mode="prism_1_eps0", splitter_rate=0.15)),
        "PRISM-2": eval_clean(learn_prism(base_idx, noisy_tr, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2", splitter_rate=0.15)),
        "PRISM": eval_clean(learn_prism(base_idx, noisy_tr, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_full", splitter_rate=0.15)),
    }
    return {"methods": m_out, "pareto_sweep": {}}


def _ablation_seed_worker(s: int) -> dict:
    kg = _EXP2_CTX["kg"]
    tids = _EXP2_CTX["target_ids"]
    m_samp = _EXP2_CTX["m_samples"]
    tr_s, _tr_t, te_s, te_t, mean_delta, valid_targets = generate_three_tier_market_cohorts(kg, tids, seed=s)
    base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=m_samp, seed=s)
    eps_mid = 0.80 * mean_delta

    def _ev(p_obj):
        split_cache = {
            (tid,): audit_target_split_attack(kg, tid, p_obj, use_milp=True, num_bundles=2).best_split_cost
            for tid in valid_targets
        }
        def split_fn(q_tup, p_dir):
            return split_cache.get(q_tup, sum(float(p_obj.price_ids([x])) for x in q_tup) if len(q_tup) >= 2 else p_dir)
        return evaluate_market_metrics(
            p_obj.price_ids, te_s, eval_tiers=te_t, split_cost_fn=split_fn, strategic_mix=0.50, sybil_friction_eps=eps_mid
        )

    return {
        "methods": {
            "PRISM": _ev(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, mode="prism_full", enable_edb_prior=True, enable_partial_guard=False, splitter_rate=0.15)),
            "PRISM (w/o SepCut)": _ev(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, mode="prism_full", enable_sepcut=False, splitter_rate=0.15)),
            "PRISM (w/o EB Prior)": _ev(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, mode="prism_no_eb", enable_edb_prior=False, enable_partial_guard=False, splitter_rate=0.15)),
            "PRISM (+ Soft Partial Guard)": _ev(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, mode="prism_full", enable_edb_prior=True, enable_partial_guard=True, splitter_rate=0.15)),
            "PRISM-2": _ev(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_mid, mode="prism_2", splitter_rate=0.15)),
            "PRISM-1": _ev(learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.0, mode="prism_1_eps0", splitter_rate=0.15)),
        },
        "pareto_sweep": {},
    }


def _hp_umls_task_worker(task: tuple) -> tuple:
    hp_group, hp_key, val, s = task
    kg_u = _EXP2_CTX["kg"]
    tids_u = _EXP2_CTX["target_ids"]
    m_u = _EXP2_CTX["m_samples"]
    tr_s, _tr_t, te_s, te_t, mean_delta, valid_targets = generate_three_tier_market_cohorts(kg_u, tids_u, seed=s)
    eps_mid = 0.80 * mean_delta
    m_cur = int(val) if hp_group == "m_budget" else m_u
    idx_u, _, _ = build_prism_index(kg_u, None, num_samples=m_cur, demand_samples=tr_s, seed=s)
    kw = dict(kg=kg_u, eps_arb=eps_mid, revenue_weight=0.58, splitter_rate=0.15)
    if hp_group == "alpha":
        kw["revenue_weight"] = float(val)
    elif hp_group == "rho_split":
        kw["splitter_rate"] = float(val)
    elif hp_group == "edb_quantile":
        kw["edb_quantile"] = float(val)
    elif hp_group == "anchor_reg":
        kw["anchor_reg"] = float(val)
    elif hp_group == "bin_width":
        bw = float(val)
        kw["aggregate_bins"] = bw > 0.0
        kw["bin_width"] = max(bw, 1e-6)
    p_obj = learn_prism(idx_u, tr_s, **kw)
    split_cache = {
        (tid,): audit_target_split_attack(kg_u, tid, p_obj, use_milp=True, num_bundles=2).best_split_cost
        for tid in valid_targets
    }
    def split_fn(q_tup, p_dir):
        return split_cache.get(q_tup, sum(float(p_obj.price_ids([x])) for x in q_tup) if len(q_tup) >= 2 else p_dir)
    m_res = evaluate_market_metrics(
        p_obj.price_ids, te_s, eval_tiers=te_t, split_cost_fn=split_fn, strategic_mix=0.50, sybil_friction_eps=eps_mid
    )
    return (hp_group, hp_key, m_res["mixed_50_revenue"], m_res["zero_friction_strat_revenue"], m_res["dwl_rate_pct"])


def run_parallel_noisy_ablations_and_hp(loaded: dict, seeds: list, n_workers: int) -> dict:
    """Fork-safe parallel execution of noisy WTP, real-KG ablations, and UMLS hyperparameter sweeps
    (MUST run BEFORE any main-process HiGHS MILP so Linux fork workers remain 100% clean!).
    """
    out = {"noisy_wtp_15pct": {}, "real_kg_ablations": {}, "hyperparam_sensitivity_umls": {}}
    seeds_5 = seeds[:5]

    for ds_name in ("Syn-Equity", "UMLS"):
        kg, vals, _rules, meta, m_samp = loaded[ds_name]
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        _EXP2_CTX.update({"ds_name": ds_name, "kg": kg, "vals": vals, "target_ids": tids, "m_samples": m_samp})
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            runs_noise = list(ex.map(_noisy_wtp_seed_worker, seeds))
        sum_n, _ = aggregate_market_runs(runs_noise)
        out["noisy_wtp_15pct"][ds_name] = sum_n
        print(
            f"[Noisy WTP +/-15% - {ds_name}] PRISM MixRev={sum_n['PRISM']['mixed_50_revenue_mean']:.3f}, DWL={sum_n['PRISM']['dwl_rate_pct_mean']:.1f}%"
        )

    for ds_name in ("UMLS", "Kinship", "FB15k-237"):
        kg, vals, _rules, meta, m_samp = loaded[ds_name]
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        _EXP2_CTX.update({"ds_name": ds_name, "kg": kg, "vals": vals, "target_ids": tids, "m_samples": m_samp})
        with ProcessPoolExecutor(max_workers=min(n_workers, len(seeds_5))) as ex:
            runs_ab = list(ex.map(_ablation_seed_worker, seeds_5))
        out["real_kg_ablations"][ds_name], _ = aggregate_market_runs(runs_ab)
        print(
            f"[Ablation - {ds_name}] PRISM MixRev={out['real_kg_ablations'][ds_name]['PRISM']['mixed_50_revenue_mean']:.3f}, "
            f"w/o SepCut={out['real_kg_ablations'][ds_name]['PRISM (w/o SepCut)']['mixed_50_revenue_mean']:.3f}"
        )

    kg_u, vals_u, _rules_u, meta_u, m_u = loaded["UMLS"]
    tids_u = meta_u.get("amplified_target_ids", sorted(kg_u.derivable_ids))
    _EXP2_CTX.update({"ds_name": "UMLS", "kg": kg_u, "vals": vals_u, "target_ids": tids_u, "m_samples": m_u})
    hp_specs = [
        ("alpha", [(f"{v:.2f}", v) for v in (0.0, 0.25, 0.50, 0.58, 0.75, 1.0)]),
        ("rho_split", [(f"{v:.2f}", v) for v in (0.0, 0.05, 0.15, 0.30, 0.50)]),
        ("edb_quantile", [(f"{v:.2f}", v) for v in (0.50, 0.70, 0.85, 0.95)]),
        ("anchor_reg", [(f"{v:.0e}", v) for v in (1e-6, 1e-4, 1e-2)]),
        ("bin_width", [(f"{v:.2f}", v) for v in (0.0, 0.01, 0.05, 0.25)]),
        ("m_budget", [(str(v), v) for v in (64, 128, 256, 512)]),
    ]
    hp_tasks = [(grp, k_str, val, s) for grp, pairs in hp_specs for k_str, val in pairs for s in seeds_5]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        hp_rows = list(ex.map(_hp_umls_task_worker, hp_tasks))

    hp = {grp: {} for grp, _ in hp_specs}
    for grp, pairs in hp_specs:
        for k_str, _ in pairs:
            sub = [r for r in hp_rows if r[0] == grp and r[1] == k_str]
            arr_rev = [r[2] for r in sub]
            arr_zf = [r[3] for r in sub]
            arr_dwl = [r[4] for r in sub]
            hp[grp][k_str] = {
                "mixed_50_revenue_mean": float(np.mean(arr_rev)),
                "mixed_50_revenue_std": float(np.std(arr_rev)),
                "zero_friction_strat_revenue_mean": float(np.mean(arr_zf)),
                "dwl_rate_pct_mean": float(np.mean(arr_dwl)),
                "dwl_rate_pct_std": float(np.std(arr_dwl)),
            }
    out["hyperparam_sensitivity_umls"] = hp
    print(f"[Hyperparam Sweep - UMLS] Completed all {len(hp_tasks)} MILP runs cleanly.")
    return out


def run_solo_cq_breakdown_and_conf_sweep(loaded: dict) -> dict:
    """Strictly single-process execution of SPARQL BGP microsecond latency breakdown & rule-confidence sweep."""
    out = {"sparql_cq_latency_breakdown": {}, "rule_confidence_sweep": {}}
    for ds_name in ("UMLS", "Kinship", "FB15k-237"):
        kg, _vals, _rules, meta, m_samp = loaded[ds_name]
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        rng = np.random.default_rng(42)
        tr_s, _, _, _, mean_delta, valid_targets = generate_three_tier_market_cohorts(kg, tids, seed=42)
        base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=m_samp, seed=42)
        prism_cal = learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.80 * mean_delta, mode="prism_full", splitter_rate=0.15)
        active_fids = list(dict.fromkeys(list(valid_targets) + [int(x) for s in tr_s for x in s.query_ids]))
        bg_fids = [int(t) for t in tids[:80] if not kg.is_internal_proj(int(t))] + [
            i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)
        ][:80]
        rng.shuffle(bg_fids)
        cand_fids = list(dict.fromkeys(active_fids + bg_fids))
        cqs = []
        for fid in cand_fids:
            if len(cqs) >= 30:
                break
            s_c, r1, y_c = kg.facts[fid]
            if r1.startswith(STAR_PROJ_PREFIX):
                continue
            for r2, mp_src in kg.rel_src_index.items():
                if r2.startswith(STAR_PROJ_PREFIX):
                    continue
                if y_c in mp_src:
                    cq2 = ConjunctiveQuery(("?z",), ((s_c, r1, "?y"), ("?y", r2, "?z")), name="bgp_2hop")
                    res2 = kg.evaluate_cq_duckdb_provenance(cq2)
                    if len(res2.answers) >= 1 and len(res2.union_fact_ids) <= 4000:
                        cqs.append(cq2)
                        break

        assert kg._ensure_duckdb() is not None, (
            "DuckDB is required for sparql_cq_latency_breakdown (install duckdb via requirements.txt)"
        )
        duck_lats, yan_lats, bit_lats = [], [], []
        provs = []
        for q in cqs:
            t0 = time.perf_counter_ns()
            pv = kg.evaluate_cq_duckdb_provenance(q)
            duck_lats.append((time.perf_counter_ns() - t0) / 1000.0)
            provs.append(pv)

            t1 = time.perf_counter_ns()
            yan_out2 = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, q, prism_cal)
            if yan_out2 is not None:
                prism_cal._price_from_hit_words(yan_out2[1])
            yan_lats.append((time.perf_counter_ns() - t1) / 1000.0)

        for pv in provs:
            t2 = time.perf_counter_ns()
            prism_cal.price_cq_provenance(pv)
            bit_lats.append((time.perf_counter_ns() - t2) / 1000.0)

        def _pcts(arr_list):
            a = np.asarray(arr_list, dtype=np.float64) if arr_list else np.zeros(1)
            return {
                "mean_us": float(np.mean(a)),
                "p50_us": float(np.percentile(a, 50)),
                "p95_us": float(np.percentile(a, 95)),
                "p99_us": float(np.percentile(a, 99)),
            }

        out["sparql_cq_latency_breakdown"][ds_name] = {
            "num_2hop_bgps": len(cqs),
            "duckdb_bgp_and_provenance": _pcts(duck_lats),
            "yannakakis_bitparallel_dp": _pcts(yan_lats),
            "prism_c_bitwise_pricing": _pcts(bit_lats),
        }
        print(
            f"[SPARQL Breakdown - {ds_name}] DuckDB P50={out['sparql_cq_latency_breakdown'][ds_name]['duckdb_bgp_and_provenance']['p50_us']:.1f}us, "
            f"Yannakakis P50={out['sparql_cq_latency_breakdown'][ds_name]['yannakakis_bitparallel_dp']['p50_us']:.1f}us, "
            f"PRISM C Bitwise P50={out['sparql_cq_latency_breakdown'][ds_name]['prism_c_bitwise_pricing']['p50_us']:.2f}us"
        )

    for ds_c, min_sup in [("UMLS", 12), ("FB15k-237", 30)]:
        conf_res = {}
        for tau_c in (0.80, 0.85, 0.90, 0.95, 1.00):
            kg_c, _vals_c, rules_c, meta_c = load_real_kg_benchmark(
                ds_c.lower().replace("-", ""),
                min_support=min_sup,
                min_confidence=tau_c,
                max_closure_iters=None,
                include_chain3=True,
                include_deterministic_star4=(tau_c >= 0.99),
                seed=42,
            )
            tids_c = meta_c.get("amplified_target_ids", sorted(kg_c.derivable_ids))
            if tids_c:
                tr_c, _, te_c, tet_c, md_c, _vt_c = generate_three_tier_market_cohorts(kg_c, tids_c, seed=42)
                idx_c, _, _ = build_prism_index(kg_c, None, num_samples=192, demand_samples=tr_c, seed=42)
                p_c = learn_prism(idx_c, tr_c, kg=kg_c, eps_arb=0.80 * md_c, mode="prism_full", splitter_rate=0.15)
                mkt_c = evaluate_market_metrics(p_c.price_ids, te_c, eval_tiers=tet_c, strategic_mix=0.50, sybil_friction_eps=0.80 * md_c)
                rev_c, dwl_c = mkt_c["mixed_50_revenue"], mkt_c["dwl_rate_pct"]
            else:
                rev_c, dwl_c = 0.0, 0.0
            conf_res[f"{tau_c:.2f}"] = {
                "num_rules": len(rules_c),
                "canonical_facts": kg_c.num_facts,
                "derived_only_facts": len(kg_c.derived_only_ids),
                "newly_inferred_test_hits": meta_c["newly_inferred_test_hits"],
                "prism_mixed_50_revenue": float(rev_c),
                "prism_dwl_pct": float(dwl_c),
            }
        out["rule_confidence_sweep"][ds_c] = conf_res
    return out


def main() -> None:
    t_all = time.perf_counter()
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp2_market_and_cq.json"

    loaded = {
        "Syn-Equity": (*build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)[:4], 128),
        "UMLS": (*load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:4], 192),
        "Kinship": (*load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:4], 192),
        "FB15k-237": (
            *load_real_kg_benchmark(
                "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None, include_chain3=True, include_deterministic_star4=True, seed=42
            )[:4],
            256,
        ),
    }

    seeds = [101 + 13 * i for i in range(10)]
    default_w = min(10, os.cpu_count() or 4)
    n_workers = max(1, min(int(os.environ.get("PRISM_WORKERS", str(default_w))), 24, os.cpu_count() or 4))
    only_sec = None
    for idx_a, arg in enumerate(sys.argv):
        if arg == "--only" and idx_a + 1 < len(sys.argv):
            only_sec = sys.argv[idx_a + 1]

    if "--supplement-only" in sys.argv and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        check_memory_soft_fuse(48.0, "exp2:supplement:before")
        existing.update(run_parallel_noisy_ablations_and_hp(loaded, seeds, n_workers))
        existing.update(run_solo_cq_breakdown_and_conf_sweep(loaded))
        out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Merged noisy WTP, CQ breakdown & sensitivity sweeps into {out_path}")
        return

    if only_sec is not None and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        for k_def in ("three_tier_market", "wtp_robustness_syn_equity", "sparql_cq_workloads"):
            results.setdefault(k_def, {})
    else:
        results = {"three_tier_market": {}, "wtp_robustness_syn_equity": {}, "sparql_cq_workloads": {}}

    if only_sec in (None, "market"):
        for ds_name, (kg, vals, _rules, meta, m_samp) in loaded.items():
            check_memory_soft_fuse(48.0, f"exp2:market:{ds_name}")
            t0 = time.perf_counter()
            tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
            _EXP2_CTX.update({"ds_name": ds_name, "kg": kg, "vals": vals, "target_ids": tids, "m_samples": m_samp})
            tasks = [("uniform", s) for s in seeds]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                runs = list(ex.map(_market_seed_worker, tasks))
            summary, pareto_agg = aggregate_market_runs(runs)
            results["three_tier_market"][ds_name] = {
                "summary": summary,
                "pareto_frontier": pareto_agg,
                "elapsed_sec": float(time.perf_counter() - t0),
            }
            print(
                f"[Exp2 Market - {ds_name}] done in {time.perf_counter() - t0:.1f}s | "
                f"PRISM MixRev={summary['PRISM']['mixed_50_revenue_mean']:.3f}, ZFRev={summary['PRISM']['zero_friction_strat_revenue_mean']:.3f}, "
                f"DWL={summary['PRISM']['dwl_rate_pct_mean']:.1f}%"
            )
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            gc.collect()

        # WTP Robustness across lognormal & pareto_heavytail on Syn-Equity
        kg_se, vals_se, _, meta_se, m_se = loaded["Syn-Equity"]
        tids_se = meta_se.get("amplified_target_ids", sorted(kg_se.derivable_ids))
        _EXP2_CTX.update({"ds_name": "Syn-Equity", "kg": kg_se, "vals": vals_se, "target_ids": tids_se, "m_samples": m_se})
        for wtp_d in ("lognormal", "pareto_heavytail"):
            check_memory_soft_fuse(48.0, f"exp2:wtp:{wtp_d}")
            tasks_w = [(wtp_d, s) for s in seeds]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                runs_w = list(ex.map(_market_seed_worker, tasks_w))
            sum_w, _ = aggregate_market_runs(runs_w)
            results["wtp_robustness_syn_equity"][wtp_d] = sum_w
            print(f"[Exp2 WTP - {wtp_d}] PRISM MixRev={sum_w['PRISM']['mixed_50_revenue_mean']:.3f}, DWL={sum_w['PRISM']['dwl_rate_pct_mean']:.1f}%")
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        gc.collect()

    # Run all remaining ProcessPoolExecutor blocks BEFORE any main-process HiGHS MILP so fork stays 100% clean!
    if only_sec in (None, "parallel_sweeps"):
        check_memory_soft_fuse(48.0, "exp2:parallel_sweeps")
        results.update(run_parallel_noisy_ablations_and_hp(loaded, seeds, n_workers))
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        gc.collect()

    # Finally run SPARQL BGP / CQ Why-Provenance workloads, solo microsecond latency breakdown, & rule-confidence sweeps!
    if only_sec in (None, "sparql_and_solo"):
        for ds_name in ("UMLS", "Kinship", "FB15k-237"):
            check_memory_soft_fuse(48.0, f"exp2:sparql_cq:{ds_name}")
            kg, vals, _rules, meta, m_samp = loaded[ds_name]
            tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
            results["sparql_cq_workloads"][ds_name] = benchmark_sparql_cq_workload(ds_name, kg, vals, tids, m_samples=m_samp)
            print(
                f"[Exp2 SPARQL CQ - {ds_name}] PRISM CQMixRev={results['sparql_cq_workloads'][ds_name]['methods']['PRISM']['cq_mixed_50_revenue']:.3f}, "
                f"Yannakakis diff={results['sparql_cq_workloads'][ds_name]['acyclic_yannakakis_dp']['max_abs_price_diff_vs_duckdb_prov']:.2e}"
            )
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            gc.collect()

        check_memory_soft_fuse(48.0, "exp2:solo_breakdown")
        results.update(run_solo_cq_breakdown_and_conf_sweep(loaded))

    results["total_elapsed_sec"] = float(results.get("total_elapsed_sec", 0.0)) + float(time.perf_counter() - t_all)
    ds_meta = {k: (int(v[0].num_facts), int(v[0].num_derivations)) for k, v in loaded.items()}
    results["lineage"] = build_run_lineage(ds_meta)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Experiment 2 results ({only_sec or 'all'}) to {out_path}")


if __name__ == "__main__":
    main()
