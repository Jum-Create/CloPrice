#!/usr/bin/env python3
"""
Experiment 1 (§7.2): 10-Seed Bidirectional Security & Red-Team Audit across 4 KGs.

Datasets: `Syn-Equity`, `UMLS` (least fixpoint), `Kinship` (least fixpoint), `FB15k-237` (least fixpoint).
Unified Method Roster (13 methods, zero artificial penalties, identical attackers):
  - Relational / Graph / Attribution Baselines:
      1. `Linear-Tuple`
      2. `Closure-Sum`
      3. `QIRANA` (Deep & Koutris, SIGMOD 2017 — raw stored-table neighborhood support)
      4. `QIRANA-Cl [Minimal Baseline Extension]` (SIGMOD 2017 + exact DRed deductive closure)
      5. `ARIA` (Peng et al., ICDE 2025 — domain-support tuple information gain)
      6. `ARIA-Cl [Minimal Baseline Extension]` (ICDE 2025 + deductive closure)
      7. `GQP` (Chen et al., ICDE 2022 — topological neighborhood support)
      8. `CDKT-XOS [Minimal Baseline Extension]` (Chawla et al., PVLDB 2019 — LPIP + multi-clause XOS)
      9. `OMQA-Shapley [Minimal Baseline Extension]` (Bienvenu et al., KR/PODS 2024)
     10. `FGSV [Minimal Baseline Extension]` (Lee et al., NeurIPS 2025)
  - Unified `PRISM` & Internal Ablations (demand-driven quotas, zero oracle `vals` access):
     11. `PRISM-1` (`mode="prism_1_eps0"`, strict eps=0 1-additive Span)
     12. `PRISM-2` (`mode="prism_2"`, pairwise order-2 truncated)
     13. `PRISM` (`mode="prism_full"`, unbounded-order master system)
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
)
from code.horn_engine import HornKG, STAR_PROJ_PREFIX
from code.prism_index import BuyerDemandSample, build_prism_index, check_memory_soft_fuse
from code.prism_solver import learn_prism
from code.redteam import audit_target_split_attack
from experiments.datasets import build_run_lineage, build_syn_equity_benchmark, load_real_kg_benchmark


def build_shortcut_pair(kg: HornKG, vals: np.ndarray, target_ids, frac: float = 0.50, seed: int = 99):
    """Construct unmaterialized vs. shortcut-materialized KG pair (G_base, G_mat) with
    Cl_R(G_base) == Cl_R(G_mat) == C under fixed grounded rules R.
    - When `kg` already has unmaterialized derived facts (`kg.derived_only_ids` non-empty, e.g. Syn-Equity, UMLS, Kinship),
      `kg_orig = kg` and `kg_mat` materializes `target_ids` + 50% of `derived_only_ids` into `base_ids`.
    - When `kg` is loaded from a closed triple dump (`FB15k-237` where train+valid+test contains entailed links),
      `kg_orig` strips 50% of redundantly derivable shortcuts (keeping Cl_R(kg_orig) == C!) while `kg_mat = kg`,
      faithfully testing Seller shortcut materialization G_orig -> G_mat!
    """
    rng = np.random.default_rng(seed)
    ground_derivs = [
        (tuple(kg.facts[p] for p in body), kg.facts[h])
        for body, h in zip(kg.deriv_bodies, kg.deriv_heads)
    ]

    visible_derived_only = kg.visible_derived_only_ids()
    if len(visible_derived_only) >= 5:
        base_facts = [kg.facts[i] for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)]
        derived_cands = visible_derived_only
        shortcut_ids = {
            int(tid) for tid in target_ids if (int(tid) in kg.derived_only_ids) and (not kg.is_internal_proj(int(tid)))
        }
        n_extra = max(1, int(len(derived_cands) * frac))
        picked = rng.choice(derived_cands, size=min(n_extra, len(derived_cands)), replace=False)
        shortcut_ids.update(int(x) for x in picked)
        mat_triples = base_facts + [kg.facts[i] for i in sorted(shortcut_ids)]
        kg_mat = HornKG(mat_triples, ground_derivs)
        assert kg_mat.facts == kg.facts
        assert all(not kg_mat.is_internal_proj(fid) for fid in kg_mat.base_ids)
        return kg, vals, kg_mat, vals.copy()

    # Closed real KG case (e.g. FB15k-237): strip redundant entailed shortcuts from stored base to form minimal G_orig
    cur_stored = {i for i in kg.base_ids if not kg.is_internal_proj(i)}
    cands = [int(tid) for tid in target_ids if int(tid) in cur_stored and not kg.is_internal_proj(int(tid))]
    extra_derivable = [
        i for i in sorted(kg.derivable_ids & cur_stored) if (not kg.is_internal_proj(i)) and i not in set(cands)
    ]
    rng.shuffle(extra_derivable)
    cands.extend(extra_derivable[: max(40, int(len(extra_derivable) * 0.25))])

    removed = 0
    for fid in cands:
        trial_minus = cur_stored - {fid}
        if any(
            all(p in trial_minus for p in kg.expand_visible_body(kg.deriv_bodies[d]))
            for d in kg.head_to_derivs[fid]
        ):
            cur_stored = trial_minus
            removed += 1
            if removed >= max(25, len(target_ids)):
                break

    orig_triples = [kg.facts[i] for i in sorted(cur_stored)]
    kg_orig = HornKG(orig_triples, ground_derivs)
    if kg_orig.facts != kg.facts:
        # Fallback: restore any missing visible closure fact into orig_triples so Cl_R(G_orig) == Cl_R(G_mat) is 100% exact!
        missing_visible = [
            t for t in sorted(set(kg.facts) - set(kg_orig.facts)) if not t[1].startswith(STAR_PROJ_PREFIX)
        ]
        kg_orig = HornKG(orig_triples + missing_visible, ground_derivs)
    assert kg_orig.facts == kg.facts
    assert all(not kg_orig.is_internal_proj(fid) for fid in kg_orig.base_ids)
    return kg_orig, vals.copy(), kg, vals.copy()


def build_calibration_demand(kg: HornKG, vals: np.ndarray, target_ids, rng: np.random.Generator):
    samples = []
    edb_cands = [i for i in sorted(kg.base_ids) if len(kg.head_to_derivs[i]) == 0 and not kg.is_internal_proj(i)]
    if len(edb_cands) < 20:
        edb_cands = [i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)]
    loc_choices = rng.choice(edb_cands, size=min(100, len(edb_cands)), replace=False)
    for lid in loc_choices:
        v_loc = float(vals[int(lid)]) * float(rng.uniform(1.15, 2.10))
        samples.append(BuyerDemandSample((int(lid),), valuation=v_loc, weight=1.0))

    # Include partial premise bundles + multi-hop derived targets (expanding any internal __exist_* premise to real EDB!)
    vis_targets = [int(tid) for tid in target_ids if not kg.is_internal_proj(int(tid))]
    for tid in vis_targets[:45]:
        v_glob = float(vals[int(tid)]) * float(rng.uniform(1.15, 1.55))
        samples.append(BuyerDemandSample((int(tid),), valuation=v_glob, weight=1.0))
        for d_id in kg.head_to_derivs[int(tid)][:1]:
            body = kg.expand_visible_body(kg.deriv_bodies[d_id])
            if len(body) >= 3:
                sub = tuple(body[:-1])
                v_part = sum(float(vals[p]) for p in sub) * float(rng.uniform(1.05, 1.35))
                samples.append(BuyerDemandSample(sub, valuation=v_part, weight=1.0))
    return samples


_EXP1_CTX: dict = {}


def _eval_seed_worker(seed: int):
    ds_name = _EXP1_CTX["ds_name"]
    kg_raw = _EXP1_CTX["kg"]
    vals_raw = _EXP1_CTX["vals"]
    meta = _EXP1_CTX["meta"]
    max_targets = _EXP1_CTX["max_targets"]
    m_samples = _EXP1_CTX["m_samples"]
    eps_arb = _EXP1_CTX["eps_arb"]
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    cand_unmat = [
        int(tid)
        for tid in meta.get("amplified_target_ids", kg_raw.visible_derivable_ids())
        if int(tid) in kg_raw.derived_only_ids
        and not kg_raw.is_internal_proj(int(tid))
        and any(len(kg_raw.deriv_bodies[d]) >= 2 for d in kg_raw.head_to_derivs[int(tid)])
    ]
    if len(cand_unmat) >= 15:
        cand_targets = cand_unmat
    else:
        cand_targets = [
            int(tid)
            for tid in meta.get("amplified_target_ids", kg_raw.visible_derivable_ids())
            if not kg_raw.is_internal_proj(int(tid))
            and any(len(kg_raw.deriv_bodies[d]) >= 2 for d in kg_raw.head_to_derivs[int(tid)])
        ]
    if not cand_targets:
        cand_targets = [int(tid) for tid in kg_raw.visible_derivable_ids() if kg_raw.head_to_derivs[int(tid)]]
    if len(cand_targets) > max_targets:
        target_ids = sorted(rng.choice(cand_targets, size=max_targets, replace=False).tolist())
    else:
        target_ids = sorted(cand_targets)

    kg, vals, kg_mat, vals_mat = build_shortcut_pair(kg_raw, vals_raw, target_ids, frac=0.50, seed=seed)
    is_huge = kg.num_facts > 30_000
    cal_samples = build_calibration_demand(kg, vals, target_ids, rng)
    focus_ents = {
        ent
        for s in cal_samples
        for fid in s.query_ids
        for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
    }

    # Queries for Seller PID audit: visible premise bundles Q vs padded Q' = Cl_R(Q) AND target queries {f*}
    pid_queries = []
    for tid in target_ids[:50]:
        pid_queries.append([tid])
        for d_id in kg.head_to_derivs[tid][:1]:
            body = list(kg.expand_visible_body(kg.deriv_bodies[d_id]))
            if len(body) >= 1:
                pid_queries.append(body)

    def eval_pid(fn_orig, fn_mat):
        drifts = []
        for q in pid_queries:
            p0 = float(fn_orig(q))
            q_pad = sorted(kg.forward_closure_ids(q))
            p1 = float(fn_mat(q_pad))
            denom = max(p0, p1, 1e-9)
            if denom <= 1e-8:
                continue
            drifts.append(abs(p1 - p0) / max(p0, 1e-3))
        arr = np.clip(np.array(drifts, dtype=np.float64), 0.0, 5.0) if drifts else np.zeros(1)
        return {
            "mean_pid_pct": float(np.mean(arr) * 100.0),
            "max_pid_pct": float(np.max(arr) * 100.0),
        }

    def eval_buyer_redteam(pricer_obj, use_milp_flag: bool = True):
        leaks, aprs, succ = [], [], 0
        for tid in target_ids:
            atk = audit_target_split_attack(kg, tid, pricer_obj, use_milp=use_milp_flag, num_bundles=2)
            leaks.append(atk.arbitrage_leak)
            aprs.append(atk.apr)
            if atk.arbitrage_leak > 1e-5:
                succ += 1
        return {
            "mean_apr_pct": float(np.mean(aprs) * 100.0),
            "max_apr_pct": float(np.max(aprs) * 100.0),
            "asr_pct": float(succ / max(len(target_ids), 1) * 100.0),
            "max_leak": float(np.max(leaks)),
            "eps_violation_count": int(sum(1 for lk in leaks if lk > eps_arb + 1e-4)),
        }

    # Exact untruncated backward cones across all 4 datasets (Theorem 4.1 exact global closure!)
    cone_depth = None
    cone_size = None

    def eval_rt_adaptive(pricer_obj):
        return eval_buyer_redteam(pricer_obj, use_milp_flag=True)

    check_memory_soft_fuse(48.0, f"exp1:{ds_name}:seed={seed}")
    rev_w = 0.58
    rho_cal = 0.15
    out = {}

    # 1. Linear-Tuple (demand-calibrated, zero oracle `vals` access)
    lin_g = LinearTuplePricer(kg, fact_values=None, active_pool_ids=kg.base_ids).calibrate_demand(cal_samples)
    lin_m = LinearTuplePricer(kg_mat, fact_values=None, active_pool_ids=kg_mat.base_ids).calibrate_demand(cal_samples)
    out["Linear-Tuple"] = {**eval_pid(lin_g.price_ids, lin_m.price_ids), **eval_rt_adaptive(lin_g)}

    # 2. Closure-Sum (demand-calibrated, zero oracle `vals` access)
    cs_g = ClosureSumPricer(kg, fact_values=None).calibrate_demand(cal_samples)
    cs_m = ClosureSumPricer(kg_mat, fact_values=None).calibrate_demand(cal_samples)
    out["Closure-Sum"] = {**eval_pid(cs_g.price_ids, cs_m.price_ids), **eval_rt_adaptive(cs_g)}

    # 3. QIRANA (SIGMOD 2017 — raw stored-table neighborhood support + App. A Instance Reduction)
    qir_raw_g = QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    qir_raw_m = QIRANAPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["QIRANA"] = {**eval_pid(qir_raw_g.price_ids, qir_raw_m.price_ids), **eval_rt_adaptive(qir_raw_g)}

    # 4. QIRANA-Cl [Minimal Baseline Extension] (SIGMOD 2017 + exact DRed closure)
    qir_cl_g = QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    qir_cl_m = QIRANAPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["QIRANA-Cl [Minimal Baseline Extension]"] = {**eval_pid(qir_cl_g.price_ids, qir_cl_m.price_ids), **eval_rt_adaptive(qir_cl_g)}

    # 5. ARIA (Peng et al., ICDE 2025 — domain-support tuple information gain)
    aria_g = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    aria_m = ARIAPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, closure_aware=False).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["ARIA"] = {**eval_pid(aria_g.price_ids, aria_m.price_ids), **eval_rt_adaptive(aria_g)}

    # 6. ARIA-Cl [Minimal Baseline Extension] (ICDE 2025 + deductive closure)
    aria_cl_g = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    aria_cl_m = ARIAPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, closure_aware=True).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["ARIA-Cl [Minimal Baseline Extension]"] = {**eval_pid(aria_cl_g.price_ids, aria_cl_m.price_ids), **eval_rt_adaptive(aria_cl_g)}

    # 7. GQP (ICDE 2022 — stored-graph structural neighborhood disagreement cuts)
    gqp_g = GQPPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    gqp_m = GQPPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["GQP"] = {**eval_pid(gqp_g.price_ids, gqp_m.price_ids), **eval_rt_adaptive(gqp_g)}

    # 8. OMQA-Shapley [Minimal Baseline Extension] (KR 2024 — endogenous ABox players, demand-calibrated on `cal_samples`)
    omqa_g = OMQAShapleyPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_perms_per_target=48, max_targets=350, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    omqa_m = OMQAShapleyPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, num_perms_per_target=48, max_targets=350, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["OMQA-Shapley [Minimal Baseline Extension]"] = {**eval_pid(omqa_g.price_ids, omqa_m.price_ids), **eval_rt_adaptive(omqa_g)}

    # 9. FGSV [Minimal Baseline Extension] (NeurIPS 2025 — official hypergeometric + finite-difference estimator, demand-calibrated)
    if not is_huge:
        fgsv_g = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(kg.base_ids), num_antithetic_pairs=48, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
        fgsv_m = FGSVAdaptedPricer(kg_mat, fact_values=None, active_pool_ids=sorted(kg_mat.base_ids), num_antithetic_pairs=48, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    else:
        act_u = set(target_ids)
        for tid in target_ids:
            gids, _, _ = kg.extract_backward_cone(tid, max_cone_size=60)
            act_u.update(gids)
        for q in pid_queries:
            act_u.update(kg.forward_closure_ids(q))
        fgsv_g = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(act_u & kg.base_ids), num_antithetic_pairs=40, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
        fgsv_m = FGSVAdaptedPricer(kg_mat, fact_values=None, active_pool_ids=sorted(act_u & kg_mat.base_ids), num_antithetic_pairs=40, seed=seed).calibrate_demand(cal_samples, revenue_weight=rev_w, splitter_rate=rho_cal)
    out["FGSV [Minimal Baseline Extension]"] = {**eval_pid(fgsv_g.price_ids, fgsv_m.price_ids), **eval_rt_adaptive(fgsv_g)}

    # Shared endogenous canonical BCBS index on G vs G_mat using ONLY `cal_samples` (zero oracle `vals` circularity!)
    base_idx_g, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=cal_samples, num_samples=m_samples, max_cone_depth=cone_depth, max_cone_size=cone_size, seed=None
    )
    base_idx_m, _, _ = build_prism_index(
        kg_mat, fact_values=None, demand_samples=cal_samples, num_samples=m_samples, max_cone_depth=cone_depth, max_cone_size=cone_size, seed=None
    )

    # 10. CDKT-XOS [Minimal Baseline Extension] (PVLDB 2019 — threshold-swept LPIP + CIP + Layering + UBP, equalized prior)
    xos_g = learn_cdkt_xos(base_idx_g, cal_samples, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_m = learn_cdkt_xos(base_idx_m, cal_samples, kg=kg_mat, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    out["CDKT-XOS [Minimal Baseline Extension]"] = {**eval_pid(xos_g.price_ids, xos_m.price_ids), **eval_rt_adaptive(xos_g)}

    # 11. PRISM-1 (eps = 0)
    p1_g = learn_prism(base_idx_g, cal_samples, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p1_m = learn_prism(base_idx_m, cal_samples, kg=kg_mat, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    out["PRISM-1"] = {**eval_pid(p1_g.price_ids, p1_m.price_ids), **eval_rt_adaptive(p1_g)}

    # 12. PRISM-2 (pairwise order-2 truncation)
    p2_g = learn_prism(base_idx_g, cal_samples, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    p2_m = learn_prism(base_idx_m, cal_samples, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    out["PRISM-2"] = {**eval_pid(p2_g.price_ids, p2_m.price_ids), **eval_rt_adaptive(p2_g)}

    # 13. PRISM (Unbounded-order master system)
    pf_g = learn_prism(base_idx_g, cal_samples, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)
    pf_m = learn_prism(base_idx_m, cal_samples, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)
    out["PRISM"] = {**eval_pid(pf_g.price_ids, pf_m.price_ids), **eval_rt_adaptive(pf_g)}

    return {"seed": seed, "elapsed_sec": float(time.perf_counter() - t0), "methods": out}


def aggregate_seed_runs(seed_runs):
    methods = list(seed_runs[0]["methods"].keys())
    metrics = list(seed_runs[0]["methods"][methods[0]].keys())
    summary = {}
    for m_name in methods:
        summary[m_name] = {}
        for k_met in metrics:
            vals = np.array([r["methods"][m_name][k_met] for r in seed_runs], dtype=np.float64)
            summary[m_name][f"{k_met}_mean"] = float(np.mean(vals))
            summary[m_name][f"{k_met}_std"] = float(np.std(vals))
            summary[m_name][f"{k_met}_max"] = float(np.max(vals))
    return summary


def main() -> None:
    t_all = time.perf_counter()
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "exp1_security_redteam.json"
    only_ds = None
    for idx_a, arg in enumerate(sys.argv):
        if arg == "--only" and idx_a + 1 < len(sys.argv):
            only_ds = sys.argv[idx_a + 1]

    dataset_loaders = [
        ("Syn-Equity", lambda: build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)[:4], 40, 128, 3.0),
        ("UMLS", lambda: load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:4], 45, 192, 3.0),
        ("Kinship", lambda: load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:4], 45, 192, 3.0),
        (
            "FB15k-237",
            lambda: load_real_kg_benchmark(
                "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None, include_chain3=True, include_deterministic_star4=True, seed=42
            )[:4],
            45,
            256,
            3.0,
        ),
    ]

    seeds = [42 + 7 * i for i in range(10)]
    if only_ds is not None and out_path.exists():
        results_all = json.loads(out_path.read_text(encoding="utf-8"))
        results_all.setdefault("protocol", {"num_seeds": 10, "eps_arb": 3.0, "revenue_weight": 0.58, "splitter_rate": 0.15})
        results_all.setdefault("datasets", {})
    else:
        results_all = {
            "protocol": {"num_seeds": 10, "eps_arb": 3.0, "revenue_weight": 0.58, "splitter_rate": 0.15},
            "datasets": {},
        }

    default_w = min(10, os.cpu_count() or 4)
    n_workers = max(1, min(int(os.environ.get("PRISM_WORKERS", str(default_w))), 24, os.cpu_count() or 4))
    for ds_name, loader_fn, max_t, m_samp, eps_v in dataset_loaders:
        if only_ds is not None and ds_name != only_ds:
            continue
        check_memory_soft_fuse(48.0, f"exp1:before:{ds_name}")
        t_ds = time.perf_counter()
        kg, vals, _rules, meta = loader_fn()
        _EXP1_CTX.update(
            {
                "ds_name": ds_name,
                "kg": kg,
                "vals": vals,
                "meta": meta,
                "max_targets": max_t,
                "m_samples": m_samp,
                "eps_arb": eps_v,
            }
        )
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            seed_runs = list(ex.map(_eval_seed_worker, seeds))
        agg = aggregate_seed_runs(seed_runs)
        results_all["datasets"][ds_name] = {
            "num_canonical_facts": kg.num_facts,
            "num_ground_derivations": kg.num_derivations,
            "m_samples": m_samp,
            "eps_arb": eps_v,
            "elapsed_sec": float(time.perf_counter() - t_ds),
            "summary": agg,
        }
        p_sum = agg["PRISM"]
        q_sum = agg["QIRANA-Cl [Minimal Baseline Extension]"]
        print(
            f"[{ds_name}] done in {time.perf_counter() - t_ds:.1f}s | "
            f"PRISM PID={p_sum['mean_pid_pct_mean']:.2f}%, MaxLeak={p_sum['max_leak_max']:.2f} (<= {eps_v}) | "
            f"QIRANA-Cl PID={q_sum['mean_pid_pct_mean']:.2f}%"
        )
        out_path.write_text(json.dumps(results_all, indent=2, ensure_ascii=False), encoding="utf-8")
        _EXP1_CTX.clear()
        del kg, vals, _rules, meta, seed_runs
        gc.collect()
        check_memory_soft_fuse(48.0, f"exp1:after:{ds_name}")

    results_all["total_elapsed_sec"] = float(results_all.get("total_elapsed_sec", 0.0)) + float(time.perf_counter() - t_all)
    ds_meta = {
        k: (int(v["num_canonical_facts"]), int(v["num_ground_derivations"]))
        for k, v in results_all.get("datasets", {}).items()
        if "num_canonical_facts" in v
    }
    results_all["lineage"] = build_run_lineage(ds_meta)
    out_path.write_text(json.dumps(results_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Experiment 1 results ({only_ds or 'all'}) to {out_path}")


if __name__ == "__main__":
    main()
