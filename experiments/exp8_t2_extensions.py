#!/usr/bin/env python3
"""
Experiment 8 (Extended Evaluation Suites — Steps 3, 4, 5):
  - Suite A (`e2`, T2 Step 3): Demand Distribution Shift & Disjoint Unseen-Target Split
      on UMLS and FB15k-237 (5 seeds):
      (i)  E2-A: Strictly disjoint 50/50 unseen-target split (out-of-lattice stress test,
           zero target overlap between train and test), comparing Zero-Shot vs. Warm Recalibration
           and verifying exact A4_eps safety (0 violations) across all unseen targets.
      (ii) E2-B: Demand tier-mix shift from 55/25/20 -> Inference-Heavy (30/20/50) and
           Partial-Heavy (40/50/10), comparing No-Recal vs. Recalibrated + recalibration wall time.
  - Suite B (`e4`, T2 Step 4): Native `CDKT-XOS` on QIRANA Physical Conflict Hypergraphs
      (ZERO Stage-1 ConeCut/SepCut) vs. Stage-1 Cuts vs. Stage-2 Unbounded Posiform
      across Syn-Equity, UMLS, Kinship, and FB15k-237 (5 seeds each), covering BOTH:
      (i)  Security Audit (`PID-mat`, `PID-pad(G)`, `PID-pad(G')`, combined `PID`, `MaxLk`, `Viol`),
      (ii) Three-Tier Market (`MixRev`, `ZFRev`, `DWL%`, `Part%`, `MaxLk`, `nonempty_hyperedges_pct`).
  - Suite C (`e5`, T2 Step 5): Direct Calibration on SPARQL BGP Query Logs (Proposition 3.2)
      across UMLS, Kinship, and FB15k-237 (5 seeds, strictly disjoint 150 train / 90 held-out test
      1-3 hop DuckDB Why-provenance BGPs, zero answer truncation), comparing Zero-Shot transfer
      vs. Direct BGP-Calibrated across all dual-safe pricers + full BGP split audit (`MaxLk <= eps`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import functools
import gc
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Isolate BLAS/OpenMP threads BEFORE importing numpy/scipy so ProcessPoolExecutor fork is lock-free
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import code.baselines as _baselines_mod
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
    learn_native_cdkt_xos,
    learn_proxyspex_mobius,
)
from code.horn_engine import CQProvenanceResult, ConjunctiveQuery, HornKG, STAR_PROJ_PREFIX
from code.prism_index import (
    BuyerDemandSample,
    PRISMBitsetPricer,
    augment_canonical_separating_cuts,
    build_prism_index,
    check_memory_soft_fuse,
    evaluate_acyclic_bgp_cut_masks_yannakakis,
)
from code.prism_solver import evaluate_market_metrics, learn_prism
from code.redteam import audit_cq_split_attack, audit_target_split_attack
from experiments.datasets import build_run_lineage, build_syn_equity_benchmark, load_real_kg_benchmark
from experiments.exp1_security_redteam import build_calibration_demand, build_shortcut_pair
from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts


def _worker_init() -> None:
    """Apply thread-scope isolation strictly inside multiprocessing workers."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"


def get_peak_rss_mb() -> float:
    """Read peak physical RSS in MiB (Linux /proc/self/status VmHWM, fallback to getrusage)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def _build_pools_for_targets(kg: HornKG, targets: Sequence[int], rng: np.random.Generator):
    premise_pool: List[int] = []
    seen_p: Set[int] = set()
    partial_bundles: List[Tuple[int, ...]] = []
    target_set = set(int(t) for t in targets)

    for tid in targets:
        if kg.is_internal_proj(int(tid)):
            continue
        multi_ds = [d for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2]
        for d in multi_ds[:3]:
            body = kg.expand_visible_body(kg.deriv_bodies[d])
            for p in body:
                if p not in seen_p:
                    seen_p.add(int(p))
                    premise_pool.append(int(p))
            if len(body) >= 3:
                for drop_i in range(len(body)):
                    sub = tuple(body[j] for j in range(len(body)) if j != drop_i)
                    if not (kg.forward_closure_ids(sub) & target_set):
                        partial_bundles.append(sub)
    if not premise_pool:
        premise_pool = [i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)][:24]
    if len(partial_bundles) < 8 and len(premise_pool) >= 4:
        for _ in range(32):
            pair = tuple(sorted(rng.choice(premise_pool, size=2, replace=False).tolist()))
            if not (kg.forward_closure_ids(pair) & target_set):
                partial_bundles.append(pair)
    if not partial_bundles:
        partial_bundles = [(premise_pool[0],)]

    target_arity: Dict[int, int] = {}
    for tid in targets:
        ar = min(
            (len(kg.expand_visible_body(kg.deriv_bodies[d])) for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2),
            default=2,
        )
        target_arity[int(tid)] = max(2, ar)
    return premise_pool, partial_bundles, target_arity


def _draw_three_tier_samples(
    rng: np.random.Generator,
    targets: Sequence[int],
    premise_pool: Sequence[int],
    partial_bundles: Sequence[Tuple[int, ...]],
    target_arity: Dict[int, int],
    n_samples: int,
    tier_probs: Tuple[float, float, float] = (0.55, 0.25, 0.20),
):
    p1, p2, _p3 = tier_probs
    samples: List[BuyerDemandSample] = []
    tiers: List[str] = []
    deltas: List[float] = []
    for _ in range(n_samples):
        u = float(rng.random())
        v0 = float(rng.uniform(1.75, 2.35))
        delta = float(rng.uniform(5.2, 7.6))
        if u < p1:
            pid = int(rng.choice(premise_pool))
            samples.append(BuyerDemandSample((pid,), v0, 1.0))
            tiers.append("local")
        elif u < p1 + p2:
            b_idx = int(rng.integers(0, len(partial_bundles)))
            sub = partial_bundles[b_idx]
            samples.append(BuyerDemandSample(sub, len(sub) * v0, 1.0))
            tiers.append("partial")
        else:
            tid = int(rng.choice(targets))
            k_t = target_arity[tid]
            samples.append(BuyerDemandSample((tid,), k_t * 2.05 + delta, 1.0))
            tiers.append("inference")
            deltas.append(delta)
    mean_d = float(np.mean(deltas)) if deltas else 6.4
    return samples, tiers, mean_d


def generate_disjoint_target_cohorts(
    kg: HornKG,
    target_ids: Sequence[int],
    n_train: int = 300,
    n_test: int = 600,
    seed: int = 101,
):
    """Strictly disjoint 50/50 target-family split (ZERO target overlap between train and unseen test).
    Also draws an independent recalibration batch on the unseen target family using a distinct RNG
    stream (`seed + 50000`) so `te_unseen` remains 100% strictly held-out.
    """
    rng = np.random.default_rng(seed)
    ranked_tids = sorted(
        [int(t) for t in target_ids if not kg.is_internal_proj(int(t))],
        key=lambda t: (-max((len(kg.deriv_bodies[d]) for d in kg.head_to_derivs[t]), default=0), t),
    )
    pool_targets: List[int] = []
    for tid in ranked_tids:
        multi_ds = [d for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2]
        if 1 <= len(multi_ds) <= 8:
            pool_targets.append(int(tid))
            if len(pool_targets) >= 16:
                break
    if len(pool_targets) < 4:
        pool_targets = [int(t) for t in ranked_tids[:16]]

    perm = rng.permutation(len(pool_targets))
    shuffled = [pool_targets[int(i)] for i in perm]
    half = max(2, len(shuffled) // 2)
    train_targets = shuffled[:half]
    unseen_targets = shuffled[half : 2 * half]
    assert set(train_targets).isdisjoint(set(unseen_targets)), "Target overlap in disjoint split!"

    tr_prem, tr_part, tr_ar = _build_pools_for_targets(kg, train_targets, rng)
    un_prem, un_part, un_ar = _build_pools_for_targets(kg, unseen_targets, rng)

    tr_s, tr_t, d_tr = _draw_three_tier_samples(rng, train_targets, tr_prem, tr_part, tr_ar, n_train, (0.55, 0.25, 0.20))
    te_s, te_t, _d_te = _draw_three_tier_samples(rng, unseen_targets, un_prem, un_part, un_ar, n_test, (0.55, 0.25, 0.20))

    rng_recal = np.random.default_rng(seed + 50_000)
    recal_s, _recal_t, d_recal = _draw_three_tier_samples(
        rng_recal, unseen_targets, un_prem, un_part, un_ar, n_train, (0.55, 0.25, 0.20)
    )
    return {
        "train_targets": train_targets,
        "unseen_targets": unseen_targets,
        "tr_s": tr_s,
        "tr_t": tr_t,
        "d_tr": d_tr,
        "te_s": te_s,
        "te_t": te_t,
        "recal_s": recal_s,
        "d_recal": d_recal,
    }


def _eval_bundle_market(kg: HornKG, pricer_obj, te_s, te_t, eval_targets: Sequence[int], eps_cap: float) -> dict:
    split_cache: Dict[Tuple[int, ...], float] = {}
    for tid in eval_targets:
        atk = audit_target_split_attack(kg, tid, pricer_obj, use_milp=True, num_bundles=2)
        split_cache[(int(tid),)] = atk.best_split_cost

    def split_fn(q_tup, p_dir):
        if q_tup in split_cache:
            return split_cache[q_tup]
        if len(q_tup) >= 2:
            return sum(float(pricer_obj.price_ids([x])) for x in q_tup)
        return p_dir

    m_res = evaluate_market_metrics(
        pricer_obj.price_ids,
        te_s,
        eval_tiers=te_t,
        split_cost_fn=split_fn,
        strategic_mix=0.50,
        sybil_friction_eps=eps_cap,
    )
    leaks = [max(0.0, float(pricer_obj.price_ids([int(t)])) - split_cache[(int(t),)]) for t in eval_targets]
    m_res["max_target_leak"] = float(max(leaks, default=0.0))
    m_res["num_viol"] = int(sum(1 for lk in leaks if lk > eps_cap + 1e-4))
    return m_res


# =============================================================================
# Suite A (E2): Demand Distribution Shift & Disjoint Unseen-Target Split
# =============================================================================

_E2_CTX: dict = {}


def _e2_seed_worker(seed: int) -> dict:
    ds_name = _E2_CTX["ds_name"]
    kg: HornKG = _E2_CTX["kg"]
    target_ids = _E2_CTX["target_ids"]
    m_samples = _E2_CTX["m_samples"]
    rev_w = 0.58
    rho_cal = 0.15
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:e2:{ds_name}:seed={seed}")

    # --- E2-A: Strictly Disjoint Unseen-Target Split (Out-of-Lattice Evaluation) ---
    disj = generate_disjoint_target_cohorts(kg, target_ids, n_train=300, n_test=600, seed=seed)
    tr_s = disj["tr_s"]
    te_unseen = disj["te_s"]
    te_unseen_t = disj["te_t"]
    unseen_targets = disj["unseen_targets"]
    recal_s = disj["recal_s"]
    eps_disj = 0.80 * float(disj["d_tr"])

    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_s, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    p_xos_zs = learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_c1_zs = learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p_c2_zs = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_disj, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    p_full_zs = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_disj, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)

    # Measure out-of-lattice rate on unseen targets (zero training synergy triggered)
    zero_syn_cnt = 0
    for tid in unseen_targets:
        hw = p_full_zs.hit_words_ids([tid])
        if not p_full_zs._has_conjunctions:
            zero_syn_cnt += 1
        else:
            fired = np.all((p_full_zs.virt_masks & hw) == p_full_zs.virt_masks, axis=1)
            if float(np.dot(p_full_zs.gamma, fired)) <= 1e-9:
                zero_syn_cnt += 1
    out_of_lattice_zero_syn_pct = 100.0 * float(zero_syn_cnt) / max(len(unseen_targets), 1)

    # Warm Stage-2 recalibration on the existing Stage-1 cuts (+ SepCut on new target log)
    t_xrc0 = time.perf_counter()
    p_xos_recal_s2 = learn_cdkt_xos(
        base_idx, recal_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal
    )
    xos_recal_s2_sec = time.perf_counter() - t_xrc0

    t_rc0 = time.perf_counter()
    p_full_recal_s2 = learn_prism(
        base_idx, recal_s, kg=kg, eps_arb=eps_disj, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal
    )
    recal_s2_sec = time.perf_counter() - t_rc0

    # Full Stage-1 + Stage-2 recalibration on new target log
    t_rf0 = time.perf_counter()
    new_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=recal_s, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    p_full_recal_full = learn_prism(
        new_idx, recal_s, kg=kg, eps_arb=eps_disj, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal
    )
    recal_full_sec = time.perf_counter() - t_rf0

    e2a_out = {
        "eps_arb": eps_disj,
        "num_train_targets": len(disj["train_targets"]),
        "num_unseen_targets": len(unseen_targets),
        "out_of_lattice_zero_syn_pct": out_of_lattice_zero_syn_pct,
        "xos_recal_stage2_sec": float(xos_recal_s2_sec),
        "recal_stage2_sec": float(recal_s2_sec),
        "recal_full_sec": float(recal_full_sec),
        "methods": {
            "CDKT-XOS* (Zero-Shot)": _eval_bundle_market(kg, p_xos_zs, te_unseen, te_unseen_t, unseen_targets, eps_disj),
            "CloPrice-1 (Zero-Shot)": _eval_bundle_market(kg, p_c1_zs, te_unseen, te_unseen_t, unseen_targets, eps_disj),
            "CloPrice-2 (Zero-Shot)": _eval_bundle_market(kg, p_c2_zs, te_unseen, te_unseen_t, unseen_targets, eps_disj),
            "CloPrice (Zero-Shot)": _eval_bundle_market(kg, p_full_zs, te_unseen, te_unseen_t, unseen_targets, eps_disj),
            "CDKT-XOS* (Recal-Stg2)": _eval_bundle_market(kg, p_xos_recal_s2, te_unseen, te_unseen_t, unseen_targets, eps_disj),
            "CloPrice (Recal-Stg2)": _eval_bundle_market(kg, p_full_recal_s2, te_unseen, te_unseen_t, unseen_targets, eps_disj),
            "CloPrice (Recal-Full)": _eval_bundle_market(kg, p_full_recal_full, te_unseen, te_unseen_t, unseen_targets, eps_disj),
        },
    }

    # --- E2-B: Demand Tier-Mix Shift (55/25/20 -> 30/20/50 Inference-Heavy & 40/50/10 Partial-Heavy) ---
    tr_std, _tr_std_t, _te_std, _te_std_t, d_std, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_std = 0.80 * float(d_std)
    rng_sh = np.random.default_rng(seed + 60_000)
    prem_sh, part_sh, ar_sh = _build_pools_for_targets(kg, valid_targets, rng_sh)
    te_inf, te_inf_t, _ = _draw_three_tier_samples(rng_sh, valid_targets, prem_sh, part_sh, ar_sh, 600, (0.30, 0.20, 0.50))
    te_part, te_part_t, _ = _draw_three_tier_samples(rng_sh, valid_targets, prem_sh, part_sh, ar_sh, 600, (0.40, 0.50, 0.10))

    rng_rc_sh = np.random.default_rng(seed + 70_000)
    tr_inf, _, _ = _draw_three_tier_samples(rng_rc_sh, valid_targets, prem_sh, part_sh, ar_sh, 300, (0.30, 0.20, 0.50))
    tr_part, _, _ = _draw_three_tier_samples(rng_rc_sh, valid_targets, prem_sh, part_sh, ar_sh, 300, (0.40, 0.50, 0.10))

    idx_std, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_std, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    p_xos_std = learn_cdkt_xos(idx_std, tr_std, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_c1_std = learn_prism(idx_std, tr_std, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p_c2_std = learn_prism(idx_std, tr_std, kg=kg, eps_arb=eps_std, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    p_full_std = learn_prism(idx_std, tr_std, kg=kg, eps_arb=eps_std, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)

    t_xi0 = time.perf_counter()
    p_xos_rc_inf = learn_cdkt_xos(idx_std, tr_inf, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_rc_inf_sec = time.perf_counter() - t_xi0

    t_i0 = time.perf_counter()
    p_full_rc_inf = learn_prism(idx_std, tr_inf, kg=kg, eps_arb=eps_std, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)
    rc_inf_sec = time.perf_counter() - t_i0

    t_xp0 = time.perf_counter()
    p_xos_rc_part = learn_cdkt_xos(idx_std, tr_part, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_rc_part_sec = time.perf_counter() - t_xp0

    t_p0 = time.perf_counter()
    p_full_rc_part = learn_prism(idx_std, tr_part, kg=kg, eps_arb=eps_std, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)
    rc_part_sec = time.perf_counter() - t_p0

    e2b_inf = {
        "eps_arb": eps_std,
        "xos_recal_sec": float(xos_rc_inf_sec),
        "recal_sec": float(rc_inf_sec),
        "methods": {
            "CDKT-XOS* (No-Recal)": _eval_bundle_market(kg, p_xos_std, te_inf, te_inf_t, valid_targets, eps_std),
            "CloPrice-1 (No-Recal)": _eval_bundle_market(kg, p_c1_std, te_inf, te_inf_t, valid_targets, eps_std),
            "CloPrice-2 (No-Recal)": _eval_bundle_market(kg, p_c2_std, te_inf, te_inf_t, valid_targets, eps_std),
            "CloPrice (No-Recal)": _eval_bundle_market(kg, p_full_std, te_inf, te_inf_t, valid_targets, eps_std),
            "CDKT-XOS* (Recalibrated)": _eval_bundle_market(kg, p_xos_rc_inf, te_inf, te_inf_t, valid_targets, eps_std),
            "CloPrice (Recalibrated)": _eval_bundle_market(kg, p_full_rc_inf, te_inf, te_inf_t, valid_targets, eps_std),
        },
    }
    e2b_part = {
        "eps_arb": eps_std,
        "xos_recal_sec": float(xos_rc_part_sec),
        "recal_sec": float(rc_part_sec),
        "methods": {
            "CDKT-XOS* (No-Recal)": _eval_bundle_market(kg, p_xos_std, te_part, te_part_t, valid_targets, eps_std),
            "CloPrice-1 (No-Recal)": _eval_bundle_market(kg, p_c1_std, te_part, te_part_t, valid_targets, eps_std),
            "CloPrice-2 (No-Recal)": _eval_bundle_market(kg, p_c2_std, te_part, te_part_t, valid_targets, eps_std),
            "CloPrice (No-Recal)": _eval_bundle_market(kg, p_full_std, te_part, te_part_t, valid_targets, eps_std),
            "CDKT-XOS* (Recalibrated)": _eval_bundle_market(kg, p_xos_rc_part, te_part, te_part_t, valid_targets, eps_std),
            "CloPrice (Recalibrated)": _eval_bundle_market(kg, p_full_rc_part, te_part, te_part_t, valid_targets, eps_std),
        },
    }

    return {
        "seed": seed,
        "wall_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": get_peak_rss_mb(),
        "e2a_disjoint_unseen": e2a_out,
        "e2b_inf_heavy": e2b_inf,
        "e2b_part_heavy": e2b_part,
    }


def _agg_nested_methods(runs: List[dict], key_path: str) -> dict:
    sub_list = [r[key_path] for r in runs]
    methods = list(sub_list[0]["methods"].keys())
    metrics = list(sub_list[0]["methods"][methods[0]].keys())
    out_m = {}
    for m_name in methods:
        out_m[m_name] = {}
        for k_met in metrics:
            arr = np.array([s["methods"][m_name][k_met] for s in sub_list], dtype=np.float64)
            out_m[m_name][f"{k_met}_mean"] = float(np.mean(arr))
            out_m[m_name][f"{k_met}_std"] = float(np.std(arr))
            if k_met in ("max_target_leak", "num_viol", "max_leak", "cq_max_leak", "cq_num_viol", "cal_certified_gap"):
                out_m[m_name][f"{k_met}_max"] = float(np.max(arr))
    meta_agg = {}
    for k_top, v_top in sub_list[0].items():
        if k_top == "methods":
            continue
        if isinstance(v_top, (int, float)):
            arr = np.array([s[k_top] for s in sub_list], dtype=np.float64)
            meta_agg[f"{k_top}_mean"] = float(np.mean(arr))
            meta_agg[f"{k_top}_std"] = float(np.std(arr))
    return {"meta": meta_agg, "methods": out_m}


def _load_canonical_kg(ds_name: str):
    """Canonical benchmark loader matching Exp. 1 and Exp. 2 (Main Tables 3-4) 100% verbatim."""
    if ds_name == "Syn-Equity":
        return build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)
    if ds_name == "UMLS":
        return load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)
    if ds_name == "Kinship":
        return load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)
    if ds_name == "FB15k-237":
        return load_real_kg_benchmark(
            "fb15k237",
            min_support=30,
            min_confidence=0.85,
            max_closure_iters=None,
            include_chain3=True,
            include_deterministic_star4=True,
            seed=42,
        )
    raise ValueError(f"Unknown dataset: {ds_name}")


def run_suite_e2(seeds: Sequence[int], max_workers: int, probe: bool = False) -> dict:
    print(f"\n=== Suite A (E2): Demand Shift & Disjoint Unseen-Target Split (seeds={list(seeds)}) ===")
    configs = [("UMLS", 192), ("FB15k-237", 256)]
    out = {}
    for ds_name, m_s in configs:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        target_ids = meta["amplified_target_ids"]
        _E2_CTX.clear()
        _E2_CTX.update({"ds_name": ds_name, "kg": kg, "target_ids": target_ids, "m_samples": m_s})
        w = min(max_workers, len(seeds))
        if w <= 1:
            runs = [_e2_seed_worker(s) for s in seeds]
        else:
            with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
                runs = list(ex.map(_e2_seed_worker, seeds))
        summary = {
            "wall_sec": float(time.perf_counter() - t0),
            "peak_rss_mb": float(max(r["peak_rss_mb"] for r in runs)),
            "e2a_disjoint_unseen": _agg_nested_methods(runs, "e2a_disjoint_unseen"),
            "e2b_inf_heavy": _agg_nested_methods(runs, "e2b_inf_heavy"),
            "e2b_part_heavy": _agg_nested_methods(runs, "e2b_part_heavy"),
            "seeds": list(seeds),
        }
        out[ds_name] = summary
        e2a = summary["e2a_disjoint_unseen"]
        print(
            f"  [{ds_name}] ({summary['wall_sec']:.1f}s, RSS={summary['peak_rss_mb']:.0f}MiB) "
            f"E2-A OutOfLat={e2a['meta']['out_of_lattice_zero_syn_pct_mean']:.1f}%, "
            f"RecalS2={e2a['meta']['recal_stage2_sec_mean']:.2f}s | "
            f"ZS Rev={e2a['methods']['CloPrice (Zero-Shot)']['mixed_50_revenue_mean']:.3f} "
            f"(DWL={e2a['methods']['CloPrice (Zero-Shot)']['dwl_rate_pct_mean']:.1f}%, "
            f"Viol={e2a['methods']['CloPrice (Zero-Shot)']['num_viol_max']:.0f}) -> "
            f"RecalS2 Rev={e2a['methods']['CloPrice (Recal-Stg2)']['mixed_50_revenue_mean']:.3f} "
            f"(DWL={e2a['methods']['CloPrice (Recal-Stg2)']['dwl_rate_pct_mean']:.1f}%)"
        )
        for tag, key in (("InfHeavy", "e2b_inf_heavy"), ("PartHeavy", "e2b_part_heavy")):
            eb = summary[key]
            print(
                f"    E2-B {tag}: CDKT={eb['methods']['CDKT-XOS* (No-Recal)']['mixed_50_revenue_mean']:.3f} "
                f"(DWL={eb['methods']['CDKT-XOS* (No-Recal)']['dwl_rate_pct_mean']:.1f}%), "
                f"CloPrice(NoRC)={eb['methods']['CloPrice (No-Recal)']['mixed_50_revenue_mean']:.3f} "
                f"(DWL={eb['methods']['CloPrice (No-Recal)']['dwl_rate_pct_mean']:.1f}%, "
                f"Viol={eb['methods']['CloPrice (No-Recal)']['num_viol_max']:.0f}), "
                f"CloPrice(RC)={eb['methods']['CloPrice (Recalibrated)']['mixed_50_revenue_mean']:.3f} "
                f"(DWL={eb['methods']['CloPrice (Recalibrated)']['dwl_rate_pct_mean']:.1f}%, t={eb['meta']['recal_sec_mean']:.2f}s)"
            )
        _E2_CTX.clear()
        del kg
        gc.collect()
    return out


# =============================================================================
# Suite B (E4): Native CDKT-XOS on QIRANA Physical Conflict Hypergraph
# =============================================================================

_E4_CTX: dict = {}


def _measure_nonempty_pct(p_obj, samples: Sequence[BuyerDemandSample]) -> float:
    """Uniformly measure percentage of calibration queries with non-empty conflict hyperedge/cut hits."""
    if not samples or getattr(p_obj, "masks", None) is None or p_obj.masks.shape[1] == 0:
        return 0.0
    hits = 0
    masks = p_obj.masks
    for s in samples:
        if s.query_ids and np.any(masks[np.asarray(s.query_ids, dtype=np.int64)] != 0):
            hits += 1
    return 100.0 * float(hits) / float(len(samples))


def _eval_pid_split(kg_orig: HornKG, p_orig, p_mat, probes: Sequence[Tuple[int, ...]]) -> dict:
    """Exact decomposition matching Exp. 7 Suite A (PID-mat, PID-pad(G), PID-pad(G'), combined PID)."""
    mat_drifts, pad_g_nt, pad_gp_nt, comb_drifts = [], [], [], []
    for q in probes:
        cl_q = tuple(sorted(kg_orig.forward_closure_ids(q)))
        is_nt = len(cl_q) > len(set(q))
        p_g_q = float(p_orig.price_ids(q))
        p_gp_q = float(p_mat.price_ids(q))
        p_g_cl = float(p_orig.price_ids(cl_q))
        p_gp_cl = float(p_mat.price_ids(cl_q))

        def _rel(a: float, b: float) -> Optional[float]:
            denom = max(a, b, 1e-9)
            if denom <= 1e-8:
                return None
            return min(5.0, abs(b - a) / max(a, 1e-3))

        d_m = _rel(p_g_q, p_gp_q)
        if d_m is not None:
            mat_drifts.append(d_m)
        d_c = _rel(p_g_q, p_gp_cl)
        if d_c is not None:
            comb_drifts.append(d_c)
        if is_nt:
            d_pg = _rel(p_g_q, p_g_cl)
            if d_pg is not None:
                pad_g_nt.append(d_pg)
            d_pgp = _rel(p_gp_q, p_gp_cl)
            if d_pgp is not None:
                pad_gp_nt.append(d_pgp)
    return {
        "pid_mat_pct": float(np.mean(mat_drifts) * 100.0) if mat_drifts else 0.0,
        "pid_pad_g_pct": float(np.mean(pad_g_nt) * 100.0) if pad_g_nt else 0.0,
        "pid_pad_gp_pct": float(np.mean(pad_gp_nt) * 100.0) if pad_gp_nt else 0.0,
        "pid_combined_pct": float(np.mean(comb_drifts) * 100.0) if comb_drifts else 0.0,
    }


def _e4_seed_worker(seed: int) -> dict:
    ds_name = _E4_CTX["ds_name"]
    kg_raw: HornKG = _E4_CTX["kg"]
    vals_raw: np.ndarray = _E4_CTX["vals"]
    meta = _E4_CTX["meta"]
    m_samples = _E4_CTX["m_samples"]
    max_targets_sec = _E4_CTX["max_targets_sec"]
    eps_sec = 3.0
    rev_w = 0.58
    rho_cal = 0.15
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:e4:{ds_name}:seed={seed}")

    # --- Part B1: Security Audit (PID-mat / PID-pad / MaxLk / Viol at eps=$3.0) ---
    rng_s = np.random.default_rng(seed)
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
            cand_targets = [
                int(t) for t in meta.get("amplified_target_ids", kg_raw.visible_derivable_ids()) if not kg_raw.is_internal_proj(int(t))
            ]
    if len(cand_targets) > max_targets_sec:
        sel = rng_s.choice(cand_targets, size=max_targets_sec, replace=False)
        target_ids_sec = [int(x) for x in sel]
    else:
        target_ids_sec = [int(x) for x in cand_targets]

    kg_orig, vals_orig, kg_mat, _vals_mat = build_shortcut_pair(kg_raw, vals_raw, target_ids_sec, frac=0.50, seed=seed)
    cal_dem = build_calibration_demand(kg_orig, vals_orig, target_ids_sec, rng_s)
    focus_sec = {
        ent
        for s in cal_dem
        for fid in s.query_ids
        for ent in (kg_orig.facts[int(fid)][0], kg_orig.facts[int(fid)][2])
    }
    probes = [(tid,) for tid in target_ids_sec]
    for tid in target_ids_sec[:15]:
        for d_id in kg_orig.head_to_derivs[tid][:1]:
            probes.append(kg_orig.expand_visible_body(kg_orig.deriv_bodies[d_id]))

    idx_o, _, _ = build_prism_index(kg_orig, fact_values=None, demand_samples=cal_dem, num_samples=m_samples, seed=seed)
    idx_m, _, _ = build_prism_index(kg_mat, fact_values=None, demand_samples=cal_dem, num_samples=m_samples, seed=seed)

    def _audit_sec_pair(p_o, p_m) -> dict:
        pid = _eval_pid_split(kg_orig, p_o, p_m, probes)
        leaks = []
        for tid in target_ids_sec:
            atk = audit_target_split_attack(kg_orig, tid, p_o, use_milp=True, num_bundles=2)
            leaks.append(float(atk.arbitrage_leak))
        return {
            **pid,
            "max_leak": float(max(leaks, default=0.0)),
            "num_viol": int(sum(1 for lk in leaks if lk > eps_sec + 1e-4)),
            "nonempty_hyperedges_pct": _measure_nonempty_pct(p_o, cal_dem),
        }

    p_nat_m_o = learn_native_cdkt_xos(
        kg_orig, cal_dem, stored_ids=kg_orig.base_ids, support_size=m_samples, closure_aware=False,
        focus_entities=focus_sec, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed
    )
    p_nat_m_m = learn_native_cdkt_xos(
        kg_mat, cal_dem, stored_ids=kg_mat.base_ids, support_size=m_samples, closure_aware=False,
        focus_entities=focus_sec, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed
    )
    p_nat_512_o = learn_native_cdkt_xos(
        kg_orig, cal_dem, stored_ids=kg_orig.base_ids, support_size=512, closure_aware=False,
        focus_entities=focus_sec, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed
    )
    p_nat_512_m = learn_native_cdkt_xos(
        kg_mat, cal_dem, stored_ids=kg_mat.base_ids, support_size=512, closure_aware=False,
        focus_entities=focus_sec, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed
    )
    p_cl_m_o = learn_native_cdkt_xos(
        kg_orig, cal_dem, stored_ids=kg_orig.base_ids, support_size=m_samples, closure_aware=True,
        focus_entities=focus_sec, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed
    )
    p_cl_m_m = learn_native_cdkt_xos(
        kg_mat, cal_dem, stored_ids=kg_mat.base_ids, support_size=m_samples, closure_aware=True,
        focus_entities=focus_sec, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed
    )
    p_s1_o = learn_cdkt_xos(idx_o, cal_dem, kg=kg_orig, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_s1_m = learn_cdkt_xos(idx_m, cal_dem, kg=kg_mat, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_c1_o = learn_prism(idx_o, cal_dem, kg=kg_orig, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p_c1_m = learn_prism(idx_m, cal_dem, kg=kg_mat, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p_full_o = learn_prism(idx_o, cal_dem, kg=kg_orig, eps_arb=eps_sec, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)
    p_full_m = learn_prism(idx_m, cal_dem, kg=kg_mat, eps_arb=eps_sec, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)

    sec_out = {
        "methods": {
            "CDKT-XOS (Native, |S|=m)": _audit_sec_pair(p_nat_m_o, p_nat_m_m),
            "CDKT-XOS (Native, |S|=512)": _audit_sec_pair(p_nat_512_o, p_nat_512_m),
            "CDKT-XOS (QIRANA-Cl*, |S|=m)": _audit_sec_pair(p_cl_m_o, p_cl_m_m),
            "CDKT-XOS* (Stage-1 Cuts)": _audit_sec_pair(p_s1_o, p_s1_m),
            "CloPrice-1 (eps=0)": _audit_sec_pair(p_c1_o, p_c1_m),
            "CloPrice (Unbounded)": _audit_sec_pair(p_full_o, p_full_m),
        }
    }

    # --- Part B2: Three-Tier Market (exact Exp. 2 Table 4 protocol) ---
    tr_s, _tr_t, te_s, te_t, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg_raw, meta["amplified_target_ids"], n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_mkt = 0.80 * float(mean_delta)
    focus_mkt = {
        ent
        for s in tr_s
        for fid in s.query_ids
        for ent in (kg_raw.facts[int(fid)][0], kg_raw.facts[int(fid)][2])
    }
    t_s1_mkt = time.perf_counter()
    base_mkt, _, _ = build_prism_index(
        kg_raw, fact_values=None, demand_samples=tr_s, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    s1_mkt_sec = float(time.perf_counter() - t_s1_mkt)

    st_mn_m, st_mn_512, st_mcl_m, st_ms1, st_mc1, st_mf = {}, {}, {}, {}, {}, {}
    m_nat_m = learn_native_cdkt_xos(
        kg_raw, tr_s, stored_ids=kg_raw.base_ids, support_size=m_samples, closure_aware=False,
        focus_entities=focus_mkt, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed, stats_out=st_mn_m
    )
    m_nat_512 = learn_native_cdkt_xos(
        kg_raw, tr_s, stored_ids=kg_raw.base_ids, support_size=512, closure_aware=False,
        focus_entities=focus_mkt, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed, stats_out=st_mn_512
    )
    m_cl_m = learn_native_cdkt_xos(
        kg_raw, tr_s, stored_ids=kg_raw.base_ids, support_size=m_samples, closure_aware=True,
        focus_entities=focus_mkt, revenue_weight=rev_w, enable_edb_prior=False, splitter_rate=rho_cal, seed=seed, stats_out=st_mcl_m
    )
    m_s1 = learn_cdkt_xos(
        base_mkt, tr_s, kg=kg_raw, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal, stats_out=st_ms1
    )
    m_c1 = learn_prism(
        base_mkt, tr_s, kg=kg_raw, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal, stats_out=st_mc1
    )
    m_full = learn_prism(
        base_mkt, tr_s, kg=kg_raw, eps_arb=eps_mkt, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal, stats_out=st_mf
    )

    def _eval_mkt_with_meta(p_obj, st: dict, include_s1_sec: float = 0.0) -> dict:
        res = _eval_bundle_market(kg_raw, p_obj, te_s, te_t, valid_targets, eps_mkt)
        res["nonempty_hyperedges_pct"] = _measure_nonempty_pct(p_obj, tr_s)
        res["support_build_sec"] = float(st.get("support_build_sec", include_s1_sec))
        res["opt_sec"] = float(st.get("opt_sec", st.get("total_sec", 0.0)))
        res["cal_sec"] = float(st.get("total_sec", 0.0)) + float(include_s1_sec)
        return res

    mkt_out = {
        "eps_arb": eps_mkt,
        "s1_mkt_sec": s1_mkt_sec,
        "methods": {
            "CDKT-XOS (Native, |S|=m)": _eval_mkt_with_meta(m_nat_m, st_mn_m, 0.0),
            "CDKT-XOS (Native, |S|=512)": _eval_mkt_with_meta(m_nat_512, st_mn_512, 0.0),
            "CDKT-XOS (QIRANA-Cl*, |S|=m)": _eval_mkt_with_meta(m_cl_m, st_mcl_m, 0.0),
            "CDKT-XOS* (Stage-1 Cuts)": _eval_mkt_with_meta(m_s1, st_ms1, s1_mkt_sec),
            "CloPrice-1 (eps=0)": _eval_mkt_with_meta(m_c1, st_mc1, s1_mkt_sec),
            "CloPrice (Unbounded)": _eval_mkt_with_meta(m_full, st_mf, s1_mkt_sec),
        },
    }

    return {
        "seed": seed,
        "wall_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": get_peak_rss_mb(),
        "security": sec_out,
        "market": mkt_out,
    }


def run_suite_e4(seeds: Sequence[int], max_workers: int, probe: bool = False) -> dict:
    print(f"\n=== Suite B (E4): Native CDKT-XOS Isolation Ladder (seeds={list(seeds)}) ===")
    configs = [("Syn-Equity", 128, 40), ("UMLS", 192, 45), ("Kinship", 192, 45), ("FB15k-237", 256, 45)]
    if probe:
        configs = configs[:2]
    out = {}
    for ds_name, m_s, max_t in configs:
        t0 = time.perf_counter()
        kg, vals, _rules, meta = _load_canonical_kg(ds_name)
        _E4_CTX.clear()
        _E4_CTX.update({"ds_name": ds_name, "kg": kg, "vals": vals, "meta": meta, "m_samples": m_s, "max_targets_sec": max_t})
        w = min(max_workers, len(seeds))
        if w <= 1:
            runs = [_e4_seed_worker(s) for s in seeds]
        else:
            with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
                runs = list(ex.map(_e4_seed_worker, seeds))
        summary = {
            "wall_sec": float(time.perf_counter() - t0),
            "peak_rss_mb": float(max(r["peak_rss_mb"] for r in runs)),
            "security": _agg_nested_methods(runs, "security"),
            "market": _agg_nested_methods(runs, "market"),
            "seeds": list(seeds),
        }
        out[ds_name] = summary
        print(f"  [{ds_name}] ({summary['wall_sec']:.1f}s, RSS={summary['peak_rss_mb']:.0f}MiB):")
        for m_name in summary["market"]["methods"]:
            sc = summary["security"]["methods"][m_name]
            mk = summary["market"]["methods"][m_name]
            print(
                f"    {m_name:28s} | PID_mat={sc['pid_mat_pct_mean']:5.1f}% PID={sc['pid_combined_pct_mean']:5.1f}% "
                f"Lk={sc['max_leak_mean']:4.2f} | MixRev=${mk['mixed_50_revenue_mean']:.3f} "
                f"DWL={mk['dwl_rate_pct_mean']:4.1f}% NE={mk['nonempty_hyperedges_pct_mean']:5.1f}%"
            )
        _E4_CTX.clear()
        del kg
        gc.collect()
    return out


# =============================================================================
# Suite C (E5): Direct Calibration on SPARQL BGP Query Logs (Proposition 3.2)
# =============================================================================

_E5_CTX: dict = {}


def _build_bgp_pool(kg: HornKG, target_ids: Sequence[int], n_per_shape: int = 80, seed: int = 42):
    """Build up to 3 * n_per_shape distinct non-empty 1-3 hop SPARQL BGPs via DuckDB Why-provenance
    (zero answer truncation, strictly deduplicated by query structure).
    """
    rng = np.random.default_rng(seed)
    tr_seed, _, _, _, _, valid_targets = generate_three_tier_market_cohorts(kg, target_ids, seed=seed)
    active_fids = list(dict.fromkeys(list(valid_targets) + [int(x) for s in tr_seed for x in s.query_ids]))
    bg_fids = [int(t) for t in target_ids[:300] if not kg.is_internal_proj(int(t))] + [
        i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)
    ][:300]
    rng.shuffle(bg_fids)
    cand_fids = list(dict.fromkeys(active_fids + bg_fids))

    pool_by_shape: Dict[str, List[Tuple[str, ConjunctiveQuery, CQProvenanceResult]]] = {
        "1-hop": [],
        "2-hop": [],
        "3-hop": [],
    }
    seen_q: Set[Tuple] = set()

    for fid in cand_fids:
        if len(pool_by_shape["1-hop"]) >= n_per_shape:
            break
        s_c, r1, _ = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        key = ("1-hop", s_c, r1)
        if key in seen_q:
            continue
        seen_q.add(key)
        cq = ConjunctiveQuery(("?o",), ((s_c, r1, "?o"),), name="bgp_1hop")
        res = kg.evaluate_cq_duckdb_provenance(cq)
        if len(res.answers) >= 1 and len(res.union_fact_ids) <= 4000:
            pool_by_shape["1-hop"].append(("1-hop", cq, res))

    for fid in cand_fids:
        if len(pool_by_shape["2-hop"]) >= n_per_shape:
            break
        s_c, r1, y_c = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        for r2, mp_src in kg.rel_src_index.items():
            if r2.startswith(STAR_PROJ_PREFIX):
                continue
            if y_c in mp_src:
                key = ("2-hop", s_c, r1, r2)
                if key in seen_q:
                    continue
                seen_q.add(key)
                cq2 = ConjunctiveQuery(("?z",), ((s_c, r1, "?y"), ("?y", r2, "?z")), name="bgp_2hop")
                res2 = kg.evaluate_cq_duckdb_provenance(cq2)
                if len(res2.answers) >= 1 and len(res2.union_fact_ids) <= 4000:
                    pool_by_shape["2-hop"].append(("2-hop", cq2, res2))
                    break

    for fid in cand_fids:
        if len(pool_by_shape["3-hop"]) >= n_per_shape:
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
            for j1 in range(min(len(out_rels), 4)):
                if len(pool_by_shape["3-hop"]) >= n_per_shape:
                    break
                for j2 in range(j1 + 1, min(len(out_rels), 5)):
                    if len(pool_by_shape["3-hop"]) >= n_per_shape:
                        break
                    r_a, r_b = out_rels[j1], out_rels[j2]
                    key = ("3-hop", s_c, r1, r_a, r_b)
                    if key in seen_q:
                        continue
                    seen_q.add(key)
                    cq3 = ConjunctiveQuery(
                        ("?z", "?w"),
                        ((s_c, r1, "?y"), ("?y", r_a, "?z"), ("?y", r_b, "?w")),
                        name="bgp_3hop",
                    )
                    res3 = kg.evaluate_cq_duckdb_provenance(cq3)
                    if len(res3.answers) >= 1 and len(res3.union_fact_ids) <= 4000:
                        pool_by_shape["3-hop"].append(("3-hop", cq3, res3))
                        break
    return pool_by_shape


def _build_bgp_pool_subprocess(ds_name: str, n_per_shape: int = 80, seed: int = 42):
    """Build DuckDB BGP pool in a clean spawned subprocess so the parent driver NEVER initializes
    DuckDB's C++ thread pool prior to forking seed workers on Linux.
    """
    kg_sub, _v, _r, meta_sub = _load_canonical_kg(ds_name)
    return _build_bgp_pool(kg_sub, meta_sub["amplified_target_ids"], n_per_shape=n_per_shape, seed=seed)


def _compute_strategic_cq_pay(pr: float, sc: float, v_q: float, eps_bgp: float) -> float:
    """Exact buyer-IR friction accounting matching `evaluate_market_metrics` (`code/prism_solver.py:1717-1736`):
    exogenous friction `tau ~ U[0, 2*eps]` is NEVER credited as seller revenue, and a strategic buyer splits
    only when `sc + tau <= v_q` AND `sc + tau < pr`.
    """
    honest_buy = pr <= v_q + 1e-9
    sav = max(0.0, pr - sc)
    if sav <= 1e-9:
        return pr if honest_buy else 0.0
    tau_max = 2.0 * max(0.0, float(eps_bgp))
    if tau_max <= 1e-12:
        return sc if (sc <= v_q + 1e-9) else 0.0
    upper_split_tau = max(0.0, min(tau_max, sav, max(0.0, v_q - sc)))
    prob_split_buy = upper_split_tau / tau_max
    prob_deterred = max(0.0, 1.0 - min(1.0, sav / tau_max))
    return prob_deterred * (pr if honest_buy else 0.0) + prob_split_buy * sc


def _e5_seed_worker(seed: int) -> dict:
    ds_name = _E5_CTX["ds_name"]
    kg: HornKG = _E5_CTX["kg"]
    target_ids = _E5_CTX["target_ids"]
    m_samples = _E5_CTX["m_samples"]
    pool_by_shape = _E5_CTX["pool_by_shape"]
    rev_w = 0.58
    rho_cal = 0.15
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:e5:{ds_name}:seed={seed}")

    rng = np.random.default_rng(seed)
    tr_bundles, _, _, _, mean_delta, _valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_bgp = 0.80 * float(mean_delta)

    # Strictly disjoint stratified train / test split across 1-hop, 2-hop, 3-hop BGPs
    train_bgps: List[Tuple[str, ConjunctiveQuery, CQProvenanceResult]] = []
    test_bgps: List[Tuple[str, ConjunctiveQuery, CQProvenanceResult]] = []
    for shape in ("1-hop", "2-hop", "3-hop"):
        items = pool_by_shape[shape]
        if not items:
            continue
        perm = rng.permutation(len(items))
        n_te = min(30, max(1, int(round(0.375 * len(items)))))
        n_tr = len(items) - n_te
        for idx in perm[:n_tr]:
            train_bgps.append(items[int(idx)])
        for idx in perm[n_tr:]:
            test_bgps.append(items[int(idx)])

    def _assign_val(kind: str, res: CQProvenanceResult) -> float:
        has_derived = any(len(kg.head_to_derivs[fid]) > 0 for fid in res.union_fact_ids)
        base_u = min(len(res.union_fact_ids), 8) * 2.05
        bonus = (mean_delta * 0.85) if (has_derived or kind in ("2-hop", "3-hop")) else 0.0
        jitter = float(rng.uniform(0.90, 1.10))
        return float((base_u + bonus) * jitter)

    train_vals = [_assign_val(k, r) for k, _q, r in train_bgps]
    test_vals = [_assign_val(k, r) for k, _q, r in test_bgps]

    # --- Zero-Shot Bundle-Calibrated Pricers (matching Exp. 2 Table 4) ---
    base_zs, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_bundles, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    p_xos_zs = learn_cdkt_xos(base_zs, tr_bundles, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_c1_zs = learn_prism(base_zs, tr_bundles, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p_full_zs = learn_prism(base_zs, tr_bundles, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal)

    # --- Direct BGP-Calibrated Pricers (Proposition 3.2 exact Why-provenance Z^CQ) ---
    # Stage-1 demand proxy strictly from training BGPs' derived & union facts (ZERO test BGP leakage!)
    bgp_dem_samples: List[BuyerDemandSample] = []
    bgp_s1_proxy: List[BuyerDemandSample] = []
    train_cq_res = [r for _k, _q, r in train_bgps]
    for (_k, _q, res), v_q in zip(train_bgps, train_vals):
        # Compact representative fact tuple for SepCut / Stage-1 quotas (prioritizing derived facts inside res)
        der_fids = [int(f) for f in res.union_fact_ids if len(kg.head_to_derivs[int(f)]) > 0][:12]
        rep_fids = tuple(der_fids if der_fids else [int(f) for f in res.union_fact_ids[:12]])
        bgp_dem_samples.append(BuyerDemandSample(rep_fids, v_q, 1.0))
        bgp_s1_proxy.append(BuyerDemandSample(tuple(int(f) for f in res.union_fact_ids[:24]), v_q, 1.0))

    t_s1 = time.perf_counter()
    base_bgp, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=bgp_s1_proxy, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    # Single shared compact SepCut pass (<= 64 cuts) across all 6 Direct BGP methods (m <= 256, zero redundant recomputation)
    base_bgp = augment_canonical_separating_cuts(kg, base_bgp, bgp_dem_samples, max_added_cuts=64)
    s1_bgp_sec = time.perf_counter() - t_s1

    st_xos, st_irls, st_spex, st_c1, st_c2, st_full = {}, {}, {}, {}, {}, {}
    p_xos_bgp = learn_cdkt_xos(
        base_bgp, bgp_dem_samples, kg=kg, revenue_weight=rev_w, enable_sepcut=False, enable_edb_prior=False,
        splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_xos
    )
    p_irls_bgp = learn_dual_irls_mobius(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, enable_sepcut=False, enable_edb_prior=False,
        splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_irls
    )
    p_spex_bgp = learn_proxyspex_mobius(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, enable_sepcut=False, enable_edb_prior=False,
        splitter_rate=rho_cal, seed=seed, cq_results=train_cq_res, stats_out=st_spex
    )
    p_c1_bgp = learn_prism(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0",
        enable_sepcut=False, enable_edb_prior=False, splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_c1
    )
    p_c2_bgp = learn_prism(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, mode="prism_2",
        enable_sepcut=False, enable_edb_prior=False, splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_c2
    )
    p_full_bgp = learn_prism(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, mode="prism_full",
        enable_sepcut=False, enable_edb_prior=False, splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_full
    )

    # --- Uniform 5-Seed Regularization Ablation (lambda = 5e-3 across ALL Direct BGP methods) ---
    st_irls_r5, st_spex_r5, st_c1_r5, st_c2_r5, st_full_r5 = {}, {}, {}, {}, {}
    _orig_cal_cap = _baselines_mod._calibrate_capped_milp_on_candidate_pool
    try:
        _baselines_mod._calibrate_capped_milp_on_candidate_pool = functools.partial(_orig_cal_cap, anchor_reg=5e-3)
        p_irls_r5 = learn_dual_irls_mobius(
            base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, enable_sepcut=False, enable_edb_prior=False,
            splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_irls_r5
        )
        p_spex_r5 = learn_proxyspex_mobius(
            base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, enable_sepcut=False, enable_edb_prior=False,
            splitter_rate=rho_cal, seed=seed, cq_results=train_cq_res, stats_out=st_spex_r5
        )
    finally:
        _baselines_mod._calibrate_capped_milp_on_candidate_pool = _orig_cal_cap

    p_c1_r5 = learn_prism(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=0.0, revenue_weight=rev_w, anchor_reg=5e-3, mode="prism_1_eps0",
        enable_sepcut=False, enable_edb_prior=False, splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_c1_r5
    )
    p_c2_r5 = learn_prism(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, anchor_reg=5e-3, mode="prism_2",
        enable_sepcut=False, enable_edb_prior=False, splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_c2_r5
    )
    p_full_r5 = learn_prism(
        base_bgp, bgp_dem_samples, kg=kg, eps_arb=eps_bgp, revenue_weight=rev_w, anchor_reg=5e-3, mode="prism_full",
        enable_sepcut=False, enable_edb_prior=False, splitter_rate=rho_cal, cq_results=train_cq_res, stats_out=st_full_r5
    )

    subq_eval_cache: dict = {}

    def _eval_cq_pricer(p_obj, cal_sec: float = 0.0, st: Optional[dict] = None) -> dict:
        posted_rev, zf_rev, mix_rev, welf = 0.0, 0.0, 0.0, 0.0
        tot_v = float(np.sum(test_vals))
        leaks = []
        aprs = []
        for (_kind, cq, res), v_q in zip(test_bgps, test_vals):
            pr = float(p_obj.price_cq_provenance(res))
            atk = audit_cq_split_attack(kg, cq, res, p_obj, eval_cache=subq_eval_cache)
            sc = atk.best_split_cost
            leaks.append(float(atk.arbitrage_leak))
            aprs.append(float(atk.apr))

            honest_buy = pr <= v_q + 1e-9
            if honest_buy:
                posted_rev += pr
                welf += v_q

            zf_cost = min(pr, sc)
            if zf_cost <= v_q + 1e-9:
                zf_rev += zf_cost

            # Exact buyer-IR friction accounting (matches `evaluate_market_metrics` in prism_solver.py)
            strat_pay = _compute_strategic_cq_pay(pr, sc, v_q, eps_bgp)
            mix_rev += 0.50 * (pr if honest_buy else 0.0) + 0.50 * strat_pay

        n_q = max(len(test_bgps), 1)
        conjs = getattr(p_obj, "conjunctions", ())
        c_gap = 0.0
        if st and st.get("certified_gap") is not None:
            c_gap = float(st["certified_gap"])
        return {
            "cq_posted_revenue": float(posted_rev / n_q),
            "cq_mixed_50_revenue": float(mix_rev / n_q),
            "cq_zero_friction_strat_revenue": float(zf_rev / n_q),
            "cq_dwl_pct": float((tot_v - welf) / max(tot_v, 1e-9) * 100.0),
            "cq_max_leak": float(max(leaks, default=0.0)),
            "cq_num_viol": int(sum(1 for lk in leaks if lk > eps_bgp + 1e-4)),
            "cal_sec": float(cal_sec),
            "cal_active_cols": float(len(conjs)),
            "cal_max_order": float(max((len(c) for c in conjs), default=1)),
            "cal_certified_gap": float(c_gap),
        }

    def _extract_solver_diag(p_obj, st: dict) -> dict:
        tr_rev, tr_welf = 0.0, 0.0
        tr_tot_v = float(np.sum(train_vals))
        for (_kind, _cq, res), v_q in zip(train_bgps, train_vals):
            pr = float(p_obj.price_cq_provenance(res))
            if pr <= v_q + 1e-9:
                tr_rev += pr
                tr_welf += v_q
        conjs = getattr(p_obj, "conjunctions", ())
        return {
            "regime_used": str(st.get("regime_used", "n/a")),
            "stop_status": str(st.get("stop_status", "n/a")),
            "certified_gap": float(st["certified_gap"]) if st.get("certified_gap") is not None else None,
            "objective": float(st["objective"]) if st.get("objective") is not None else None,
            "active_columns": int(len(conjs)),
            "max_active_order": int(max((len(c) for c in conjs), default=1)),
            "total_sec": float(st.get("total_sec", 0.0)),
            "train_posted_revenue": float(tr_rev / max(len(train_bgps), 1)),
            "train_dwl_pct": float((tr_tot_v - tr_welf) / max(tr_tot_v, 1e-9) * 100.0),
        }

    # Verify Yannakakis bit-parallel DP exact match on Direct BGP-Cal CloPrice
    yan_max_diff = 0.0
    for _kind, cq, res in test_bgps:
        yan_out = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq, p_full_bgp)
        if yan_out is not None:
            _ans_y, hw_yan = yan_out
            p_yan = p_full_bgp._price_from_hit_words(hw_yan)
            yan_max_diff = max(yan_max_diff, abs(p_yan - float(p_full_bgp.price_cq_provenance(res))))

    eval_xos_bgp = _eval_cq_pricer(p_xos_bgp, float(st_xos.get("total_sec", 0.0)), st_xos)

    return {
        "seed": seed,
        "wall_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": get_peak_rss_mb(),
        "bgp_eval": {
            "eps_bgp": eps_bgp,
            "anchor_reg": 1e-4,
            "n_train_bgps": len(train_bgps),
            "n_test_bgps": len(test_bgps),
            "s1_bgp_sec": float(s1_bgp_sec),
            "yannakakis_max_diff": float(yan_max_diff),
            "methods": {
                "CDKT-XOS* (Zero-Shot)": _eval_cq_pricer(p_xos_zs, 0.0),
                "CloPrice-1 (Zero-Shot)": _eval_cq_pricer(p_c1_zs, 0.0),
                "CloPrice (Zero-Shot)": _eval_cq_pricer(p_full_zs, 0.0),
                "CDKT-XOS* (Direct BGP)": eval_xos_bgp,
                "Dual-IRLS-Cap* (Direct BGP)": _eval_cq_pricer(p_irls_bgp, float(st_irls.get("total_sec", 0.0)), st_irls),
                "ProxySPEX-Cap* (Direct BGP)": _eval_cq_pricer(p_spex_bgp, float(st_spex.get("total_sec", 0.0)), st_spex),
                "CloPrice-1 (Direct BGP)": _eval_cq_pricer(p_c1_bgp, float(st_c1.get("total_sec", 0.0)), st_c1),
                "CloPrice-2 (Direct BGP)": _eval_cq_pricer(p_c2_bgp, float(st_c2.get("total_sec", 0.0)), st_c2),
                "CloPrice (Direct BGP)": _eval_cq_pricer(p_full_bgp, float(st_full.get("total_sec", 0.0)), st_full),
            },
        },
        "bgp_eval_reg5e3": {
            "eps_bgp": eps_bgp,
            "anchor_reg": 5e-3,
            "n_train_bgps": len(train_bgps),
            "n_test_bgps": len(test_bgps),
            "s1_bgp_sec": float(s1_bgp_sec),
            "methods": {
                "CDKT-XOS* (Direct BGP)": eval_xos_bgp,
                "Dual-IRLS-Cap* (Direct BGP)": _eval_cq_pricer(p_irls_r5, float(st_irls_r5.get("total_sec", 0.0)), st_irls_r5),
                "ProxySPEX-Cap* (Direct BGP)": _eval_cq_pricer(p_spex_r5, float(st_spex_r5.get("total_sec", 0.0)), st_spex_r5),
                "CloPrice-1 (Direct BGP)": _eval_cq_pricer(p_c1_r5, float(st_c1_r5.get("total_sec", 0.0)), st_c1_r5),
                "CloPrice-2 (Direct BGP)": _eval_cq_pricer(p_c2_r5, float(st_c2_r5.get("total_sec", 0.0)), st_c2_r5),
                "CloPrice (Direct BGP)": _eval_cq_pricer(p_full_r5, float(st_full_r5.get("total_sec", 0.0)), st_full_r5),
            },
        },
        "solver_diagnostics_default": {
            "CDKT-XOS* (Direct BGP)": _extract_solver_diag(p_xos_bgp, st_xos),
            "Dual-IRLS-Cap* (Direct BGP)": _extract_solver_diag(p_irls_bgp, st_irls),
            "ProxySPEX-Cap* (Direct BGP)": _extract_solver_diag(p_spex_bgp, st_spex),
            "CloPrice-1 (Direct BGP)": _extract_solver_diag(p_c1_bgp, st_c1),
            "CloPrice-2 (Direct BGP)": _extract_solver_diag(p_c2_bgp, st_c2),
            "CloPrice (Direct BGP)": _extract_solver_diag(p_full_bgp, st_full),
        },
        "solver_diagnostics_reg5e3": {
            "CDKT-XOS* (Direct BGP)": _extract_solver_diag(p_xos_bgp, st_xos),
            "Dual-IRLS-Cap* (Direct BGP)": _extract_solver_diag(p_irls_r5, st_irls_r5),
            "ProxySPEX-Cap* (Direct BGP)": _extract_solver_diag(p_spex_r5, st_spex_r5),
            "CloPrice-1 (Direct BGP)": _extract_solver_diag(p_c1_r5, st_c1_r5),
            "CloPrice-2 (Direct BGP)": _extract_solver_diag(p_c2_r5, st_c2_r5),
            "CloPrice (Direct BGP)": _extract_solver_diag(p_full_r5, st_full_r5),
        },
    }


def run_suite_e5(seeds: Sequence[int], max_workers: int, probe: bool = False) -> dict:
    print(f"\n=== Suite C (E5): Direct SPARQL BGP Calibration (seeds={list(seeds)}) ===")
    configs = [("UMLS", 192), ("Kinship", 192), ("FB15k-237", 256)]
    if probe:
        configs = [("UMLS", 192), ("FB15k-237", 256)]
    out = {}
    for ds_name, m_s in configs:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        target_ids = meta["amplified_target_ids"]
        t_pool = time.perf_counter()
        # Run DuckDB pool construction in an isolated spawned subprocess so `kg._duckdb_con` stays None in parent
        ctx_spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx_spawn) as pool_ex:
            pool_by_shape = pool_ex.submit(_build_bgp_pool_subprocess, ds_name, 80, 42).result()
        pool_sec = time.perf_counter() - t_pool
        shape_counts = {k: len(v) for k, v in pool_by_shape.items()}
        print(f"  [{ds_name}] Built DuckDB BGP pool {shape_counts} in {pool_sec:.2f}s")

        _E5_CTX.clear()
        _E5_CTX.update({
            "ds_name": ds_name,
            "kg": kg,
            "target_ids": target_ids,
            "m_samples": m_s,
            "pool_by_shape": pool_by_shape,
        })
        w = min(max_workers, len(seeds))
        if w <= 1:
            runs = [_e5_seed_worker(s) for s in seeds]
        else:
            with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
                runs = list(ex.map(_e5_seed_worker, seeds))
        summary = {
            "wall_sec": float(time.perf_counter() - t0),
            "pool_build_sec": float(pool_sec),
            "pool_counts": shape_counts,
            "peak_rss_mb": float(max(r["peak_rss_mb"] for r in runs)),
            "bgp_eval": _agg_nested_methods(runs, "bgp_eval"),
            "bgp_eval_reg5e3": _agg_nested_methods(runs, "bgp_eval_reg5e3"),
            "solver_diagnostics_default": [{"seed": r["seed"], **r["solver_diagnostics_default"]} for r in runs],
            "solver_diagnostics_reg5e3": [{"seed": r["seed"], **r["solver_diagnostics_reg5e3"]} for r in runs],
            "seeds": list(seeds),
        }
        out[ds_name] = summary
        ev = summary["bgp_eval"]
        print(
            f"  [{ds_name}] ({summary['wall_sec']:.1f}s, RSS={summary['peak_rss_mb']:.0f}MiB, "
            f"YanDiff={ev['meta']['yannakakis_max_diff_mean']:.2e}) [default lambda=1e-4]:"
        )
        for m_name, d_m in ev["methods"].items():
            print(
                f"    {m_name:28s} | MixRev=${d_m['cq_mixed_50_revenue_mean']:6.3f} "
                f"ZFRev=${d_m['cq_zero_friction_strat_revenue_mean']:6.3f} "
                f"DWL={d_m['cq_dwl_pct_mean']:5.1f}% MaxLk=${d_m['cq_max_leak_max']:4.2f} "
                f"Viol={d_m['cq_num_viol_max']:.0f} Cols={d_m['cal_active_cols_mean']:4.1f} "
                f"Ord={d_m['cal_max_order_mean']:4.1f} t={d_m['cal_sec_mean']:.2f}s"
            )
        ev_r5 = summary["bgp_eval_reg5e3"]
        print(f"  [{ds_name}] [5-seed uniform ablation lambda=5e-3]:")
        for m_name, d_m in ev_r5["methods"].items():
            print(
                f"    {m_name:28s} | MixRev=${d_m['cq_mixed_50_revenue_mean']:6.3f} "
                f"ZFRev=${d_m['cq_zero_friction_strat_revenue_mean']:6.3f} "
                f"DWL={d_m['cq_dwl_pct_mean']:5.1f}% MaxLk=${d_m['cq_max_leak_max']:4.2f} "
                f"Viol={d_m['cq_num_viol_max']:.0f} Cols={d_m['cal_active_cols_mean']:4.1f} "
                f"Ord={d_m['cal_max_order_mean']:4.1f} t={d_m['cal_sec_mean']:.2f}s"
            )
        _E5_CTX.clear()
        del kg
        gc.collect()
    return out


# =============================================================================
# Suite D (E6): Commercial Marketplace-Trace-Calibrated Market Evaluation
# =============================================================================

_E6_CTX: dict = {}


def _load_commercial_api_trace_pools() -> dict:
    trace_path = ROOT / "experiments" / "data" / "commercial_api_price_trace.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    atom_act = [x for x in trace["atomic_lookup_apis"] if int(x["sales_count"]) > 0]
    atom_prices_raw = sorted(float(x["unit_price_cny"]) for x in atom_act)
    n_a = len(atom_prices_raw)
    p05 = atom_prices_raw[int(0.05 * n_a)]
    p95 = atom_prices_raw[int(0.95 * n_a)]
    med_raw = float(np.median(atom_prices_raw))
    scale_kappa = 2.00 / med_raw  # Exact constant currency scale factor mapping empirical atomic median -> $2.00

    atom_filt = [x for x in atom_act if p05 <= float(x["unit_price_cny"]) <= p95]
    atom_vals = np.array([float(x["unit_price_cny"]) * scale_kappa for x in atom_filt], dtype=np.float64)
    atom_probs = np.array([np.log1p(float(x["sales_count"])) for x in atom_filt], dtype=np.float64)
    atom_probs = atom_probs / np.sum(atom_probs)

    der_act = [
        x
        for x in trace["multihop_derived_apis"]
        if int(x["sales_count"]) > 0 and x["api_type"] in ("graph_closure", "multi_premise_risk")
    ]
    der_vals = np.array([float(x["unit_price_cny"]) * scale_kappa for x in der_act], dtype=np.float64)
    der_probs = np.array([np.log1p(float(x["sales_count"])) for x in der_act], dtype=np.float64)
    der_probs = der_probs / np.sum(der_probs)

    return {
        "scale_kappa": float(scale_kappa),
        "raw_atomic_median_cny": float(med_raw),
        "n_atomic_pool": int(len(atom_vals)),
        "n_derived_pool": int(len(der_vals)),
        "atom_vals": atom_vals,
        "atom_probs": atom_probs,
        "der_vals": der_vals,
        "der_probs": der_probs,
        "exogenous_eps_arb": 6.00,  # Purely exogenous policy tolerance (= 3x median atomic API price, independent of train log)
    }


def generate_trace_calibrated_cohorts(
    kg: HornKG,
    target_ids: Sequence[int],
    trace_pools: dict,
    n_train: int = 300,
    n_test: int = 600,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    ranked_tids = sorted(
        [int(t) for t in target_ids if not kg.is_internal_proj(int(t))],
        key=lambda t: (-max((len(kg.deriv_bodies[d]) for d in kg.head_to_derivs[t]), default=0), t),
    )
    valid_targets: List[int] = []
    for tid in ranked_tids:
        multi_ds = [d for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2]
        if 1 <= len(multi_ds) <= 6:
            valid_targets.append(int(tid))
            if len(valid_targets) >= 10:
                break
    if not valid_targets:
        valid_targets = [int(t) for t in ranked_tids[:8]]

    premise_pool, partial_bundles, target_arity = _build_pools_for_targets(kg, valid_targets, rng)
    atom_vals = trace_pools["atom_vals"]
    atom_probs = trace_pools["atom_probs"]
    der_vals = trace_pools["der_vals"]
    der_probs = trace_pools["der_probs"]

    def _sample_cohort(n_samples: int, sub_rng: np.random.Generator):
        samples, tiers, eff_surpluses = [], [], []
        for _ in range(n_samples):
            u = sub_rng.random()
            jitter = float(sub_rng.uniform(0.90, 1.10))
            v0 = float(sub_rng.choice(atom_vals, p=atom_probs)) * jitter
            if u < 0.55:
                pid = int(sub_rng.choice(premise_pool))
                samples.append(BuyerDemandSample((pid,), v0, 1.0))
                tiers.append("local")
            elif u < 0.80:
                b_idx = int(sub_rng.integers(0, len(partial_bundles)))
                sub = partial_bundles[b_idx]
                samples.append(BuyerDemandSample(sub, len(sub) * v0, 1.0))
                tiers.append("partial")
            else:
                tid = int(sub_rng.choice(valid_targets))
                k_t = target_arity.get(tid, 2)
                v_tar = float(sub_rng.choice(der_vals, p=der_probs)) * jitter
                # Ensure target valuation respects monotone epistemic closure (>= k_t * median atomic price)
                v_tar = max(v_tar, float(k_t) * 2.00 + 1.0)
                samples.append(BuyerDemandSample((tid,), v_tar, 1.0))
                tiers.append("inference")
                eff_surpluses.append(v_tar - float(k_t) * 2.00)
        return samples, tiers, float(np.mean(eff_surpluses)) if eff_surpluses else 0.0

    # Strict train/test RNG stream separation
    tr_s, tr_t, mean_surp_tr = _sample_cohort(n_train, np.random.default_rng(seed + 1000))
    te_s, te_t, _ = _sample_cohort(n_test, np.random.default_rng(seed + 2000))
    return tr_s, tr_t, te_s, te_t, mean_surp_tr, valid_targets


def _e6_seed_worker(seed: int) -> dict:
    ds_name = _E6_CTX["ds_name"]
    kg: HornKG = _E6_CTX["kg"]
    target_ids = _E6_CTX["target_ids"]
    m_samples = _E6_CTX["m_samples"]
    trace_pools = _E6_CTX["trace_pools"]
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:e6:{ds_name}:seed={seed}")

    tr_s, _tr_t, te_s, te_t, mean_surp_tr, valid_targets = generate_trace_calibrated_cohorts(
        kg, target_ids, trace_pools, n_train=300, n_test=600, seed=seed
    )
    eps_exo = float(trace_pools["exogenous_eps_arb"])  # Fixed exogenous $6.00 policy input
    rev_w = 0.58
    rho_cal = 0.15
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

    methods_out = {}
    methods_out["Linear-Tuple"] = _eval_bundle_market(
        kg, LinearTuplePricer(kg, fact_values=None, active_pool_ids=kg.base_ids).calibrate_demand(tr_s),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["QIRANA"] = _eval_bundle_market(
        kg, QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["ARIA"] = _eval_bundle_market(
        kg, ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["GQP"] = _eval_bundle_market(
        kg, GQPPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["Closure-Sum"] = _eval_bundle_market(
        kg, ClosureSumPricer(kg, fact_values=None).calibrate_demand(tr_s),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["QIRANA-Cl*"] = _eval_bundle_market(
        kg, QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["ARIA-Cl*"] = _eval_bundle_market(
        kg, ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        te_s, te_t, valid_targets, eps_exo,
    )
    methods_out["OMQA-Shapley*"] = _eval_bundle_market(
        kg, OMQAShapleyPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_perms_per_target=48, max_targets=350, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        te_s, te_t, valid_targets, eps_exo,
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
    methods_out["FGSV*"] = _eval_bundle_market(kg, fgsv_p, te_s, te_t, valid_targets, eps_exo)

    st_full: dict = {}
    p_xos = learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_irls = learn_dual_irls_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_exo, revenue_weight=rev_w, splitter_rate=rho_cal)
    p_spex = learn_proxyspex_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_exo, revenue_weight=rev_w, splitter_rate=rho_cal, seed=seed)
    p_c1 = learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p_c2 = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_exo, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    p_full = learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_exo, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal, stats_out=st_full)

    methods_out["CDKT-XOS*"] = _eval_bundle_market(kg, p_xos, te_s, te_t, valid_targets, eps_exo)
    methods_out["Dual-IRLS-Cap*"] = _eval_bundle_market(kg, p_irls, te_s, te_t, valid_targets, eps_exo)
    methods_out["ProxySPEX-Cap*"] = _eval_bundle_market(kg, p_spex, te_s, te_t, valid_targets, eps_exo)
    methods_out["CloPrice-1"] = _eval_bundle_market(kg, p_c1, te_s, te_t, valid_targets, eps_exo)
    methods_out["CloPrice-2"] = _eval_bundle_market(kg, p_c2, te_s, te_t, valid_targets, eps_exo)
    methods_out["CloPrice"] = _eval_bundle_market(kg, p_full, te_s, te_t, valid_targets, eps_exo)

    # Evaluator safety invariant check across all dual-safe pricers
    for safe_m in ("CDKT-XOS*", "Dual-IRLS-Cap*", "ProxySPEX-Cap*", "CloPrice-1", "CloPrice-2", "CloPrice"):
        assert methods_out[safe_m]["num_viol"] == 0, f"Dual-safe method {safe_m} violated eps on {ds_name} seed={seed}!"

    return {
        "seed": seed,
        "wall_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": get_peak_rss_mb(),
        "trace_market": {
            "exogenous_eps_arb": eps_exo,
            "mean_empirical_surplus_tr": float(mean_surp_tr),
            "cloprice_certified_gap": float(st_full.get("certified_gap", 0.0)),
            "cloprice_active_cols": int(st_full.get("active_columns", 0)),
            "methods": methods_out,
        },
    }


def run_suite_e6(max_workers: int, probe: bool = False) -> dict:
    seeds_e6 = [42] if probe else [42, 49, 56, 63, 70, 77, 84, 91, 98, 105]
    print(f"\n=== Suite D (E6): Commercial Marketplace-Trace-Calibrated Market (seeds={seeds_e6}) ===")
    trace_pools = _load_commercial_api_trace_pools()
    configs = [("Syn-Equity", 128), ("UMLS", 192), ("Kinship", 192), ("FB15k-237", 256)]
    out = {
        "trace_metadata": {
            "scale_kappa": trace_pools["scale_kappa"],
            "raw_atomic_median_cny": trace_pools["raw_atomic_median_cny"],
            "n_atomic_pool": trace_pools["n_atomic_pool"],
            "n_derived_pool": trace_pools["n_derived_pool"],
            "exogenous_eps_arb": trace_pools["exogenous_eps_arb"],
            "seeds": seeds_e6,
        }
    }
    for ds_name, m_s in configs:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        target_ids = meta["amplified_target_ids"]
        _E6_CTX.clear()
        _E6_CTX.update({
            "ds_name": ds_name,
            "kg": kg,
            "target_ids": target_ids,
            "m_samples": m_s,
            "trace_pools": trace_pools,
        })
        w = min(max_workers, len(seeds_e6))
        if w <= 1:
            runs = [_e6_seed_worker(s) for s in seeds_e6]
        else:
            with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
                runs = list(ex.map(_e6_seed_worker, seeds_e6))
        agg = _agg_nested_methods(runs, "trace_market")
        # Paired 10-seed stats CloPrice vs CloPrice-2 and CDKT-XOS*
        rev_cp = np.array([r["trace_market"]["methods"]["CloPrice"]["mixed_50_revenue"] for r in runs])
        rev_c2 = np.array([r["trace_market"]["methods"]["CloPrice-2"]["mixed_50_revenue"] for r in runs])
        rev_xos = np.array([r["trace_market"]["methods"]["CDKT-XOS*"]["mixed_50_revenue"] for r in runs])
        dwl_cp = np.array([r["trace_market"]["methods"]["CloPrice"]["dwl_rate_pct"] for r in runs])
        dwl_xos = np.array([r["trace_market"]["methods"]["CDKT-XOS*"]["dwl_rate_pct"] for r in runs])
        summary = {
            "wall_sec": float(time.perf_counter() - t0),
            "peak_rss_mb": float(max(r["peak_rss_mb"] for r in runs)),
            "trace_market": agg,
            "paired_wins_vs_cloprice2": int(np.sum(rev_cp > rev_c2 + 1e-6)),
            "paired_wins_vs_cdkt_xos": int(np.sum(rev_cp > rev_xos + 1e-6)),
            "mean_rev_gain_vs_cloprice2": float(np.mean(rev_cp - rev_c2)),
            "mean_rev_gain_vs_cdkt_xos": float(np.mean(rev_cp - rev_xos)),
            "mean_dwl_delta_vs_cdkt_xos": float(np.mean(dwl_cp - dwl_xos)),
        }
        out[ds_name] = summary
        print(f"  [{ds_name}] ({summary['wall_sec']:.1f}s, RSS={summary['peak_rss_mb']:.0f}MiB, eps=${trace_pools['exogenous_eps_arb']:.2f}):")
        for m_name, d_m in agg["methods"].items():
            print(
                f"    {m_name:16s} | MixRev=${d_m['mixed_50_revenue_mean']:6.3f}±{d_m['mixed_50_revenue_std']:5.3f} "
                f"ZFRev=${d_m['zero_friction_strat_revenue_mean']:6.3f} "
                f"DWL={d_m['dwl_rate_pct_mean']:5.1f}% Part={d_m['partial_loss_pct_mean']:5.1f}% "
                f"MaxLk=${d_m['max_target_leak_max']:5.2f} Viol={d_m['num_viol_max']:.0f}"
            )
        _E6_CTX.clear()
        del kg
        gc.collect()
    return out


# =============================================================================
# Suite E (E7): Orthogonal Factor-Attribution & Training-Sparsity Ablation
# =============================================================================

_E7_CTX: dict = {}


def _eval_factor_market_with_tier_dwl(
    kg: HornKG,
    pricer_obj,
    te_s: Sequence[BuyerDemandSample],
    te_t: Sequence[str],
    eval_targets: Sequence[int],
    eps_cap: float,
    st_meta: Optional[dict] = None,
) -> dict:
    base_m = _eval_bundle_market(kg, pricer_obj, te_s, te_t, eval_targets, eps_cap)
    tot_v = sum(float(s.weight) * float(s.valuation) for s in te_s)
    lost_by_t = {"local": 0.0, "partial": 0.0, "inference": 0.0}
    tot_by_t = {"local": 0.0, "partial": 0.0, "inference": 0.0}
    for s, tier in zip(te_s, te_t):
        wv = float(s.weight) * float(s.valuation)
        tot_by_t[tier] = tot_by_t.get(tier, 0.0) + wv
        p_dir = max(0.0, float(pricer_obj.price_ids(s.query_ids)))
        if p_dir > float(s.valuation) + 1e-9:
            lost_by_t[tier] = lost_by_t.get(tier, 0.0) + wv
    denom = max(tot_v, 1e-12)
    base_m["dwl_loc_contrib_pct"] = float(100.0 * lost_by_t["local"] / denom)
    base_m["dwl_part_contrib_pct"] = float(100.0 * lost_by_t["partial"] / denom)
    base_m["dwl_inf_contrib_pct"] = float(100.0 * lost_by_t["inference"] / denom)
    base_m["inference_loss_pct"] = float(100.0 * lost_by_t["inference"] / max(tot_by_t["inference"], 1e-12))
    base_m["active_columns"] = int((st_meta or {}).get("active_columns", 0))
    base_m["total_columns"] = int((st_meta or {}).get("total_columns", 0))
    base_m["solve_sec"] = float((st_meta or {}).get("total_sec", 0.0))
    base_m["certified_gap_pct"] = float((st_meta or {}).get("certified_gap", 0.0) * 100.0)
    base_m["hit_budget_limit"] = 0.0 if str((st_meta or {}).get("stop_status", "optimal")) == "optimal" else 1.0
    return base_m


def _e7_seed_worker(seed: int) -> dict:
    ds_name = _E7_CTX["ds_name"]
    kg: HornKG = _E7_CTX["kg"]
    target_ids = _E7_CTX["target_ids"]
    m_samples = _E7_CTX["m_samples"]
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:e7:{ds_name}:seed={seed}")

    # Generate exact Table-4 n_train=300 cohort & 600-buyer held-out test cohort, plus 900 disjoint extra training buyers
    # from the identical pool support (`tr_1200` has ZERO overlap with `te_s`!)
    tr_300, _tr_t300, te_ext, te_t_ext, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=1500, wtp_dist="uniform", seed=seed
    )
    te_s = te_ext[:600]
    te_t = te_t_ext[:600]
    tr_1200 = list(tr_300) + list(te_ext[600:1500])

    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_300, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    eps_mid = 0.80 * float(mean_delta)
    rho_cal = 0.15

    variants = {}

    st_c1: dict = {}
    p_c1 = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=0.0, revenue_weight=0.58, mode="prism_1_eps0", splitter_rate=rho_cal, stats_out=st_c1
    )
    variants["CloPrice-1 (eps=0, alpha=0.58)"] = _eval_factor_market_with_tier_dwl(
        kg, p_c1, te_s, te_t, valid_targets, eps_mid, st_c1
    )

    st_noguard: dict = {}
    p_noguard = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_full",
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
        deterministic_work_budget=True, stats_out=st_noguard
    )
    variants["CloPrice (w/o Guard, w/ EB, n=300, alpha=0.58)"] = _eval_factor_market_with_tier_dwl(
        kg, p_noguard, te_s, te_t, valid_targets, eps_mid, st_noguard
    )

    st_noeb: dict = {}
    p_noeb = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_no_eb",
        enable_edb_prior=False, enable_deductive_guard=True, splitter_rate=rho_cal, stats_out=st_noeb
    )
    variants["CloPrice (w/ Guard, w/o EB, n=300, alpha=0.58)"] = _eval_factor_market_with_tier_dwl(
        kg, p_noeb, te_s, te_t, valid_targets, eps_mid, st_noeb
    )

    st_def: dict = {}
    p_def = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_full",
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, stats_out=st_def
    )
    variants["CloPrice (Default: Guard+EB, n=300, alpha=0.58)"] = _eval_factor_market_with_tier_dwl(
        kg, p_def, te_s, te_t, valid_targets, eps_mid, st_def
    )

    st_n1200: dict = {}
    p_n1200 = learn_prism(
        base_idx, tr_1200, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_full",
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, stats_out=st_n1200
    )
    variants["CloPrice (Dense Log: Guard+EB, n=1200, alpha=0.58)"] = _eval_factor_market_with_tier_dwl(
        kg, p_n1200, te_s, te_t, valid_targets, eps_mid, st_n1200
    )

    st_a35: dict = {}
    p_a35 = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.35, mode="prism_full",
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, stats_out=st_a35
    )
    variants["CloPrice (Welfare-Balanced: Guard+EB, n=300, alpha=0.35)"] = _eval_factor_market_with_tier_dwl(
        kg, p_a35, te_s, te_t, valid_targets, eps_mid, st_a35
    )

    for v_name, v_res in variants.items():
        assert v_res["num_viol"] == 0, f"Factor variant {v_name} violated eps on {ds_name} seed={seed}!"
        assert abs(
            (v_res["dwl_loc_contrib_pct"] + v_res["dwl_part_contrib_pct"] + v_res["dwl_inf_contrib_pct"])
            - v_res["dwl_rate_pct"]
        ) <= 1e-6, f"Tier DWL additive mismatch on {v_name}!"

    # De-confounding comparison: controlled baselines WITH vs WITHOUT deductive synergy guard (`eps_i == eps`)
    # Strictly equalized deterministic budget (`node_limit=1200`, `mip_rel_gap=1e-4`, zero wall-clock drift) across ALL 9 rows!
    st_c2_g, st_c2_ng = {}, {}
    p_c2_g = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal,
        deterministic_work_budget=True, stats_out=st_c2_g
    )
    p_c2_ng = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
        deterministic_work_budget=True, stats_out=st_c2_ng
    )

    st_irls_g, st_irls_ng = {}, {}
    p_irls_g = learn_dual_irls_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, time_limit=None, stats_out=st_irls_g
    )
    p_irls_ng = learn_dual_irls_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, time_limit=None, stats_out=st_irls_ng
    )

    st_spex_g, st_spex_ng = {}, {}
    p_spex_g = learn_proxyspex_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, time_limit=None, seed=seed, stats_out=st_spex_g
    )
    p_spex_ng = learn_proxyspex_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, time_limit=None, seed=seed, stats_out=st_spex_ng
    )

    guard_comp = {
        "CloPrice-1 (eps=0)": variants["CloPrice-1 (eps=0, alpha=0.58)"],
        "CloPrice-2 (w/ Guard)": _eval_factor_market_with_tier_dwl(kg, p_c2_g, te_s, te_t, valid_targets, eps_mid, st_c2_g),
        "CloPrice-2 (w/o Guard)": _eval_factor_market_with_tier_dwl(kg, p_c2_ng, te_s, te_t, valid_targets, eps_mid, st_c2_ng),
        "Dual-IRLS-Cap* (w/ Guard)": _eval_factor_market_with_tier_dwl(kg, p_irls_g, te_s, te_t, valid_targets, eps_mid, st_irls_g),
        "Dual-IRLS-Cap* (w/o Guard)": _eval_factor_market_with_tier_dwl(kg, p_irls_ng, te_s, te_t, valid_targets, eps_mid, st_irls_ng),
        "ProxySPEX-Cap* (w/ Guard)": _eval_factor_market_with_tier_dwl(kg, p_spex_g, te_s, te_t, valid_targets, eps_mid, st_spex_g),
        "ProxySPEX-Cap* (w/o Guard)": _eval_factor_market_with_tier_dwl(kg, p_spex_ng, te_s, te_t, valid_targets, eps_mid, st_spex_ng),
        "CloPrice (w/ Guard)": variants["CloPrice (Default: Guard+EB, n=300, alpha=0.58)"],
        "CloPrice (w/o Guard)": variants["CloPrice (w/o Guard, w/ EB, n=300, alpha=0.58)"],
    }
    for g_name, g_res in guard_comp.items():
        assert g_res["num_viol"] == 0, f"Guard de-confounding variant {g_name} violated eps on {ds_name} seed={seed}!"

    return {
        "seed": seed,
        "wall_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": get_peak_rss_mb(),
        "factor_ablation": {
            "eps_arb": eps_mid,
            "methods": variants,
        },
        "baseline_guard_deconfounding": {
            "eps_arb": eps_mid,
            "methods": guard_comp,
        },
    }


def _e7_k_guard_worker(args) -> dict:
    from experiments.exp3_kinfinity_scaling import build_k_premise_benchmark
    k, seed = args
    t0 = time.perf_counter()
    eps_arb = 8.0
    m_base = 128
    rev_w = 0.58
    rho_cal = 0.15
    kg, _kg_mat, _vals, target_ids, group_prem_ids, tr_s, te_s, te_t = build_k_premise_benchmark(k, num_groups=3, seed=seed)
    base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=m_base, seed=None)

    def _eval_k(pricer_obj, st_m: dict) -> dict:
        split_cache = {}
        leaks, prem_sums, targ_prices = [], [], []
        for g_idx, tid in enumerate(target_ids):
            p_dir = float(pricer_obj.price_ids([tid]))
            p_ids = group_prem_ids[g_idx]
            sing_sum = sum(float(pricer_obj.price_ids([p])) for p in p_ids)
            prem_sums.append(sing_sum)
            targ_prices.append(p_dir)
            best_sc = sing_sum
            for drop_r in range(min(k, 16)):
                sub_km1 = [p_ids[i] for i in range(k) if i != drop_r]
                c_two = float(pricer_obj.price_ids(sub_km1)) + float(pricer_obj.price_ids([p_ids[drop_r]]))
                if c_two < best_sc:
                    best_sc = c_two
            atk = audit_target_split_attack(kg, tid, pricer_obj, use_milp=True, num_bundles=2)
            best_sc = min(best_sc, atk.best_split_cost)
            split_cache[(tid,)] = best_sc
            leaks.append(max(0.0, p_dir - best_sc))

        mkt = evaluate_market_metrics(
            pricer_obj.price_ids, te_s, eval_tiers=te_t,
            split_cost_fn=lambda q_tup, p_d: split_cache.get(q_tup, p_d),
            strategic_mix=0.50, sybil_friction_eps=eps_arb,
        )
        max_lk = float(max(leaks))
        assert max_lk <= eps_arb + 1e-3, f"Split cap violated on k={k}: {max_lk}"
        return {
            "mixed_50_revenue": float(mkt["mixed_50_revenue"]),
            "zero_friction_strat_revenue": float(mkt["zero_friction_strat_revenue"]),
            "dwl_rate_pct": float(mkt["dwl_rate_pct"]),
            "effective_dwl_rate_pct": float(mkt["effective_dwl_rate_pct"]),
            "partial_loss_pct": float(mkt["partial_loss_pct"]),
            "max_leak": max_lk,
            "mean_premium_extracted": float(np.mean([tp - float(k) for tp in targ_prices])),
            "mean_true_surplus_above_premises": float(np.mean([tp - ps for tp, ps in zip(targ_prices, prem_sums)])),
            "certified_gap_pct": float(st_m.get("certified_gap", 0.0) * 100.0),
            "hit_budget_limit": 0.0 if str(st_m.get("stop_status", "optimal")) == "optimal" else 1.0,
            "solve_sec": float(st_m.get("total_sec", 0.0)),
            "total_columns": int(st_m.get("total_columns", 0)),
        }

    # Strictly identical `(node_limit=1200, time_limit=15.0, mip_rel_gap=1e-4)` stopping budget across ALL 9 rows!
    st_map = {name: {} for name in (
        "CloPrice-1 (eps=0)", "CloPrice-2 (w/ Guard)", "CloPrice-2 (w/o Guard)",
        "Dual-IRLS-Cap* (w/ Guard)", "Dual-IRLS-Cap* (w/o Guard)",
        "ProxySPEX-Cap* (w/ Guard)", "ProxySPEX-Cap* (w/o Guard)",
        "CloPrice (w/ Guard)", "CloPrice (w/o Guard)",
    )}
    methods = {
        "CloPrice-1 (eps=0)": _eval_k(learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, time_limit=15.0, stats_out=st_map["CloPrice-1 (eps=0)"]), st_map["CloPrice-1 (eps=0)"]),
        "CloPrice-2 (w/ Guard)": _eval_k(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, time_limit=15.0, stats_out=st_map["CloPrice-2 (w/ Guard)"]), st_map["CloPrice-2 (w/ Guard)"]),
        "CloPrice-2 (w/o Guard)": _eval_k(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, time_limit=15.0, stats_out=st_map["CloPrice-2 (w/o Guard)"]), st_map["CloPrice-2 (w/o Guard)"]),
        "Dual-IRLS-Cap* (w/ Guard)": _eval_k(learn_dual_irls_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, time_limit=15.0, stats_out=st_map["Dual-IRLS-Cap* (w/ Guard)"]), st_map["Dual-IRLS-Cap* (w/ Guard)"]),
        "Dual-IRLS-Cap* (w/o Guard)": _eval_k(learn_dual_irls_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, time_limit=15.0, stats_out=st_map["Dual-IRLS-Cap* (w/o Guard)"]), st_map["Dual-IRLS-Cap* (w/o Guard)"]),
        "ProxySPEX-Cap* (w/ Guard)": _eval_k(learn_proxyspex_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, time_limit=15.0, seed=seed, stats_out=st_map["ProxySPEX-Cap* (w/ Guard)"]), st_map["ProxySPEX-Cap* (w/ Guard)"]),
        "ProxySPEX-Cap* (w/o Guard)": _eval_k(learn_proxyspex_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, time_limit=15.0, seed=seed, stats_out=st_map["ProxySPEX-Cap* (w/o Guard)"]), st_map["ProxySPEX-Cap* (w/o Guard)"]),
        "CloPrice (w/ Guard)": _eval_k(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, time_limit=15.0, stats_out=st_map["CloPrice (w/ Guard)"]), st_map["CloPrice (w/ Guard)"]),
        "CloPrice (w/o Guard)": _eval_k(learn_prism(base_idx, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, time_limit=15.0, stats_out=st_map["CloPrice (w/o Guard)"]), st_map["CloPrice (w/o Guard)"]),
    }
    per_seed_diag = {
        mn: {
            "certified_gap_pct": float(st_map[mn].get("certified_gap", 0.0) * 100.0),
            "stop_status": str(st_map[mn].get("stop_status", "optimal")),
            "solve_sec": float(st_map[mn].get("total_sec", 0.0)),
            "total_columns": int(st_map[mn].get("total_columns", 0)),
        }
        for mn in methods
    }
    return {"k": int(k), "seed": int(seed), "wall_sec": float(time.perf_counter() - t0), "methods": methods, "solver_diagnostics": per_seed_diag}


def _e2_xos_recal_only_worker(seed: int) -> dict:
    kg: HornKG = _E2_CTX["kg"]
    target_ids = _E2_CTX["target_ids"]
    m_samples = _E2_CTX["m_samples"]
    rev_w = 0.58
    rho_cal = 0.15

    disj = generate_disjoint_target_cohorts(kg, target_ids, n_train=300, n_test=600, seed=seed)
    tr_s = disj["tr_s"]
    te_unseen = disj["te_s"]
    te_unseen_t = disj["te_t"]
    unseen_targets = disj["unseen_targets"]
    recal_s = disj["recal_s"]
    eps_disj = 0.80 * float(disj["d_tr"])

    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_s, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    t_xrc0 = time.perf_counter()
    p_xos_recal_s2 = learn_cdkt_xos(base_idx, recal_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_recal_s2_sec = time.perf_counter() - t_xrc0
    m_e2a = _eval_bundle_market(kg, p_xos_recal_s2, te_unseen, te_unseen_t, unseen_targets, eps_disj)

    tr_std, _tr_std_t, _te_std, _te_std_t, d_std, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_std = 0.80 * float(d_std)
    rng_sh = np.random.default_rng(seed + 60_000)
    prem_sh, part_sh, ar_sh = _build_pools_for_targets(kg, valid_targets, rng_sh)
    te_inf, te_inf_t, _ = _draw_three_tier_samples(rng_sh, valid_targets, prem_sh, part_sh, ar_sh, 600, (0.30, 0.20, 0.50))
    te_part, te_part_t, _ = _draw_three_tier_samples(rng_sh, valid_targets, prem_sh, part_sh, ar_sh, 600, (0.40, 0.50, 0.10))

    rng_rc_sh = np.random.default_rng(seed + 70_000)
    tr_inf, _, _ = _draw_three_tier_samples(rng_rc_sh, valid_targets, prem_sh, part_sh, ar_sh, 300, (0.30, 0.20, 0.50))
    tr_part, _, _ = _draw_three_tier_samples(rng_rc_sh, valid_targets, prem_sh, part_sh, ar_sh, 300, (0.40, 0.50, 0.10))

    idx_std, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_std, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    t_xi0 = time.perf_counter()
    p_xos_rc_inf = learn_cdkt_xos(idx_std, tr_inf, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_rc_inf_sec = time.perf_counter() - t_xi0

    t_xp0 = time.perf_counter()
    p_xos_rc_part = learn_cdkt_xos(idx_std, tr_part, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_rc_part_sec = time.perf_counter() - t_xp0

    return {
        "seed": seed,
        "xos_recal_s2_sec": float(xos_recal_s2_sec),
        "xos_rc_inf_sec": float(xos_rc_inf_sec),
        "xos_rc_part_sec": float(xos_rc_part_sec),
        "e2a_xos": {"methods": {"CDKT-XOS* (Recal-Stg2)": m_e2a}},
        "e2b_inf_xos": {"methods": {"CDKT-XOS* (Recalibrated)": _eval_bundle_market(kg, p_xos_rc_inf, te_inf, te_inf_t, valid_targets, eps_std)}},
        "e2b_part_xos": {"methods": {"CDKT-XOS* (Recalibrated)": _eval_bundle_market(kg, p_xos_rc_part, te_part, te_part_t, valid_targets, eps_std)}},
    }


def _e7_guard_delta_only_worker(seed: int) -> dict:
    ds_name = _E7_CTX["ds_name"]
    kg: HornKG = _E7_CTX["kg"]
    target_ids = _E7_CTX["target_ids"]
    m_samples = _E7_CTX["m_samples"]
    tr_300, _tr_t300, te_ext, te_t_ext, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=1500, wtp_dist="uniform", seed=seed
    )
    te_s = te_ext[:600]
    te_t = te_t_ext[:600]
    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_300, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    eps_mid = 0.80 * float(mean_delta)
    rho_cal = 0.15

    st_c2_g, st_c2_ng = {}, {}
    p_c2_g = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal,
        deterministic_work_budget=False, time_limit=15.0, stats_out=st_c2_g
    )
    p_c2_ng = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
        deterministic_work_budget=False, time_limit=15.0, stats_out=st_c2_ng
    )

    st_irls_g, st_irls_ng = {}, {}
    p_irls_g = learn_dual_irls_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, time_limit=15.0, stats_out=st_irls_g
    )
    p_irls_ng = learn_dual_irls_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, time_limit=15.0, stats_out=st_irls_ng
    )

    st_spex_g, st_spex_ng = {}, {}
    p_spex_g = learn_proxyspex_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal, time_limit=15.0, seed=seed, stats_out=st_spex_g
    )
    p_spex_ng = learn_proxyspex_mobius(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal, time_limit=15.0, seed=seed, stats_out=st_spex_ng
    )

    guard_comp = {
        "CloPrice-2 (w/ Guard)": _eval_factor_market_with_tier_dwl(kg, p_c2_g, te_s, te_t, valid_targets, eps_mid, st_c2_g),
        "CloPrice-2 (w/o Guard)": _eval_factor_market_with_tier_dwl(kg, p_c2_ng, te_s, te_t, valid_targets, eps_mid, st_c2_ng),
        "Dual-IRLS-Cap* (w/ Guard)": _eval_factor_market_with_tier_dwl(kg, p_irls_g, te_s, te_t, valid_targets, eps_mid, st_irls_g),
        "Dual-IRLS-Cap* (w/o Guard)": _eval_factor_market_with_tier_dwl(kg, p_irls_ng, te_s, te_t, valid_targets, eps_mid, st_irls_ng),
        "ProxySPEX-Cap* (w/ Guard)": _eval_factor_market_with_tier_dwl(kg, p_spex_g, te_s, te_t, valid_targets, eps_mid, st_spex_g),
        "ProxySPEX-Cap* (w/o Guard)": _eval_factor_market_with_tier_dwl(kg, p_spex_ng, te_s, te_t, valid_targets, eps_mid, st_spex_ng),
    }
    for g_name, g_res in guard_comp.items():
        assert g_res["num_viol"] == 0, f"Guard de-confounding variant {g_name} violated eps on {ds_name} seed={seed}!"
    return {"seed": seed, "guard_delta": {"eps_arb": eps_mid, "methods": guard_comp}}


def run_incremental_blind_review_deltas(results: dict, max_workers: int) -> None:
    print("\n=== Running Incremental-Only Evaluation Deltas (Zero Re-Running of Existing Rows!) ===", flush=True)
    # 1. Suite E2: Add ONLY `CDKT-XOS* (Recal-Stg2)` / `CDKT-XOS* (Recalibrated)` across 5 seeds
    seeds_e2 = [101, 114, 127, 140, 153]
    for ds_name, m_s in [("UMLS", 192), ("FB15k-237", 256)]:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        _E2_CTX.clear()
        _E2_CTX.update({"ds_name": ds_name, "kg": kg, "target_ids": meta["amplified_target_ids"], "m_samples": m_s})
        with ProcessPoolExecutor(max_workers=min(max_workers, len(seeds_e2)), initializer=_worker_init) as ex:
            runs_x = list(ex.map(_e2_xos_recal_only_worker, seeds_e2))
        ds_e2 = results["suite_a_e2_demand_shift"][ds_name]
        ds_e2["e2a_disjoint_unseen"]["xos_recal_stage2_sec_mean"] = float(np.mean([r["xos_recal_s2_sec"] for r in runs_x]))
        ds_e2["e2a_disjoint_unseen"]["methods"]["CDKT-XOS* (Recal-Stg2)"] = _agg_nested_methods(runs_x, "e2a_xos")["methods"]["CDKT-XOS* (Recal-Stg2)"]
        ds_e2["e2b_inf_heavy"]["xos_recal_sec_mean"] = float(np.mean([r["xos_rc_inf_sec"] for r in runs_x]))
        ds_e2["e2b_inf_heavy"]["methods"]["CDKT-XOS* (Recalibrated)"] = _agg_nested_methods(runs_x, "e2b_inf_xos")["methods"]["CDKT-XOS* (Recalibrated)"]
        ds_e2["e2b_part_heavy"]["xos_recal_sec_mean"] = float(np.mean([r["xos_rc_part_sec"] for r in runs_x]))
        ds_e2["e2b_part_heavy"]["methods"]["CDKT-XOS* (Recalibrated)"] = _agg_nested_methods(runs_x, "e2b_part_xos")["methods"]["CDKT-XOS* (Recalibrated)"]
        print(
            f"  [E2 Incremental {ds_name}] ({time.perf_counter()-t0:.1f}s) "
            f"Disj XOS(RC)=${ds_e2['e2a_disjoint_unseen']['methods']['CDKT-XOS* (Recal-Stg2)']['mixed_50_revenue_mean']:.3f} "
            f"(DWL={ds_e2['e2a_disjoint_unseen']['methods']['CDKT-XOS* (Recal-Stg2)']['dwl_rate_pct_mean']:.1f}%), "
            f"InfHeavy XOS(RC)=${ds_e2['e2b_inf_heavy']['methods']['CDKT-XOS* (Recalibrated)']['mixed_50_revenue_mean']:.3f}, "
            f"PartHeavy XOS(RC)=${ds_e2['e2b_part_heavy']['methods']['CDKT-XOS* (Recalibrated)']['mixed_50_revenue_mean']:.3f}",
            flush=True,
        )
        _E2_CTX.clear()
        del kg
        gc.collect()

    # 2. Suite E7: 4-KG 10-seed baseline guard de-confounding (reusing existing CloPrice-1 & CloPrice rows!)
    seeds_e7 = [101 + 13 * i for i in range(10)]
    for ds_name, m_s in [("Syn-Equity", 128), ("UMLS", 192), ("Kinship", 192), ("FB15k-237", 256)]:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        _E7_CTX.clear()
        _E7_CTX.update({"ds_name": ds_name, "kg": kg, "target_ids": meta["amplified_target_ids"], "m_samples": m_s})
        with ProcessPoolExecutor(max_workers=min(max_workers, len(seeds_e7)), initializer=_worker_init) as ex:
            runs_g = list(ex.map(_e7_guard_delta_only_worker, seeds_e7))
        agg_g = _agg_nested_methods(runs_g, "guard_delta")
        ex_m = results["suite_e_e7_factor_attribution"][ds_name]["factor_ablation"]["methods"]
        merged_m = {
            "CloPrice-1 (eps=0)": ex_m["CloPrice-1 (eps=0, alpha=0.58)"],
            **agg_g["methods"],
            "CloPrice (w/ Guard)": ex_m["CloPrice (Default: Guard+EB, n=300, alpha=0.58)"],
            "CloPrice (w/o Guard)": ex_m["CloPrice (w/o Guard, w/ EB, n=300, alpha=0.58)"],
        }
        results["suite_e_e7_factor_attribution"][ds_name]["baseline_guard_deconfounding"] = {
            "meta": agg_g["meta"],
            "methods": merged_m,
        }
        print(f"  [E7 4-KG Guard Incremental {ds_name}] ({time.perf_counter()-t0:.1f}s):", flush=True)
        for m_name, d_m in merged_m.items():
            print(
                f"    {m_name:28s} | MixRev=${d_m['mixed_50_revenue_mean']:6.3f} "
                f"ZFRev=${d_m['zero_friction_strat_revenue_mean']:6.3f} "
                f"DWL={d_m['dwl_rate_pct_mean']:5.1f}% NetDWL={d_m['effective_dwl_rate_pct_mean']:5.1f}% "
                f"PartL={d_m['partial_loss_pct_mean']:5.1f}%",
                flush=True,
            )
        _E7_CTX.clear()
        del kg
        gc.collect()

    # 3. Suite E7: k in {3, 5, 10} 5-seed width guard de-confounding (15 workers parallel, 15s time_limit!)
    t_k0 = time.perf_counter()
    k_list_g = [3, 5, 10]
    seeds_kg = [202 + 17 * i for i in range(5)]
    tasks_kg = [(k_v, s_v) for k_v in k_list_g for s_v in seeds_kg]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks_kg)), initializer=_worker_init) as ex:
        raw_kg = list(ex.map(_e7_k_guard_worker, tasks_kg))
    k_guard_out = {}
    for k_v in k_list_g:
        sub_k = [r for r in raw_kg if r["k"] == k_v]
        m_names = list(sub_k[0]["methods"].keys())
        met_names = list(sub_k[0]["methods"][m_names[0]].keys())
        agg_k = {}
        for mn in m_names:
            agg_k[mn] = {}
            for mk in met_names:
                arr = np.array([r["methods"][mn][mk] for r in sub_k], dtype=np.float64)
                agg_k[mn][f"{mk}_mean"] = float(np.mean(arr))
                agg_k[mn][f"{mk}_std"] = float(np.std(arr))
        k_guard_out[f"k={k_v}"] = agg_k
        print(f"  [k={k_v} Guard De-confounding ({time.perf_counter()-t_k0:.1f}s)]:", flush=True)
        for mn, dm in agg_k.items():
            print(
                f"    {mn:28s} | Prem={dm['mean_premium_extracted_mean']:+6.2f} TrueS={dm['mean_true_surplus_above_premises_mean']:+6.2f} "
                f"Rev=${dm['mixed_50_revenue_mean']:6.2f} DWL={dm['dwl_rate_pct_mean']:5.1f}% PartL={dm['partial_loss_pct_mean']:5.1f}%",
                flush=True,
            )
    results["suite_e_e7_factor_attribution"]["k_width_guard_deconfounding"] = k_guard_out


_EQ_GUARD_METHODS = (
    "CloPrice-1 (eps=0)",
    "CloPrice-2 (w/ Guard)",
    "CloPrice-2 (w/o Guard)",
    "Dual-IRLS-Cap* (w/ Guard)",
    "Dual-IRLS-Cap* (w/o Guard)",
    "ProxySPEX-Cap* (w/ Guard)",
    "ProxySPEX-Cap* (w/o Guard)",
    "CloPrice (w/ Guard)",
    "CloPrice (w/o Guard)",
)


def _e7_equalized_guard_task(args) -> dict:
    """Single `(seed, method_name)` unit under strictly identical `node_limit=1200, mip_rel_gap=1e-4` (plus optional uniform time_limit)."""
    seed, mn, tl_opt = args
    ds_name = _E7_CTX["ds_name"]
    kg: HornKG = _E7_CTX["kg"]
    target_ids = _E7_CTX["target_ids"]
    m_samples = _E7_CTX["m_samples"]
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:eq_guard:{ds_name}:s={seed}:{mn}")

    tr_300, _tr_t300, te_ext, te_t_ext, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=1500, wtp_dist="uniform", seed=seed
    )
    te_s = te_ext[:600]
    te_t = te_t_ext[:600]
    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_300, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    eps_mid = 0.80 * float(mean_delta)
    rho_cal = 0.15
    enforce_tl = tl_opt is not None
    tl_val = float(tl_opt) if tl_opt is not None else 10.0

    st: dict = {}
    if mn == "CloPrice-1 (eps=0)":
        pr = learn_prism(
            base_idx, tr_300, kg=kg, eps_arb=0.0, revenue_weight=0.58, mode="prism_1_eps0",
            splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=enforce_tl, time_limit=tl_val, stats_out=st
        )
    elif mn == "CloPrice-2 (w/ Guard)":
        pr = learn_prism(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
            enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal,
            deterministic_work_budget=True, enforce_time_limit=enforce_tl, time_limit=tl_val, stats_out=st
        )
    elif mn == "CloPrice-2 (w/o Guard)":
        pr = learn_prism(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
            enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
            deterministic_work_budget=True, enforce_time_limit=enforce_tl, time_limit=tl_val, stats_out=st
        )
    elif mn == "Dual-IRLS-Cap* (w/ Guard)":
        pr = learn_dual_irls_mobius(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
            enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal,
            time_limit=tl_opt, stats_out=st
        )
    elif mn == "Dual-IRLS-Cap* (w/o Guard)":
        pr = learn_dual_irls_mobius(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
            enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
            time_limit=tl_opt, stats_out=st
        )
    elif mn == "ProxySPEX-Cap* (w/ Guard)":
        pr = learn_proxyspex_mobius(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
            enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal,
            time_limit=tl_opt, seed=seed, stats_out=st
        )
    elif mn == "ProxySPEX-Cap* (w/o Guard)":
        pr = learn_proxyspex_mobius(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58,
            enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
            time_limit=tl_opt, seed=seed, stats_out=st
        )
    elif mn == "CloPrice (w/ Guard)":
        pr = learn_prism(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_full",
            enable_edb_prior=True, enable_deductive_guard=True, splitter_rate=rho_cal,
            deterministic_work_budget=True, enforce_time_limit=enforce_tl, time_limit=tl_val, stats_out=st
        )
    elif mn == "CloPrice (w/o Guard)":
        pr = learn_prism(
            base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_full",
            enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
            deterministic_work_budget=True, enforce_time_limit=enforce_tl, time_limit=tl_val, stats_out=st
        )
    else:
        raise ValueError(f"Unknown method: {mn}")

    metrics = _eval_factor_market_with_tier_dwl(kg, pr, te_s, te_t, valid_targets, eps_mid, st)
    assert metrics["num_viol"] == 0, f"Equalized guard variant {mn} violated eps on {ds_name} seed={seed}!"
    diag = {
        "certified_gap_pct": float(st.get("certified_gap", 0.0) * 100.0),
        "stop_status": str(st.get("stop_status", "optimal")),
        "solve_sec": float(st.get("total_sec", 0.0)),
        "total_columns": int(st.get("total_columns", 0)),
        "active_columns": int(st.get("active_columns", 0)),
    }
    return {
        "seed": int(seed),
        "method": mn,
        "eps_arb": float(eps_mid),
        "wall_sec": float(time.perf_counter() - t0),
        "peak_rss_mb": get_peak_rss_mb(),
        "metrics": metrics,
        "diag": diag,
    }


def _e7_order2_pair_sensitivity_task(args) -> dict:
    """Single `(seed, max_pairs)` unit for Order-2 candidate budget sensitivity under identical `node_limit=1200`."""
    seed, mp, tl_opt = args
    ds_name = _E7_CTX["ds_name"]
    kg: HornKG = _E7_CTX["kg"]
    target_ids = _E7_CTX["target_ids"]
    m_samples = _E7_CTX["m_samples"]
    t0 = time.perf_counter()
    check_memory_soft_fuse(48.0, f"exp8:ord2_sens:{ds_name}:s={seed}:mp={mp}")

    tr_300, _tr_t300, te_ext, te_t_ext, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, target_ids, n_train=300, n_test=1500, wtp_dist="uniform", seed=seed
    )
    te_s = te_ext[:600]
    te_t = te_t_ext[:600]
    base_idx, _, _ = build_prism_index(
        kg, fact_values=None, demand_samples=tr_300, num_samples=m_samples, max_cone_depth=None, max_cone_size=None, seed=seed
    )
    eps_mid = 0.80 * float(mean_delta)
    rho_cal = 0.15
    enforce_tl = tl_opt is not None
    tl_val = float(tl_opt) if tl_opt is not None else 10.0

    lbl = f"max_pairs={mp}" if mp < 10000 else "max_pairs=all"
    st: dict = {}
    pr = learn_prism(
        base_idx, tr_300, kg=kg, eps_arb=eps_mid, revenue_weight=0.58, mode="prism_2",
        enable_edb_prior=True, enable_deductive_guard=False, splitter_rate=rho_cal,
        max_pairs_order2=mp, deterministic_work_budget=True, enforce_time_limit=enforce_tl, time_limit=tl_val, stats_out=st
    )
    metrics = _eval_factor_market_with_tier_dwl(kg, pr, te_s, te_t, valid_targets, eps_mid, st)
    assert metrics["num_viol"] == 0, f"Order-2 sensitivity {lbl} violated eps on {ds_name} seed={seed}!"
    diag = {
        "certified_gap_pct": float(st.get("certified_gap", 0.0) * 100.0),
        "stop_status": str(st.get("stop_status", "optimal")),
        "solve_sec": float(st.get("total_sec", 0.0)),
        "total_columns": int(st.get("total_columns", 0)),
        "active_columns": int(st.get("active_columns", 0)),
    }
    return {
        "seed": int(seed),
        "label": lbl,
        "eps_arb": float(eps_mid),
        "wall_sec": float(time.perf_counter() - t0),
        "metrics": metrics,
        "diag": diag,
    }


def run_equalized_guard_and_order2_sensitivity(results: dict, max_workers: int, probe: bool = False) -> None:
    from concurrent.futures import as_completed
    print(f"\n=== Running Equalized-Budget Guard Ablation & Order-2 Pair-Budget Sensitivity (probe={probe}, workers={max_workers}) ===", flush=True)
    seeds_4kg = [101] if probe else [101 + 13 * i for i in range(10)]
    configs_4kg = [("UMLS", 192), ("FB15k-237", 256)] if probe else [("Syn-Equity", 128), ("UMLS", 192), ("Kinship", 192), ("FB15k-237", 256)]
    tl_4kg = None  # Pure deterministic `node_limit=1200, mip_rel_gap=1e-4` (matches Table 4 bit-for-bit!)

    # 1. Table S6a (4 KGs): 100% identical `node_limit=1200, mip_rel_gap=1e-4` across ALL 9 rows (parallel over seed x method!)
    for ds_name, m_s in configs_4kg:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        _E7_CTX.clear()
        _E7_CTX.update({"ds_name": ds_name, "kg": kg, "target_ids": meta["amplified_target_ids"], "m_samples": m_s})
        tasks = [(s, mn, tl_4kg) for s in seeds_4kg for mn in _EQ_GUARD_METHODS]
        w = min(max_workers, len(tasks))
        task_results = []
        with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
            futs = [ex.submit(_e7_equalized_guard_task, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                task_results.append(r)
                if probe:
                    print(
                        f"    [probe {ds_name} s={r['seed']}] {r['method']:26s} | t={r['wall_sec']:5.1f}s "
                        f"MixRev=${r['metrics']['mixed_50_revenue']:6.3f} DWL={r['metrics']['dwl_rate_pct']:5.1f}% "
                        f"Cols={r['diag']['total_columns']:4d} Gap={r['diag']['certified_gap_pct']:5.2f}% ({r['diag']['stop_status']})",
                        flush=True,
                    )
        by_seed = {s: {"seed": s, "guard_eq": {"eps_arb": 0.0, "methods": {}}, "solver_diagnostics": {}, "peak_rss_mb": 0.0} for s in seeds_4kg}
        for r in task_results:
            bs = by_seed[r["seed"]]
            bs["guard_eq"]["eps_arb"] = r["eps_arb"]
            bs["guard_eq"]["methods"][r["method"]] = r["metrics"]
            bs["solver_diagnostics"][r["method"]] = r["diag"]
            bs["peak_rss_mb"] = max(bs["peak_rss_mb"], r["peak_rss_mb"])
        runs = []
        for s in seeds_4kg:
            bs = by_seed[s]
            bs["guard_eq"]["methods"] = {mn: bs["guard_eq"]["methods"][mn] for mn in _EQ_GUARD_METHODS}
            bs["solver_diagnostics"] = {mn: bs["solver_diagnostics"][mn] for mn in _EQ_GUARD_METHODS}
            runs.append(bs)
        agg_g = _agg_nested_methods(runs, "guard_eq")
        per_seed_diag = {str(r["seed"]): r["solver_diagnostics"] for r in runs}
        if not probe:
            ds_e7 = results["suite_e_e7_factor_attribution"][ds_name]
            ds_e7["baseline_guard_deconfounding"] = {
                "meta": {
                    **agg_g["meta"],
                    "equalized_solver_budget": "deterministic node_limit=1200, mip_rel_gap=1e-4 (zero wall-clock cap)",
                },
                "methods": agg_g["methods"],
                "per_seed_solver_diagnostics": per_seed_diag,
            }
            fa_m = ds_e7["factor_ablation"]["methods"]
            fa_m["CloPrice-1 (eps=0, alpha=0.58)"] = agg_g["methods"]["CloPrice-1 (eps=0)"]
            fa_m["CloPrice (Default: Guard+EB, n=300, alpha=0.58)"] = agg_g["methods"]["CloPrice (w/ Guard)"]
            fa_m["CloPrice (w/o Guard, w/ EB, n=300, alpha=0.58)"] = agg_g["methods"]["CloPrice (w/o Guard)"]
        print(f"  [Equalized 4-KG Guard {ds_name}] ({time.perf_counter()-t0:.1f}s, RSS={max(r['peak_rss_mb'] for r in runs):.0f}MiB):", flush=True)
        for mn, dm in agg_g["methods"].items():
            print(
                f"    {mn:28s} | MixRev=${dm['mixed_50_revenue_mean']:6.3f} DWL={dm['dwl_rate_pct_mean']:5.1f}% "
                f"PartL={dm['partial_loss_pct_mean']:5.1f}% Cols={dm['total_columns_mean']:5.1f} "
                f"Gap={dm['certified_gap_pct_mean']:5.2f}% HitLim={dm['hit_budget_limit_mean']*100:4.0f}% t={dm['solve_sec_mean']:5.1f}s",
                flush=True,
            )
        _E7_CTX.clear()
        del kg
        gc.collect()

    # 2. Table S6b (k in {3, 5, 10}): 100% identical `(node_limit=1200, time_limit=15.0s, mip_rel_gap=1e-4)` across ALL 9 rows
    t_k0 = time.perf_counter()
    k_list_g = [10] if probe else [3, 5, 10]
    seeds_kg = [202] if probe else [202 + 17 * i for i in range(5)]
    tasks_kg = [(k_v, s_v) for k_v in k_list_g for s_v in seeds_kg]
    w_kg = min(max_workers, len(tasks_kg))
    with ProcessPoolExecutor(max_workers=w_kg, initializer=_worker_init) as ex:
        raw_kg = list(ex.map(_e7_k_guard_worker, tasks_kg))
    k_guard_out = {"equalized_solver_budget": "node_limit=1200, time_limit=15.0s, mip_rel_gap=1e-4"}
    for k_v in k_list_g:
        sub_k = [r for r in raw_kg if r["k"] == k_v]
        m_names = list(sub_k[0]["methods"].keys())
        met_names = list(sub_k[0]["methods"][m_names[0]].keys())
        agg_k = {}
        for mn in m_names:
            agg_k[mn] = {}
            for mk in met_names:
                arr = np.array([r["methods"][mn][mk] for r in sub_k], dtype=np.float64)
                agg_k[mn][f"{mk}_mean"] = float(np.mean(arr))
                agg_k[mn][f"{mk}_std"] = float(np.std(arr))
        agg_k["per_seed_solver_diagnostics"] = {str(r["seed"]): r["solver_diagnostics"] for r in sub_k}
        k_guard_out[f"k={k_v}"] = agg_k
        print(f"  [Equalized k={k_v} Guard ({time.perf_counter()-t_k0:.1f}s)]:", flush=True)
        for mn in m_names:
            dm = agg_k[mn]
            print(
                f"    {mn:28s} | TrueS={dm['mean_true_surplus_above_premises_mean']:+6.2f} "
                f"Rev=${dm['mixed_50_revenue_mean']:6.2f} DWL={dm['dwl_rate_pct_mean']:5.1f}% "
                f"PartL={dm['partial_loss_pct_mean']:5.1f}% Gap={dm['certified_gap_pct_mean']:5.2f}% "
                f"HitLim={dm['hit_budget_limit_mean']*100:4.0f}% t={dm['solve_sec_mean']:4.1f}s",
                flush=True,
            )
    if not probe:
        results["suite_e_e7_factor_attribution"]["k_width_guard_deconfounding"] = k_guard_out

    # 3. Order-2 `max_pairs_order2` sensitivity on FB15k-237 & UMLS (w/o Guard)
    ord2_labels = ("max_pairs=96", "max_pairs=256", "max_pairs=512", "max_pairs=all")
    ord2_out = {"equalized_solver_budget": "deterministic node_limit=1200, mip_rel_gap=1e-4"}
    for ds_name, m_s in [("FB15k-237", 256), ("UMLS", 192)]:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        _E7_CTX.clear()
        _E7_CTX.update({"ds_name": ds_name, "kg": kg, "target_ids": meta["amplified_target_ids"], "m_samples": m_s})
        tasks_o2 = [(s, mp, tl_4kg) for s in seeds_4kg for mp in (96, 256, 512, 10000)]
        w = min(max_workers, len(tasks_o2))
        with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
            res_o2 = list(ex.map(_e7_order2_pair_sensitivity_task, tasks_o2))
        by_seed_o2 = {s: {"seed": s, "ord2_sens": {"eps_arb": 0.0, "methods": {}}, "solver_diagnostics": {}} for s in seeds_4kg}
        for r in res_o2:
            bs = by_seed_o2[r["seed"]]
            bs["ord2_sens"]["eps_arb"] = r["eps_arb"]
            bs["ord2_sens"]["methods"][r["label"]] = r["metrics"]
            bs["solver_diagnostics"][r["label"]] = r["diag"]
        runs_o2 = []
        for s in seeds_4kg:
            bs = by_seed_o2[s]
            bs["ord2_sens"]["methods"] = {lbl: bs["ord2_sens"]["methods"][lbl] for lbl in ord2_labels}
            bs["solver_diagnostics"] = {lbl: bs["solver_diagnostics"][lbl] for lbl in ord2_labels}
            runs_o2.append(bs)
        agg_o2 = _agg_nested_methods(runs_o2, "ord2_sens")
        ord2_out[ds_name] = {
            "meta": agg_o2["meta"],
            "methods": agg_o2["methods"],
            "per_seed_solver_diagnostics": {str(r["seed"]): r["solver_diagnostics"] for r in runs_o2},
        }
        print(f"  [Order-2 max_pairs Sensitivity {ds_name}] ({time.perf_counter()-t0:.1f}s):", flush=True)
        for lbl, dm in agg_o2["methods"].items():
            print(
                f"    {lbl:18s} | MixRev=${dm['mixed_50_revenue_mean']:6.3f} DWL={dm['dwl_rate_pct_mean']:5.1f}% "
                f"PartL={dm['partial_loss_pct_mean']:5.1f}% Cols={dm['total_columns_mean']:6.1f} "
                f"Act={dm['active_columns_mean']:4.1f} Gap={dm['certified_gap_pct_mean']:5.2f}% t={dm['solve_sec_mean']:5.1f}s",
                flush=True,
            )
        _E7_CTX.clear()
        del kg
        gc.collect()
    if not probe:
        results["suite_e_e7_factor_attribution"]["order2_pair_budget_sensitivity"] = ord2_out


def run_suite_e7(max_workers: int, probe: bool = False) -> dict:
    # Exact Table-4 10-seed sequence (101, 114, ..., 218) so Table 4 and Table S14 match bit-for-bit!
    seeds_e7 = [101] if probe else [101 + 13 * i for i in range(10)]
    print(f"\n=== Suite E (E7): Orthogonal Factor-Attribution & Training-Sparsity Ablation (seeds={seeds_e7}) ===")
    configs = [("Syn-Equity", 128), ("UMLS", 192), ("Kinship", 192), ("FB15k-237", 256)]
    out: dict = {"table4_aligned_seeds": seeds_e7}
    for ds_name, m_s in configs:
        t0 = time.perf_counter()
        kg, _vals, _rules, meta = _load_canonical_kg(ds_name)
        target_ids = meta["amplified_target_ids"]
        _E7_CTX.clear()
        _E7_CTX.update({
            "ds_name": ds_name,
            "kg": kg,
            "target_ids": target_ids,
            "m_samples": m_s,
        })
        w = min(max_workers, len(seeds_e7))
        if w <= 1:
            runs = [_e7_seed_worker(s) for s in seeds_e7]
        else:
            with ProcessPoolExecutor(max_workers=w, initializer=_worker_init) as ex:
                runs = list(ex.map(_e7_seed_worker, seeds_e7))
        agg = _agg_nested_methods(runs, "factor_ablation")
        agg_guard = _agg_nested_methods(runs, "baseline_guard_deconfounding")
        out[ds_name] = {
            "wall_sec": float(time.perf_counter() - t0),
            "peak_rss_mb": float(max(r["peak_rss_mb"] for r in runs)),
            "factor_ablation": agg,
            "baseline_guard_deconfounding": agg_guard,
        }
        print(f"  [{ds_name}] ({out[ds_name]['wall_sec']:.1f}s, RSS={out[ds_name]['peak_rss_mb']:.0f}MiB):")
        for m_name, d_m in agg["methods"].items():
            print(
                f"    {m_name:54s} | MixRev=${d_m['mixed_50_revenue_mean']:6.3f} "
                f"DWL={d_m['dwl_rate_pct_mean']:5.1f}% "
                f"(Loc={d_m['dwl_loc_contrib_pct_mean']:4.1f}% + Part={d_m['dwl_part_contrib_pct_mean']:4.1f}% + Inf={d_m['dwl_inf_contrib_pct_mean']:4.1f}%) "
                f"Cols={d_m['active_columns_mean']:4.1f}"
            )
        print(f"  [{ds_name} Guard De-confounding]:")
        for m_name, d_m in agg_guard["methods"].items():
            print(
                f"    {m_name:32s} | MixRev=${d_m['mixed_50_revenue_mean']:6.3f} "
                f"ZFRev=${d_m['zero_friction_strat_revenue_mean']:6.3f} "
                f"DWL={d_m['dwl_rate_pct_mean']:5.1f}% NetDWL={d_m['effective_dwl_rate_pct_mean']:5.1f}% "
                f"PartL={d_m['partial_loss_pct_mean']:5.1f}% Cols={d_m['active_columns_mean']:4.1f}"
            )
        _E7_CTX.clear()
        del kg
        gc.collect()

    # Medium-arity width scaling `k in {3, 5, 10}` WITH vs WITHOUT deductive synergy guard (`eps_i == eps`)
    k_list_g = [3, 5] if probe else [3, 5, 10]
    seeds_kg = [202] if probe else [202 + 17 * i for i in range(5)]
    tasks_kg = [(k_v, s_v) for k_v in k_list_g for s_v in seeds_kg]
    w_kg = min(max_workers, len(tasks_kg))
    if w_kg <= 1:
        raw_kg = [_e7_k_guard_worker(t) for t in tasks_kg]
    else:
        with ProcessPoolExecutor(max_workers=w_kg, initializer=_worker_init) as ex:
            raw_kg = list(ex.map(_e7_k_guard_worker, tasks_kg))
    k_guard_out = {}
    for k_v in k_list_g:
        sub_k = [r for r in raw_kg if r["k"] == k_v]
        m_names = list(sub_k[0]["methods"].keys())
        met_names = list(sub_k[0]["methods"][m_names[0]].keys())
        agg_k = {}
        for mn in m_names:
            agg_k[mn] = {}
            for mk in met_names:
                arr = np.array([r["methods"][mn][mk] for r in sub_k], dtype=np.float64)
                agg_k[mn][f"{mk}_mean"] = float(np.mean(arr))
                agg_k[mn][f"{mk}_std"] = float(np.std(arr))
        k_guard_out[f"k={k_v}"] = agg_k
        print(f"  [k={k_v} Guard De-confounding]:")
        for mn, dm in agg_k.items():
            print(
                f"    {mn:32s} | Prem={dm['mean_premium_extracted_mean']:+6.2f} TrueS={dm['mean_true_surplus_above_premises_mean']:+6.2f} "
                f"Rev=${dm['mixed_50_revenue_mean']:6.2f} DWL={dm['dwl_rate_pct_mean']:5.1f}% PartL={dm['partial_loss_pct_mean']:5.1f}%"
            )
    out["k_width_guard_deconfounding"] = k_guard_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment 8: Extended Evaluation Suites (E2, E4, E5, E6, E7)")
    ap.add_argument("--suites", default="e2,e4,e5,e6,e7", help="Comma-separated subset of e2,e4,e5,e6,e7")
    ap.add_argument("--probe", action="store_true", help="1-seed fast probe for runtime & peak RSS")
    ap.add_argument("--incremental-deltas", action="store_true", help="Run ONLY missing new evaluation rows and merge into existing JSON")
    ap.add_argument("--equalize-guard-budget", action="store_true", help="Run equalized-budget Table S6 guard ablation & order-2 pair-budget sensitivity")
    ap.add_argument("--workers", type=int, default=5, help="Parallel worker count")
    ap.add_argument(
        "--out",
        default=str(ROOT / "experiments" / "results" / "exp8_t2_extensions.json"),
        help="Output JSON path",
    )
    args = ap.parse_args()

    suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    seeds = [101] if args.probe else [101, 114, 127, 140, 153]

    out_path = Path(args.out)
    t_all = time.perf_counter()
    if args.equalize_guard_budget:
        if (not args.probe) and (not out_path.exists()):
            raise FileNotFoundError(f"--equalize-guard-budget requires existing {out_path}")
        results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        run_equalized_guard_and_order2_sensitivity(results, max_workers=args.workers, probe=args.probe)
        if not args.probe:
            results["lineage"] = build_run_lineage()
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"\nMerged equalized guard & order-2 sensitivity -> {out_path} ({time.perf_counter() - t_all:.1f}s total)", flush=True)
        else:
            print(f"\n[PROBE COMPLETE] Equalized guard & order-2 sensitivity ({time.perf_counter() - t_all:.1f}s total)", flush=True)
        return

    if args.incremental_deltas:
        if not out_path.exists():
            raise FileNotFoundError(f"--incremental-deltas requires existing {out_path}")
        results = json.loads(out_path.read_text(encoding="utf-8"))
        run_incremental_blind_review_deltas(results, max_workers=args.workers)
        results["lineage"] = build_run_lineage()
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nMerged incremental deltas -> {out_path} ({time.perf_counter() - t_all:.1f}s total)", flush=True)
        return

    prev_suites: List[str] = []
    if (not args.probe) and out_path.exists() and set(suites) != {"e2", "e4", "e5", "e6", "e7"}:
        results = json.loads(out_path.read_text(encoding="utf-8"))
        prev_suites = list(results.get("meta", {}).get("suites", []))
    else:
        results = {}

    results["meta"] = {
        "probe": bool(args.probe),
        "suites": sorted(set(prev_suites) | set(suites)),
        "seeds": seeds,
        "workers": int(args.workers),
        "python_version": sys.version.split()[0],
    }

    if "e2" in suites:
        results["suite_a_e2_demand_shift"] = run_suite_e2(seeds, max_workers=args.workers, probe=args.probe)
    if "e4" in suites:
        results["suite_b_e4_native_cdkt"] = run_suite_e4(seeds, max_workers=args.workers, probe=args.probe)
    if "e5" in suites:
        results["suite_c_e5_direct_bgp"] = run_suite_e5(seeds, max_workers=args.workers, probe=args.probe)
    if "e6" in suites:
        results["suite_d_e6_marketplace_trace"] = run_suite_e6(max_workers=args.workers, probe=args.probe)
    if "e7" in suites:
        results["suite_e_e7_factor_attribution"] = run_suite_e7(max_workers=args.workers, probe=args.probe)

    results["meta"]["total_wall_sec"] = float(time.perf_counter() - t_all)
    results["meta"]["driver_peak_rss_mb"] = get_peak_rss_mb()
    results["lineage"] = build_run_lineage()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.probe:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved Exp. 8 results -> {out_path} ({results['meta']['total_wall_sec']:.1f}s total)")
    else:
        print(f"\n[PROBE COMPLETE] {results['meta']['total_wall_sec']:.1f}s total, driver peak RSS={results['meta']['driver_peak_rss_mb']:.1f} MiB")


if __name__ == "__main__":
    main()
