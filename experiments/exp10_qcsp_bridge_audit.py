#!/usr/bin/env python3
"""
Experiment 10 (Stage 3A — Formal Quality-Certified Submodular-Envelope Pricing Audit):
Comprehensive benchmark suite for Plan A flagship `CloPrice (SBMS-ME + OrderCut + UB_Lat)`
across 4 decoupled suites (strictly zero train/test leakage, full lineage):

  - Suite A: Exact Expressiveness Benchmark (8 Value Structures: Additive, Substitutable-2,
             Substitutable-3 K*P_rank, Complementary, Diminishing-Returns 10*sqrt, Mixed Submod+Synergy,
             Saturating-Synergy (6,6,6,6), Saturating-Synergy+Base (1,1,1; 7,7,7,7)).
             Compares CloPrice-Legacy (Eq.5), SBMS-Posiform (Plan B), flagship CloPrice (SBMS-ME),
             and exact OPT_Lat (both MAE & Surrogate), plus exhaustive A1-A4_eps & exact PID == 0.00%.
  - Suite B: 10-Seed Full-Lattice Certificate, Cut-Budget Scaling, & Market/Held-Out Evaluation
             across Syn-Equity, UMLS, Kinship, and FB15k-237:
             * B1: Cut-Budget Curve (m in {16, 32, 64, 128, 256}) & 4-Level Optimality Hierarchy
                   (common unregularized functional objective J_T at rho=0, lambda=0 vs UB_Lat, plus
                    held-out production MixRev, DWL%, NetDWL%, PartL%, MaxLeak <= eps, Spur%, Coll%,
                    added_ordercuts, R_act, |J|).
             * B2: Full Dual-Layer External Baseline Ladder at m=256 (10 seeds): unmodified native
                   baselines (Linear-Tuple, Closure-Sum, QIRANA, ARIA, GQP), controlled baselines
                   (QIRANA-Cl*, ARIA-Cl*, OMQA-Shapley*, FGSV*, CDKT-XOS*, Dual-IRLS-Cap*, ProxySPEX-Cap*),
                   and CloPrice family (CloPrice-1, CloPrice-2, CloPrice-Legacy, CloPrice SBMS-ME+OC),
                   with paired Wilcoxon signed-rank tests & 10-seed win/tie/loss counts.
             * B3: Diminishing-Returns Multi-Bundle Held-Out Test (partial pool split, m=128, 10 seeds)
                   + Commercial API Price Trace (`experiments/data/commercial_api_price_trace.json`,
                     exogenous eps=$6.00, 10 seeds, comparing CDKT-XOS*, CloPrice-Legacy, CloPrice SBMS-ME+OC,
                     and UB_Lat).
  - Suite C: 10-Seed 3-Hop Multi-Hop Blind-Spot & OrderCut Ablation across m in {16, 32, 64, 128}
             (ConeCut-only vs ConeCut+SepCut vs ConeCut+SepCut+OrderCut) + real-KG UMLS/FB15k-237 collapse summary.
  - Suite D: Real DuckDB SPARQL BGP / CQ (5 seeds on UMLS, Kinship, FB15k-237; zero-shot & direct BGP)
             + Wide-Rule Scaling k in {3, 5, 10, 25, 50, 100} (5 seeds, eps=$8.00)
             + Bilateral Threat Model Security Audit (PID_mat, PID_pad, MaxLeak <= eps, 5 seeds x 4 KGs).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

# Preserve the original standalone launch settings without changing library imports.
if __name__ == "__main__":
    for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_env_k, "1")

import numpy as np
from scipy.stats import wilcoxon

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
from code.horn_engine import CQProvenanceResult, ConjunctiveQuery, HornKG, STAR_PROJ_PREFIX
from code.prism_index import (
    HAS_NATIVE_C_KERNELS,
    BuyerDemandSample,
    PRISMBitsetPricer,
    augment_canonical_separating_cuts,
    augment_order_preserving_cuts,
    build_prism_index,
    check_memory_soft_fuse,
    evaluate_acyclic_bgp_cut_masks_yannakakis,
    measure_order_embedding_deficit,
)
from code.prism_solver import (
    compute_full_lattice_certificate,
    eval_functional_surrogate,
    evaluate_market_metrics,
    learn_prism,
    learn_sbms_me,
    learn_sbms_posiform,
)
from code.redteam import audit_cq_split_attack, audit_target_split_attack
from experiments.datasets import build_run_lineage, build_syn_equity_benchmark, load_real_kg_benchmark
from experiments.exp1_security_redteam import build_calibration_demand, build_shortcut_pair
from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts
from experiments.exp3_kinfinity_scaling import build_k_premise_benchmark
from experiments.exp8_t2_extensions import (
    _build_bgp_pool,
    _compute_strategic_cq_pay,
    _load_commercial_api_trace_pools,
    generate_trace_calibrated_cohorts,
)

SEEDS_10: List[int] = [101 + 13 * i for i in range(10)]
SEEDS_5: List[int] = SEEDS_10[:5]
DS_ORDER: Tuple[str, ...] = ("Syn-Equity", "UMLS", "Kinship", "FB15k-237")


# =============================================================================
# 0. Remote Compute Quota, Worker Thread Isolation & Statistics Helpers
# =============================================================================


def _worker_init() -> None:
    """Enforce single-threaded BLAS/OpenMP strictly inside worker subprocesses."""
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = "1"


def read_cgroup_v2_budget(max_cap: int = 24) -> Dict[str, object]:
    """Read live Linux cgroup v2 CPU/memory quotas and compute safe parallel worker count."""
    c_quota = float(os.cpu_count() or 4)
    m_quota_gib = 16.0
    m_used_gib = 0.0
    c_used = 0.0
    try:
        raw_cpu = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
        if len(raw_cpu) == 2 and raw_cpu[0] != "max":
            c_quota = float(int(raw_cpu[0])) / float(int(raw_cpu[1]))
    except Exception:
        pass
    try:
        raw_mm = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if raw_mm.isdigit():
            m_quota_gib = float(int(raw_mm)) / (1024.0 ** 3)
        raw_mc = Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip()
        if raw_mc.isdigit():
            m_used_gib = float(int(raw_mc)) / (1024.0 ** 3)
    except Exception:
        pass
    try:
        def _read_usage_us() -> int:
            for line in Path("/sys/fs/cgroup/cpu.stat").read_text(encoding="utf-8").splitlines():
                if line.startswith("usage_usec"):
                    return int(line.split()[1])
            return 0
        u0 = _read_usage_us()
        time.sleep(0.25)
        u1 = _read_usage_us()
        c_used = max(0.0, (u1 - u0) / 250_000.0)
    except Exception:
        pass

    c_avail = max(1, int(math.floor(0.85 * c_quota)) - int(math.ceil(c_used)))
    m_avail_gib = max(4.0, 0.70 * m_quota_gib - m_used_gib)
    w_rec = max(1, min(max_cap, c_avail, int(m_avail_gib / 1.5)))
    return {
        "c_quota": float(c_quota),
        "c_used": float(c_used),
        "c_avail": int(c_avail),
        "m_quota_gib": float(m_quota_gib),
        "m_used_gib": float(m_used_gib),
        "m_avail_gib": float(m_avail_gib),
        "recommended_workers": int(w_rec),
    }


def get_peak_rss_mb() -> float:
    """Read Linux `/proc/self/status` VmHWM (MiB) with `resource.getrusage` fallback."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def load_canonical_dataset(ds_name: str):
    """Single source of truth for loading the 4 canonical benchmark KGs."""
    if ds_name == "Syn-Equity":
        return build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)[:4]
    if ds_name == "UMLS":
        return load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:4]
    if ds_name == "Kinship":
        return load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:4]
    if ds_name == "FB15k-237":
        return load_real_kg_benchmark(
            "fb15k237",
            min_support=30,
            min_confidence=0.85,
            max_closure_iters=None,
            include_chain3=True,
            include_deterministic_star4=True,
            seed=42,
        )[:4]
    raise ValueError(f"Unknown dataset: {ds_name}")


def paired_wilcoxon_summary(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    higher_is_better: bool = True,
    tol: float = 1e-6,
) -> Dict[str, object]:
    """Compute paired mean diff, win/tie/loss counts, and two-sided Wilcoxon signed-rank p-value."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diff = (a - b) if higher_is_better else (b - a)
    wins = int(np.sum(diff > tol))
    losses = int(np.sum(diff < -tol))
    ties = int(len(diff) - wins - losses)
    nz = diff[np.abs(diff) > tol]
    if len(nz) == 0:
        p_val = 1.0
    elif len(nz) < 4:
        p_val = float(2.0 * (0.5 ** len(nz))) if (wins == len(nz) or losses == len(nz)) else 1.0
    else:
        try:
            res = wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
            p_val = float(res.pvalue)
        except Exception:
            p_val = 1.0
    return {
        "n_pairs": int(len(a)),
        "mean_delta": float(np.mean(a - b)),
        "median_delta": float(np.median(a - b)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "wilcoxon_p": p_val,
    }


def evaluate_heldout_with_audit(
    kg: HornKG,
    pricer_obj,
    eval_samples: Sequence[BuyerDemandSample],
    eval_tiers: Sequence[str],
    valid_targets: Sequence[int],
    eps_budget: float,
) -> Dict[str, float]:
    """Evaluate strict held-out market metrics AND stress-test split leakage across targets + multi-fact bundles."""
    split_cache: Dict[Tuple[int, ...], float] = {}
    max_lk = 0.0

    for tid in valid_targets:
        t_int = int(tid)
        atk = audit_target_split_attack(kg, t_int, pricer_obj, use_milp=True, num_bundles=2)
        best_sc = float(atk.best_split_cost)
        p_dir = float(pricer_obj.price_ids([t_int]))
        for d in kg.head_to_derivs[t_int][:6]:
            body = tuple(sorted(set(kg.expand_visible_body(kg.deriv_bodies[d]))))
            if len(body) >= 2 and t_int not in body:
                sc_sing = sum(float(pricer_obj.price_ids([b])) for b in body)
                if sc_sing < best_sc:
                    best_sc = sc_sing
                if len(body) >= 3:
                    mid = len(body) // 2
                    sc_2w = float(pricer_obj.price_ids(body[:mid])) + float(pricer_obj.price_ids(body[mid:]))
                    if sc_2w < best_sc:
                        best_sc = sc_2w
                    for drop_i in range(len(body)):
                        sub_b = tuple(body[j] for j in range(len(body)) if j != drop_i)
                        sc_k1 = float(pricer_obj.price_ids(sub_b)) + float(pricer_obj.price_ids([body[drop_i]]))
                        if sc_k1 < best_sc:
                            best_sc = sc_k1
        split_cache[(t_int,)] = min(p_dir, best_sc)
        max_lk = max(max_lk, p_dir - split_cache[(t_int,)])

    def split_fn(q_tup: Tuple[int, ...], p_dir: float) -> float:
        if q_tup in split_cache:
            return split_cache[q_tup]
        if len(q_tup) >= 2:
            best = sum(float(pricer_obj.price_ids([x])) for x in q_tup)
            if len(q_tup) >= 3:
                mid = len(q_tup) // 2
                sc_2w = float(pricer_obj.price_ids(q_tup[:mid])) + float(pricer_obj.price_ids(q_tup[mid:]))
                if sc_2w < best:
                    best = sc_2w
            return min(p_dir, best)
        return p_dir

    seen_q: Set[Tuple[int, ...]] = set()
    for s in eval_samples:
        qt = tuple(sorted(set(int(x) for x in s.query_ids)))
        if len(qt) >= 2 and qt not in seen_q:
            seen_q.add(qt)
            pd = float(pricer_obj.price_ids(qt))
            sc = split_fn(qt, pd)
            max_lk = max(max_lk, pd - sc)

    m_res = evaluate_market_metrics(
        pricer_obj.price_ids,
        eval_samples,
        eval_tiers=eval_tiers,
        split_cost_fn=split_fn,
        strategic_mix=0.50,
        sybil_friction_eps=eps_budget,
    )
    m_res["max_leak"] = float(max(0.0, max_lk))
    m_res["leak_safe"] = bool(max_lk <= eps_budget + 1e-6)
    return m_res


def _agg_dicts(rows: Sequence[Dict[str, object]], numeric_keys: Sequence[str]) -> Dict[str, object]:
    """Aggregate numeric keys across seeds into mean, std, min, and max (explicit seed-mean vs worst-seed)."""
    out: Dict[str, object] = {"n_seeds": int(len(rows))}
    for k in numeric_keys:
        vals = [float(r[k]) for r in rows if k in r and r[k] is not None and not isinstance(r[k], bool)]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(arr))
        out[f"{k}_std"] = float(np.std(arr))
        out[f"{k}_min"] = float(np.min(arr))
        out[f"{k}_max"] = float(np.max(arr))
    return out


# =============================================================================
# SUITE A: Exact Expressiveness Benchmark (8 Value Structures, MAE + Surrogate)
# =============================================================================


def _exhaustive_safety_audit_small(kg: HornKG, pricer_obj, eps: float) -> Dict[str, object]:
    n = kg.num_facts
    assert n <= 10
    closed_set: Set[FrozenSet[int]] = set()
    all_subs = [tuple(i for i in range(n) if (mask >> i) & 1) for mask in range(1 << n)]
    for q in all_subs:
        closed_set.add(frozenset(kg.forward_closure_ids(q)))
    L = sorted(closed_set, key=lambda s: (len(s), sorted(s)))

    p_sub = {q: float(pricer_obj.price_ids(q)) for q in all_subs}
    p_cl = {X: float(pricer_obj.price_ids(sorted(X))) for X in L}

    a1_val = p_sub[()]
    max_a3_diff = max(abs(p_sub[q] - p_cl[frozenset(kg.forward_closure_ids(q))]) for q in all_subs)
    a2_viols = 0
    max_a2_viol = 0.0
    for X in L:
        px = p_cl[X]
        for Y in L:
            if X <= Y and px - p_cl[Y] > 1e-8:
                a2_viols += 1
                max_a2_viol = max(max_a2_viol, px - p_cl[Y])

    max_lk2 = 0.0
    for X in L:
        for Y in L:
            J = frozenset(kg.forward_closure_ids(list(X | Y)))
            max_lk2 = max(max_lk2, p_cl[J] - p_cl[X] - p_cl[Y])

    max_lk3 = max_lk2
    L_ne = [X for X in L if X]
    if len(L_ne) <= 36:
        for i in range(len(L_ne)):
            Xi, pi = L_ne[i], p_cl[L_ne[i]]
            for j in range(i, len(L_ne)):
                Xj, pij, uij = L_ne[j], pi + p_cl[L_ne[j]], Xi | L_ne[j]
                for k in range(j, len(L_ne)):
                    J = frozenset(kg.forward_closure_ids(list(uij | L_ne[k])))
                    max_lk3 = max(max_lk3, p_cl[J] - pij - p_cl[L_ne[k]])

    return {
        "a1_ok": bool(abs(a1_val) <= 1e-10),
        "a2_violations": int(a2_viols),
        "max_a2_viol": float(max_a2_viol),
        "max_a3_diff": float(max_a3_diff),
        "a3_ok": bool(max_a3_diff <= 1e-8),
        "max_leak_2way": float(max(0.0, max_lk2)),
        "max_leak_3way": float(max(0.0, max_lk3)),
        "a4_eps_ok": bool(max_lk3 <= eps + 1e-6),
    }


def run_suite_a_expressiveness() -> Dict[str, object]:
    """Suite A: Exact expressiveness separation across 8 value structures (MAE + Surrogate + A1-A4_eps + PID)."""
    t0 = time.perf_counter()
    print("\n" + "=" * 78)
    print("SUITE A: Exact Expressiveness Benchmark (8 Value Structures, MAE + Surrogate)")
    print("=" * 78)

    t_a, t_b, t_c, t_f = ("a", "r", "1"), ("b", "r", "1"), ("c", "r", "1"), ("f", "r", "1")
    kg3 = HornKG([t_a, t_b, t_c], [((t_a, t_b, t_c), t_f)])
    kg3_mat = HornKG([t_a, t_b, t_c, t_f], [((t_a, t_b, t_c), t_f)])
    assert kg3.facts == kg3_mat.facts and kg3.num_derivations == 1
    ia, ib, ic, if_ = kg3.fact_to_id[t_a], kg3.fact_to_id[t_b], kg3.fact_to_id[t_c], kg3.fact_to_id[t_f]
    q3_list = [(ia,), (ib,), (ic,), (ia, ib), (ia, ic), (ib, ic), (ia, ib, ic), (if_,)]

    ta, tb, tc, td, tm, tf = (
        ("a", "r", "1"), ("b", "r", "1"), ("c", "r", "1"),
        ("d", "r", "1"), ("m", "r", "1"), ("f", "r", "1"),
    )
    kg4 = HornKG([ta, tb, tc, td], [((ta, tb), tm), ((tm, tc, td), tf)])
    kg4_mat = HornKG([ta, tb, tc, td, tm, tf], [((ta, tb), tm), ((tm, tc, td), tf)])
    assert kg4.facts == kg4_mat.facts and kg4.num_derivations == 2
    ja, jb, jc, jd, jm, jf = [kg4.fact_to_id[t] for t in (ta, tb, tc, td, tm, tf)]
    q4_list = [
        (ja,), (jb,), (jc,), (jd,),
        (ja, jb), (ja, jc), (ja, jd), (jb, jc), (jb, jd), (jc, jd),
        (ja, jb, jc), (ja, jb, jd), (ja, jc, jd), (jb, jc, jd),
        (ja, jb, jc, jd), (jm,), (jf,),
    ]

    def _mk(kg: HornKG, ql: Sequence[Tuple[int, ...]], vf: Callable[[FrozenSet[int]], float], wf=None):
        out = []
        for q in ql:
            cl = frozenset(kg.forward_closure_ids(q))
            out.append(BuyerDemandSample(q, float(vf(cl)), float(wf(cl)) if wf else 1.0))
        return out

    cases = [
        ("1_Additive", kg3, kg3_mat, 0.0, _mk(kg3, q3_list, lambda cl: 2.0 * (ia in cl) + 3.0 * (ib in cl) + 4.0 * (ic in cl))),
        ("2_Substitutable-2", kg3, kg3_mat, 0.0, _mk(kg3, q3_list, lambda cl: 6.0 * min(1, len(cl & {ia, ib})) + 3.0 * (ic in cl))),
        ("3_Substitutable-3_Prank", kg3, kg3_mat, 0.0, _mk(kg3, q3_list, lambda cl: 5.0 * min(2, len(cl & {ia, ib, ic})))),
        ("4_Complementary", kg3, kg3_mat, 8.0, _mk(kg3, q3_list, lambda cl: 2.0 * len(cl & {ia, ib, ic}) + (8.0 if if_ in cl else 0.0))),
        ("5_Diminishing-Returns", kg4, kg4_mat, 0.0, _mk(kg4, q4_list, lambda cl: 10.0 * float(np.sqrt(len(cl & {ja, jb, jc, jd}))))),
        (
            "6_Mixed_Submod+Synergy",
            kg3,
            kg3_mat,
            8.0,
            _mk(kg3, q3_list, lambda cl: 2.0 * min(1, len(cl & {ia, ib, ic})) + 3.0 * min(2, len(cl & {ia, ib, ic})) + (8.0 if if_ in cl else 0.0)),
        ),
        (
            "7a_Saturating-Synergy_6666",
            kg3,
            kg3_mat,
            10.0,
            _mk(kg3, q3_list, lambda cl: 6.0 if (len(cl & {ia, ib, ic}) >= 2 or (if_ in cl)) else 0.0),
        ),
        (
            "7b_Saturating-Synergy+Base_1777",
            kg3,
            kg3_mat,
            10.0,
            _mk(
                kg3,
                q3_list,
                lambda cl: (1.0 if cl else 0.0) + (6.0 if (len(cl & {ia, ib, ic}) >= 2 or (if_ in cl)) else 0.0),
                wf=lambda cl: 3.0 if len(cl) == 1 and (if_ not in cl) else 1.0,
            ),
        ),
    ]

    results: Dict[str, object] = {}
    for name, kg, kg_mat, eps, samples in cases:
        base_idx, _, _ = build_prism_index(kg, None, demand_samples=samples, num_samples=32, seed=None)
        base_idx, _ = augment_order_preserving_cuts(kg, base_idx, samples, max_added_cuts=32)
        base_idx_m, _, _ = build_prism_index(kg_mat, None, demand_samples=samples, num_samples=32, seed=None)
        base_idx_m, _ = augment_order_preserving_cuts(kg_mat, base_idx_m, samples, max_added_cuts=32)

        cert_mae = compute_full_lattice_certificate(kg, samples, eps_arb=eps, objective_mode="mae", use_exact_sep_milp=True)
        cert_sur = compute_full_lattice_certificate(kg, samples, eps_arb=eps, revenue_weight=0.58, objective_mode="surrogate", use_exact_sep_milp=True)
        assert cert_mae["certified_exact"] and cert_sur["certified_exact"], f"[{name}] OPT_Lat not exact!"

        tw = sum(s.weight for s in samples)
        all_subs = [tuple(i for i in range(kg.num_facts) if (mask >> i) & 1) for mask in range(1 << kg.num_facts)]

        common_kw = dict(
            eps_arb=eps,
            revenue_weight=0.58,
            splitter_rate=0.0,
            anchor_reg=1e-7,
            enable_sepcut=True,
            enable_ordercut=False,
            enable_edb_prior=False,
            enable_deductive_guard=False,
            exact_zero_gap=True,
            aggregate_bins=False,
            time_limit=10.0,
        )

        method_specs = [
            ("CloPrice-Legacy (Eq.5)", lambda idx, k, om: learn_sbms_posiform(idx, samples, kg=k, enable_submodular_base=False, objective_mode=om, **common_kw)),
            ("SBMS-Posiform", lambda idx, k, om: learn_sbms_posiform(idx, samples, kg=k, enable_submodular_base=True, objective_mode=om, **common_kw)),
            ("CloPrice (SBMS-ME)", lambda idx, k, om: learn_sbms_me(idx, samples, kg=k, enable_submodular_base=True, tv_reg=1e-7, objective_mode=om, **common_kw)),
        ]

        # Cross-verify production learn_prism(..., mode="prism_no_eb") matches CloPrice-Legacy Surrogate
        prod_leg = learn_prism(
            base_idx, samples, kg=kg, eps_arb=eps, mode="prism_no_eb", revenue_weight=0.58,
            anchor_reg=1e-7, enable_sepcut=True, enable_edb_prior=False, enable_deductive_guard=False,
            splitter_rate=0.0, exact_zero_gap=True, aggregate_bins=False,
        )
        prod_leg_sur = eval_functional_surrogate(prod_leg.price_ids, samples, 0.58)

        m_out: Dict[str, object] = {}
        for m_name, fn in method_specs:
            p_mae = fn(base_idx, kg, "mae")
            p_mae_m = fn(base_idx_m, kg_mat, "mae")
            mae_v = float(sum((s.weight / tw) * abs(p_mae.price_ids(s.query_ids) - s.valuation) for s in samples))
            pid_mae = float(max(abs(p_mae.price_ids(q) - p_mae_m.price_ids(q)) for q in all_subs))
            saf_mae = _exhaustive_safety_audit_small(kg, p_mae, eps)

            p_sur = fn(base_idx, kg, "surrogate")
            p_sur_m = fn(base_idx_m, kg_mat, "surrogate")
            sur_v = eval_functional_surrogate(p_sur.price_ids, samples, 0.58)
            pid_sur = float(max(abs(p_sur.price_ids(q) - p_sur_m.price_ids(q)) for q in all_subs))
            saf_sur = _exhaustive_safety_audit_small(kg, p_sur, eps)

            assert saf_mae["a1_ok"] and saf_mae["a2_violations"] == 0 and saf_mae["a3_ok"] and saf_mae["a4_eps_ok"]
            assert saf_sur["a1_ok"] and saf_sur["a2_violations"] == 0 and saf_sur["a3_ok"] and saf_sur["a4_eps_ok"]
            assert pid_mae <= 1e-8 and pid_sur <= 1e-8, f"[{name}][{m_name}] PID violation: {pid_mae}, {pid_sur}"

            m_out[m_name] = {
                "mae": mae_v,
                "mae_gap_to_opt": float(max(0.0, mae_v - float(cert_mae["ub_lat"]))),
                "surrogate": sur_v,
                "surrogate_gap_to_opt": float(max(0.0, float(cert_sur["ub_lat"]) - sur_v)),
                "pid_max_diff": float(max(pid_mae, pid_sur)),
                "safety_mae": saf_mae,
                "safety_sur": saf_sur,
            }

        assert abs(m_out["CloPrice-Legacy (Eq.5)"]["surrogate"] - prod_leg_sur) <= 1e-4
        results[name] = {
            "eps": eps,
            "num_facts": int(kg.num_facts),
            "m_cuts": int(base_idx.num_samples),
            "opt_lat_mae": float(cert_mae["ub_lat"]),
            "opt_lat_surrogate": float(cert_sur["ub_lat"]),
            "methods": m_out,
        }
        print(
            f"  {name:32s} | OPT MAE={cert_mae['ub_lat']:.3f} Sur={cert_sur['ub_lat']:.3f} | "
            f"Legacy={m_out['CloPrice-Legacy (Eq.5)']['mae']:.3f}/{m_out['CloPrice-Legacy (Eq.5)']['surrogate']:.3f} | "
            f"Pos={m_out['SBMS-Posiform']['mae']:.3f}/{m_out['SBMS-Posiform']['surrogate']:.3f} | "
            f"ME={m_out['CloPrice (SBMS-ME)']['mae']:.3f}/{m_out['CloPrice (SBMS-ME)']['surrogate']:.3f}"
        )

    return {"elapsed_sec": float(time.perf_counter() - t0), "cases": results}


# =============================================================================
# SUITE B: 10-Seed Certificate, Cut-Budget Scaling, Baseline Ladder, DimRet & Trace
# =============================================================================

_STAGE_CTX: Dict[str, object] = {}


def _b1_worker(task: Tuple[str, int, int]) -> Dict[str, object]:
    """Suite B1 worker: single (ds_name, m_budget, seed) from flattened `_STAGE_CTX['loaded_ds']`."""
    ds_name, m_b, seed = task
    kg, _vals, _rules, meta = _STAGE_CTX["loaded_ds"][ds_name]  # type: ignore
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    check_memory_soft_fuse(48.0, f"exp10:B1:{ds_name}:m={m_b}:seed={seed}")

    tr_s, _tr_t, te_s, te_t, mean_delta_tr, valid_targets = generate_three_tier_market_cohorts(
        kg, tids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_mid = 0.80 * mean_delta_tr
    rev_w = 0.58

    cert = compute_full_lattice_certificate(
        kg,
        tr_s,
        eps_arb=eps_mid,
        revenue_weight=rev_w,
        objective_mode="surrogate",
        max_sep_rounds=12,
        time_limit_per_round=10.0,
        node_limit=6000,
        use_exact_sep_milp=True,
    )
    ub_lat = float(cert["ub_lat"])

    base_idx, _, _ = build_prism_index(kg, None, demand_samples=tr_s, num_samples=m_b, seed=seed)
    tr_uniq_qs = list(dict.fromkeys(tuple(sorted(set(int(x) for x in s.query_ids))) for s in tr_s))

    sep_idx = augment_canonical_separating_cuts(kg, base_idx, tr_s)
    oc_idx, oc_diag = augment_order_preserving_cuts(kg, sep_idx, tr_s, max_added_cuts=128)
    def_raw = measure_order_embedding_deficit(kg, base_idx, tr_uniq_qs)
    def_sep = measure_order_embedding_deficit(kg, sep_idx, tr_uniq_qs)
    def_oc = measure_order_embedding_deficit(kg, oc_idx, tr_uniq_qs)

    # Common unregularized functional objective J_T(P) at rho=0, lambda=0, tv=0, no EB/deductive guard
    unreg_kw = dict(
        kg=kg,
        eps_arb=eps_mid,
        revenue_weight=rev_w,
        splitter_rate=0.0,
        anchor_reg=0.0,
        enable_sepcut=True,
        enable_edb_prior=False,
        enable_deductive_guard=False,
        aggregate_bins=True,
        bin_width=0.05,
        deterministic_work_budget=True,
        enforce_time_limit=True,
        node_limit=1200,
        time_limit=12.0,
    )
    # Production regularized defaults
    prod_kw = dict(
        kg=kg,
        eps_arb=eps_mid,
        revenue_weight=rev_w,
        splitter_rate=0.15,
        anchor_reg=1e-4,
        enable_sepcut=True,
        enable_edb_prior=True,
        enable_deductive_guard=True,
        aggregate_bins=True,
        bin_width=0.05,
        deterministic_work_budget=True,
        enforce_time_limit=True,
        node_limit=1200,
        time_limit=12.0,
    )

    specs = [
        ("CloPrice-1", lambda kw: learn_prism(base_idx, tr_s, mode="prism_1_eps0", **kw)),
        ("CloPrice-Legacy (Eq.5)", lambda kw: learn_prism(base_idx, tr_s, mode="prism_full", **kw)),
        ("SBMS-Posiform", lambda kw: learn_prism(base_idx, tr_s, mode="sbms_posiform", **kw)),
        ("SBMS-ME (w/o OC)", lambda kw: learn_prism(base_idx, tr_s, mode="sbms_me_no_oc", tv_reg=kw["anchor_reg"], **kw)),
        ("CloPrice (SBMS-ME+OC)", lambda kw: learn_prism(base_idx, tr_s, mode="cloprice_qcsp", tv_reg=kw["anchor_reg"], **kw)),
    ]

    insample: Dict[str, dict] = {}
    heldout: Dict[str, dict] = {}
    for label, fn in specs:
        st_u: dict = {}
        pr_u = fn({**unreg_kw, "stats_out": st_u})
        jt = eval_functional_surrogate(pr_u.price_ids, tr_s, revenue_weight=rev_w)
        insample[label] = {
            "J_T": float(jt),
            "add_regret": float(max(0.0, ub_lat - jt)),
            "rel_regret_pct": float(max(0.0, ub_lat - jt) / max(ub_lat, 1e-9) * 100.0),
            "m_final": int(st_u.get("m_final", pr_u.num_samples)),
            "added_sepcuts": int(st_u.get("added_sepcuts", 0)),
            "added_ordercuts": int(st_u.get("added_ordercuts", 0)),
            "R_act": int(st_u.get("num_sub_features_act", 0)),
            "J_or_K_act": int(st_u.get("num_jump_patterns", st_u.get("active_columns", 0))),
            "solve_sec": float(st_u.get("total_sec", 0.0)),
            "mip_gap": float(st_u.get("mip_gap", st_u.get("certified_gap", 0.0))),
            "stop_status": str(st_u.get("stop_status", "ok")),
            "incumbent_source": str(st_u.get("incumbent_source", "primary")),
        }

        st_p: dict = {}
        pr_p = fn({**prod_kw, "stats_out": st_p})
        mkt = evaluate_heldout_with_audit(kg, pr_p, te_s, te_t, valid_targets, eps_mid)
        heldout[label] = {
            **mkt,
            "m_final": int(st_p.get("m_final", pr_p.num_samples)),
            "added_ordercuts": int(st_p.get("added_ordercuts", 0)),
            "R_act": int(st_p.get("num_sub_features_act", 0)),
            "J_or_K_act": int(st_p.get("num_jump_patterns", st_p.get("active_columns", 0))),
            "solve_sec": float(st_p.get("total_sec", 0.0)),
            "stop_status": str(st_p.get("stop_status", "ok")),
            "incumbent_source": str(st_p.get("incumbent_source", "primary")),
        }

    return {
        "dataset": ds_name,
        "m": int(m_b),
        "seed": int(seed),
        "eps_mid": float(eps_mid),
        "ub_lat": ub_lat,
        "certified_exact": bool(cert["certified_exact"]),
        "ub_sep_rounds": int(cert["sep_rounds"]),
        "ub_elapsed_sec": float(cert["elapsed_sec"]),
        "added_ordercuts": int(oc_diag["added_order_cuts"]),
        "deficit_raw": def_raw,
        "deficit_after_sepcut": def_sep,
        "deficit_after_ordercut": def_oc,
        "insample": insample,
        "heldout": heldout,
    }


def _b2_worker(task: Tuple[str, int]) -> Dict[str, object]:
    """Suite B2 worker: full dual-layer external baseline ladder at m=256 (flattened cross-KG)."""
    ds_name, seed = task
    kg, _vals, _rules, meta = _STAGE_CTX["loaded_ds"][ds_name]  # type: ignore
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    m_samples = 256
    check_memory_soft_fuse(48.0, f"exp10:B2:{ds_name}:seed={seed}")

    tr_s, _tr_t, te_s, te_t, mean_delta, valid_targets = generate_three_tier_market_cohorts(
        kg, tids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_mid = 0.80 * mean_delta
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

    def _ev(pricer_obj) -> dict:
        return evaluate_heldout_with_audit(kg, pricer_obj, te_s, te_t, valid_targets, eps_mid)

    methods: Dict[str, dict] = {}
    # Unmodified Native Baselines (Diagnostic Layer)
    methods["Linear-Tuple"] = _ev(LinearTuplePricer(kg, fact_values=None, active_pool_ids=kg.base_ids).calibrate_demand(tr_s))
    methods["Closure-Sum"] = _ev(ClosureSumPricer(kg, fact_values=None).calibrate_demand(tr_s))
    methods["QIRANA"] = _ev(
        QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed)
        .calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods["ARIA"] = _ev(
        ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False)
        .calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods["GQP"] = _ev(
        GQPPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_cuts=m_samples, seed=seed)
        .calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )

    # Controlled Competitive Baselines (`[Minimal Baseline Extension]`)
    methods["QIRANA-Cl [Minimal Baseline Extension]"] = _ev(
        QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed)
        .calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods["ARIA-Cl [Minimal Baseline Extension]"] = _ev(
        ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True)
        .calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods["OMQA-Shapley [Minimal Baseline Extension]"] = _ev(
        OMQAShapleyPricer(kg, fact_values=None, stored_ids=kg.base_ids, num_perms_per_target=48, max_targets=350, seed=seed)
        .calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    if not is_huge:
        fgsv_p = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(kg.base_ids), num_antithetic_pairs=48, seed=seed).calibrate_demand(
            tr_s, revenue_weight=rev_w, splitter_rate=rho_cal
        )
    else:
        act_u = set(valid_targets)
        for tid in valid_targets:
            gids, _, _ = kg.extract_backward_cone(tid, max_cone_size=60)
            act_u.update(gids)
        for s in tr_s:
            act_u.update(s.query_ids)
        fgsv_p = FGSVAdaptedPricer(kg, fact_values=None, active_pool_ids=sorted(act_u & kg.base_ids), num_antithetic_pairs=40, seed=seed).calibrate_demand(
            tr_s, revenue_weight=rev_w, splitter_rate=rho_cal
        )
    methods["FGSV [Minimal Baseline Extension]"] = _ev(fgsv_p)
    methods["CDKT-XOS [Minimal Baseline Extension]"] = _ev(
        learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    )
    methods["Dual-IRLS-Cap [Minimal Baseline Extension]"] = _ev(
        learn_dual_irls_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=rho_cal)
    )
    methods["ProxySPEX-Cap [Minimal Baseline Extension]"] = _ev(
        learn_proxyspex_mobius(base_idx, tr_s, kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=rho_cal, seed=seed)
    )

    # CloPrice Family
    b2_kw = dict(kg=kg, revenue_weight=rev_w, splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0)
    methods["CloPrice-1"] = _ev(learn_prism(base_idx, tr_s, eps_arb=0.0, mode="prism_1_eps0", **b2_kw))
    methods["CloPrice-2"] = _ev(learn_prism(base_idx, tr_s, eps_arb=eps_mid, mode="prism_2", **b2_kw))
    methods["CloPrice-Legacy (Eq.5)"] = _ev(learn_prism(base_idx, tr_s, eps_arb=eps_mid, mode="prism_full", **b2_kw))
    st_qcsp: dict = {}
    p_qcsp = learn_prism(
        base_idx, tr_s, eps_arb=eps_mid, mode="cloprice_qcsp",
        tv_reg=1e-4, stats_out=st_qcsp, **b2_kw,
    )
    methods["CloPrice (SBMS-ME+OC)"] = {
        **_ev(p_qcsp),
        "R_act": int(st_qcsp.get("num_sub_features_act", 0)),
        "J_act": int(st_qcsp.get("num_jump_patterns", 0)),
        "added_ordercuts": int(st_qcsp.get("added_ordercuts", 0)),
        "solve_sec": float(st_qcsp.get("total_sec", 0.0)),
    }
    return {"dataset": ds_name, "seed": int(seed), "eps_mid": float(eps_mid), "methods": methods}


def generate_diminishing_returns_cohorts(
    kg: HornKG,
    target_ids: Sequence[int],
    n_train: int = 300,
    n_test: int = 600,
    seed: int = 42,
):
    """Diminishing-returns multi-bundle workload (65% seen / 35% UNSEEN held-out combinations, strict RNG split)."""
    rng = np.random.default_rng(seed)
    ranked_tids = sorted(
        [int(t) for t in target_ids if not kg.is_internal_proj(int(t))],
        key=lambda t: (-max((len(kg.deriv_bodies[d]) for d in kg.head_to_derivs[t]), default=0), t),
    )
    valid_targets: List[int] = []
    premise_pool: List[int] = []
    seen_p: Set[int] = set()
    for tid in ranked_tids:
        multi_ds = [d for d in kg.head_to_derivs[tid] if len(kg.deriv_bodies[d]) >= 2]
        if 1 <= len(multi_ds) <= 8:
            valid_targets.append(int(tid))
            for d in multi_ds[:3]:
                for p in kg.expand_visible_body(kg.deriv_bodies[d]):
                    if p not in seen_p:
                        seen_p.add(int(p))
                        premise_pool.append(int(p))
            if len(valid_targets) >= 8:
                break
    if len(premise_pool) < 8:
        for fid in sorted(kg.base_ids):
            if not kg.is_internal_proj(fid) and fid not in seen_p:
                seen_p.add(int(fid))
                premise_pool.append(int(fid))
                if len(premise_pool) >= 16:
                    break
    premise_pool = premise_pool[:12]

    cand_bundles: List[Tuple[int, ...]] = []
    seen_b: Set[Tuple[int, ...]] = set()
    for _ in range(400):
        k_sz = min(len(premise_pool), int(rng.choice([2, 3, 4], p=[0.40, 0.35, 0.25])))
        b = tuple(sorted(rng.choice(premise_pool, size=k_sz, replace=False).tolist()))
        if b in seen_b:
            continue
        cl_b = kg.forward_closure_ids(b)
        if not any(t in cl_b for t in valid_targets):
            seen_b.add(b)
            cand_bundles.append(b)
        if len(cand_bundles) >= 48:
            break
    if not cand_bundles:
        cand_bundles = [tuple(premise_pool[:2])]

    rng.shuffle(cand_bundles)
    split_pt = max(8, int(0.65 * len(cand_bundles)))
    train_pool = cand_bundles[:split_pt]
    test_pool = cand_bundles  # Includes 35% strictly unseen combinations

    def _draw(n_s: int, b_pool: Sequence[Tuple[int, ...]], sub_rng: np.random.Generator):
        samps, tiers, deltas = [], [], []
        for _ in range(n_s):
            u = sub_rng.random()
            v0 = float(sub_rng.uniform(3.6, 4.4))
            delta = float(sub_rng.uniform(4.8, 6.8))
            if u < 0.25:
                pid = int(sub_rng.choice(premise_pool))
                samps.append(BuyerDemandSample((pid,), v0, 1.0))
                tiers.append("local")
            elif u < 0.80:
                b = b_pool[int(sub_rng.integers(0, len(b_pool)))]
                samps.append(BuyerDemandSample(b, v0 * float(np.sqrt(len(b))), 1.0))
                tiers.append("partial")
            else:
                tid = int(sub_rng.choice(valid_targets))
                samps.append(BuyerDemandSample((tid,), v0 * float(np.sqrt(3.0)) + delta, 1.0))
                tiers.append("inference")
                deltas.append(delta)
        return samps, tiers, (float(np.mean(deltas)) if deltas else 5.8)

    tr_s, tr_t, d_tr = _draw(n_train, train_pool, np.random.default_rng(seed + 1000))
    te_s, te_t, _ = _draw(n_test, test_pool, np.random.default_rng(seed + 2000))
    return tr_s, tr_t, te_s, te_t, d_tr, valid_targets


def _b3_combined_worker(task: Tuple[str, str, int]) -> Dict[str, object]:
    """Suite B3 worker: kind in {'dimret', 'trace'} x ds_name x seed (flattened cross-KG)."""
    kind, ds_name, seed = task
    kg, _vals, _rules, meta = _STAGE_CTX["loaded_ds"][ds_name]  # type: ignore
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    if kind == "dimret":
        res = _b3_dimret_run(ds_name, kg, tids, seed)
    else:
        res = _b3_trace_run(ds_name, kg, tids, _STAGE_CTX["trace_pools"], seed)
    res["kind"] = kind
    res["dataset"] = ds_name
    return res


def _b3_dimret_run(ds_name: str, kg: HornKG, tids, seed: int) -> Dict[str, object]:
    check_memory_soft_fuse(48.0, f"exp10:B3A:{ds_name}:seed={seed}")

    tr_s, _tr_t, te_s, te_t, d_tr, valid_targets = generate_diminishing_returns_cohorts(kg, tids, seed=seed)
    eps_mid = 0.80 * d_tr
    rev_w = 0.58

    cert = compute_full_lattice_certificate(
        kg, tr_s, eps_arb=eps_mid, revenue_weight=rev_w, objective_mode="surrogate",
        max_sep_rounds=12, time_limit_per_round=10.0, node_limit=6000, use_exact_sep_milp=True,
    )
    ub_lat = float(cert["ub_lat"])
    base_idx, _, _ = build_prism_index(kg, None, demand_samples=tr_s, num_samples=128, seed=seed)

    unreg_kw = dict(
        kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=0.0, anchor_reg=0.0,
        enable_sepcut=True, enable_edb_prior=False, enable_deductive_guard=False,
        aggregate_bins=True, bin_width=0.05, deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0,
    )
    prod_kw = dict(
        kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=0.15, anchor_reg=1e-4,
        enable_sepcut=True, enable_edb_prior=True, enable_deductive_guard=True,
        aggregate_bins=True, bin_width=0.05, deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0,
    )

    specs = [
        ("CloPrice-1", lambda kw: learn_prism(base_idx, tr_s, mode="prism_1_eps0", **kw)),
        ("CloPrice-Legacy (Eq.5)", lambda kw: learn_prism(base_idx, tr_s, mode="prism_full", **kw)),
        ("SBMS-Posiform", lambda kw: learn_prism(base_idx, tr_s, mode="sbms_posiform", **kw)),
        ("SBMS-ME (w/o OC)", lambda kw: learn_prism(base_idx, tr_s, mode="sbms_me_no_oc", tv_reg=kw["anchor_reg"], **kw)),
        ("CloPrice (SBMS-ME+OC)", lambda kw: learn_prism(base_idx, tr_s, mode="cloprice_qcsp", tv_reg=kw["anchor_reg"], **kw)),
    ]

    insample: Dict[str, dict] = {}
    heldout: Dict[str, dict] = {}
    p_xos = learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=0.15)
    heldout["CDKT-XOS [Minimal Baseline Extension]"] = evaluate_heldout_with_audit(kg, p_xos, te_s, te_t, valid_targets, eps_mid)

    for label, fn in specs:
        st_u: dict = {}
        pr_u = fn({**unreg_kw, "stats_out": st_u})
        jt = eval_functional_surrogate(pr_u.price_ids, tr_s, revenue_weight=rev_w)
        insample[label] = {
            "J_T": float(jt),
            "add_regret": float(max(0.0, ub_lat - jt)),
            "rel_regret_pct": float(max(0.0, ub_lat - jt) / max(ub_lat, 1e-9) * 100.0),
            "R_act": int(st_u.get("num_sub_features_act", 0)),
            "J_or_K_act": int(st_u.get("num_jump_patterns", st_u.get("active_columns", 0))),
            "solve_sec": float(st_u.get("total_sec", 0.0)),
        }
        st_p: dict = {}
        pr_p = fn({**prod_kw, "stats_out": st_p})
        heldout[label] = {
            **evaluate_heldout_with_audit(kg, pr_p, te_s, te_t, valid_targets, eps_mid),
            "R_act": int(st_p.get("num_sub_features_act", 0)),
            "J_or_K_act": int(st_p.get("num_jump_patterns", st_p.get("active_columns", 0))),
            "added_ordercuts": int(st_p.get("added_ordercuts", 0)),
        }

    return {
        "seed": int(seed),
        "eps_mid": float(eps_mid),
        "ub_lat": ub_lat,
        "certified_exact": bool(cert["certified_exact"]),
        "insample": insample,
        "heldout": heldout,
    }


def _b3_trace_run(ds_name: str, kg: HornKG, tids, trace_pools: dict, seed: int) -> Dict[str, object]:
    """Suite B3-B: Commercial API Price Trace (`eps=$6.00` exogenous), 10 seeds, m=128."""
    check_memory_soft_fuse(48.0, f"exp10:B3B:{ds_name}:seed={seed}")

    tr_s, _tr_t, te_s, te_t, mean_surp_tr, valid_targets = generate_trace_calibrated_cohorts(
        kg, tids, trace_pools, n_train=300, n_test=600, seed=seed
    )
    eps_exo = float(trace_pools["exogenous_eps_arb"])  # Fixed exogenous $6.00
    rev_w = 0.58

    cert = compute_full_lattice_certificate(
        kg, tr_s, eps_arb=eps_exo, revenue_weight=rev_w, objective_mode="surrogate",
        max_sep_rounds=12, time_limit_per_round=10.0, node_limit=6000, use_exact_sep_milp=True,
    )
    ub_lat = float(cert["ub_lat"])
    base_idx, _, _ = build_prism_index(kg, None, demand_samples=tr_s, num_samples=128, seed=seed)

    unreg_kw = dict(
        kg=kg, eps_arb=eps_exo, revenue_weight=rev_w, splitter_rate=0.0, anchor_reg=0.0,
        enable_sepcut=True, enable_edb_prior=False, enable_deductive_guard=False,
        aggregate_bins=True, bin_width=0.05, deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0,
    )
    prod_kw = dict(
        kg=kg, eps_arb=eps_exo, revenue_weight=rev_w, splitter_rate=0.15, anchor_reg=1e-4,
        enable_sepcut=True, enable_edb_prior=True, enable_deductive_guard=True,
        aggregate_bins=True, bin_width=0.05, deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0,
    )

    insample: Dict[str, dict] = {}
    heldout: Dict[str, dict] = {}
    p_xos = learn_cdkt_xos(base_idx, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=0.15)
    heldout["CDKT-XOS [Minimal Baseline Extension]"] = evaluate_heldout_with_audit(kg, p_xos, te_s, te_t, valid_targets, eps_exo)

    for label, mode_str in [
        ("CloPrice-Legacy (Eq.5)", "prism_full"),
        ("CloPrice (SBMS-ME+OC)", "cloprice_qcsp"),
    ]:
        st_u: dict = {}
        pr_u = learn_prism(base_idx, tr_s, mode=mode_str, tv_reg=0.0, stats_out=st_u, **unreg_kw)
        jt = eval_functional_surrogate(pr_u.price_ids, tr_s, revenue_weight=rev_w)
        insample[label] = {
            "J_T": float(jt),
            "add_regret": float(max(0.0, ub_lat - jt)),
            "rel_regret_pct": float(max(0.0, ub_lat - jt) / max(ub_lat, 1e-9) * 100.0),
            "solve_sec": float(st_u.get("total_sec", 0.0)),
        }
        st_p: dict = {}
        pr_p = learn_prism(base_idx, tr_s, mode=mode_str, tv_reg=1e-4, stats_out=st_p, **prod_kw)
        heldout[label] = {
            **evaluate_heldout_with_audit(kg, pr_p, te_s, te_t, valid_targets, eps_exo),
            "R_act": int(st_p.get("num_sub_features_act", 0)),
            "J_or_K_act": int(st_p.get("num_jump_patterns", st_p.get("active_columns", 0))),
            "added_ordercuts": int(st_p.get("added_ordercuts", 0)),
        }

    return {
        "seed": int(seed),
        "eps_exo": eps_exo,
        "mean_surp_tr": float(mean_surp_tr),
        "ub_lat": ub_lat,
        "certified_exact": bool(cert["certified_exact"]),
        "insample": insample,
        "heldout": heldout,
    }


# =============================================================================
# SUITE C: 10-Seed 3-Hop Multi-Hop Blind-Spot & OrderCut Ablation
# =============================================================================


def build_multihop_blindspot_kg(num_chains: int = 8):
    base_triples: List[Tuple[str, str, str]] = []
    derivs: List[Tuple[Tuple[Tuple[str, str, str], ...], Tuple[str, str, str]]] = []
    top_triples: List[Tuple[str, str, str]] = []
    partial_triple_bundles: List[Tuple[Tuple[str, str, str], ...]] = []
    chain_base_triples: List[Tuple[str, str, str]] = []

    for c in range(num_chains):
        t_e1, t_e2, t_e3, t_e4 = (f"C{c}_e1", "has", "1"), (f"C{c}_e2", "has", "1"), (f"C{c}_e3", "has", "1"), (f"C{c}_e4", "has", "1")
        t_m1, t_m2, t_top = (f"C{c}_m1", "mid1", "1"), (f"C{c}_m2", "mid2", "1"), (f"C{c}_top", "top", "1")
        base_triples.extend([t_e1, t_e2, t_e3, t_e4])
        chain_base_triples.extend([t_e1, t_e2, t_e3, t_e4])
        top_triples.append(t_top)
        derivs.append(((t_e1, t_e2), t_m1))
        derivs.append(((t_m1, t_e3), t_m2))
        derivs.append(((t_m2, t_e4), t_top))
        partial_triple_bundles.extend([(t_e1, t_e2, t_e3), (t_e1, t_e3, t_e4), (t_m1, t_e4), (t_e2, t_e3, t_e4)])

    for b in range(36):
        base_triples.append((f"BG_{b:02d}", "bg", "1"))

    kg = HornKG(base_triples, derivs)
    assert kg.num_derivations == 3 * num_chains
    tops = [kg.fact_to_id[t] for t in top_triples]
    chain_bases = [kg.fact_to_id[t] for t in chain_base_triples]
    partials = [tuple(sorted(kg.fact_to_id[t] for t in b)) for b in partial_triple_bundles]
    top_set = set(tops)
    for pb in partials:
        assert not (set(kg.forward_closure_ids(pb)) & top_set)
    return kg, tops, partials, chain_bases


def generate_multihop_cohorts(kg, tops, partials, chain_bases, seed):
    """Original three-hop draw shared by the benchmark and paired controls."""
    def _draw(n_s: int, sub_rng: np.random.Generator):
        samps, tiers, deltas = [], [], []
        for _ in range(n_s):
            u = sub_rng.random()
            if u < 0.35:
                bid = int(sub_rng.choice(chain_bases))
                c_id = int(kg.facts[bid][0].split("_")[0][1:])
                v0 = float(sub_rng.uniform(1.5, 2.1) if c_id < 4 else sub_rng.uniform(2.3, 3.0))
                samps.append(BuyerDemandSample((bid,), v0, 1.0))
                tiers.append("local")
            elif u < 0.70:
                p_b = partials[int(sub_rng.integers(0, len(partials)))]
                c_id = int(kg.facts[p_b[0]][0].split("_")[0][1:])
                vp = float(sub_rng.uniform(4.2, 5.2) if c_id < 4 else sub_rng.uniform(5.6, 6.8))
                samps.append(BuyerDemandSample(p_b, vp, 1.0))
                tiers.append("partial")
            else:
                tid = int(sub_rng.choice(tops))
                c_id = int(kg.facts[tid][0].split("_")[0][1:])
                delta = float(sub_rng.uniform(4.5, 5.5) if c_id < 4 else sub_rng.uniform(6.5, 8.0))
                samps.append(BuyerDemandSample((tid,), (6.0 if c_id < 4 else 8.0) + delta, 1.0))
                tiers.append("inference")
                deltas.append(delta)
        return samps, tiers, (float(np.mean(deltas)) if deltas else 6.0)

    tr_s, _tr_t, d_tr = _draw(280, np.random.default_rng(seed + 1000))
    te_s, te_t, _ = _draw(560, np.random.default_rng(seed + 2000))
    return tr_s, _tr_t, te_s, te_t, d_tr


def _c_multihop_worker(task: Tuple[int, int]) -> Dict[str, object]:
    m_b, seed = task
    check_memory_soft_fuse(48.0, f"exp10:C:m={m_b}:seed={seed}")
    kg, tops, partials, chain_bases = build_multihop_blindspot_kg(num_chains=8)

    tr_s, _tr_t, te_s, te_t, d_tr = generate_multihop_cohorts(kg, tops, partials, chain_bases, seed)
    eps_mid = 0.80 * d_tr
    rev_w = 0.58

    cert = compute_full_lattice_certificate(
        kg, tr_s, eps_arb=eps_mid, revenue_weight=rev_w, objective_mode="surrogate",
        max_sep_rounds=12, time_limit_per_round=10.0, node_limit=6000, use_exact_sep_milp=True,
    )
    ub_lat = float(cert["ub_lat"])

    base_idx, _, _ = build_prism_index(kg, None, demand_samples=tr_s, num_samples=m_b, seed=seed)
    tr_uniq_qs = list(dict.fromkeys(tuple(sorted(set(int(x) for x in s.query_ids))) for s in tr_s))
    sep_idx = augment_canonical_separating_cuts(kg, base_idx, tr_s)
    oc_idx, oc_diag = augment_order_preserving_cuts(kg, sep_idx, tr_s, max_added_cuts=128)
    def_raw = measure_order_embedding_deficit(kg, base_idx, tr_uniq_qs)
    def_sep = measure_order_embedding_deficit(kg, sep_idx, tr_uniq_qs)
    def_oc = measure_order_embedding_deficit(kg, oc_idx, tr_uniq_qs)

    unreg_kw = dict(
        kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=0.0, anchor_reg=0.0,
        enable_edb_prior=False, enable_deductive_guard=False, aggregate_bins=True, bin_width=0.05,
        deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0,
    )
    prod_kw = dict(
        kg=kg, eps_arb=eps_mid, revenue_weight=rev_w, splitter_rate=0.15, anchor_reg=1e-4,
        enable_edb_prior=True, enable_deductive_guard=True, aggregate_bins=True, bin_width=0.05,
        deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0,
    )

    specs = [
        ("RandomCut (ConeCut only)", lambda kw: learn_prism(base_idx, tr_s, mode="sbms_me_no_oc", enable_sepcut=False, tv_reg=kw["anchor_reg"], **kw)),
        ("ConeCut + SepCut", lambda kw: learn_prism(base_idx, tr_s, mode="sbms_me_no_oc", enable_sepcut=True, tv_reg=kw["anchor_reg"], **kw)),
        ("ConeCut + SepCut + OrderCut", lambda kw: learn_prism(base_idx, tr_s, mode="cloprice_qcsp", enable_sepcut=True, tv_reg=kw["anchor_reg"], **kw)),
        ("CloPrice-Legacy (Eq.5)", lambda kw: learn_prism(base_idx, tr_s, mode="prism_full", enable_sepcut=True, **kw)),
    ]

    insample: Dict[str, dict] = {}
    heldout: Dict[str, dict] = {}
    for label, fn in specs:
        st_u: dict = {}
        pr_u = fn({**unreg_kw, "stats_out": st_u})
        jt = eval_functional_surrogate(pr_u.price_ids, tr_s, revenue_weight=rev_w)
        insample[label] = {
            "J_T": float(jt),
            "add_regret": float(max(0.0, ub_lat - jt)),
            "rel_regret_pct": float(max(0.0, ub_lat - jt) / max(ub_lat, 1e-9) * 100.0),
            "added_sepcuts": int(st_u.get("added_sepcuts", 0)),
            "added_ordercuts": int(st_u.get("added_ordercuts", 0)),
            "solve_sec": float(st_u.get("total_sec", 0.0)),
        }
        st_p: dict = {}
        pr_p = fn({**prod_kw, "stats_out": st_p})
        heldout[label] = {
            **evaluate_heldout_with_audit(kg, pr_p, te_s, te_t, tops, eps_mid),
            "added_sepcuts": int(st_p.get("added_sepcuts", 0)),
            "added_ordercuts": int(st_p.get("added_ordercuts", 0)),
        }

    return {
        "m": int(m_b),
        "seed": int(seed),
        "eps_mid": float(eps_mid),
        "ub_lat": ub_lat,
        "certified_exact": bool(cert["certified_exact"]),
        "added_sepcuts": int(sep_idx.num_samples - base_idx.num_samples),
        "added_ordercuts": int(oc_diag["added_order_cuts"]),
        "deficit_raw": def_raw,
        "deficit_after_sepcut": def_sep,
        "deficit_after_ordercut": def_oc,
        "insample": insample,
        "heldout": heldout,
    }


# =============================================================================
# SUITE D: DuckDB SPARQL BGP/CQ + Wide-Rule k={3..100} + Bilateral Threat Audit
# =============================================================================


def _spawn_build_bgp_pool(ds_name: str, n_per_shape: int = 80, seed: int = 42):
    """Build DuckDB BGP pool in a clean spawned subprocess so parent never holds DuckDB C++ threads before fork."""
    kg_sub, _v, _r, meta_sub = load_canonical_dataset(ds_name)
    tids_sub = meta_sub.get("amplified_target_ids", sorted(kg_sub.derivable_ids))
    return _build_bgp_pool(kg_sub, tids_sub, n_per_shape=n_per_shape, seed=seed)


def _d1_cq_worker(task: Tuple[str, int]) -> Dict[str, object]:
    """Suite D1 worker: Zero-Shot vs Direct DuckDB SPARQL BGP/CQ (flattened cross-KG)."""
    ds_name, seed = task
    kg, _vals, _rules, meta = _STAGE_CTX["loaded_ds"][ds_name]  # type: ignore
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    pool_by_shape = _STAGE_CTX["bgp_pools"][ds_name]  # type: ignore
    m_samples = 192
    rev_w = 0.58
    rho_cal = 0.15
    check_memory_soft_fuse(48.0, f"exp10:D1:{ds_name}:seed={seed}")

    rng = np.random.default_rng(seed)
    tr_bundles, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(
        kg, tids, n_train=300, n_test=600, wtp_dist="uniform", seed=seed
    )
    eps_bgp = 0.80 * float(mean_delta)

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

    def _assign_val(kind: str, res: CQProvenanceResult, sub_rng: np.random.Generator) -> float:
        has_derived = any(len(kg.head_to_derivs[fid]) > 0 for fid in res.union_fact_ids)
        base_u = min(len(res.union_fact_ids), 8) * 2.05
        bonus = (mean_delta * 0.85) if (has_derived or kind in ("2-hop", "3-hop")) else 0.0
        return float((base_u + bonus) * float(sub_rng.uniform(0.90, 1.10)))

    rng_tr = np.random.default_rng(seed + 3000)
    rng_te = np.random.default_rng(seed + 4000)
    train_vals = [_assign_val(k, r, rng_tr) for k, _q, r in train_bgps]
    test_vals = [_assign_val(k, r, rng_te) for k, _q, r in test_bgps]

    # Zero-Shot (Bundle-calibrated)
    base_zs, _, _ = build_prism_index(kg, None, demand_samples=tr_bundles, num_samples=m_samples, seed=seed)
    cq_kw = dict(kg=kg, revenue_weight=rev_w, splitter_rate=rho_cal, deterministic_work_budget=True, enforce_time_limit=True, node_limit=1200, time_limit=12.0)
    p_xos_zs = learn_cdkt_xos(base_zs, tr_bundles, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    p_leg_zs = learn_prism(base_zs, tr_bundles, eps_arb=eps_bgp, mode="prism_full", **cq_kw)
    p_qcsp_zs = learn_prism(base_zs, tr_bundles, eps_arb=eps_bgp, mode="cloprice_qcsp", tv_reg=1e-4, **cq_kw)

    # Direct BGP-Calibrated (Proposition 3.2 exact Why-provenance Z^CQ, ZERO test BGP leakage)
    bgp_dem_samples: List[BuyerDemandSample] = []
    bgp_s1_proxy: List[BuyerDemandSample] = []
    train_cq_res = [r for _k, _q, r in train_bgps]
    for (_k, _q, res), v_q in zip(train_bgps, train_vals):
        der_fids = [int(f) for f in res.union_fact_ids if len(kg.head_to_derivs[int(f)]) > 0][:12]
        rep_fids = tuple(der_fids if der_fids else [int(f) for f in res.union_fact_ids[:12]])
        bgp_dem_samples.append(BuyerDemandSample(rep_fids, v_q, 1.0))
        bgp_s1_proxy.append(BuyerDemandSample(tuple(int(f) for f in res.union_fact_ids[:24]), v_q, 1.0))

    base_bgp, _, _ = build_prism_index(kg, None, demand_samples=bgp_s1_proxy, num_samples=m_samples, seed=seed)
    base_bgp = augment_canonical_separating_cuts(kg, base_bgp, bgp_dem_samples, max_added_cuts=64)

    p_xos_dir = learn_cdkt_xos(
        base_bgp, bgp_dem_samples, kg=kg, revenue_weight=rev_w, enable_sepcut=False, enable_edb_prior=False,
        splitter_rate=rho_cal, cq_results=train_cq_res,
    )
    p_leg_dir = learn_prism(
        base_bgp, bgp_dem_samples, eps_arb=eps_bgp, mode="prism_full",
        enable_sepcut=False, enable_edb_prior=False, cq_results=train_cq_res, **cq_kw,
    )
    st_qcsp_dir: dict = {}
    p_qcsp_dir = learn_prism(
        base_bgp, bgp_dem_samples, eps_arb=eps_bgp, mode="cloprice_qcsp",
        enable_sepcut=False, enable_ordercut=False, enable_edb_prior=False,
        tv_reg=1e-4, cq_results=train_cq_res, stats_out=st_qcsp_dir, **cq_kw,
    )

    subq_eval_cache: dict = {}

    def _eval_cq(p_obj) -> dict:
        posted_rev, zf_rev, mix_rev, welf = 0.0, 0.0, 0.0, 0.0
        tot_v = float(np.sum(test_vals))
        leaks, aprs = [], []
        for (_kind, cq, res), v_q in zip(test_bgps, test_vals):
            pr = float(p_obj.price_cq_provenance(res))
            atk = audit_cq_split_attack(kg, cq, res, p_obj, eval_cache=subq_eval_cache)
            sc = float(atk.best_split_cost)
            leaks.append(float(atk.arbitrage_leak))
            aprs.append(float(atk.apr))
            honest_buy = pr <= v_q + 1e-9
            if honest_buy:
                posted_rev += pr
                welf += v_q
            zf_cost = min(pr, sc)
            if zf_cost <= v_q + 1e-9:
                zf_rev += zf_cost
            strat_pay = _compute_strategic_cq_pay(pr, sc, v_q, eps_bgp)
            mix_rev += 0.50 * (pr if honest_buy else 0.0) + 0.50 * strat_pay
        n_q = max(len(test_bgps), 1)
        max_lk = float(np.max(leaks)) if leaks else 0.0
        return {
            "cq_posted_revenue": float(posted_rev / n_q),
            "cq_mixed_50_revenue": float(mix_rev / n_q),
            "cq_zero_friction_strat_revenue": float(zf_rev / n_q),
            "cq_dwl_pct": float((tot_v - welf) / max(tot_v, 1e-9) * 100.0),
            "cq_mean_apr_pct": float(np.mean(aprs) * 100.0) if aprs else 0.0,
            "cq_max_leak": max_lk,
            "cq_leak_safe": bool(max_lk <= eps_bgp + 1e-6),
        }

    # Verify Acyclic Yannakakis uint64 DP parity directly on CloPrice (SBMS-ME)
    yan_max_diff = 0.0
    for _kind, cq, res in test_bgps[:30]:
        yan_out = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq, p_qcsp_dir)
        if yan_out is not None:
            p_yan = float(p_qcsp_dir._price_from_hit_words(yan_out[1]))
            yan_max_diff = max(yan_max_diff, abs(p_yan - float(p_qcsp_dir.price_cq_provenance(res))))

    return {
        "dataset": ds_name,
        "seed": int(seed),
        "eps_bgp": float(eps_bgp),
        "n_train_bgps": int(len(train_bgps)),
        "n_test_bgps": int(len(test_bgps)),
        "yannakakis_max_abs_diff": float(yan_max_diff),
        "zero_shot": {
            "CDKT-XOS [Minimal Baseline Extension]": _eval_cq(p_xos_zs),
            "CloPrice-Legacy (Eq.5)": _eval_cq(p_leg_zs),
            "CloPrice (SBMS-ME+OC)": _eval_cq(p_qcsp_zs),
        },
        "direct_bgp": {
            "CDKT-XOS [Minimal Baseline Extension]": _eval_cq(p_xos_dir),
            "CloPrice-Legacy (Eq.5)": _eval_cq(p_leg_dir),
            "CloPrice (SBMS-ME)": {
                **_eval_cq(p_qcsp_dir),
                "R_act": int(st_qcsp_dir.get("num_sub_features_act", 0)),
                "J_act": int(st_qcsp_dir.get("num_jump_patterns", 0)),
            },
        },
    }


def _d2_wide_rule_worker(task: Tuple[int, int]) -> Dict[str, object]:
    """Suite D2 worker: wide-rule k in {3, 5, 10, 25, 50, 100} under eps=$8.00."""
    k, seed = task
    eps_arb = 8.0
    m_base = 128
    rev_w = 0.58
    rho_cal = 0.15
    check_memory_soft_fuse(48.0, f"exp10:D2:k={k}:seed={seed}")

    kg, kg_mat, _vals, target_ids, group_prem_ids, tr_s, te_s, te_t = build_k_premise_benchmark(k, num_groups=3, seed=seed)
    base_idx_g, _, _ = build_prism_index(kg, None, demand_samples=tr_s, num_samples=m_base, seed=None)
    base_idx_m, _, _ = build_prism_index(kg_mat, None, demand_samples=tr_s, num_samples=m_base, seed=None)

    def _eval_pair(pr_g, pr_m, st_g: Optional[dict] = None) -> dict:
        split_cache: Dict[Tuple[int, ...], float] = {}
        leaks = []
        for g_idx, tid in enumerate(target_ids):
            p_dir = float(pr_g.price_ids([tid]))
            p_ids = group_prem_ids[g_idx]
            best_sc = sum(float(pr_g.price_ids([p])) for p in p_ids)
            for drop_r in range(min(k, 16)):
                sub_km1 = [p_ids[i] for i in range(k) if i != drop_r]
                c_two = float(pr_g.price_ids(sub_km1)) + float(pr_g.price_ids([p_ids[drop_r]]))
                if c_two < best_sc:
                    best_sc = c_two
            if k <= 25:
                atk = audit_target_split_attack(kg, tid, pr_g, use_milp=True, num_bundles=2)
                best_sc = min(best_sc, float(atk.best_split_cost))
            split_cache[(tid,)] = min(p_dir, best_sc)
            leaks.append(max(0.0, p_dir - split_cache[(tid,)]))

        def split_fn(q_tup, p_dir):
            return split_cache.get(q_tup, p_dir)

        mkt = evaluate_market_metrics(
            pr_g.price_ids, te_s, eval_tiers=te_t, split_cost_fn=split_fn, strategic_mix=0.50, sybil_friction_eps=eps_arb
        )
        # Bilateral PID: shortcut materialization (G vs G') and query closure padding (Q vs Cl(Q))
        pid_mat_diffs = []
        pid_pad_diffs = []
        for tid in target_ids:
            p0 = float(pr_g.price_ids([tid]))
            p1 = float(pr_m.price_ids([tid]))
            if max(p0, p1) > 1e-8:
                pid_mat_diffs.append(abs(p1 - p0) / max(p0, 1e-3))
        for g_idx, p_ids in enumerate(group_prem_ids):
            p_raw = float(pr_g.price_ids(p_ids))
            p_cl = float(pr_g.price_ids(sorted(kg.forward_closure_ids(p_ids))))
            if max(p_raw, p_cl) > 1e-8:
                pid_pad_diffs.append(abs(p_cl - p_raw) / max(p_raw, 1e-3))

        # Exact premium extracted above sum of premise prices, above nominal k*$1.0, and active target synergy jump
        prem_vs_sum = [
            float(pr_g.price_ids([tid])) - sum(float(pr_g.price_ids([p])) for p in group_prem_ids[gi])
            for gi, tid in enumerate(target_ids)
        ]
        prem_vs_k = [float(pr_g.price_ids([tid])) - float(k) for tid in target_ids]
        mean_target_p = float(np.mean([float(pr_g.price_ids([tid])) for tid in target_ids]))
        mean_split_prem = float(np.mean(leaks)) if leaks else 0.0
        max_lk = float(max(leaks)) if leaks else 0.0
        out = {
            **mkt,
            "max_leak": max_lk,
            "leak_safe": bool(max_lk <= eps_arb + 1e-6),
            "pid_mat_pct": float(np.mean(pid_mat_diffs) * 100.0) if pid_mat_diffs else 0.0,
            "pid_pad_pct": float(np.mean(pid_pad_diffs) * 100.0) if pid_pad_diffs else 0.0,
            "mean_target_price": mean_target_p,
            "mean_synergy_jump": mean_split_prem,
            "mean_premium_above_sum_prems": float(np.mean(prem_vs_sum)),
            "mean_premium_above_k": float(np.mean(prem_vs_k)),
        }
        if st_g is not None:
            out["solve_sec"] = float(st_g.get("total_sec", 0.0))
            out["added_ordercuts"] = int(st_g.get("added_ordercuts", 0))
            out["R_act"] = int(st_g.get("num_sub_features_act", 0))
            out["J_act"] = int(st_g.get("num_jump_patterns", 0))
        return out

    methods: Dict[str, dict] = {}
    xos_g = learn_cdkt_xos(base_idx_g, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_m = learn_cdkt_xos(base_idx_m, tr_s, kg=kg_mat, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    methods["CDKT-XOS [Minimal Baseline Extension]"] = _eval_pair(xos_g, xos_m)

    p1_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p1_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    methods["CloPrice-1"] = _eval_pair(p1_g, p1_m)

    p2_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    p2_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    methods["CloPrice-2"] = _eval_pair(p2_g, p2_m)

    st_leg: dict = {}
    leg_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, splitter_rate=rho_cal, stats_out=st_leg)
    leg_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, splitter_rate=rho_cal)
    methods["CloPrice-Legacy (Eq.5)"] = _eval_pair(leg_g, leg_m, st_leg)

    st_qcsp: dict = {}
    # Note: for k=100, node_limit=1500 + deterministic_work_budget keeps PID bit-exact == 0.00%
    qcsp_g = learn_prism(
        base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="cloprice_qcsp",
        enable_edb_prior=True, splitter_rate=rho_cal, tv_reg=1e-4, deterministic_work_budget=True,
        node_limit=1500, time_limit=25.0, stats_out=st_qcsp,
    )
    qcsp_m = learn_prism(
        base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="cloprice_qcsp",
        enable_edb_prior=True, splitter_rate=rho_cal, tv_reg=1e-4, deterministic_work_budget=True,
        node_limit=1500, time_limit=25.0,
    )
    methods["CloPrice (SBMS-ME+OC)"] = _eval_pair(qcsp_g, qcsp_m, st_qcsp)

    return {"k": int(k), "seed": int(seed), "methods": methods}


def _d3_security_worker(task: Tuple[str, int]) -> Dict[str, object]:
    """Suite D3 worker: Bilateral Threat Model Security Audit (`PID_mat`, `PID_pad`, `MaxLeak <= eps`) across 4 KGs."""
    ds_name, seed = task
    kg_orig, vals_orig, kg_mat, tids = _STAGE_CTX["shortcut_pairs"][ds_name]  # type: ignore
    m_samples = 128
    rev_w = 0.58
    rho_cal = 0.15
    check_memory_soft_fuse(48.0, f"exp10:D3:{ds_name}:seed={seed}")

    rng = np.random.default_rng(seed)
    tr_s = build_calibration_demand(kg_orig, vals_orig, tids, rng)
    eps_sec = 4.0
    audit_targets = [int(t) for t in tids[:20] if not kg_orig.is_internal_proj(int(t))]
    focus_ents = {
        ent
        for s in tr_s
        for fid in s.query_ids
        for ent in (kg_orig.facts[int(fid)][0], kg_orig.facts[int(fid)][2])
    }

    idx_o, _, _ = build_prism_index(kg_orig, None, demand_samples=tr_s, num_samples=m_samples, seed=None)
    idx_m, _, _ = build_prism_index(kg_mat, None, demand_samples=tr_s, num_samples=m_samples, seed=None)

    # Pre-build premise bundles for padding audit (Q = body vs Cl_R(Q) containing derived target!)
    pad_pairs: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for tid in audit_targets:
        for d in kg_orig.head_to_derivs[tid][:2]:
            body = tuple(sorted(set(kg_orig.expand_visible_body(kg_orig.deriv_bodies[d]))))
            if len(body) >= 2:
                cl_b = tuple(sorted(kg_orig.forward_closure_ids(body)))
                pad_pairs.append((body, cl_b))

    def _audit(pr_o, pr_m) -> dict:
        pid_mat_list = []
        for tid in audit_targets:
            p0 = float(pr_o.price_ids([tid]))
            p1 = float(pr_m.price_ids([tid]))
            if max(p0, p1) > 1e-8:
                pid_mat_list.append(min(5.0, abs(p1 - p0) / max(p0, 1e-3)))
            else:
                pid_mat_list.append(0.0)
        pid_pad_list = []
        for q_raw, q_cl in pad_pairs:
            p0 = float(pr_o.price_ids(q_raw))
            p1 = float(pr_o.price_ids(q_cl))
            if max(p0, p1) > 1e-8:
                pid_pad_list.append(min(5.0, abs(p1 - p0) / max(p0, 1e-3)))
            else:
                pid_pad_list.append(0.0)

        leaks = []
        viols = 0
        for tid in audit_targets:
            atk = audit_target_split_attack(kg_orig, tid, pr_o, use_milp=True, num_bundles=2)
            lk = max(0.0, float(atk.arbitrage_leak))
            leaks.append(lk)
            if lk > eps_sec + 1e-6:
                viols += 1
        return {
            "pid_mat_pct": float(np.mean(pid_mat_list) * 100.0) if pid_mat_list else 0.0,
            "pid_mat_max_pct": float(np.max(pid_mat_list) * 100.0) if pid_mat_list else 0.0,
            "pid_pad_pct": float(np.mean(pid_pad_list) * 100.0) if pid_pad_list else 0.0,
            "pid_pad_max_pct": float(np.max(pid_pad_list) * 100.0) if pid_pad_list else 0.0,
            "max_leak": float(max(leaks)) if leaks else 0.0,
            "eps_violations": int(viols),
        }

    methods: Dict[str, dict] = {}
    methods["QIRANA"] = _audit(
        QIRANAPricer(kg_orig, None, stored_ids=kg_orig.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        QIRANAPricer(kg_mat, None, stored_ids=kg_mat.base_ids, support_size=m_samples, closure_aware=False, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
    )
    methods["QIRANA-Cl [Minimal Baseline Extension]"] = _audit(
        QIRANAPricer(kg_orig, None, stored_ids=kg_orig.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        QIRANAPricer(kg_mat, None, stored_ids=kg_mat.base_ids, support_size=m_samples, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
    )
    methods["ARIA"] = _audit(
        ARIAPricer(kg_orig, None, stored_ids=kg_orig.base_ids, closure_aware=False).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        ARIAPricer(kg_mat, None, stored_ids=kg_mat.base_ids, closure_aware=False).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
    )
    methods["ARIA-Cl [Minimal Baseline Extension]"] = _audit(
        ARIAPricer(kg_orig, None, stored_ids=kg_orig.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        ARIAPricer(kg_mat, None, stored_ids=kg_mat.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
    )
    methods["GQP"] = _audit(
        GQPPricer(kg_orig, None, stored_ids=kg_orig.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
        GQPPricer(kg_mat, None, stored_ids=kg_mat.base_ids, num_cuts=m_samples, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal),
    )
    methods["CDKT-XOS [Minimal Baseline Extension]"] = _audit(
        learn_cdkt_xos(idx_o, tr_s, kg=kg_orig, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal),
        learn_cdkt_xos(idx_m, tr_s, kg=kg_mat, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal),
    )
    methods["CloPrice-Legacy (Eq.5)"] = _audit(
        learn_prism(idx_o, tr_s, kg=kg_orig, eps_arb=eps_sec, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal),
        learn_prism(idx_m, tr_s, kg=kg_mat, eps_arb=eps_sec, revenue_weight=rev_w, mode="prism_full", splitter_rate=rho_cal),
    )
    methods["CloPrice (SBMS-ME+OC)"] = _audit(
        learn_prism(idx_o, tr_s, kg=kg_orig, eps_arb=eps_sec, revenue_weight=rev_w, mode="cloprice_qcsp", splitter_rate=rho_cal, tv_reg=1e-4),
        learn_prism(idx_m, tr_s, kg=kg_mat, eps_arb=eps_sec, revenue_weight=rev_w, mode="cloprice_qcsp", splitter_rate=rho_cal, tv_reg=1e-4),
    )
    return {"dataset": ds_name, "seed": int(seed), "eps_sec": eps_sec, "n_targets": len(audit_targets), "methods": methods}


# =============================================================================
# Aggregation & Orchestration
# =============================================================================


def _aggregate_b1(runs: Sequence[dict], m_list: Sequence[int]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for m_b in m_list:
        sub = [r for r in runs if int(r["m"]) == m_b]
        if not sub:
            continue
        m_labels = list(sub[0]["insample"].keys())
        in_agg: Dict[str, dict] = {}
        ho_agg: Dict[str, dict] = {}
        for lb in m_labels:
            in_agg[lb] = _agg_dicts(
                [r["insample"][lb] for r in sub],
                ("J_T", "add_regret", "rel_regret_pct", "m_final", "added_sepcuts", "added_ordercuts", "R_act", "J_or_K_act", "solve_sec", "mip_gap"),
            )
            ho_rows = [r["heldout"][lb] for r in sub]
            ho_agg[lb] = {
                **_agg_dicts(
                    ho_rows,
                    ("posted_revenue", "mixed_50_revenue", "zero_friction_strat_revenue", "dwl_rate_pct", "effective_dwl_rate_pct", "partial_loss_pct", "max_leak", "R_act", "J_or_K_act", "added_ordercuts", "solve_sec"),
                ),
                "leak_safe_pct": float(np.mean([100.0 if rr["leak_safe"] else 0.0 for rr in ho_rows])),
            }
        # Paired comparisons: CloPrice (SBMS-ME+OC) vs CloPrice-Legacy (Eq.5)
        paired = {}
        for met, hib in (("rel_regret_pct", False), ("J_T", True)):
            paired[f"insample_{met}_vs_legacy"] = paired_wilcoxon_summary(
                [r["insample"]["CloPrice (SBMS-ME+OC)"][met] for r in sub],
                [r["insample"]["CloPrice-Legacy (Eq.5)"][met] for r in sub],
                higher_is_better=hib,
            )
        for met, hib in (("mixed_50_revenue", True), ("dwl_rate_pct", False), ("effective_dwl_rate_pct", False)):
            paired[f"heldout_{met}_vs_legacy"] = paired_wilcoxon_summary(
                [r["heldout"]["CloPrice (SBMS-ME+OC)"][met] for r in sub],
                [r["heldout"]["CloPrice-Legacy (Eq.5)"][met] for r in sub],
                higher_is_better=hib,
            )

        out[f"m={m_b}"] = {
            "n_seeds": len(sub),
            "ub_lat_mean": float(np.mean([r["ub_lat"] for r in sub])),
            "ub_lat_std": float(np.std([r["ub_lat"] for r in sub])),
            "certified_exact_pct": float(np.mean([100.0 if r["certified_exact"] else 0.0 for r in sub])),
            "added_ordercuts_mean": float(np.mean([r["added_ordercuts"] for r in sub])),
            "spurious_raw_pct_mean": float(np.mean([r["deficit_raw"]["spurious_order_rate"] * 100.0 for r in sub])),
            "spurious_after_sepcut_pct_mean": float(np.mean([r["deficit_after_sepcut"]["spurious_order_rate"] * 100.0 for r in sub])),
            "spurious_after_ordercut_pct_mean": float(np.mean([r["deficit_after_ordercut"]["spurious_order_rate"] * 100.0 for r in sub])),
            "collision_after_sepcut_pct_mean": float(np.mean([r["deficit_after_sepcut"]["collision_rate"] * 100.0 for r in sub])),
            "collision_after_ordercut_pct_mean": float(np.mean([r["deficit_after_ordercut"]["collision_rate"] * 100.0 for r in sub])),
            "insample_unreg": in_agg,
            "heldout_prod": ho_agg,
            "paired_stats": paired,
            "per_seed": sub,
        }
    return out


def _aggregate_b2(runs: Sequence[dict]) -> Dict[str, object]:
    m_names = list(runs[0]["methods"].keys())
    met_keys = (
        "posted_revenue", "mixed_50_revenue", "strategic_100_revenue", "zero_friction_strat_revenue",
        "dwl_rate_pct", "effective_dwl_rate_pct", "local_loss_pct", "partial_loss_pct", "max_leak",
        "R_act", "J_act", "added_ordercuts", "solve_sec",
    )
    summary: Dict[str, dict] = {}
    for m in m_names:
        rows_m = [r["methods"][m] for r in runs]
        summary[m] = {
            **_agg_dicts(rows_m, met_keys),
            "leak_safe_pct": float(np.mean([100.0 if rr["leak_safe"] else 0.0 for rr in rows_m])),
        }
    paired: Dict[str, dict] = {}
    for ref_m, tag in (
        ("CDKT-XOS [Minimal Baseline Extension]", "vs_cdkt_xos"),
        ("CloPrice-Legacy (Eq.5)", "vs_legacy"),
    ):
        paired[tag] = {}
        for met, hib in (
            ("mixed_50_revenue", True),
            ("posted_revenue", True),
            ("zero_friction_strat_revenue", True),
            ("dwl_rate_pct", False),
            ("effective_dwl_rate_pct", False),
        ):
            paired[tag][met] = paired_wilcoxon_summary(
                [r["methods"]["CloPrice (SBMS-ME+OC)"][met] for r in runs],
                [r["methods"][ref_m][met] for r in runs],
                higher_is_better=hib,
            )
    return {
        "n_seeds": len(runs),
        "eps_mid_mean": float(np.mean([r["eps_mid"] for r in runs])),
        "summary": summary,
        "paired_stats": paired,
        "per_seed": list(runs),
    }


def _aggregate_b3(runs: Sequence[dict]) -> Dict[str, object]:
    in_names = list(runs[0]["insample"].keys())
    ho_names = list(runs[0]["heldout"].keys())
    in_agg = {
        lb: _agg_dicts([r["insample"][lb] for r in runs], ("J_T", "add_regret", "rel_regret_pct", "R_act", "J_or_K_act", "solve_sec"))
        for lb in in_names
    }
    ho_agg = {}
    for lb in ho_names:
        rows_lb = [r["heldout"][lb] for r in runs]
        ho_agg[lb] = {
            **_agg_dicts(
                rows_lb,
                ("posted_revenue", "mixed_50_revenue", "zero_friction_strat_revenue", "dwl_rate_pct", "effective_dwl_rate_pct", "partial_loss_pct", "max_leak", "R_act", "J_or_K_act", "added_ordercuts"),
            ),
            "leak_safe_pct": float(np.mean([100.0 if rr["leak_safe"] else 0.0 for rr in rows_lb])),
        }
    paired: Dict[str, dict] = {}
    for ref_m, tag in (("CDKT-XOS [Minimal Baseline Extension]", "vs_cdkt_xos"), ("CloPrice-Legacy (Eq.5)", "vs_legacy")):
        if ref_m in ho_names:
            paired[tag] = {
                met: paired_wilcoxon_summary(
                    [r["heldout"]["CloPrice (SBMS-ME+OC)"][met] for r in runs],
                    [r["heldout"][ref_m][met] for r in runs],
                    higher_is_better=hib,
                )
                for met, hib in (("mixed_50_revenue", True), ("dwl_rate_pct", False), ("effective_dwl_rate_pct", False))
            }
    return {
        "n_seeds": len(runs),
        "ub_lat_mean": float(np.mean([r["ub_lat"] for r in runs])),
        "certified_exact_pct": float(np.mean([100.0 if r["certified_exact"] else 0.0 for r in runs])),
        "insample_unreg": in_agg,
        "heldout_prod": ho_agg,
        "paired_stats": paired,
        "per_seed": list(runs),
    }


def _aggregate_suite_c(runs: Sequence[dict], m_list: Sequence[int]) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for m_b in m_list:
        sub = [r for r in runs if int(r["m"]) == m_b]
        if not sub:
            continue
        m_labels = list(sub[0]["insample"].keys())
        in_agg = {
            lb: _agg_dicts([r["insample"][lb] for r in sub], ("J_T", "add_regret", "rel_regret_pct", "added_sepcuts", "added_ordercuts", "solve_sec"))
            for lb in m_labels
        }
        ho_agg = {}
        for lb in m_labels:
            rows_lb = [r["heldout"][lb] for r in sub]
            ho_agg[lb] = {
                **_agg_dicts(
                    rows_lb,
                    ("posted_revenue", "mixed_50_revenue", "zero_friction_strat_revenue", "dwl_rate_pct", "effective_dwl_rate_pct", "partial_loss_pct", "max_leak", "added_sepcuts", "added_ordercuts"),
                ),
                "leak_safe_pct": float(np.mean([100.0 if rr["leak_safe"] else 0.0 for rr in rows_lb])),
            }
        paired = {
            "heldout_mixrev_oc_vs_sepcut": paired_wilcoxon_summary(
                [r["heldout"]["ConeCut + SepCut + OrderCut"]["mixed_50_revenue"] for r in sub],
                [r["heldout"]["ConeCut + SepCut"]["mixed_50_revenue"] for r in sub],
                higher_is_better=True,
            ),
            "insample_regret_oc_vs_sepcut": paired_wilcoxon_summary(
                [r["insample"]["ConeCut + SepCut + OrderCut"]["rel_regret_pct"] for r in sub],
                [r["insample"]["ConeCut + SepCut"]["rel_regret_pct"] for r in sub],
                higher_is_better=False,
            ),
        }
        out[f"m={m_b}"] = {
            "n_seeds": len(sub),
            "ub_lat_mean": float(np.mean([r["ub_lat"] for r in sub])),
            "certified_exact_pct": float(np.mean([100.0 if r["certified_exact"] else 0.0 for r in sub])),
            "added_sepcuts_mean": float(np.mean([r["added_sepcuts"] for r in sub])),
            "added_ordercuts_mean": float(np.mean([r["added_ordercuts"] for r in sub])),
            "spurious_raw_pct_mean": float(np.mean([r["deficit_raw"]["spurious_order_rate"] * 100.0 for r in sub])),
            "spurious_after_sepcut_pct_mean": float(np.mean([r["deficit_after_sepcut"]["spurious_order_rate"] * 100.0 for r in sub])),
            "spurious_after_ordercut_pct_mean": float(np.mean([r["deficit_after_ordercut"]["spurious_order_rate"] * 100.0 for r in sub])),
            "collision_raw_pct_mean": float(np.mean([r["deficit_raw"]["collision_rate"] * 100.0 for r in sub])),
            "collision_after_sepcut_pct_mean": float(np.mean([r["deficit_after_sepcut"]["collision_rate"] * 100.0 for r in sub])),
            "collision_after_ordercut_pct_mean": float(np.mean([r["deficit_after_ordercut"]["collision_rate"] * 100.0 for r in sub])),
            "insample_unreg": in_agg,
            "heldout_prod": ho_agg,
            "paired_stats": paired,
            "per_seed": sub,
        }
    return out


def _scan_nan_inf(obj, path: str = "root") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_scan_nan_inf(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            bad.extend(_scan_nan_inf(v, f"{path}[{idx}]"))
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 10: Formal QCSP Bridge Benchmarks (Stage 3A)")
    parser.add_argument("--probe", action="store_true", help="Run fast 1-seed pre-run probe measuring wall time & VmHWM")
    parser.add_argument("--resume", action="store_true", help="Resume from existing checkpoint JSON, skipping completed suites")
    parser.add_argument("--suite", default="all", choices=("all", "A", "B1", "B2", "B3", "C", "D"))
    parser.add_argument("--workers", type=int, default=0, help="Override worker count (0 = auto cgroup v2, capped at 24)")
    parser.add_argument("--out", default="", help="Override output JSON path")
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert HAS_NATIVE_C_KERNELS, "Native C99 pricing kernel MUST be compiled and loaded!"

    cg = read_cgroup_v2_budget(max_cap=24)
    n_workers = int(args.workers) if args.workers > 0 else int(cg["recommended_workers"])
    n_workers = max(1, min(24, n_workers))
    print(
        f"[exp10] C99={HAS_NATIVE_C_KERNELS} | cgroup CPU={cg['c_quota']:.1f} (used={cg['c_used']:.2f}, avail={cg['c_avail']}) "
        f"| MEM={cg['m_used_gib']:.2f}/{cg['m_quota_gib']:.1f} GiB | workers={n_workers} | mode={'PROBE' if args.probe else 'FULL'}"
    )

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.out:
        out_path = Path(args.out)
    elif args.probe:
        out_path = out_dir / "exp10_qcsp_bridge_probe_tmp.json"
    else:
        out_path = out_dir / "exp10_qcsp_bridge_audit.json"

    # Load existing partial results if running a single suite or resuming from checkpoint cleanly
    if (args.suite != "all" or args.resume) and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[exp10] Loaded existing checkpoint {out_path.name} with completed keys: {list(results.keys())}")
    else:
        results = {}

    seeds_10 = SEEDS_10[:1] if args.probe else SEEDS_10
    seeds_5 = SEEDS_5[:1] if args.probe else SEEDS_5
    m_b1_list = [16, 32, 64, 128, 256]
    m_c_list = [16, 32, 64, 128]
    k_list = [3, 25, 100] if args.probe else [3, 5, 10, 25, 50, 100]
    ds_b1_list = ("Syn-Equity", "FB15k-237") if args.probe else DS_ORDER
    ds_b2_list = ("UMLS", "FB15k-237") if args.probe else DS_ORDER
    ds_b3_list = ("UMLS", "FB15k-237") if args.probe else DS_ORDER
    ds_d1_list = ("UMLS",) if args.probe else ("UMLS", "Kinship", "FB15k-237")
    ds_d3_list = ("Syn-Equity", "FB15k-237") if args.probe else DS_ORDER

    # Load datasets once (BEFORE any main-process HiGHS or DuckDB calls so Linux fork is 100% clean!)
    loaded_ds: Dict[str, tuple] = {}
    ds_lineage_meta: Dict[str, Tuple[int, int]] = {}
    for ds_name in DS_ORDER:
        kg_d, vals_d, rules_d, meta_d = load_canonical_dataset(ds_name)
        loaded_ds[ds_name] = (kg_d, vals_d, rules_d, meta_d)
        ds_lineage_meta[ds_name] = (int(kg_d.num_facts), int(kg_d.num_derivations))
    trace_pools = _load_commercial_api_trace_pools()
    print(f"[exp10] Loaded 4 canonical KGs ({ds_lineage_meta}), VmHWM={get_peak_rss_mb():.1f} MiB")

    # Pre-build DuckDB BGP pools in clean `spawn` subprocesses BEFORE any `fork` pools!
    bgp_pools: Dict[str, dict] = {}
    if args.suite in ("all", "D") and not (args.resume and "suite_d_cq_widerule_security" in results):
        t_bgp0 = time.perf_counter()
        spawn_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(len(ds_d1_list), 3), mp_context=spawn_ctx) as sp_ex:
            futs = {ds: sp_ex.submit(_spawn_build_bgp_pool, ds, 80, 42) for ds in ds_d1_list}
            for ds, fut in futs.items():
                bgp_pools[ds] = fut.result()
        print(f"[exp10] Built DuckDB BGP pools ({list(bgp_pools.keys())}) via spawn in {time.perf_counter() - t_bgp0:.1f}s")

    # Pre-build shortcut pairs for Suite D3 before forking workers
    shortcut_pairs: Dict[str, tuple] = {}
    if args.suite in ("all", "D") and not (args.resume and "suite_d_cq_widerule_security" in results):
        for ds_name in ds_d3_list:
            kg_d, vals_d, _r, meta_d = loaded_ds[ds_name]
            tids_d = meta_d.get("amplified_target_ids", sorted(kg_d.derivable_ids))
            kg_o, vals_o, kg_m, _vals_m = build_shortcut_pair(kg_d, vals_d, tids_d, frac=0.50, seed=99)
            shortcut_pairs[ds_name] = (kg_o, vals_o, kg_m, tids_d)

    _STAGE_CTX.clear()
    _STAGE_CTX.update({
        "loaded_ds": loaded_ds,
        "trace_pools": trace_pools,
        "bgp_pools": bgp_pools,
        "shortcut_pairs": shortcut_pairs,
    })

    def _checkpoint_save(tag: str) -> None:
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [checkpoint:{tag}] saved {out_path.name} ({out_path.stat().st_size / 1024.0:.1f} KiB, VmHWM={get_peak_rss_mb():.0f} MiB)")

    fork_ctx = multiprocessing.get_context("fork")

    # -------------------------------------------------------------------------
    # SUITE B1: 10-Seed Cut-Budget Scaling & Full-Lattice Certificate (flattened pool!)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "B1") and not (args.resume and "suite_b1_cut_budget_certificate" in results):
        t_b1 = time.perf_counter()
        check_memory_soft_fuse(48.0, "exp10:B1:start")
        tasks_b1 = [(ds, m_b, s) for ds in ds_b1_list for m_b in m_b1_list for s in seeds_10]
        print("\n" + "=" * 78)
        print(f"SUITE B1: Cut-Budget Curve & UB_Lat ({len(tasks_b1)} tasks across {n_workers} workers)")
        print("=" * 78)
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_b1)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            all_b1_runs = list(ex.map(_b1_worker, tasks_b1))
        b1_out: Dict[str, object] = {}
        for ds_name in ds_b1_list:
            ds_runs = [r for r in all_b1_runs if r["dataset"] == ds_name]
            b1_out[ds_name] = _aggregate_b1(ds_runs, m_b1_list)
            m256 = b1_out[ds_name]["m=256"]
            print(
                f"  [{ds_name}] m=256 UB_Lat={m256['ub_lat_mean']:.3f} (exact={m256['certified_exact_pct']:.0f}%) | "
                f"Regret: Leg={m256['insample_unreg']['CloPrice-Legacy (Eq.5)']['rel_regret_pct_mean']:.2f}% "
                f"-> ME+OC={m256['insample_unreg']['CloPrice (SBMS-ME+OC)']['rel_regret_pct_mean']:.2f}% | "
                f"HeldOut MixRev: Leg={m256['heldout_prod']['CloPrice-Legacy (Eq.5)']['mixed_50_revenue_mean']:.3f} "
                f"-> ME+OC={m256['heldout_prod']['CloPrice (SBMS-ME+OC)']['mixed_50_revenue_mean']:.3f} | "
                f"Spur: {m256['spurious_after_sepcut_pct_mean']:.1f}%->{m256['spurious_after_ordercut_pct_mean']:.1f}%"
            )
        results["suite_b1_cut_budget_certificate"] = {"elapsed_sec": float(time.perf_counter() - t_b1), "datasets": b1_out}
        print(f"  [Suite B1 total: {time.perf_counter() - t_b1:.1f}s]")
        _checkpoint_save("B1")
        gc.collect()

    # -------------------------------------------------------------------------
    # SUITE B2: 10-Seed Full Dual-Layer External Baseline Ladder at m=256 (flattened pool!)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "B2") and not (args.resume and "suite_b2_baseline_ladder_m256" in results):
        t_b2 = time.perf_counter()
        check_memory_soft_fuse(48.0, "exp10:B2:start")
        tasks_b2 = [(ds, s) for ds in ds_b2_list for s in seeds_10]
        print("\n" + "=" * 78)
        print(f"SUITE B2: Full Dual-Layer Baseline Ladder at m=256 ({len(tasks_b2)} tasks across {n_workers} workers)")
        print("=" * 78)
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_b2)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            all_b2_runs = list(ex.map(_b2_worker, tasks_b2))
        b2_out: Dict[str, object] = {}
        for ds_name in ds_b2_list:
            ds_runs = [r for r in all_b2_runs if r["dataset"] == ds_name]
            b2_out[ds_name] = _aggregate_b2(ds_runs)
            s_m = b2_out[ds_name]["summary"]
            p_leg = b2_out[ds_name]["paired_stats"]["vs_legacy"]["mixed_50_revenue"]
            p_xos = b2_out[ds_name]["paired_stats"]["vs_cdkt_xos"]["mixed_50_revenue"]
            print(
                f"  [{ds_name}] MixRev: "
                f"XOS*={s_m['CDKT-XOS [Minimal Baseline Extension]']['mixed_50_revenue_mean']:.3f}, "
                f"Leg={s_m['CloPrice-Legacy (Eq.5)']['mixed_50_revenue_mean']:.3f}, "
                f"ME+OC={s_m['CloPrice (SBMS-ME+OC)']['mixed_50_revenue_mean']:.3f} "
                f"(vs Leg {p_leg['wins']}W/{p_leg['ties']}T/{p_leg['losses']}L p={p_leg['wilcoxon_p']:.3g}; "
                f"vs XOS* {p_xos['wins']}W/{p_xos['ties']}T/{p_xos['losses']}L p={p_xos['wilcoxon_p']:.3g}) | "
                f"DWL={s_m['CloPrice (SBMS-ME+OC)']['dwl_rate_pct_mean']:.1f}% | "
                f"MaxLk_max={s_m['CloPrice (SBMS-ME+OC)']['max_leak_max']:.2f}"
            )
        results["suite_b2_baseline_ladder_m256"] = {"elapsed_sec": float(time.perf_counter() - t_b2), "datasets": b2_out}
        print(f"  [Suite B2 total: {time.perf_counter() - t_b2:.1f}s]")
        _checkpoint_save("B2")
        gc.collect()

    # -------------------------------------------------------------------------
    # SUITE B3: Diminishing-Returns Multi-Bundle + Commercial API Trace (flattened pool!)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "B3") and not (args.resume and "suite_b3_dimret_and_commercial_trace" in results):
        t_b3 = time.perf_counter()
        check_memory_soft_fuse(48.0, "exp10:B3:start")
        tasks_b3 = [(kind, ds, s) for kind in ("dimret", "trace") for ds in ds_b3_list for s in seeds_10]
        print("\n" + "=" * 78)
        print(f"SUITE B3: Diminishing-Returns + Commercial API Trace ({len(tasks_b3)} tasks across {n_workers} workers)")
        print("=" * 78)
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_b3)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            all_b3_runs = list(ex.map(_b3_combined_worker, tasks_b3))
        b3a_out: Dict[str, object] = {}
        b3b_out: Dict[str, object] = {}
        for ds_name in ds_b3_list:
            runs_dr = [r for r in all_b3_runs if r["kind"] == "dimret" and r["dataset"] == ds_name]
            runs_tr = [r for r in all_b3_runs if r["kind"] == "trace" and r["dataset"] == ds_name]
            b3a_out[ds_name] = _aggregate_b3(runs_dr)
            b3b_out[ds_name] = _aggregate_b3(runs_tr)
            dr_ho = b3a_out[ds_name]["heldout_prod"]
            tr_ho = b3b_out[ds_name]["heldout_prod"]
            print(
                f"  [{ds_name}] DimRet MixRev: "
                f"Leg={dr_ho['CloPrice-Legacy (Eq.5)']['mixed_50_revenue_mean']:.3f} -> "
                f"ME+OC={dr_ho['CloPrice (SBMS-ME+OC)']['mixed_50_revenue_mean']:.3f} | "
                f"Trace($6) MixRev: XOS*={tr_ho['CDKT-XOS [Minimal Baseline Extension]']['mixed_50_revenue_mean']:.3f}, "
                f"Leg={tr_ho['CloPrice-Legacy (Eq.5)']['mixed_50_revenue_mean']:.3f}, "
                f"ME+OC={tr_ho['CloPrice (SBMS-ME+OC)']['mixed_50_revenue_mean']:.3f} "
                f"(MaxLk_max={tr_ho['CloPrice (SBMS-ME+OC)']['max_leak_max']:.2f} <= 6.0)"
            )
        results["suite_b3_dimret_and_commercial_trace"] = {
            "elapsed_sec": float(time.perf_counter() - t_b3),
            "trace_meta": {
                "exogenous_eps_arb": float(trace_pools["exogenous_eps_arb"]),
                "scale_kappa": float(trace_pools["scale_kappa"]),
                "n_atomic_pool": int(trace_pools["n_atomic_pool"]),
                "n_derived_pool": int(trace_pools["n_derived_pool"]),
            },
            "diminishing_returns_m128": b3a_out,
            "commercial_api_trace_m128": b3b_out,
        }
        print(f"  [Suite B3 total: {time.perf_counter() - t_b3:.1f}s]")
        _checkpoint_save("B3")
        gc.collect()

    # -------------------------------------------------------------------------
    # SUITE C: 10-Seed 3-Hop Multi-Hop Blind-Spot & OrderCut Ablation
    # -------------------------------------------------------------------------
    if args.suite in ("all", "C") and not (args.resume and "suite_c_multihop_ordercut_ablation" in results):
        t_c = time.perf_counter()
        check_memory_soft_fuse(48.0, "exp10:C:start")
        print("\n" + "=" * 78)
        print(f"SUITE C: 3-Hop Blind-Spot & OrderCut Ablation ({len(seeds_10)} seeds x m={m_c_list})")
        print("=" * 78)
        tasks_c = [(m_b, s) for m_b in m_c_list for s in seeds_10]
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_c)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            runs_c = list(ex.map(_c_multihop_worker, tasks_c))
        agg_c = _aggregate_suite_c(runs_c, m_c_list)
        for m_b in m_c_list:
            row = agg_c[f"m={m_b}"]
            print(
                f"  [3-Hop m={m_b:3d}] Spur: Raw={row['spurious_raw_pct_mean']:.1f}% -> Sep={row['spurious_after_sepcut_pct_mean']:.1f}% "
                f"-> OC={row['spurious_after_ordercut_pct_mean']:.2f}% (+{row['added_ordercuts_mean']:.1f} cuts) | "
                f"Regret: Sep={row['insample_unreg']['ConeCut + SepCut']['rel_regret_pct_mean']:.2f}% -> "
                f"OC={row['insample_unreg']['ConeCut + SepCut + OrderCut']['rel_regret_pct_mean']:.2f}% | "
                f"HeldOut MixRev: Sep={row['heldout_prod']['ConeCut + SepCut']['mixed_50_revenue_mean']:.3f} -> "
                f"OC={row['heldout_prod']['ConeCut + SepCut + OrderCut']['mixed_50_revenue_mean']:.3f}"
            )
        real_kg_collapse: Dict[str, object] = {}
        if "suite_b1_cut_budget_certificate" in results:
            b1_ds = results["suite_b1_cut_budget_certificate"]["datasets"]
            for ds_k in ("UMLS", "FB15k-237"):
                if ds_k in b1_ds:
                    real_kg_collapse[ds_k] = {
                        mk: {
                            "spurious_raw_pct_mean": mv["spurious_raw_pct_mean"],
                            "spurious_after_sepcut_pct_mean": mv["spurious_after_sepcut_pct_mean"],
                            "spurious_after_ordercut_pct_mean": mv["spurious_after_ordercut_pct_mean"],
                            "collision_after_sepcut_pct_mean": mv["collision_after_sepcut_pct_mean"],
                            "collision_after_ordercut_pct_mean": mv["collision_after_ordercut_pct_mean"],
                            "added_ordercuts_mean": mv["added_ordercuts_mean"],
                        }
                        for mk, mv in b1_ds[ds_k].items()
                    }
        results["suite_c_multihop_ordercut_ablation"] = {
            "elapsed_sec": float(time.perf_counter() - t_c),
            "multihop_3hop_kg": agg_c,
            "real_kg_order_collapse_summary": real_kg_collapse,
        }
        print(f"  [Suite C total: {time.perf_counter() - t_c:.1f}s]")
        _checkpoint_save("C")
        gc.collect()

    # -------------------------------------------------------------------------
    # SUITE D: DuckDB SPARQL BGP/CQ + Wide-Rule k={3..100} + Bilateral Security (flattened pools!)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "D") and not (args.resume and "suite_d_cq_widerule_security" in results):
        t_d = time.perf_counter()
        check_memory_soft_fuse(48.0, "exp10:D:start")
        print("\n" + "=" * 78)
        print(f"SUITE D: DuckDB CQ ({len(seeds_5)}s) + Wide-Rule k={k_list} ({len(seeds_5)}s) + Bilateral Security ({len(seeds_5)}s)")
        print("=" * 78)

        # D1: DuckDB SPARQL BGP/CQ (flattened across datasets)
        t_d1 = time.perf_counter()
        tasks_d1 = [(ds, s) for ds in ds_d1_list for s in seeds_5]
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_d1)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            all_cq_runs = list(ex.map(_d1_cq_worker, tasks_d1))
        d1_out: Dict[str, object] = {}
        for ds_name in ds_d1_list:
            runs_cq = [r for r in all_cq_runs if r["dataset"] == ds_name]

            def _agg_cq_block(blk_key: str) -> dict:
                m_keys = list(runs_cq[0][blk_key].keys())
                out_b = {}
                for mk in m_keys:
                    r_mk = [r[blk_key][mk] for r in runs_cq]
                    out_b[mk] = {
                        **_agg_dicts(r_mk, ("cq_posted_revenue", "cq_mixed_50_revenue", "cq_zero_friction_strat_revenue", "cq_dwl_pct", "cq_mean_apr_pct", "cq_max_leak", "R_act", "J_act")),
                        "cq_leak_safe_pct": float(np.mean([100.0 if rr["cq_leak_safe"] else 0.0 for rr in r_mk])),
                    }
                return out_b

            d1_out[ds_name] = {
                "n_seeds": len(runs_cq),
                "eps_bgp_mean": float(np.mean([r["eps_bgp"] for r in runs_cq])),
                "yannakakis_max_abs_diff": float(max(r["yannakakis_max_abs_diff"] for r in runs_cq)),
                "zero_shot": _agg_cq_block("zero_shot"),
                "direct_bgp": _agg_cq_block("direct_bgp"),
                "per_seed": runs_cq,
            }
            zs_m = d1_out[ds_name]["zero_shot"]
            db_m = d1_out[ds_name]["direct_bgp"]
            print(
                f"  [D1 CQ {ds_name}] ZS MixRev: "
                f"XOS*={zs_m['CDKT-XOS [Minimal Baseline Extension]']['cq_mixed_50_revenue_mean']:.3f}, "
                f"Leg={zs_m['CloPrice-Legacy (Eq.5)']['cq_mixed_50_revenue_mean']:.3f}, "
                f"ME+OC={zs_m['CloPrice (SBMS-ME+OC)']['cq_mixed_50_revenue_mean']:.3f} | "
                f"Direct MixRev: Leg={db_m['CloPrice-Legacy (Eq.5)']['cq_mixed_50_revenue_mean']:.3f}, "
                f"ME={db_m['CloPrice (SBMS-ME)']['cq_mixed_50_revenue_mean']:.3f} | "
                f"YanDiff={d1_out[ds_name]['yannakakis_max_abs_diff']:.2e}"
            )
        print(f"  [D1 total: {time.perf_counter() - t_d1:.1f}s]")

        # D2: Wide-Rule Scaling k in {3, 5, 10, 25, 50, 100}
        t_d2 = time.perf_counter()
        tasks_d2 = [(k_v, s) for k_v in k_list for s in seeds_5]
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_d2)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            runs_d2 = list(ex.map(_d2_wide_rule_worker, tasks_d2))
        d2_out: Dict[str, object] = {}
        for k_v in k_list:
            sub_k = [r for r in runs_d2 if int(r["k"]) == k_v]
            m_keys = list(sub_k[0]["methods"].keys())
            sum_k = {}
            for mk in m_keys:
                r_mk = [r["methods"][mk] for r in sub_k]
                sum_k[mk] = {
                    **_agg_dicts(
                        r_mk,
                        ("posted_revenue", "mixed_50_revenue", "zero_friction_strat_revenue", "dwl_rate_pct", "effective_dwl_rate_pct", "partial_loss_pct", "max_leak", "pid_mat_pct", "pid_pad_pct", "mean_target_price", "mean_synergy_jump", "mean_premium_above_sum_prems", "mean_premium_above_k", "solve_sec", "added_ordercuts", "R_act", "J_act"),
                    ),
                    "leak_safe_pct": float(np.mean([100.0 if rr["leak_safe"] else 0.0 for rr in r_mk])),
                }
            d2_out[f"k={k_v}"] = {"n_seeds": len(sub_k), "summary": sum_k, "per_seed": sub_k}
            me_k = sum_k["CloPrice (SBMS-ME+OC)"]
            leg_k = sum_k["CloPrice-Legacy (Eq.5)"]
            print(
                f"  [D2 k={k_v:3d}] ME+OC Prem=+{me_k['mean_premium_above_sum_prems_mean']:.2f} "
                f"(Leg=+{leg_k['mean_premium_above_sum_prems_mean']:.2f}) | PartL={me_k['partial_loss_pct_mean']:.1f}% | "
                f"MixRev={me_k['mixed_50_revenue_mean']:.2f} | MaxLk={me_k['max_leak_max']:.2f}<=8.0 | "
                f"PID_mat={me_k['pid_mat_pct_max']:.4f}% PID_pad={me_k['pid_pad_pct_max']:.4f}%"
            )
        print(f"  [D2 total: {time.perf_counter() - t_d2:.1f}s]")

        # D3: Bilateral Threat Model Security Audit across 4 KGs (flattened pool!)
        t_d3 = time.perf_counter()
        tasks_d3 = [(ds, s) for ds in ds_d3_list for s in seeds_5]
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks_d3)), mp_context=fork_ctx, initializer=_worker_init) as ex:
            all_sec_runs = list(ex.map(_d3_security_worker, tasks_d3))
        d3_out: Dict[str, object] = {}
        for ds_name in ds_d3_list:
            runs_sec = [r for r in all_sec_runs if r["dataset"] == ds_name]
            m_keys = list(runs_sec[0]["methods"].keys())
            sum_sec = {}
            for mk in m_keys:
                r_mk = [r["methods"][mk] for r in runs_sec]
                sum_sec[mk] = {
                    **_agg_dicts(r_mk, ("pid_mat_pct", "pid_mat_max_pct", "pid_pad_pct", "pid_pad_max_pct", "max_leak")),
                    "total_eps_violations": int(sum(int(rr["eps_violations"]) for rr in r_mk)),
                }
            d3_out[ds_name] = {"n_seeds": len(runs_sec), "eps_sec": 4.0, "summary": sum_sec, "per_seed": runs_sec}
            me_s = sum_sec["CloPrice (SBMS-ME+OC)"]
            q_s = sum_sec["QIRANA"]
            print(
                f"  [D3 Security {ds_name}] ME+OC PID_mat={me_s['pid_mat_max_pct_max']:.4f}% PID_pad={me_s['pid_pad_max_pct_max']:.4f}% "
                f"MaxLk={me_s['max_leak_max']:.2f}<=4.0 Viols={me_s['total_eps_violations']} | "
                f"QIRANA PID_mat={q_s['pid_mat_pct_mean']:.1f}% Viols={q_s['total_eps_violations']}"
            )
        print(f"  [D3 total: {time.perf_counter() - t_d3:.1f}s]")

        results["suite_d_cq_widerule_security"] = {
            "elapsed_sec": float(time.perf_counter() - t_d),
            "d1_duckdb_sparql_cq": d1_out,
            "d2_wide_rule_scaling": {"elapsed_sec": float(time.perf_counter() - t_d2), "by_k": d2_out},
            "d3_bilateral_security_audit": {"elapsed_sec": float(time.perf_counter() - t_d3), "datasets": d3_out},
        }
        _checkpoint_save("D")
        gc.collect()

    # -------------------------------------------------------------------------
    # SUITE A: Exact Expressiveness Benchmark (runs in main process AFTER forks!)
    # -------------------------------------------------------------------------
    if args.suite in ("all", "A") and not (args.resume and "suite_a_expressiveness" in results):
        results["suite_a_expressiveness"] = run_suite_a_expressiveness()

    # Final lineage metadata + NaN/Inf scan
    results["lineage"] = {
        **build_run_lineage(ds_lineage_meta),
        "has_native_c_kernels": bool(HAS_NATIVE_C_KERNELS),
        "probe_mode": bool(args.probe),
        "seeds_10": seeds_10,
        "seeds_5": seeds_5,
        "workers_used": int(n_workers),
        "cgroup_v2": cg,
        "peak_rss_mb": float(get_peak_rss_mb()),
        "total_wall_sec": float(time.perf_counter() - t_start),
        "protocol_notes": {
            "insample_certificate_objective": "Common parameterization-free unregularized functional objective J_T(P) at rho_split=0, anchor_reg=0, tv_reg=0, enable_edb_prior=False, enable_deductive_guard=False, compared directly against UB_Lat from compute_full_lattice_certificate on identical training samples.",
            "heldout_production_protocol": "Strict train/test separation (zero test leakage) at production defaults (revenue_weight=0.58, splitter_rate=0.15, anchor_reg=1e-4, tv_reg=1e-4, enable_edb_prior=True, enable_deductive_guard=True) with exogenous Sybil friction tau ~ Uniform[0, 2*eps] never credited to seller revenue.",
            "baseline_layers": "Dual-layer comparison preserving both Unmodified Native Baselines (Linear-Tuple, Closure-Sum, QIRANA, ARIA, GQP) and Controlled Competitive Baselines marked [Minimal Baseline Extension].",
        },
    }

    bad_vals = _scan_nan_inf(results)
    assert not bad_vals, f"NaN/Inf detected in exp10 results: {bad_vals[:10]}"

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[DONE] Saved {out_path} ({out_path.stat().st_size / 1024.0:.1f} KiB) in "
        f"{time.perf_counter() - t_start:.1f}s | Peak VmHWM={get_peak_rss_mb():.1f} MiB | 0 NaN/Inf!"
    )


if __name__ == "__main__":
    main()
