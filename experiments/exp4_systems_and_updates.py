#!/usr/bin/env python3
"""
Experiment 4 (§7.6): Statistical Convergence, Million-Triple Systems Scalability
(including Real Deterministic Biomedical Ontology `PrimeKG-Det-1M`), Native C Bitwise Kernel &
Memory Breakdown, Full-Catalog Sparse Cut-List Index (`100%` Coverage), Large Calibration Log
Scaling (`|D_cal|` up to `10,000`), `BCG-Polar` Anytime Gap Curve (`10s–120s`), and
5-Seed End-to-End Incremental DRed + BCBS + Warm-Start Stage-2 Dynamic KG Maintenance.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.baselines import ExactIPPPricer, NaiveForwardCSPricer, QIRANAPricer, exact_dred_lost_closure_ids
from code.horn_engine import HornKG, STAR_PROJ_PREFIX, apply_dynamic_edge_update
from code.prism_index import (
    HAS_NATIVE_C_KERNELS,
    BuyerDemandSample,
    PRISMBitsetPricer,
    _C_LIB,
    build_prism_index,
    build_sparse_prism_index,
    check_memory_soft_fuse,
    estimate_demand_driven_quotas,
    get_peak_rss_mb,
    update_prism_index_incremental,
)
from code.prism_solver import DEFAULT_MILP_NODE_LIMIT, aggregate_demand_samples, calibrate_sparse_by_component, learn_prism
from experiments.datasets import (
    DATA_ROOT,
    build_run_lineage,
    build_syn_equity_benchmark,
    build_syn_scalefree_benchmark,
    load_or_prepare_primekg_deterministic_benchmark,
    load_real_kg_benchmark,
)
from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts


def measure_latency_us(fn, queries, warmup: int = 150) -> dict:
    for q in queries[: min(warmup, len(queries))]:
        fn(q)
    lat_us = np.empty(len(queries), dtype=np.float64)
    t_b0 = time.perf_counter()
    for idx, q in enumerate(queries):
        t0 = time.perf_counter_ns()
        fn(q)
        lat_us[idx] = (time.perf_counter_ns() - t0) / 1000.0
    batch_s = max(time.perf_counter() - t_b0, 1e-9)
    return {
        "mean_us": float(np.mean(lat_us)),
        "p50_us": float(np.percentile(lat_us, 50)),
        "p95_us": float(np.percentile(lat_us, 95)),
        "p99_us": float(np.percentile(lat_us, 99)),
        "throughput_qps": float(len(queries) / batch_s),
    }


def _generate_realistic_demand_log(kg: HornKG, n_samples: int = 300, seed: int = 42) -> list[BuyerDemandSample]:
    rng = np.random.default_rng(seed)
    deriv_multi = [
        i
        for i in sorted(kg.derivable_ids)
        if (not kg.facts[i][1].startswith(STAR_PROJ_PREFIX))
        and any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[i])
    ]
    deriv_vis = kg.visible_derivable_ids()
    vis_all = kg.visible_fact_ids()
    deriv_pool = deriv_multi if deriv_multi else (deriv_vis if deriv_vis else vis_all)
    base_vis = [i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)]
    base_pool = base_vis if base_vis else vis_all
    samples: list[BuyerDemandSample] = []
    n_loc = int(round(0.55 * n_samples))
    n_part = int(round(0.25 * n_samples))
    n_inf = max(1, n_samples - n_loc - n_part)

    for _ in range(n_loc):
        fid = int(rng.choice(base_pool))
        samples.append(BuyerDemandSample((fid,), float(rng.uniform(1.75, 2.35)), 1.0))
    for _ in range(n_part):
        sz = min(int(rng.integers(2, 4)), len(base_pool))
        q_ids = tuple(sorted(int(x) for x in rng.choice(base_pool, size=max(1, sz), replace=False)))
        samples.append(BuyerDemandSample(q_ids, len(q_ids) * float(rng.uniform(1.75, 2.35)), 1.0))
    for _ in range(n_inf):
        tid = int(rng.choice(deriv_pool))
        samples.append(BuyerDemandSample((tid,), float(rng.uniform(9.0, 12.5)), 1.0))
    return samples


def pairwise_concordance_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    concordant = 0.0
    valid_pairs = 0
    n = len(y_true)
    for i in range(n):
        for j in range(i + 1, n):
            diff_t = y_true[i] - y_true[j]
            if abs(diff_t) <= 1e-9:
                continue
            valid_pairs += 1
            diff_p = y_pred[i] - y_pred[j]
            if diff_t * diff_p > 0:
                concordant += 1.0
            elif abs(diff_p) <= 1e-12:
                concordant += 0.5
    return float(concordant / max(valid_pairs, 1))


def run_suite_a_convergence_and_noncollapse() -> dict:
    """Suite A: Unbiased convergence of Stage-1 BCBS estimator (Theorem 5.2) vs Exact-IPP
    and Non-Collapse Rate (Theorem 5.1) vs Naive-Forward-MC.
    """
    out_a = {"m_convergence": {}, "non_collapse_vs_K": {}}

    for ds_name, builder in [
        ("Syn-Equity", lambda: build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)[:2]),
        ("UMLS", lambda: load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:2]),
        ("Kinship", lambda: load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:2]),
    ]:
        kg, vals = builder()
        exact_ref = ExactIPPPricer(
            kg, vals, ref_samples_fallback=2048, total_ref_budget=32768, num_workers=min(4, os.cpu_count() or 4), seed=7
        )
        rng = np.random.default_rng(42)
        high_pool = np.flatnonzero(vals > 1.5).tolist()
        q_pool = high_pool if len(high_pool) >= 12 else list(range(kg.num_facts))
        eval_qs = []
        for _ in range(160):
            q_sz = int(rng.integers(2, min(6, len(q_pool) + 1)))
            eval_qs.append(rng.choice(q_pool, size=q_sz, replace=False).tolist())
        gt_prices = np.array([exact_ref.price_ids(q) for q in eval_qs], dtype=np.float64)
        v_tot = float(np.sum(vals))

        m_curve = {}
        for m in (32, 64, 128, 256, 512, 1024, 2048):
            ares, aucs, p95_abs = [], [], []
            for s in range(5):
                idx_m, _, _ = build_prism_index(kg, vals, num_samples=m, seed=300 + 19 * s + m)
                preds = np.array([idx_m.price_ids(q) for q in eval_qs], dtype=np.float64)
                nz = gt_prices > 1e-6
                ares.append(float(np.mean(np.abs(preds[nz] - gt_prices[nz]) / gt_prices[nz]) * 100.0))
                aucs.append(pairwise_concordance_auc(gt_prices, preds) * 100.0)
                p95_abs.append(float(np.percentile(np.abs(preds - gt_prices) / v_tot, 95)))
            m_curve[str(m)] = {
                "mean_are_pct": float(np.mean(ares)),
                "std_are_pct": float(np.std(ares)),
                "ranking_auc_pct": float(np.mean(aucs)),
                "std_auc_pct": float(np.std(aucs)),
                "norm_p95_abs_err": float(np.mean(p95_abs)),
            }
        out_a["m_convergence"][ds_name] = m_curve
        print(
            f"[Suite A - {ds_name}] m=256 ARE={m_curve['256']['mean_are_pct']:.2f}%+-{m_curve['256']['std_are_pct']:.2f}% | "
            f"m=2048 ARE={m_curve['2048']['mean_are_pct']:.2f}%"
        )

    for K in (2, 5, 10, 20):
        base_t = []
        derivs_t = []
        target_t = ("Hub", "reaches", "Goal")
        for r in range(K):
            p1 = (f"S_{r}", "e1", f"M_{r}")
            p2 = (f"M_{r}", "e2", "Goal")
            base_t.extend([p1, p2])
            derivs_t.append(((p1, p2), target_t))
        kg_k = HornKG(base_t, derivs_t)
        v_k = np.zeros(kg_k.num_facts, dtype=np.float64)
        v_k[kg_k.fact_to_id[target_t]] = 10.0
        _, _, diag_bcbs = build_prism_index(kg_k, v_k, num_samples=512, seed=42)
        nf = NaiveForwardCSPricer(kg_k, v_k, num_samples=512, keep_prob=0.5, seed=42)
        out_a["non_collapse_vs_K"][f"K={K}"] = {
            "prism_bcbs_non_collapse_pct": float(diag_bcbs.non_collapse_rate * 100.0),
            "naive_forward_non_collapse_pct": float(nf.non_collapse_rate * 100.0),
            "theoretical_ub_pct": float(((1.0 - 0.25) ** K) * 100.0),
        }

    return out_a


def _build_c99_unitprop_fn(kg: HornKG, unit_w: np.ndarray):
    """Build an allocation-free dirty-reset C99 Dowling-Gallier forward-closure function for apples-to-apples
    C99-vs-C99 online latency comparison against CloPrice's closure-free bitwise kernel.
    """
    import ctypes

    if _C_LIB is None:
        return None
    n_f = kg.num_facts
    n_d = kg.num_derivations
    indptr = np.zeros(n_f + 1, dtype=np.int32)
    flat_d: list[int] = []
    for u in range(n_f):
        indptr[u] = len(flat_d)
        flat_d.extend(kg.prem_to_derivs[u])
    indptr[n_f] = len(flat_d)
    prem_derivs = np.asarray(flat_d, dtype=np.int32) if flat_d else np.zeros(1, dtype=np.int32)
    deriv_heads = np.asarray(kg.deriv_heads, dtype=np.int32) if n_d > 0 else np.zeros(1, dtype=np.int32)
    init_rem = np.asarray([len(b) for b in kg.deriv_bodies], dtype=np.uint16) if n_d > 0 else np.zeros(1, dtype=np.uint16)
    in_cl = np.zeros(max(n_f, 1), dtype=np.uint8)
    rem_buf = init_rem.copy()
    touched_f = np.zeros(max(n_f, 1), dtype=np.int32)
    touched_d = np.zeros(max(n_d, 1), dtype=np.int32)
    qbuf = (ctypes.c_int32 * 256)()

    w_ptr = np.ascontiguousarray(unit_w, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    ip_ptr = indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    pd_ptr = prem_derivs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    dh_ptr = deriv_heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    ir_ptr = init_rem.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    cl_ptr = in_cl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rm_ptr = rem_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    tf_ptr = touched_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    td_ptr = touched_d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
    q_ptr = ctypes.cast(qbuf, ctypes.POINTER(ctypes.c_int32))
    c_fn = _C_LIB.prism_dg_sparse_closure_sum

    def _run_c99_up(q_ids):
        nq = min(len(q_ids), 256)
        for idx_q in range(nq):
            qbuf[idx_q] = int(q_ids[idx_q])
        return float(c_fn(w_ptr, ip_ptr, pd_ptr, dh_ptr, ir_ptr, q_ptr, nq, cl_ptr, rm_ptr, tf_ptr, td_ptr))

    return _run_c99_up


def _mem_mb_dict(pricer: PRISMBitsetPricer) -> dict:
    bd = pricer.memory_breakdown_bytes()
    return {k.replace("_bytes", "_mb"): float(v / (1024.0 * 1024.0)) for k, v in bd.items()}


def run_suite_b_million_triple_scalability() -> dict:
    """Suite B: Scale-up from 500 to >1.05M canonical triples (`Syn-ScaleFree`), Real KGs (`UMLS`, `Kinship`,
    `FB15k-237`), Million-Triple Real Deterministic Ontology KG (`PrimeKG-Det-1M`), Genuine Stage-2 Calibrated
    Conjunctions via Native C `__builtin_popcountll` Kernels, Full Memory Breakdown, and 100%-Coverage Sparse Index.
    """
    scale_results = {
        "syn_scalefree": {},
        "real_kgs": {},
        "full_catalog_sparse": {},
    }

    scales = [500, 2500, 10000, 50000, 150000, 500000, 1000000]
    for target_n in scales:
        kg, _vals, _rules, _meta = build_syn_scalefree_benchmark(
            target_triples=target_n, rule_density="medium", max_closure_iters=None, seed=42
        )
        rng = np.random.default_rng(42)
        cal_dem = _generate_realistic_demand_log(kg, n_samples=300, seed=42)
        prem_facts = [i for i in range(kg.num_facts) if kg.prem_to_derivs[i]]
        pool = prem_facts if len(prem_facts) >= 20 else list(range(kg.num_facts))
        queries = [rng.choice(pool, size=int(rng.integers(2, 8)), replace=False).tolist() for _ in range(6000)]

        t0 = time.perf_counter()
        idx_256, _, diag_256 = build_prism_index(kg, fact_values=None, demand_samples=cal_dem, num_samples=256, seed=42)
        build_256_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        idx_1024, _, _ = build_prism_index(kg, fact_values=None, demand_samples=cal_dem, num_samples=1024, seed=42)
        build_1024_s = time.perf_counter() - t0

        # Genuine Stage-2 calibrated PRISM pricers (NO synthetic dummy conjunctions!)
        st_256, st_1024 = {}, {}
        prism_256 = learn_prism(idx_256, cal_dem, kg=kg, eps_arb=4.5, mode="prism_full", splitter_rate=0.15, stats_out=st_256)
        prism_1024 = learn_prism(idx_1024, cal_dem, kg=kg, eps_arb=4.5, mode="prism_full", splitter_rate=0.15, stats_out=st_1024)

        lat_pop_256 = measure_latency_us(idx_256.price_ids, queries)
        lat_prism_256 = measure_latency_us(prism_256.price_ids, queries)
        lat_prism_1024 = measure_latency_us(prism_1024.price_ids, queries)
        unit_w = np.ones(kg.num_facts, dtype=np.float64)
        lat_unitprop = measure_latency_us(
            lambda q: float(sum(unit_w[i] for i in kg.forward_closure_ids(q))),
            queries[:600],
            warmup=20,
        )
        c99_up_fn = _build_c99_unitprop_fn(kg, unit_w)
        lat_unitprop_c99 = measure_latency_us(c99_up_fn, queries[:2000], warmup=50) if c99_up_fn is not None else None

        stored_list = sorted(kg.base_ids)
        upd_dels = [[stored_list[int(rng.integers(0, len(stored_list)))]] for _ in range(64)]

        def online_qirana_ivm(q_ids):
            q_set = set(q_ids)
            hits = 0
            for del_u in upd_dels:
                lost = exact_dred_lost_closure_ids(kg, kg.base_ids, del_u)
                if any(f in q_set for f in lost):
                    hits += 1
            return float(hits)

        lat_qirana_online = measure_latency_us(online_qirana_ivm, queries[:120], warmup=5)

        scale_results["syn_scalefree"][str(target_n)] = {
            "canonical_triples": kg.num_facts,
            "ground_derivations": kg.num_derivations,
            "build_256_sec": float(build_256_s),
            "build_1024_sec": float(build_1024_s),
            "memory_256_mb": float(prism_256.memory_bytes() / (1024 * 1024)),
            "memory_1024_mb": float(prism_1024.memory_bytes() / (1024 * 1024)),
            "memory_breakdown_256_mb": _mem_mb_dict(prism_256),
            "peak_rss_mb": float(get_peak_rss_mb()),
            "mean_cone_size": float(diag_256.mean_cone_size),
            "rollback_rate": float(diag_256.rollback_rate),
            "calibrated_conjunctions_256": int(len(prism_256.conjunctions)),
            "max_conj_order_256": int(max((len(c) for c in prism_256.conjunctions), default=1)),
            "prism_popcount_256": lat_pop_256,
            "prism_full_256": lat_prism_256,
            "prism_full_1024": lat_prism_1024,
            "online_unitprop_closure": lat_unitprop,
            "online_unitprop_c99_closure": lat_unitprop_c99,
            "online_qirana_ivm_64": lat_qirana_online,
        }
        print(
            f"[ScaleFree {kg.num_facts:,} triples] build_256={build_256_s:.3f}s, core_mem={prism_256.memory_bytes()/(1024*1024):.2f}MB, "
            f"conjs={len(prism_256.conjunctions)} (max_ord={scale_results['syn_scalefree'][str(target_n)]['max_conj_order_256']}), "
            f"PRISM-256 P50={lat_prism_256['p50_us']:.2f}us / P99={lat_prism_256['p99_us']:.2f}us ({lat_prism_256['throughput_qps']:,.0f} QPS)"
        )

    # Real KGs (`UMLS`, `Kinship`, `FB15k-237`, plus `PrimeKG-Det-1M` deterministic 1M+ real biomedical KG!)
    real_specs: list[tuple[str, object]] = [
        ("UMLS", lambda: load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)),
        ("Kinship", lambda: load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)),
        (
            "FB15k-237",
            lambda: load_real_kg_benchmark(
                "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None, include_chain3=True, include_deterministic_star4=True, seed=42
            ),
        ),
        ("PrimeKG-Det-1M", lambda: load_or_prepare_primekg_deterministic_benchmark(seed=42)),
    ]

    for r_name, loader_fn in real_specs:
        kg, _vals, _rules, meta_r = loader_fn()
        rng = np.random.default_rng(42)
        cal_dem = _generate_realistic_demand_log(kg, n_samples=300, seed=42)
        vis_ids = np.asarray(kg.visible_fact_ids(), dtype=np.int64)
        queries = [rng.choice(vis_ids, size=int(rng.integers(2, 8)), replace=False).tolist() for _ in range(5000)]

        t0 = time.perf_counter()
        idx_256, _, diag = build_prism_index(kg, fact_values=None, demand_samples=cal_dem, num_samples=256, seed=42)
        b_s = time.perf_counter() - t0

        st_r = {}
        t_s2 = time.perf_counter()
        prism_r = learn_prism(idx_256, cal_dem, kg=kg, eps_arb=4.5, mode="prism_full", splitter_rate=0.15, stats_out=st_r)
        s2_s = time.perf_counter() - t_s2

        lat_p = measure_latency_us(prism_r.price_ids, queries)
        unit_w = np.ones(kg.num_facts, dtype=np.float64)
        lat_u = measure_latency_us(lambda q: float(sum(unit_w[i] for i in kg.forward_closure_ids(q))), queries[:400], warmup=15)

        focus_ents = {
            ent
            for s in cal_dem
            for fid in s.query_ids
            for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
        }
        t_q0 = time.perf_counter()
        _qir_cl = QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=256, closure_aware=True, focus_entities=focus_ents, seed=42)
        qir_build_s = time.perf_counter() - t_q0

        scale_results["real_kgs"][r_name] = {
            "canonical_triples": kg.num_facts,
            "derived_only_triples": len(kg.derived_only_ids),
            "ground_derivations": kg.num_derivations,
            "rule_confidence_min": float(meta_r.get("rule_confidence", meta_r.get("min_confidence", 1.0))),
            "closure_ground_sec": float(meta_r.get("closure_ground_sec", 0.0)),
            "prism_build_256_sec": float(b_s),
            "prism_stage2_cal_sec": float(s2_s),
            "qirana_cl_build_256_sec": float(qir_build_s),
            "memory_256_mb": float(prism_r.memory_bytes() / (1024 * 1024)),
            "memory_breakdown_256_mb": _mem_mb_dict(prism_r),
            "peak_rss_mb": float(get_peak_rss_mb()),
            "mean_cone_size": float(diag.mean_cone_size),
            "rollback_rate": float(diag.rollback_rate),
            "calibrated_conjunctions": int(len(prism_r.conjunctions)),
            "max_conj_order": int(max((len(c) for c in prism_r.conjunctions), default=1)),
            "prism_full_256": lat_p,
            "online_unitprop_closure": lat_u,
        }
        print(
            f"[Real KG {r_name}: |C|={kg.num_facts:,}] build={b_s:.3f}s, stage2={s2_s:.3f}s, "
            f"conjs={len(prism_r.conjunctions)}, P50={lat_p['p50_us']:.2f}us / P99={lat_p['p99_us']:.2f}us"
        )

        if r_name in ("FB15k-237", "PrimeKG-Det-1M"):
            del idx_256, prism_r, _qir_cl
            gc.collect()
            t_sp0 = time.perf_counter()
            sp_idx, _, sp_meta = build_sparse_prism_index(
                kg,
                fact_values=None,
                demand_samples=cal_dem,
                num_samples=65536,
                ensure_full_catalog_coverage=True,
                seed=42,
            )
            sp_build_s = time.perf_counter() - t_sp0
            dem_sp = _generate_realistic_demand_log(kg, n_samples=500, seed=77)
            sp_cal, cal_meta = calibrate_sparse_by_component(sp_idx, dem_sp, eps_arb=3.0, mode="prism_full")
            lat_sp = measure_latency_us(sp_cal.price_ids, queries)
            # Also benchmark hot-catalog queries from `dem_sp` that directly exercise calibrated C99 CSR synergies!
            hot_queries = [list(s.query_ids) for s in dem_sp if len(s.query_ids) >= 1]
            hot_pool = (hot_queries * ((5000 // max(len(hot_queries), 1)) + 1))[:5000]
            lat_sp_hot = measure_latency_us(sp_cal.price_ids, hot_pool)
            # Audit zero-priced visible catalog facts across 2,000 random singleton queries!
            sample_sings = rng.choice(vis_ids, size=min(2000, len(vis_ids)), replace=False)
            zero_priced_cnt = int(sum(1 for fid in sample_sings if sp_cal.price_ids([int(fid)]) <= 1e-12))
            scale_results["full_catalog_sparse"][r_name] = {
                **sp_meta,
                **cal_meta,
                "sparse_build_sec": float(sp_build_s),
                "zero_priced_singletons_out_of_2000": zero_priced_cnt,
                "sparse_online_latency": lat_sp,
                "sparse_hot_synergy_latency": lat_sp_hot,
                "sparse_calibrated_mem_mb": float(sp_cal.memory_bytes() / (1024 * 1024)),
            }
            print(
                f"[{r_name} Sparse m=65,536] covered={sp_meta['covered_active_pct']:.2f}%, zero_priced={zero_priced_cnt}/2000, "
                f"mem={sp_meta['sparse_index_mb']:.2f}MB vs dense {sp_meta['equivalent_dense_bitmask_mb']:.1f}MB, "
                f"P50={lat_sp['p50_us']:.2f}us, hot_syn P50={lat_sp_hot['p50_us']:.2f}us"
            )
            del sp_idx, sp_cal
        del kg
        gc.collect()

    # Keep backwards-compatible alias for plotting scripts
    if "FB15k-237" in scale_results["full_catalog_sparse"]:
        scale_results["fb15k237_full_catalog_sparse"] = scale_results["full_catalog_sparse"]["FB15k-237"]

    return scale_results


def run_suite_c_dynamic_kg_incremental_updates() -> dict:
    """Suite C (`EXP5.1–5.4`): 5-Seed End-to-End Dynamic KG Maintenance!
    Includes INSIDE the timed window:
      1. `apply_dynamic_edge_update` (incremental two-phase cyclic DRed + semi-naive delta grounding);
      2. `update_prism_index_incremental` (cone-localized BCBS refresh, skipping zero-quota facts & EDB singletons);
      3. Warm-started Stage-2 `learn_prism(..., warm_start_pricer=...)` with `SepCut` maintenance!
    Compares directly against BOTH full `local_cone` rebuild AND fast `global` rebuild!
    """
    dyn_out = {}
    configs = [
        ("UMLS", lambda: load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:3], 256),
        ("Kinship", lambda: load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:3], 256),
        ("Syn-ScaleFree-100k", lambda: build_syn_scalefree_benchmark(target_triples=100000, rule_density="medium", max_closure_iters=None, seed=42)[:3], 512),
        (
            "FB15k-237",
            lambda: load_real_kg_benchmark(
                "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None, include_chain3=True, include_deterministic_star4=True, seed=42
            )[:3],
            256,
        ),
    ]
    if (DATA_ROOT / "primekg" / "base_triples.tsv").exists():
        configs.append(("PrimeKG-Det-1M", lambda: load_or_prepare_primekg_deterministic_benchmark(seed=42)[:3], 256))

    seeds_5 = [42, 59, 76, 93, 110]

    for ds_name, loader, m_samp in configs:
        kg, _vals, fo_rules = loader()
        cal_dem_init = _generate_realistic_demand_log(kg, n_samples=240, seed=42)
        quotas_init = estimate_demand_driven_quotas(kg, cal_dem_init)

        t_init0 = time.perf_counter()
        pricer_init, _, _ = build_prism_index(kg, quotas_init, num_samples=m_samp, seed_mode="local_cone")
        cal_init = learn_prism(pricer_init, cal_dem_init, kg=kg, eps_arb=3.5, mode="prism_full", splitter_rate=0.15)
        full_init_sec = time.perf_counter() - t_init0
        cone_cache_mb = pricer_init.memory_breakdown_bytes()["cone_cache_bytes"] / (1024.0 * 1024.0)

        base_list = [kg.facts[i] for i in sorted(kg.base_ids)]
        all_base_triples = list(base_list)
        ds_batches = {}
        batch_sizes = (5,) if ds_name == "PrimeKG-Det-1M" else (1, 5, 20, 100)

        for batch_sz in batch_sizes:
            dred_ms_l, bcbs_ms_l, s2_ms_l = [], [], []
            s1_inc_ms_l, s1_full_lc_ms_l, s1_full_gl_ms_l = [], [], []
            e2e_inc_ms_l, e2e_full_lc_ms_l, e2e_full_gl_ms_l = [], [], []
            reused_l, aff_l, deltac_l = [], [], []
            all_bit_exact = True

            for s_seed in seeds_5:
                rng_s = np.random.default_rng(s_seed + batch_sz * 101)
                del_idx = rng_s.choice(len(base_list), size=min(batch_sz, max(1, len(base_list) // 10)), replace=False)
                del_triples = [base_list[int(i)] for i in del_idx]
                del_set = set(del_triples)
                rem_base_triples = [t for t in all_base_triples if t not in del_set]

                # --- TIMED END-TO-END INCREMENTAL PIPELINE ---
                t_d0 = time.perf_counter()
                kg_new, delta_c, affected_ids = apply_dynamic_edge_update(kg, fo_rules, deleted_triples=del_triples)
                dred_s = time.perf_counter() - t_d0

                # Map calibration log & quotas to surviving facts in kg_new
                cal_new: list[BuyerDemandSample] = []
                for samp in cal_dem_init:
                    mapped = tuple(
                        kg_new.fact_to_id[kg.facts[old_fid]]
                        for old_fid in samp.query_ids
                        if kg.facts[old_fid] in kg_new.fact_to_id
                    )
                    if mapped:
                        cal_new.append(BuyerDemandSample(mapped, samp.valuation, samp.weight))
                # Preserve exact old target weights on surviving facts so Stage-1 bitmask equivalence is testable!
                quotas_new = np.ones(kg_new.num_facts, dtype=np.float64)
                for fid_n, tr_n in enumerate(kg_new.facts):
                    oid = kg.fact_to_id.get(tr_n)
                    if oid is not None:
                        quotas_new[fid_n] = quotas_init[oid]

                t_b0 = time.perf_counter()
                p_inc, inc_meta = update_prism_index_incremental(pricer_init, kg_new, quotas_new, affected_ids, num_samples=m_samp)
                bcbs_s = time.perf_counter() - t_b0

                t_w0 = time.perf_counter()
                _cal_inc = learn_prism(
                    p_inc, cal_new, kg=kg_new, eps_arb=3.5, mode="prism_full", splitter_rate=0.15, warm_start_pricer=cal_init
                )
                s2_warm_s = time.perf_counter() - t_w0

                s1_inc_s = dred_s + bcbs_s
                e2e_inc_s = s1_inc_s + s2_warm_s

                inc_masks = p_inc.masks.copy()
                n_aff = len(affected_ids)
                n_dc = len(delta_c)
                del kg_new, p_inc, _cal_inc
                gc.collect()

                # --- TIMED FULL REBUILD (`local_cone` deterministic mode) ---
                t_flc0 = time.perf_counter()
                kg_scratch = HornKG.from_first_order_rules(rem_base_triples, fo_rules, max_closure_iters=None)
                cl_scratch_s = time.perf_counter() - t_flc0
                t_blc0 = time.perf_counter()
                p_full_lc, _, _ = build_prism_index(kg_scratch, quotas_new, num_samples=m_samp, seed_mode="local_cone")
                s1_full_lc_s = cl_scratch_s + (time.perf_counter() - t_blc0)
                t_flc_s2 = time.perf_counter()
                _cal_full_lc = learn_prism(p_full_lc, cal_new, kg=kg_scratch, eps_arb=3.5, mode="prism_full", splitter_rate=0.15)
                e2e_full_lc_s = s1_full_lc_s + (time.perf_counter() - t_flc_s2)

                bit_exact = bool(np.array_equal(inc_masks, p_full_lc.masks))
                assert bit_exact, f"Incremental update mismatch on {ds_name} batch={batch_sz} seed={s_seed}!"
                all_bit_exact = all_bit_exact and bit_exact
                del p_full_lc, _cal_full_lc, inc_masks

                # --- TIMED FAST GLOBAL REBUILD (`seed_mode="global"`) ---
                t_bgl0 = time.perf_counter()
                p_full_gl, _, _ = build_prism_index(kg_scratch, quotas_new, num_samples=m_samp, seed_mode="global", seed=42)
                s1_full_gl_s = cl_scratch_s + (time.perf_counter() - t_bgl0)
                t_fgl_s2 = time.perf_counter()
                _cal_full_gl = learn_prism(p_full_gl, cal_new, kg=kg_scratch, eps_arb=3.5, mode="prism_full", splitter_rate=0.15)
                e2e_full_gl_s = s1_full_gl_s + (time.perf_counter() - t_fgl_s2)
                del kg_scratch, p_full_gl, _cal_full_gl, rem_base_triples
                gc.collect()

                dred_ms_l.append(dred_s * 1000.0)
                bcbs_ms_l.append(bcbs_s * 1000.0)
                s2_ms_l.append(s2_warm_s * 1000.0)
                s1_inc_ms_l.append(s1_inc_s * 1000.0)
                s1_full_lc_ms_l.append(s1_full_lc_s * 1000.0)
                s1_full_gl_ms_l.append(s1_full_gl_s * 1000.0)
                e2e_inc_ms_l.append(e2e_inc_s * 1000.0)
                e2e_full_lc_ms_l.append(e2e_full_lc_s * 1000.0)
                e2e_full_gl_ms_l.append(e2e_full_gl_s * 1000.0)
                reused_l.append(float(inc_meta["reused_targets"] / max(inc_meta["active_targets_total"], 1) * 100.0))
                aff_l.append(n_aff)
                deltac_l.append(n_dc)

            mean_s1_inc = float(np.mean(s1_inc_ms_l))
            mean_s1_lc = float(np.mean(s1_full_lc_ms_l))
            mean_s1_gl = float(np.mean(s1_full_gl_ms_l))
            mean_e2e_inc = float(np.mean(e2e_inc_ms_l))
            mean_e2e_lc = float(np.mean(e2e_full_lc_ms_l))
            mean_e2e_gl = float(np.mean(e2e_full_gl_ms_l))

            ds_batches[f"delta={batch_sz}"] = {
                "num_seeds": len(seeds_5),
                "delta_closure_size": float(np.mean(deltac_l)),
                "affected_targets": float(np.mean(aff_l)),
                "unaffected_reused_pct": float(np.mean(reused_l)),
                "unaffected_reused_std": float(np.std(reused_l)),
                "dred_closure_ms_mean": float(np.mean(dred_ms_l)),
                "bcbs_cone_ms_mean": float(np.mean(bcbs_ms_l)),
                "warm_stage2_ms_mean": float(np.mean(s2_ms_l)),
                "stage1_plus_dred_inc_ms_mean": mean_s1_inc,
                "stage1_plus_dred_inc_ms_std": float(np.std(s1_inc_ms_l)),
                "stage1_plus_dred_full_local_cone_ms_mean": mean_s1_lc,
                "stage1_plus_dred_full_global_ms_mean": mean_s1_gl,
                "e2e_inc_ms_mean": mean_e2e_inc,
                "e2e_inc_ms_std": float(np.std(e2e_inc_ms_l)),
                "e2e_full_local_cone_ms_mean": mean_e2e_lc,
                "e2e_full_global_ms_mean": mean_e2e_gl,
                "speedup_stage1_vs_local_cone_x": float(mean_s1_lc / max(mean_s1_inc, 1e-6)),
                "speedup_stage1_vs_global_x": float(mean_s1_gl / max(mean_s1_inc, 1e-6)),
                "speedup_e2e_vs_local_cone_x": float(mean_e2e_lc / max(mean_e2e_inc, 1e-6)),
                "speedup_e2e_vs_global_x": float(mean_e2e_gl / max(mean_e2e_inc, 1e-6)),
                # Backwards-compatible plotting aliases (using full DRed+BCBS incremental vs scratch Datalog+BCBS!)
                "incremental_sec": float(mean_s1_inc / 1000.0),
                "incremental_std_sec": float(np.std(s1_inc_ms_l) / 1000.0),
                "full_rebuild_sec": float(mean_s1_lc / 1000.0),
                "speedup_x": float(mean_s1_lc / max(mean_s1_inc, 1e-6)),
                "bit_identical_to_full_rebuild": all_bit_exact,
            }

        dyn_out[ds_name] = {
            "initial_full_build_sec": float(full_init_sec),
            "cone_cut_records_cache_mb": float(cone_cache_mb),
            "batches": ds_batches,
        }
        b5 = ds_batches["delta=5"]
        print(
            f"[Suite C Dynamic 5-Seed - {ds_name}] delta=5: DRed+BCBS inc={b5['stage1_plus_dred_inc_ms_mean']:.1f}ms "
            f"(E2E+Stage2={b5['e2e_inc_ms_mean']:.1f}ms) vs Full-LC={b5['stage1_plus_dred_full_local_cone_ms_mean']:.1f}ms "
            f"({b5['speedup_stage1_vs_local_cone_x']:.1f}x) / Full-Global={b5['stage1_plus_dred_full_global_ms_mean']:.1f}ms "
            f"({b5['speedup_stage1_vs_global_x']:.1f}x), bit_exact={b5['bit_identical_to_full_rebuild']}"
        )
        del kg, pricer_init, cal_init, base_list, all_base_triples
        gc.collect()

    return dyn_out


def run_suite_d_pipeline_and_scaling_audits() -> dict:
    """Suite D (`EXP1.4` & `EXP5`):
      1. End-to-end offline pipeline breakdown (Datalog closure + non-oracle Stage 1 BCBS + Stage 2 calibration);
      2. `BCG-Polar` anytime runtime-vs-gap curve across `10s, 30s, 60s, 120s` on `UMLS` (`m = 256`);
      3. Large calibration log scaling across `|D_cal| in {300, 1000, 5000, 10000}` (binned vs. unbinned sparse CSC);
      4. Dynamic KG pure edge insertions (`+5`) & mixed updates (`+5 ins, -5 del`) with DRed inside timed window.
    """
    out_d = {
        "offline_pipeline_breakdown": {},
        "bcg_polar_time_gap_curve": {},
        "calibration_log_scaling": {},
        "dynamic_insert_and_mixed": {},
    }

    pipeline_specs = [
        ("Syn-Equity", lambda: build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)[:4], 128),
        ("UMLS", lambda: load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:4], 256),
        ("Kinship", lambda: load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:4], 256),
        (
            "FB15k-237",
            lambda: load_real_kg_benchmark(
                "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None, include_chain3=True, include_deterministic_star4=True, seed=42
            )[:4],
            256,
        ),
        ("ScaleFree-1M", lambda: build_syn_scalefree_benchmark(target_triples=1000000, rule_density="medium", max_closure_iters=None, seed=42)[:4], 256),
    ]
    if (DATA_ROOT / "primekg" / "base_triples.tsv").exists():
        pipeline_specs.append(("PrimeKG-Det-1M", lambda: load_or_prepare_primekg_deterministic_benchmark(seed=42)[:4], 256))

    for ds_name, loader, m_samp in pipeline_specs:
        kg, _vals, fo_rules, _meta = loader()
        if "closure_ground_sec" in _meta and float(_meta["closure_ground_sec"]) > 0.0:
            closure_sec = float(_meta["closure_ground_sec"])
        else:
            base_triples = [kg.facts[i] for i in sorted(kg.base_ids)]
            t_cl0 = time.perf_counter()
            if fo_rules:
                _kg_cl = HornKG.from_first_order_rules(base_triples, fo_rules, max_closure_iters=None)
                del _kg_cl
            closure_sec = time.perf_counter() - t_cl0
            del base_triples
            gc.collect()

        cal_samples = _generate_realistic_demand_log(kg, n_samples=300, seed=42)
        t_s1 = time.perf_counter()
        idx_s1, _, _ = build_prism_index(kg, fact_values=None, demand_samples=cal_samples, num_samples=m_samp, seed=42)
        stage1_sec = time.perf_counter() - t_s1

        st_cal: dict = {}
        t_s2 = time.perf_counter()
        _ = learn_prism(idx_s1, cal_samples, kg=kg, eps_arb=3.0, revenue_weight=0.58, mode="prism_full", splitter_rate=0.15, stats_out=st_cal)
        stage2_sec = time.perf_counter() - t_s2

        out_d["offline_pipeline_breakdown"][ds_name] = {
            "canonical_triples": int(kg.num_facts),
            "ground_derivations": int(kg.num_derivations),
            "m_cuts": int(m_samp),
            "datalog_closure_sec": float(closure_sec),
            "stage1_bcbs_sec": float(stage1_sec),
            "stage2_calibration_sec": float(stage2_sec),
            "regime_used": st_cal.get("regime_used", "unknown"),
            "stop_status": st_cal.get("stop_status", "unknown"),
            "active_conjunctions": int(st_cal.get("active_columns", 0)),
            "objective": float(st_cal.get("objective", 0.0)),
            "certified_gap": float(st_cal.get("certified_gap", 0.0)),
        }
        print(
            f"[Suite D Pipeline - {ds_name}] closure={closure_sec:.3f}s, stage1={stage1_sec:.3f}s, "
            f"stage2={stage2_sec:.3f}s ({st_cal.get('regime_used')}, gap={st_cal.get('certified_gap', 0.0):.5f}, "
            f"obj={st_cal.get('objective', 0.0):.3f}, act_cols={st_cal.get('active_columns')})"
        )
        del kg, idx_s1
        gc.collect()

    # 2. High-dimensional m=256 dense overlapping query stress test: BCG-Polar Time-vs-Gap Curve (10s -> 120s)
    kg_u, _vals_u, _, meta_u = load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)
    cal_u = _generate_realistic_demand_log(kg_u, n_samples=300, seed=42)
    idx_u256, _, _ = build_prism_index(kg_u, fact_values=None, demand_samples=cal_u, num_samples=256, seed=42)
    rng_st = np.random.default_rng(77)
    dense_pool = [i for i in range(kg_u.num_facts) if int(np.sum(idx_u256.hit_vector_ids([i]))) >= 3]
    if len(dense_pool) < 40:
        dense_pool = list(range(kg_u.num_facts))
    stress_samples = [
        BuyerDemandSample(
            tuple(int(x) for x in rng_st.choice(dense_pool, size=6, replace=False)),
            float(rng_st.uniform(6.0, 16.0)),
            1.0,
        )
        for _ in range(120)
    ]

    for budget_s in (10.0, 30.0, 60.0, 120.0):
        st_b: dict = {}
        t_b0 = time.perf_counter()
        _ = learn_prism(
            idx_u256,
            stress_samples,
            kg=kg_u,
            eps_arb=3.0,
            revenue_weight=0.58,
            mode="prism_full",
            solver_regime="auto",
            lcm_max_closed=2500,
            deterministic_work_budget=False,
            time_limit=budget_s,
            stats_out=st_b,
        )
        wall_b = time.perf_counter() - t_b0
        out_d["bcg_polar_time_gap_curve"][f"{int(budget_s)}s"] = {
            "budget_sec": float(budget_s),
            "wall_sec": float(wall_b),
            "regime_triggered": st_b.get("regime_used"),
            "primal_objective": float(st_b.get("objective", 0.0)),
            "certified_rel_gap": float(st_b.get("certified_gap", 0.0)),
            "generated_columns": int(st_b.get("total_columns", 0)),
            "active_columns": int(st_b.get("active_columns", 0)),
        }
        print(f"[BCG-Polar Budget {int(budget_s)}s] {out_d['bcg_polar_time_gap_curve'][f'{int(budget_s)}s']}")
    out_d["bcg_polar_m256_stress"] = out_d["bcg_polar_time_gap_curve"]["30s"]

    # 3. Large Calibration Log Scaling (`|D_cal| in {300, 1000, 5000, 10000}`, Table-4 three-tier catalog, sparse CSC)
    # Run each `n_dem` in an isolated fresh subprocess so `peak_rss_mb` reflects ONLY UMLS + Stage-2 calibration
    # without cumulative `ru_maxrss` carryover from earlier 1.10M-triple PrimeKG-1M / ScaleFree-1M runs!
    out_d["calibration_log_scaling"]["UMLS"] = run_isolated_umls_log_scaling()

    # 4. Dynamic KG pure insertions (+5) & mixed updates (+5 ins, -5 del) with DRed inside timed window!
    for ds_name, loader, m_samp in [
        ("UMLS", lambda: load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)[:3], 256),
        ("Kinship", lambda: load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)[:3], 256),
        ("Syn-ScaleFree-100k", lambda: build_syn_scalefree_benchmark(target_triples=100000, rule_density="medium", max_closure_iters=None, seed=42)[:3], 512),
        (
            "FB15k-237",
            lambda: load_real_kg_benchmark(
                "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None, include_chain3=True, include_deterministic_star4=True, seed=42
            )[:3],
            256,
        ),
    ]:
        kg_full, _vals_full, fo_rules = loader()
        rng_d = np.random.default_rng(123)
        all_base = [kg_full.facts[i] for i in sorted(kg_full.base_ids)]
        holdout_idx = set(int(x) for x in rng_d.choice(len(all_base), size=10, replace=False))
        held_out = [all_base[i] for i in sorted(holdout_idx)]
        kept_base = [all_base[i] for i in range(len(all_base)) if i not in holdout_idx]
        kg0 = HornKG.from_first_order_rules(kept_base, fo_rules, max_closure_iters=None) if fo_rules else HornKG(kept_base, [])
        cal0 = _generate_realistic_demand_log(kg0, n_samples=200, seed=42)
        quotas0 = estimate_demand_driven_quotas(kg0, cal0)
        pricer0, _, _ = build_prism_index(kg0, quotas0, num_samples=m_samp, seed_mode="local_cone")

        modes_res = {}
        for mode_label, add_t, del_t in [
            ("insert_5", held_out[:5], []),
            ("mixed_ins5_del5", held_out[5:10], kept_base[:5]),
        ]:
            t_i0 = time.perf_counter()
            kg_u2, delta_c, aff_ids = apply_dynamic_edge_update(kg0, fo_rules, added_triples=add_t, deleted_triples=del_t)
            quotas_u2 = np.ones(kg_u2.num_facts, dtype=np.float64)
            for fid_u in range(kg_u2.num_facts):
                oid = kg0.fact_to_id.get(kg_u2.facts[fid_u])
                if oid is not None:
                    quotas_u2[fid_u] = quotas0[oid]
            p_inc, inc_meta = update_prism_index_incremental(pricer0, kg_u2, quotas_u2, aff_ids, num_samples=m_samp)
            inc_s = time.perf_counter() - t_i0

            del_set_m = set(del_t)
            target_base_m = [t for t in kept_base if t not in del_set_m] + list(add_t)
            t_f0 = time.perf_counter()
            kg_scr = HornKG.from_first_order_rules(target_base_m, fo_rules, max_closure_iters=None) if fo_rules else HornKG(target_base_m, [])
            p_full, _, _ = build_prism_index(kg_scr, quotas_u2, num_samples=m_samp, seed_mode="local_cone")
            full_s = time.perf_counter() - t_f0

            bit_eq = bool(np.array_equal(p_inc.masks, p_full.masks))
            assert bit_eq, f"Bit mismatch on {ds_name} {mode_label}!"
            modes_res[mode_label] = {
                "delta_closure_size": len(delta_c),
                "affected_targets": len(aff_ids),
                "reused_pct": float(inc_meta["reused_targets"] / max(inc_meta["active_targets_total"], 1) * 100.0),
                "incremental_ms": float(inc_s * 1000.0),
                "full_rebuild_ms": float(full_s * 1000.0),
                "speedup_x": float(full_s / max(inc_s, 1e-6)),
                "bit_identical": bit_eq,
            }
            print(
                f"[Suite D {ds_name} - {mode_label}] DRed+BCBS speedup={modes_res[mode_label]['speedup_x']:.2f}x, "
                f"reused={modes_res[mode_label]['reused_pct']:.1f}%, bit_eq={bit_eq}"
            )
        out_d["dynamic_insert_and_mixed"][ds_name] = modes_res

    return out_d


def _single_umls_log_scale_worker(n_dem: int) -> dict:
    kg_sc, _vals_u, _, meta_u = load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)
    tids_sc = meta_u["amplified_target_ids"]
    big_dem, _, _, _, mean_d_sc, _ = generate_three_tier_market_cohorts(
        kg_sc, tids_sc, n_train=n_dem, n_test=10, seed=500 + n_dem
    )
    binned_rows = len(aggregate_demand_samples(big_dem, bin_width=0.05))
    eps_sc = 0.80 * mean_d_sc
    idx_sc, _, _ = build_prism_index(kg_sc, fact_values=None, demand_samples=big_dem, num_samples=192, seed=42)

    st_bin, st_raw = {}, {}
    t_bin0 = time.perf_counter()
    _ = learn_prism(
        idx_sc, big_dem, kg=kg_sc, eps_arb=eps_sc, mode="prism_full",
        aggregate_bins=True, bin_width=0.05, deterministic_work_budget=True, node_limit=DEFAULT_MILP_NODE_LIMIT, time_limit=30.0, stats_out=st_bin
    )
    sec_bin = time.perf_counter() - t_bin0

    t_raw0 = time.perf_counter()
    _ = learn_prism(
        idx_sc, big_dem, kg=kg_sc, eps_arb=eps_sc, mode="prism_full",
        aggregate_bins=False, deterministic_work_budget=True, node_limit=DEFAULT_MILP_NODE_LIMIT, time_limit=30.0, stats_out=st_raw
    )
    sec_raw = time.perf_counter() - t_raw0

    return {
        "raw_queries": int(n_dem),
        "binned_rows": int(binned_rows),
        "binned_005_sec": float(sec_bin),
        "binned_objective": float(st_bin.get("objective", 0.0)),
        "binned_certified_gap": float(st_bin.get("certified_gap", 0.0)),
        "binned_stop_status": st_bin.get("stop_status", "unknown"),
        "unbinned_exact_sec": float(sec_raw),
        "unbinned_objective": float(st_raw.get("objective", 0.0)),
        "unbinned_certified_gap": float(st_raw.get("certified_gap", 0.0)),
        "unbinned_stop_status": st_raw.get("stop_status", "unknown"),
        "peak_rss_mb": float(get_peak_rss_mb()),
    }


def run_isolated_umls_log_scaling(scales=(300, 1000, 5000, 10000), parallel_subprocs: bool = False) -> dict:
    import subprocess
    sc_res = {}
    script_path = str(Path(__file__).resolve())
    if parallel_subprocs:
        procs = {
            n_dem: subprocess.Popen(
                [sys.executable, script_path, "--single-log-scale-worker", str(int(n_dem))],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for n_dem in scales
        }
        outputs = {n_dem: p.communicate() for n_dem, p in procs.items()}
        for n_dem, p in procs.items():
            if p.returncode != 0:
                raise RuntimeError(f"Subprocess failed for n_dem={n_dem}: {outputs[n_dem][1]}")
    else:
        outputs = {}
        for n_dem in scales:
            proc = subprocess.run(
                [sys.executable, script_path, "--single-log-scale-worker", str(int(n_dem))],
                capture_output=True,
                text=True,
                check=True,
            )
            outputs[n_dem] = (proc.stdout, proc.stderr)

    marker = "__LOG_SCALE_JSON__:"
    for n_dem in scales:
        out_txt, err_txt = outputs[n_dem]
        parsed = None
        for line in out_txt.splitlines():
            if line.startswith(marker):
                parsed = json.loads(line[len(marker):])
        if parsed is None:
            raise RuntimeError(f"Missing log-scale JSON output for n_dem={n_dem}: {out_txt}\n{err_txt}")
        sc_res[str(n_dem)] = parsed
        print(
            f"[Isolated |D_cal|={n_dem} (bin={parsed['binned_rows']}) Scaling] "
            f"binned={parsed['binned_005_sec']:.3f}s (obj={parsed['binned_objective']:.4f}, gap={parsed['binned_certified_gap']:.4f}), "
            f"unbinned_csc={parsed['unbinned_exact_sec']:.3f}s (obj={parsed['unbinned_objective']:.4f}, gap={parsed['unbinned_certified_gap']:.4f}), "
            f"isolated_rss={parsed['peak_rss_mb']:.1f}MiB",
            flush=True,
        )
    return sc_res


def main() -> None:
    if "--single-log-scale-worker" in sys.argv:
        idx_w = sys.argv.index("--single-log-scale-worker")
        n_q = int(sys.argv[idx_w + 1])
        res_one = _single_umls_log_scale_worker(n_q)
        print("__LOG_SCALE_JSON__:" + json.dumps(res_one))
        return
    t0 = time.perf_counter()
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp4_systems_and_updates.json"

    if "--log-scaling-only" in sys.argv and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        scales_arg = (300,) if "--probe" in sys.argv else (300, 1000, 5000, 10000)
        sc_umls = run_isolated_umls_log_scaling(scales=scales_arg, parallel_subprocs=True)
        if "--probe" in sys.argv:
            print(f"[PROBE] Isolated UMLS log scaling RSS check passed: {sc_umls}")
            return
        cur_umls = existing.setdefault("suite_d_pipeline_and_mixed_updates", {}).setdefault("calibration_log_scaling", {}).setdefault("UMLS", {})
        for k_sc, v_sc in sc_umls.items():
            if k_sc in cur_umls and isinstance(cur_umls[k_sc], dict):
                cur_umls[k_sc]["peak_rss_mb"] = float(v_sc["peak_rss_mb"])
            else:
                cur_umls[k_sc] = v_sc
        ds_meta_ls = {
            k: (int(v["canonical_triples"]), int(v["ground_derivations"]))
            for k, v in existing.get("suite_b_scalability", {}).get("real_kgs", {}).items()
            if isinstance(v, dict) and "canonical_triples" in v
        }
        existing["lineage"] = build_run_lineage(ds_meta_ls)
        out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Updated isolated UMLS peak_rss_mb in {out_path}")
        return

    if "--suite-d-only" in sys.argv and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing["suite_d_pipeline_and_mixed_updates"] = run_suite_d_pipeline_and_scaling_audits()
        out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Merged Suite D into {out_path}")
        return

    only_suite = None
    for idx_arg, arg in enumerate(sys.argv):
        if arg == "--only" and idx_arg + 1 < len(sys.argv):
            only_suite = sys.argv[idx_arg + 1]

    resume = ("--resume" in sys.argv) or (only_suite is not None)
    if resume and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results.setdefault("hardware", {})
        results["hardware"].update(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "native_c_popcount_kernels": bool(HAS_NATIVE_C_KERNELS),
            }
        )
    else:
        results = {
            "hardware": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "cpu_count": os.cpu_count(),
                "native_c_popcount_kernels": bool(HAS_NATIVE_C_KERNELS),
                "peak_rss_mb": float(get_peak_rss_mb()),
            },
        }

    if (only_suite in (None, "suite_a")) and ("suite_a_convergence" not in results or only_suite == "suite_a"):
        check_memory_soft_fuse(48.0, "exp4:suite_a")
        results["suite_a_convergence"] = run_suite_a_convergence_and_noncollapse()
        results["hardware"]["peak_rss_mb"] = max(float(results["hardware"].get("peak_rss_mb", 0.0)), float(get_peak_rss_mb()))
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if (only_suite in (None, "suite_b")) and ("suite_b_scalability" not in results or only_suite == "suite_b"):
        check_memory_soft_fuse(48.0, "exp4:suite_b")
        results["suite_b_scalability"] = run_suite_b_million_triple_scalability()
        results["hardware"]["peak_rss_mb"] = max(float(results["hardware"].get("peak_rss_mb", 0.0)), float(get_peak_rss_mb()))
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if (only_suite in (None, "suite_c")) and ("suite_c_dynamic_updates" not in results or only_suite == "suite_c"):
        check_memory_soft_fuse(48.0, "exp4:suite_c")
        results["suite_c_dynamic_updates"] = run_suite_c_dynamic_kg_incremental_updates()
        results["hardware"]["peak_rss_mb"] = max(float(results["hardware"].get("peak_rss_mb", 0.0)), float(get_peak_rss_mb()))
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if (only_suite in (None, "suite_d")) and ("suite_d_pipeline_and_mixed_updates" not in results or only_suite == "suite_d"):
        check_memory_soft_fuse(48.0, "exp4:suite_d")
        results["suite_d_pipeline_and_mixed_updates"] = run_suite_d_pipeline_and_scaling_audits()
        results["hardware"]["peak_rss_mb"] = max(float(results["hardware"].get("peak_rss_mb", 0.0)), float(get_peak_rss_mb()))

    results["total_elapsed_sec"] = float(results.get("total_elapsed_sec", 0.0)) + float(time.perf_counter() - t0)
    ds_meta = {
        k: (int(v["canonical_triples"]), int(v["ground_derivations"]))
        for k, v in results.get("suite_b_scalability", {}).get("real_kgs", {}).items()
        if isinstance(v, dict) and "canonical_triples" in v
    }
    results["lineage"] = build_run_lineage(ds_meta)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Experiment 4 results ({only_suite or 'all'}) to {out_path}")


if __name__ == "__main__":
    main()
