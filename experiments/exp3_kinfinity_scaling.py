#!/usr/bin/env python3
"""
Experiment 3 (§7.5): Exact / Certified-Gap Galois Certification up to 2^14 = 16,384 Columns &
Unbounded Rule-Premise Width Scaling across k in {3, 5, 10, 20, 50, 100}.

Evaluates:
  - Suite A: Exact certification of `PRISM` Regime I (`LCM` Galois Quotient) and Regime II
             (`BCG-Polar` Universal Polar Cut Column Generation) against Brute-Force 2^m MILP across
             m in {10, 12, 14} (1,013, 4,083, and 16,369 higher-order columns, 5 seeds each).
  - Suite B: Asymptotic rule-premise width scaling across k in {3, 5, 10, 20, 50, 100} (5 seeds each),
             validating Theorem 4.4 (fixed-order `PRISM-2` collapse to 0 premium as k -> inf),
             Theorem 5.1 (Coupon-Collector barrier of `PRISM w/o SepCut` vs. `SepCut`),
             Proposition 6.2 (`PRISM w/o EB Prior` vs. strict `Z_edb_anchor` vs. `+ Soft Partial Guard`),
             and equalized-prior `Dual-IRLS-Cap*` / `ProxySPEX-Cap*` / `ARIA-Cl*`.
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
    QIRANAPricer,
    learn_cdkt_xos,
    learn_dual_irls_mobius,
    learn_proxyspex_mobius,
)
from code.horn_engine import HornKG
from code.prism_index import BuyerDemandSample, PRISMBitsetPricer, build_prism_index, check_memory_soft_fuse
from code.prism_solver import evaluate_market_metrics, learn_prism
from code.redteam import audit_target_split_attack
from experiments.datasets import build_run_lineage


def run_zero_gap_certification_audit() -> dict:
    """Compare Brute-Force 2^m MILP vs. Regime I (`LCM`) vs. Regime II (`BCG-Polar`) across m in {10, 12, 14}."""
    audit_out = {}
    for m in (10, 12, 14):
        full_col_cnt = (1 << m) - m - 1
        runs_m = []
        for s_idx in range(5):
            seed = 700 + 31 * m + s_idx
            rng = np.random.default_rng(seed)
            n_facts = 22
            masks = np.zeros((n_facts, 1), dtype=np.uint64)
            for fid in range(n_facts):
                card = int(rng.integers(2, min(7, m)))
                chosen = rng.choice(m, size=card, replace=False)
                for c in chosen:
                    masks[fid, 0] |= np.uint64(1) << np.uint64(int(c))
            f2id = {("e", "r", str(i)): i for i in range(n_facts)}
            base_p = PRISMBitsetPricer(f2id, masks, np.ones(m, dtype=np.float64))

            dem = []
            for _ in range(18):
                q_sz = int(rng.integers(1, 4))
                q_ids = tuple(sorted(rng.choice(n_facts, size=q_sz, replace=False).tolist()))
                v_q = float(rng.uniform(4.0, 22.0))
                dem.append(BuyerDemandSample(q_ids, v_q, 1.0))

            eps = 4.0
            st_bf, st_lcm, st_bcg = {}, {}, {}
            learn_prism(
                base_p, dem, eps_arb=eps, mode="prism_no_eb", enable_sepcut=False,
                solver_regime="brute_force_2m", exact_zero_gap=True, time_limit=30.0, stats_out=st_bf,
            )
            learn_prism(
                base_p, dem, eps_arb=eps, mode="prism_no_eb", enable_sepcut=False,
                solver_regime="lcm_direct", exact_zero_gap=True, time_limit=15.0, stats_out=st_lcm,
            )
            learn_prism(
                base_p, dem, eps_arb=eps, mode="prism_no_eb", enable_sepcut=False,
                solver_regime="bcg_polar", exact_zero_gap=True, time_limit=15.0, stats_out=st_bcg,
            )
            runs_m.append(
                {
                    "seed": seed,
                    "bf_obj": st_bf["objective"],
                    "lcm_obj": st_lcm["objective"],
                    "bcg_obj": st_bcg["objective"],
                    "abs_diff_lcm": abs(st_bf["objective"] - st_lcm["objective"]),
                    "abs_diff_bcg": abs(st_bf["objective"] - st_bcg["objective"]),
                    "bf_cols": st_bf["total_columns"],
                    "lcm_cols": st_lcm["total_columns"],
                    "bcg_cols": st_bcg["total_columns"],
                    "bf_sec": st_bf["total_sec"],
                    "lcm_sec": st_lcm["total_sec"],
                    "bcg_sec": st_bcg["total_sec"],
                    "bcg_certified_gap": st_bcg["certified_gap"],
                }
            )

        audit_out[f"m={m}"] = {
            "full_2m_columns": full_col_cnt,
            "max_abs_obj_diff_lcm": float(max(r["abs_diff_lcm"] for r in runs_m)),
            "max_abs_obj_diff_bcg": float(max(r["abs_diff_bcg"] for r in runs_m)),
            "mean_lcm_cols": float(np.mean([r["lcm_cols"] for r in runs_m])),
            "mean_bcg_cols": float(np.mean([r["bcg_cols"] for r in runs_m])),
            "bcg_compression_ratio": float(full_col_cnt / max(np.mean([r["bcg_cols"] for r in runs_m]), 1.0)),
            "mean_bf_sec": float(np.mean([r["bf_sec"] for r in runs_m])),
            "mean_lcm_sec": float(np.mean([r["lcm_sec"] for r in runs_m])),
            "mean_bcg_sec": float(np.mean([r["bcg_sec"] for r in runs_m])),
            "runs": runs_m,
        }
        print(
            f"[Zero-Gap m={m} ({full_col_cnt} cols)] max_diff_LCM={audit_out[f'm={m}']['max_abs_obj_diff_lcm']:.2e}, "
            f"max_diff_BCG={audit_out[f'm={m}']['max_abs_obj_diff_bcg']:.2e}, "
            f"BCG cols={audit_out[f'm={m}']['mean_bcg_cols']:.1f} ({audit_out[f'm={m}']['bcg_compression_ratio']:.1f}x compression)"
        )
    return audit_out


def build_k_premise_benchmark(k: int, num_groups: int = 3, seed: int = 42):
    """Build a multi-group k-premise deductive KG with G_g: e_{g,0} ^ ... ^ e_{g,k-1} => f*_g
    plus cross-group decoy facts and shortcut-materialized G' for PID testing.
    """
    rng = np.random.default_rng(seed)
    base_triples = []
    derivs = []
    group_info = []

    for g in range(num_groups):
        prems = [(f"G{g}_P{i}", "premise_of", f"Hub_{g}") for i in range(k)]
        target = (f"Hub_{g}", "entails_conclusion", f"Target_{g}")
        base_triples.extend(prems)
        derivs.append((tuple(prems), target))
        group_info.append((prems, target))

    # Add independent background EDB triples
    for b_i in range(20):
        base_triples.append((f"Noise_{b_i}", "aux_rel", f"Node_{b_i}"))

    kg = HornKG(base_triples, derivs)
    # Shortcut-materialized G' adding all derived targets into stored base
    mat_triples = list(base_triples) + [t for _, t in group_info]
    kg_mat = HornKG(mat_triples, derivs)
    assert kg.facts == kg_mat.facts

    vals = np.ones(kg.num_facts, dtype=np.float64)
    target_ids = []
    group_prem_ids = []
    for prems, target in group_info:
        tid = kg.fact_to_id[target]
        vals[tid] = float(k) + 12.0
        target_ids.append(tid)
        group_prem_ids.append([kg.fact_to_id[p] for p in prems])

    # Generate realistic 3-tier calibration & held-out evaluation cohorts:
    # Calibration has finite sample budget n_train=220 (so for k=50, 100, >50% of individual premises are UNOBSERVED standalone!)
    def gen_cohort(n_total: int, rng_c: np.random.Generator):
        samples, tiers = [], []
        for _ in range(n_total):
            u = rng_c.random()
            g_idx = int(rng_c.integers(0, num_groups))
            p_ids = group_prem_ids[g_idx]
            tid = target_ids[g_idx]
            v0 = float(rng_c.uniform(0.92, 1.08))
            if u < 0.40:
                # Tier 1: standalone premise buyer
                pick_p = int(rng_c.choice(p_ids))
                samples.append(BuyerDemandSample((pick_p,), v0, 1.0))
                tiers.append("local")
            elif u < 0.72:
                # Tier 2: (k-1)-premise partial bundle buyer (missing 1 random premise -> does NOT entail target!)
                drop = int(rng_c.integers(0, k))
                sub = tuple(p_ids[i] for i in range(k) if i != drop)
                samples.append(BuyerDemandSample(sub, float(k - 1) * v0, 1.0))
                tiers.append("partial")
            else:
                # Tier 3: amplified target conclusion buyer (Delta_inf ~ [10, 14] > eps = 8.0!)
                delta = float(rng_c.uniform(10.0, 14.0))
                samples.append(BuyerDemandSample((tid,), float(k) * 1.0 + delta, 1.0))
                tiers.append("inference")
        return samples, tiers

    tr_s, tr_t = gen_cohort(220, rng)
    te_s, te_t = gen_cohort(500, rng)
    return kg, kg_mat, vals, target_ids, group_prem_ids, tr_s, te_s, te_t


def _eval_k_seed_worker(args):
    k, seed = args
    eps_arb = 8.0
    m_base = 128
    kg, kg_mat, _vals, target_ids, group_prem_ids, tr_s, te_s, te_t = build_k_premise_benchmark(k, num_groups=3, seed=seed)

    base_idx_g, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=m_base, seed=None)
    base_idx_m, _, _ = build_prism_index(kg_mat, fact_values=None, demand_samples=tr_s, num_samples=m_base, seed=None)

    def eval_one(pricer_g, pricer_m):
        split_cache = {}
        leaks = []
        for g_idx, tid in enumerate(target_ids):
            p_dir = float(pricer_g.price_ids([tid]))
            p_ids = group_prem_ids[g_idx]
            sing_sum = sum(float(pricer_g.price_ids([p])) for p in p_ids)
            best_sc = sing_sum
            for drop_r in range(min(k, 16)):
                sub_km1 = [p_ids[i] for i in range(k) if i != drop_r]
                c_two = float(pricer_g.price_ids(sub_km1)) + float(pricer_g.price_ids([p_ids[drop_r]]))
                if c_two < best_sc:
                    best_sc = c_two
            if k <= 25:
                atk = audit_target_split_attack(kg, tid, pricer_g, use_milp=True, num_bundles=2)
                best_sc = min(best_sc, atk.best_split_cost)
            split_cache[(tid,)] = best_sc
            leaks.append(max(0.0, p_dir - best_sc))

        def split_fn(q_tup, p_dir):
            if q_tup in split_cache:
                return split_cache[q_tup]
            return p_dir

        mkt = evaluate_market_metrics(
            pricer_g.price_ids, te_s, eval_tiers=te_t, split_cost_fn=split_fn, strategic_mix=0.50, sybil_friction_eps=eps_arb
        )

        pids = []
        for tid in target_ids:
            p0 = float(pricer_g.price_ids([tid]))
            p1 = float(pricer_m.price_ids([tid]))
            if max(p0, p1) > 1e-8:
                pids.append(min(5.0, abs(p1 - p0) / max(p0, 1e-3)))

        q_bench = [s.query_ids for s in te_s[:400]]
        for qb in q_bench[:30]:
            pricer_g.price_ids(qb)
        lats = np.empty(len(q_bench), dtype=np.float64)
        for i_q, qb in enumerate(q_bench):
            t_ns = time.perf_counter_ns()
            pricer_g.price_ids(qb)
            lats[i_q] = (time.perf_counter_ns() - t_ns) / 1000.0

        return {
            **mkt,
            "max_leak": float(max(leaks)),
            "mean_pid_pct": float(np.mean(pids) * 100.0) if pids else 0.0,
            "p50_latency_us": float(np.percentile(lats, 50)),
            "p95_latency_us": float(np.percentile(lats, 95)),
            "p99_latency_us": float(np.percentile(lats, 99)),
            "mean_premium_extracted": float(np.mean([float(pricer_g.price_ids([t])) - float(k) for t in target_ids])),
        }

    check_memory_soft_fuse(48.0, f"exp3:k={k}:seed={seed}")
    rev_w = 0.58
    rho_cal = 0.15
    focus_ents = {
        ent
        for s in tr_s
        for fid in s.query_ids
        for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
    }
    methods = {}
    # 1. QIRANA-Cl (equalized revenue_weight & splitter_rate)
    q_g = QIRANAPricer(kg, fact_values=None, stored_ids=kg.base_ids, support_size=m_base, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    q_m = QIRANAPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, support_size=m_base, closure_aware=True, focus_entities=focus_ents, seed=seed).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    methods["QIRANA-Cl [Minimal Baseline Extension]"] = eval_one(q_g, q_m)

    # 2. ARIA-Cl (ICDE 2025 + closure, equalized revenue_weight & splitter_rate)
    ar_g = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    ar_m = ARIAPricer(kg_mat, fact_values=None, stored_ids=kg_mat.base_ids, closure_aware=True).calibrate_demand(tr_s, revenue_weight=rev_w, splitter_rate=rho_cal)
    methods["ARIA-Cl [Minimal Baseline Extension]"] = eval_one(ar_g, ar_m)

    # 3. CDKT-XOS (PVLDB 2019 threshold-swept LPIP + CIP + Layering + UBP, with equalized EDB Empirical-Bayes prior!)
    xos_g = learn_cdkt_xos(base_idx_g, tr_s, kg=kg, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    xos_m = learn_cdkt_xos(base_idx_m, tr_s, kg=kg_mat, revenue_weight=rev_w, enable_edb_prior=True, splitter_rate=rho_cal)
    methods["CDKT-XOS [Minimal Baseline Extension]"] = eval_one(xos_g, xos_m)

    # 4. Dual-IRLS-Cap (with equalized EDB Empirical-Bayes prior!)
    irls_g = learn_dual_irls_mobius(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, splitter_rate=rho_cal, enable_edb_prior=True)
    irls_m = learn_dual_irls_mobius(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, splitter_rate=rho_cal, enable_edb_prior=True)
    methods["Dual-IRLS-Cap [Minimal Baseline Extension]"] = eval_one(irls_g, irls_m)

    # 5. ProxySPEX-Cap (with equalized EDB Empirical-Bayes prior!)
    spex_g = learn_proxyspex_mobius(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, splitter_rate=rho_cal, enable_edb_prior=True, seed=seed)
    spex_m = learn_proxyspex_mobius(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, splitter_rate=rho_cal, enable_edb_prior=True, seed=seed)
    methods["ProxySPEX-Cap [Minimal Baseline Extension]"] = eval_one(spex_g, spex_m)

    # 6. PRISM-1 (eps = 0)
    p1_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    p1_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=0.0, revenue_weight=rev_w, mode="prism_1_eps0", splitter_rate=rho_cal)
    methods["PRISM-1"] = eval_one(p1_g, p1_m)

    # 7. PRISM-2 (pairwise order-2 truncation)
    p2_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_2", splitter_rate=rho_cal)
    p2_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, mode="prism_2", splitter_rate=rho_cal)
    methods["PRISM-2"] = eval_one(p2_g, p2_m)

    # 8. PRISM w/o SepCut (demonstrating Coupon-Collector barrier at large k!)
    p_nosep_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_sepcut=False, splitter_rate=rho_cal)
    p_nosep_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_sepcut=False, splitter_rate=rho_cal)
    methods["PRISM (w/o SepCut)"] = eval_one(p_nosep_g, p_nosep_m)

    # 9. PRISM w/o EB Prior (pure demand log, no Z_edb_anchor, no partial guard)
    p_noeb_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, mode="prism_no_eb", enable_edb_prior=False, enable_partial_guard=False, splitter_rate=rho_cal, revenue_weight=rev_w)
    p_noeb_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, mode="prism_no_eb", enable_edb_prior=False, enable_partial_guard=False, splitter_rate=rho_cal, revenue_weight=rev_w)
    methods["PRISM (w/o EB Prior)"] = eval_one(p_noeb_g, p_noeb_m)

    # 10. PRISM (Strict Theorem 6.1: Z_edb_anchor ON, Z_part_zero_syn / partial_guard OFF!)
    pf_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, enable_partial_guard=False, splitter_rate=rho_cal)
    pf_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, enable_partial_guard=False, splitter_rate=rho_cal)
    methods["PRISM"] = eval_one(pf_g, pf_m)

    # 11. PRISM (+ Soft Partial Guard — decoupled ablation)
    pg_g = learn_prism(base_idx_g, tr_s, kg=kg, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, enable_partial_guard=True, splitter_rate=rho_cal)
    pg_m = learn_prism(base_idx_m, tr_s, kg=kg_mat, eps_arb=eps_arb, revenue_weight=rev_w, mode="prism_full", enable_edb_prior=True, enable_partial_guard=True, splitter_rate=rho_cal)
    methods["PRISM (+ Soft Partial Guard)"] = eval_one(pg_g, pg_m)

    return {"k": k, "seed": seed, "methods": methods}


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_path = out_dir / "exp3_kinfinity_scaling.json"
    only_suite = None
    for idx_a, arg in enumerate(sys.argv):
        if arg == "--only" and idx_a + 1 < len(sys.argv):
            only_suite = sys.argv[idx_a + 1]

    out_data = json.loads(out_path.read_text(encoding="utf-8")) if (only_suite is not None and out_path.exists()) else {}

    # Suite B FIRST (before any main-process HiGHS threads are spawned so fork is 100% clean!): k in {3, 5, 10, 20, 50, 100}
    if only_suite in (None, "suite_b"):
        check_memory_soft_fuse(48.0, "exp3:suite_b:before")
        k_list = [3, 5, 10, 20, 50, 100]
        seeds = [202 + 17 * i for i in range(5)]
        tasks = [(k, s) for k in k_list for s in seeds]
        default_w = min(15, os.cpu_count() or 4)
        n_workers = max(1, min(int(os.environ.get("PRISM_WORKERS", str(default_w))), 24, os.cpu_count() or 4))
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            raw_runs = list(ex.map(_eval_k_seed_worker, tasks))

        k_scaling = {}
        for k in k_list:
            sub = [r for r in raw_runs if r["k"] == k]
            m_names = list(sub[0]["methods"].keys())
            met_names = list(sub[0]["methods"][m_names[0]].keys())
            agg_k = {}
            for mn in m_names:
                agg_k[mn] = {}
                for mk in met_names:
                    arr = np.array([r["methods"][mn][mk] for r in sub], dtype=np.float64)
                    agg_k[mn][f"{mk}_mean"] = float(np.mean(arr))
                    agg_k[mn][f"{mk}_std"] = float(np.std(arr))
                    agg_k[mn][f"{mk}_max"] = float(np.max(arr))
            k_scaling[f"k={k}"] = agg_k
            p_f = agg_k["PRISM"]
            p_2 = agg_k["PRISM-2"]
            print(
                f"[k={k:3d}] PRISM MixRev={p_f['mixed_50_revenue_mean']:.2f}, DWL={p_f['dwl_rate_pct_mean']:.1f}%, "
                f"PartLoss={p_f['partial_loss_pct_mean']:.1f}%, P50={p_f['p50_latency_us_mean']:.1f}us | "
                f"PRISM-2 MixRev={p_2['mixed_50_revenue_mean']:.2f}, DWL={p_2['dwl_rate_pct_mean']:.1f}%"
            )
        out_data["k_width_scaling"] = k_scaling
        out_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
        del raw_runs
        gc.collect()

    # Suite A: Zero-Gap Audit up to 2^14 = 16,384 columns (run in main process after ProcessPoolExecutor finishes)
    if only_suite in (None, "suite_a"):
        check_memory_soft_fuse(48.0, "exp3:suite_a:before")
        out_data["zero_gap_certification"] = run_zero_gap_certification_audit()

    out_data["total_elapsed_sec"] = float(out_data.get("total_elapsed_sec", 0.0)) + float(time.perf_counter() - t0)
    out_data["lineage"] = build_run_lineage()
    out_path.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Experiment 3 results ({only_suite or 'all'}) to {out_path}")


if __name__ == "__main__":
    main()
