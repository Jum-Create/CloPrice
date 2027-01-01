#!/usr/bin/env python3
"""
Experiment 9 (Variant A+): End-to-End Pipeline, Isolated True Peak RSS, Cold-vs-Warm,
Fine-Grained CQ & Bundle Latency Breakdown, and Read-Only Concurrency Audit.

Benchmarking protocol:
  - Reads Linux cgroup v2 CPU/memory quotas dynamically and checks low-load preconditions
    before microsecond timing; enforces the 0.75 * M_quota physical-memory soft fuse.
  - Spawns FRESH ISOLATED Python subprocesses (`subprocess.run`) for every dataset's offline
    pipeline RSS measurement (`ru_maxrss` + `/proc/self/status` `VmHWM` + stage-by-stage `VmRSS`)
    and every controlled cold-start pass, guaranteeing ZERO cross-dataset memory or cache carryover.
  - Uses exact SSOT dataset loaders (`experiments/datasets.py`), exact `exp2` CQ generators,
    and exact `exp4` Dense (`m=256`) / Sparse-CSR (`m_base=65536`, full-catalog coverage) configs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.horn_engine import ConjunctiveQuery, FirstOrderHornRule, HornKG, STAR_PROJ_PREFIX, mine_closed_horn_rules
from code.prism_index import (
    HAS_NATIVE_C_KERNELS,
    BuyerDemandSample,
    PRISMBitsetPricer,
    SparseCutListPricer,
    augment_canonical_separating_cuts,
    build_prism_index,
    build_sparse_prism_index,
    check_memory_soft_fuse,
    evaluate_acyclic_bgp_cut_masks_yannakakis,
    get_peak_rss_mb,
)
from code.prism_solver import (
    aggregate_demand_samples,
    calibrate_sparse_by_component,
    compute_soft_partial_guard_samples,
    learn_prism,
)
from experiments.datasets import (
    DATA_ROOT,
    _build_deterministic_star4_rules,
    _primekg_deterministic_rules,
    build_run_lineage,
    load_real_kg_benchmark,
    prepare_primekg_tsv,
    read_tsv_triples,
)
from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts
from experiments.exp4_systems_and_updates import _generate_realistic_demand_log


# =============================================================================
# 1. Cgroup v2 Quota, Hardware Telemetry & Exact Process RSS Utilities
# =============================================================================

def read_cgroup_v2_and_hardware() -> Dict[str, Any]:
    """Read live Linux cgroup v2 CPU/RAM quotas and 1s CPU utilization (never trusting host `nproc`/`free`)."""
    info: Dict[str, Any] = {
        "os": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "has_native_c_kernels": bool(HAS_NATIVE_C_KERNELS),
        "host_logical_cpus": int(os.cpu_count() or 1),
        "cpu_model": platform.processor() or "unknown",
        "cgroup_v2_detected": False,
        "cpu_quota_cores": float(os.cpu_count() or 1),
        "cpu_used_1s_cores": 0.0,
        "cpu_avail_cores": max(1, int(os.cpu_count() or 1)),
        "memory_quota_gib": 64.0,
        "memory_used_gib": 0.0,
        "memory_soft_fuse_gib": 48.0,
    }
    try:
        import scipy
        info["scipy_version"] = scipy.__version__
    except Exception:
        info["scipy_version"] = "unavailable"
    try:
        import duckdb
        info["duckdb_version"] = duckdb.__version__
    except Exception:
        info["duckdb_version"] = "unavailable"

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break

    cpu_max_p = Path("/sys/fs/cgroup/cpu.max")
    cpu_stat_p = Path("/sys/fs/cgroup/cpu.stat")
    mem_max_p = Path("/sys/fs/cgroup/memory.max")
    mem_cur_p = Path("/sys/fs/cgroup/memory.current")

    if cpu_max_p.exists() and mem_max_p.exists():
        info["cgroup_v2_detected"] = True
        try:
            parts = cpu_max_p.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
                info["cpu_quota_cores"] = float(int(parts[0]) / int(parts[1]))
        except Exception:
            pass
        try:
            def _read_usage_usec() -> int:
                for ln in cpu_stat_p.read_text(encoding="utf-8").splitlines():
                    if ln.startswith("usage_usec"):
                        return int(ln.split()[1])
                return 0

            if cpu_stat_p.exists():
                u1 = _read_usage_usec()
                time.sleep(1.0)
                u2 = _read_usage_usec()
                info["cpu_used_1s_cores"] = float(max(0.0, (u2 - u1) / 1_000_000.0))
        except Exception:
            pass
        try:
            raw_mm = mem_max_p.read_text(encoding="utf-8").strip()
            if raw_mm.isdigit():
                m_gib = float(int(raw_mm) / (1024.0 ** 3))
                info["memory_quota_gib"] = m_gib
                info["memory_soft_fuse_gib"] = 0.75 * m_gib
        except Exception:
            pass
        try:
            raw_mc = mem_cur_p.read_text(encoding="utf-8").strip()
            if raw_mc.isdigit():
                info["memory_used_gib"] = float(int(raw_mc) / (1024.0 ** 3))
        except Exception:
            pass

    c_q = info["cpu_quota_cores"]
    c_u = info["cpu_used_1s_cores"]
    info["cpu_avail_cores"] = int(max(1, int(0.85 * c_q) - int(np.ceil(c_u))))
    info["low_load_ok_for_timing"] = bool(
        (c_u <= max(1.0, 0.15 * c_q)) and (info["memory_used_gib"] <= 0.65 * info["memory_quota_gib"])
    )
    return info


def read_process_rss_snapshot() -> Dict[str, float]:
    """Read both `resource.getrusage(RUSAGE_SELF).ru_maxrss` and Linux `/proc/self/status` `VmHWM`/`VmRSS`."""
    ru_mb = get_peak_rss_mb()
    vm_hwm_mb: Optional[float] = None
    vm_rss_mb: Optional[float] = None
    status_p = Path("/proc/self/status")
    if status_p.exists():
        for ln in status_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("VmHWM:"):
                toks = ln.split()
                if len(toks) >= 2 and toks[1].isdigit():
                    vm_hwm_mb = float(int(toks[1]) / 1024.0)
            elif ln.startswith("VmRSS:"):
                toks = ln.split()
                if len(toks) >= 2 and toks[1].isdigit():
                    vm_rss_mb = float(int(toks[1]) / 1024.0)
    eff_hwm = vm_hwm_mb if vm_hwm_mb is not None else ru_mb
    eff_rss = vm_rss_mb if vm_rss_mb is not None else ru_mb
    return {
        "ru_maxrss_mb": float(ru_mb),
        "ru_maxrss_gib": float(ru_mb / 1024.0),
        "vm_hwm_mb": float(eff_hwm),
        "vm_hwm_gib": float(eff_hwm / 1024.0),
        "vm_rss_mb": float(eff_rss),
        "vm_rss_gib": float(eff_rss / 1024.0),
    }


def summarize_latencies_us(arr: Sequence[float], wall_sec: Optional[float] = None) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64) if len(arr) > 0 else np.zeros(1, dtype=np.float64)
    out = {
        "count": int(len(arr)),
        "mean_us": float(np.mean(a)),
        "p50_us": float(np.percentile(a, 50)),
        "p95_us": float(np.percentile(a, 95)),
        "p99_us": float(np.percentile(a, 99)),
        "min_us": float(np.min(a)),
        "max_us": float(np.max(a)),
    }
    if wall_sec is not None and wall_sec > 0.0:
        out["throughput_qps"] = float(len(arr) / wall_sec)
    elif len(arr) > 0 and float(np.sum(a)) > 0.0:
        out["throughput_qps"] = float(len(arr) / (float(np.sum(a)) / 1e6))
    return out


# =============================================================================
# 2. Exact Staged Dataset Loader (Matching `exp4` & `exp2` Bit-for-Bit)
# =============================================================================

DATASET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "UMLS": {
        "kind": "real_mined",
        "dir_name": "umls",
        "min_support": 12,
        "min_confidence": 0.82,
        "max_rules": 100,
        "include_chain3": True,
        "include_deterministic_star4": False,
        "exp4_m": 256,
        "exp2_m": 192,
    },
    "Kinship": {
        "kind": "real_mined",
        "dir_name": "kinship",
        "min_support": 15,
        "min_confidence": 0.82,
        "max_rules": 100,
        "include_chain3": True,
        "include_deterministic_star4": False,
        "exp4_m": 256,
        "exp2_m": 192,
    },
    "FB15k-237": {
        "kind": "real_mined",
        "dir_name": "fb15k237",
        "min_support": 30,
        "min_confidence": 0.85,
        "max_rules": 100,
        "include_chain3": True,
        "include_deterministic_star4": True,
        "exp4_m": 256,
        "exp2_m": 256,
    },
    "PrimeKG-Det-1M": {
        "kind": "primekg_det",
        "exp4_m": 256,
        "exp2_m": 256,
    },
}


def load_dataset_with_stage_timers(dataset: str, seed: int = 42) -> Tuple[HornKG, List[FirstOrderHornRule], Dict[str, Any]]:
    """Load dataset cleanly with separate timers & RSS snapshots for TSV load, rule load/mining, and closure."""
    cfg = DATASET_CONFIGS[dataset]
    stage_rss: Dict[str, Dict[str, float]] = {"initial_import": read_process_rss_snapshot()}

    if cfg["kind"] == "real_mined":
        ds_dir = DATA_ROOT / cfg["dir_name"]
        t0 = time.perf_counter()
        train_triples = read_tsv_triples(ds_dir / "train.txt")
        valid_triples = read_tsv_triples(ds_dir / "valid.txt")
        test_triples = read_tsv_triples(ds_dir / "test.txt")
        observed_triples = list(dict.fromkeys(train_triples + valid_triples))
        tsv_load_sec = time.perf_counter() - t0
        stage_rss["after_tsv_load"] = read_process_rss_snapshot()

        t1 = time.perf_counter()
        rules = mine_closed_horn_rules(
            observed_triples,
            min_support=cfg["min_support"],
            min_confidence=cfg["min_confidence"],
            max_rules=cfg["max_rules"],
            include_chain3=cfg["include_chain3"],
            seed=seed,
        )
        if cfg["include_deterministic_star4"]:
            rules.extend(_build_deterministic_star4_rules(observed_triples, k=4))
        rule_sec = time.perf_counter() - t1
        stage_rss["after_rule_load_or_mine"] = read_process_rss_snapshot()

        t2 = time.perf_counter()
        kg = HornKG.from_first_order_rules(observed_triples, rules, max_closure_iters=None)
        closure_sec = time.perf_counter() - t2
        stage_rss["after_datalog_closure"] = read_process_rss_snapshot()

        num_base_loaded = len(observed_triples)
        del train_triples, valid_triples, test_triples, observed_triples
    else:
        tsv_path = prepare_primekg_tsv(DATA_ROOT, target_base_triples=860_000)
        t0 = time.perf_counter()
        base_triples = read_tsv_triples(tsv_path)
        tsv_load_sec = time.perf_counter() - t0
        stage_rss["after_tsv_load"] = read_process_rss_snapshot()

        t1 = time.perf_counter()
        rules = _primekg_deterministic_rules()
        rule_sec = time.perf_counter() - t1
        stage_rss["after_rule_load_or_mine"] = read_process_rss_snapshot()

        t2 = time.perf_counter()
        kg = HornKG.from_first_order_rules(base_triples, rules, max_closure_iters=None)
        closure_sec = time.perf_counter() - t2
        stage_rss["after_datalog_closure"] = read_process_rss_snapshot()

        num_base_loaded = len(set(base_triples))
        del base_triples

    meta = {
        "dataset": dataset,
        "num_base_triples": int(num_base_loaded),
        "num_rules": int(len(rules)),
        "canonical_triples": int(kg.num_facts),
        "derived_only_triples": int(len(kg.derived_only_ids)),
        "ground_derivations": int(kg.num_derivations),
        "tsv_load_sec": float(tsv_load_sec),
        "rule_load_or_mine_sec": float(rule_sec),
        "datalog_closure_sec": float(closure_sec),
        "stage_rss": stage_rss,
    }
    return kg, rules, meta


def _build_solver_aligned_agg_samples(
    kg: HornKG,
    cal_dem: Sequence[BuyerDemandSample],
    eps_arb: float,
    bin_width: float = 0.05,
) -> List[BuyerDemandSample]:
    """Replicate `learn_prism` lines 931-951 so standalone `SepCut` matches in-solver `SepCut` identically."""
    raw_samples = list(cal_dem)
    if eps_arb > 1e-12:
        edb_u_vals = [
            float(s.valuation) / len(s.query_ids)
            for s in raw_samples
            if len(s.query_ids) >= 1
            and all(
                len(kg.head_to_derivs[int(x)]) == 0
                for x in kg.forward_closure_ids(s.query_ids)
                if not kg.is_internal_proj(int(x))
            )
        ]
        u_med = float(np.median(edb_u_vals)) if edb_u_vals else 1.0
        raw_samples.extend(compute_soft_partial_guard_samples(kg, cal_dem, unit_base_val=u_med))
    return aggregate_demand_samples(raw_samples, bin_width=bin_width)


# =============================================================================
# 3. Part (b2) & (c2): Fact-Bundle E2E Breakdown + Cold-vs-Warm Helper
# =============================================================================

def benchmark_bundle_e2e_cold_and_warm(
    kg: HornKG,
    pricer: Any,
    num_queries: int = 5000,
    cold_distinct_count: int = 100,
    warmup: int = 150,
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure controlled cold-start vs 150-warmup hot-cache, string dict lookup,
    pre-indexed int32 C99 kernel, and local JSON request parse / response serialize.
    MUST be called on a brand-new `pricer` BEFORE any prior `price_ids` calls!
    """
    rng = np.random.default_rng(seed)
    vis_ids = np.asarray(kg.visible_fact_ids(), dtype=np.int64)
    total_needed = num_queries + cold_distinct_count
    all_q_lists = [
        rng.choice(vis_ids, size=int(rng.integers(2, 8)), replace=False).tolist()
        for _ in range(total_needed)
    ]
    cold_q_lists = all_q_lists[:cold_distinct_count]
    warm_q_lists = all_q_lists[cold_distinct_count:]
    warm_q_ndarrays = [np.asarray(q, dtype=np.int32) for q in warm_q_lists]
    warm_q_triples = [[kg.facts[int(fid)] for fid in q] for q in warm_q_lists]

    # Pre-encode local JSON payloads BEFORE timing (simulating incoming request bytes/strings)
    json_id_reqs = [json.dumps({"fact_ids": q}) for q in warm_q_lists]
    json_triple_reqs = [
        json.dumps({"triples": [[s, r, o] for (s, r, o) in qt]})
        for qt in warm_q_triples
    ]

    # -------------------------------------------------------------------------
    # (1) Controlled COLD pass: ZERO prior calls to `pricer.price_ids`!
    # -------------------------------------------------------------------------
    cold_lats = np.empty(len(cold_q_lists), dtype=np.float64)
    t_cold0 = time.perf_counter()
    for i, q in enumerate(cold_q_lists):
        ts = time.perf_counter_ns()
        pricer.price_ids(q)
        cold_lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    cold_wall = max(time.perf_counter() - t_cold0, 1e-9)

    # -------------------------------------------------------------------------
    # (2) Warm-up (150 calls) + Pre-indexed int32 `price_ids` C99 kernel ONLY
    # -------------------------------------------------------------------------
    for q in warm_q_lists[: min(warmup, len(warm_q_lists))]:
        pricer.price_ids(q)

    warm_list_lats = np.empty(len(warm_q_lists), dtype=np.float64)
    t_wl0 = time.perf_counter()
    for i, q in enumerate(warm_q_lists):
        ts = time.perf_counter_ns()
        pricer.price_ids(q)
        warm_list_lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    warm_list_wall = max(time.perf_counter() - t_wl0, 1e-9)

    # Also measure contiguous int32 ndarray zero-copy fast path
    for qa in warm_q_ndarrays[: min(warmup, len(warm_q_ndarrays))]:
        pricer.price_ids(qa)
    warm_nd_lats = np.empty(len(warm_q_ndarrays), dtype=np.float64)
    t_wn0 = time.perf_counter()
    for i, qa in enumerate(warm_q_ndarrays):
        ts = time.perf_counter_ns()
        pricer.price_ids(qa)
        warm_nd_lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    warm_nd_wall = max(time.perf_counter() - t_wn0, 1e-9)

    # -------------------------------------------------------------------------
    # (3) String-triple `fact_to_id` dict lookup ONLY + combined `price(triples)`
    # -------------------------------------------------------------------------
    f2id = pricer.fact_to_id
    for qt in warm_q_triples[: min(warmup, len(warm_q_triples))]:
        _ = [f2id[t] for t in qt if t in f2id]

    lookup_lats = np.empty(len(warm_q_triples), dtype=np.float64)
    t_lk0 = time.perf_counter()
    for i, qt in enumerate(warm_q_triples):
        ts = time.perf_counter_ns()
        _qids = [f2id[t] for t in qt if t in f2id]
        lookup_lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    lookup_wall = max(time.perf_counter() - t_lk0, 1e-9)

    str_total_lats = np.empty(len(warm_q_triples), dtype=np.float64)
    t_st0 = time.perf_counter()
    for i, qt in enumerate(warm_q_triples):
        ts = time.perf_counter_ns()
        pricer.price(qt)
        str_total_lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    str_total_wall = max(time.perf_counter() - t_st0, 1e-9)

    # -------------------------------------------------------------------------
    # (4) Local JSON request parse + response serialize (isolated + full local E2E)
    # -------------------------------------------------------------------------
    for s_req in json_id_reqs[: min(warmup, len(json_id_reqs))]:
        obj = json.loads(s_req)
        _ = json.dumps({"price": pricer.price_ids(obj["fact_ids"])})

    json_loads_ids_lats = np.empty(len(json_id_reqs), dtype=np.float64)
    json_dumps_lats = np.empty(len(json_id_reqs), dtype=np.float64)
    json_id_e2e_lats = np.empty(len(json_id_reqs), dtype=np.float64)
    t_je0 = time.perf_counter()
    for i, s_req in enumerate(json_id_reqs):
        t0_ns = time.perf_counter_ns()
        payload = json.loads(s_req)
        q_ids = payload["fact_ids"]
        t1_ns = time.perf_counter_ns()
        price_val = pricer.price_ids(q_ids)
        t2_ns = time.perf_counter_ns()
        _resp = json.dumps({"price": price_val})
        t3_ns = time.perf_counter_ns()
        json_loads_ids_lats[i] = (t1_ns - t0_ns) / 1000.0
        json_dumps_lats[i] = (t3_ns - t2_ns) / 1000.0
        json_id_e2e_lats[i] = (t3_ns - t0_ns) / 1000.0
    json_id_e2e_wall = max(time.perf_counter() - t_je0, 1e-9)

    json_loads_tr_lats = np.empty(len(json_triple_reqs), dtype=np.float64)
    json_tr_lookup_lats = np.empty(len(json_triple_reqs), dtype=np.float64)
    json_tr_kernel_lats = np.empty(len(json_triple_reqs), dtype=np.float64)
    json_tr_dumps_lats = np.empty(len(json_triple_reqs), dtype=np.float64)
    json_tr_e2e_lats = np.empty(len(json_triple_reqs), dtype=np.float64)
    t_jte0 = time.perf_counter()
    for i, s_req in enumerate(json_triple_reqs):
        t0_ns = time.perf_counter_ns()
        payload = json.loads(s_req)
        raw_trs = payload["triples"]
        t1_ns = time.perf_counter_ns()
        q_ids = [f2id[(tr[0], tr[1], tr[2])] for tr in raw_trs if (tr[0], tr[1], tr[2]) in f2id]
        t2_ns = time.perf_counter_ns()
        price_val = pricer.price_ids(q_ids)
        t3_ns = time.perf_counter_ns()
        _resp = json.dumps({"price": price_val})
        t4_ns = time.perf_counter_ns()
        json_loads_tr_lats[i] = (t1_ns - t0_ns) / 1000.0
        json_tr_lookup_lats[i] = (t2_ns - t1_ns) / 1000.0
        json_tr_kernel_lats[i] = (t3_ns - t2_ns) / 1000.0
        json_tr_dumps_lats[i] = (t4_ns - t3_ns) / 1000.0
        json_tr_e2e_lats[i] = (t4_ns - t0_ns) / 1000.0
    json_tr_e2e_wall = max(time.perf_counter() - t_jte0, 1e-9)

    return {
        "scope_note": (
            "1-thread local in-process timings for |Q| in [2, 7] bundles; excludes network/TCP/TLS/HTTP transport."
        ),
        "cold_start": {
            "cold_first_call_us": float(cold_lats[0]),
            "cold_first_100_distinct": summarize_latencies_us(cold_lats, wall_sec=cold_wall),
        },
        "warm_preindexed_int32_list": summarize_latencies_us(warm_list_lats, wall_sec=warm_list_wall),
        "warm_preindexed_int32_ndarray": summarize_latencies_us(warm_nd_lats, wall_sec=warm_nd_wall),
        "string_triple_dict_lookup_only": summarize_latencies_us(lookup_lats, wall_sec=lookup_wall),
        "string_triple_price_total": summarize_latencies_us(str_total_lats, wall_sec=str_total_wall),
        "local_json_ids_payload": {
            "json_loads_only": summarize_latencies_us(json_loads_ids_lats),
            "json_dumps_only": summarize_latencies_us(json_dumps_lats),
            "json_serdes_combined_p50_us": float(np.percentile(json_loads_ids_lats + json_dumps_lats, 50)),
            "json_serdes_combined_p95_us": float(np.percentile(json_loads_ids_lats + json_dumps_lats, 95)),
            "json_serdes_combined_p99_us": float(np.percentile(json_loads_ids_lats + json_dumps_lats, 99)),
            "e2e_local_json_ids": summarize_latencies_us(json_id_e2e_lats, wall_sec=json_id_e2e_wall),
        },
        "local_json_triples_payload": {
            "json_loads_only": summarize_latencies_us(json_loads_tr_lats),
            "fact_to_id_lookup_only": summarize_latencies_us(json_tr_lookup_lats),
            "c_kernel_price_ids_only": summarize_latencies_us(json_tr_kernel_lats),
            "json_dumps_only": summarize_latencies_us(json_tr_dumps_lats),
            "e2e_local_json_triples": summarize_latencies_us(json_tr_e2e_lats, wall_sec=json_tr_e2e_wall),
        },
    }


# =============================================================================
# 4. Part (d): Multi-Thread & Read-Only Fork Multi-Process Concurrency Scaling
# =============================================================================

_FORK_CONC_CTX: Dict[str, Any] = {}


def _mp_cow_worker(args: Tuple[int, int, Any]) -> Tuple[float, List[float], int]:
    """Read-only copy-on-write forked process worker for GIL-free hardware scaling comparison."""
    wid, reqs_per_worker, barrier = args
    pricer = _FORK_CONC_CTX["pricer"]
    queries = _FORK_CONC_CTX["queries"]
    ref_prices = _FORK_CONC_CTX["ref_prices"]
    n_q = len(queries)

    # Warm local thread buffer & CPU state before synchronized barrier
    for i in range(min(150, n_q)):
        pricer.price_ids(queries[i])

    # Validate exactness on 256 queries
    mismatches = 0
    for k in range(min(256, n_q)):
        idx_k = (k + wid * 31) % n_q
        if abs(pricer.price_ids(queries[idx_k]) - ref_prices[idx_k]) > 1e-12:
            mismatches += 1

    barrier.wait()
    lats = np.empty(reqs_per_worker, dtype=np.float64)
    t0 = time.perf_counter()
    for i in range(reqs_per_worker):
        q = queries[(i + wid * 97) % n_q]
        ts = time.perf_counter_ns()
        pricer.price_ids(q)
        lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    elapsed = time.perf_counter() - t0
    return float(elapsed), lats.tolist(), int(mismatches)


def benchmark_concurrency_scaling(
    kg: HornKG,
    pricer: Any,
    thread_counts: Sequence[int],
    reqs_per_thread: int = 10000,
    seed: int = 123,
) -> Dict[str, Any]:
    """Measure (1) Python multi-thread concurrency on shared read-only `pricer.price_ids`
    (verifying zero shared mutable buffer races + exact Python/ctypes GIL behavior) and
    (2) read-only `fork` copy-on-write multi-process scaling (showing true hardware multi-core
    C99 kernel scaling without Python GIL serialization).
    """
    rng = np.random.default_rng(seed)
    vis_ids = np.asarray(kg.visible_fact_ids(), dtype=np.int64)
    pool_size = 4096
    queries = [
        np.asarray(rng.choice(vis_ids, size=int(rng.integers(2, 8)), replace=False), dtype=np.int32)
        for _ in range(pool_size)
    ]
    queries_list = [q.tolist() for q in queries]
    # Single-thread ground-truth reference prices for thread-safety verification
    ref_prices = [float(pricer.price_ids(q)) for q in queries]

    mt_results: Dict[str, Any] = {}
    for n_threads in thread_counts:
        barrier = threading.Barrier(n_threads)
        per_thread_lats: List[Optional[np.ndarray]] = [None] * n_threads
        per_thread_mismatches = [0] * n_threads
        t_start_holder = [0.0]

        def _thread_fn(tid: int) -> None:
            # Verify exact thread safety across both contiguous int32 ndarray and Python list[int] TLS paths
            mm = 0
            for k in range(256):
                idx_k = (k + tid * 37) % pool_size
                got_nd = pricer.price_ids(queries[idx_k])
                got_ls = pricer.price_ids(queries_list[idx_k])
                if abs(got_nd - ref_prices[idx_k]) > 1e-12 or abs(got_ls - ref_prices[idx_k]) > 1e-12:
                    mm += 1
            per_thread_mismatches[tid] = mm

            # Warmup
            for k in range(150):
                pricer.price_ids(queries[(k + tid * 13) % pool_size])

            arr_l = np.empty(reqs_per_thread, dtype=np.float64)
            b_idx = barrier.wait()
            if b_idx == 0:
                t_start_holder[0] = time.perf_counter()
            for i in range(reqs_per_thread):
                q = queries[(i + tid * 97) % pool_size]
                ts = time.perf_counter_ns()
                pricer.price_ids(q)
                arr_l[i] = (time.perf_counter_ns() - ts) / 1000.0
            per_thread_lats[tid] = arr_l

        threads = [threading.Thread(target=_thread_fn, args=(tid,)) for tid in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall_sec = max(time.perf_counter() - t_start_holder[0], 1e-9)

        all_lats = np.concatenate([a for a in per_thread_lats if a is not None])
        total_reqs = int(n_threads * reqs_per_thread)
        total_mm = int(sum(per_thread_mismatches))
        assert total_mm == 0, f"THREAD-SAFETY FAILURE at n_threads={n_threads}: {total_mm} mismatches!"
        mt_results[str(n_threads)] = {
            "num_threads": int(n_threads),
            "total_requests": total_reqs,
            "wall_sec": float(wall_sec),
            "aggregate_qps": float(total_reqs / wall_sec),
            "per_request_mean_us": float(np.mean(all_lats)),
            "per_request_p50_us": float(np.percentile(all_lats, 50)),
            "per_request_p95_us": float(np.percentile(all_lats, 95)),
            "per_request_p99_us": float(np.percentile(all_lats, 99)),
            "thread_safety_mismatches": total_mm,
        }

    # Supplementary GIL-free read-only `fork` CoW multi-process scaling (Linux only)
    mp_results: Dict[str, Any] = {}
    if sys.platform.startswith("linux"):
        _FORK_CONC_CTX["pricer"] = pricer
        _FORK_CONC_CTX["queries"] = queries
        _FORK_CONC_CTX["ref_prices"] = ref_prices
        ctx = multiprocessing.get_context("fork")
        for n_procs in thread_counts:
            if n_procs == 1:
                # Direct 1-worker baseline matching fork path
                bar1 = ctx.Barrier(1)
                el1, lats1, mm1 = _mp_cow_worker((0, reqs_per_thread, bar1))
                assert mm1 == 0
                arr1 = np.asarray(lats1, dtype=np.float64)
                mp_results["1"] = {
                    "num_processes": 1,
                    "total_requests": int(reqs_per_thread),
                    "wall_sec": float(el1),
                    "aggregate_qps": float(reqs_per_thread / max(el1, 1e-9)),
                    "per_request_mean_us": float(np.mean(arr1)),
                    "per_request_p50_us": float(np.percentile(arr1, 50)),
                    "per_request_p95_us": float(np.percentile(arr1, 95)),
                    "per_request_p99_us": float(np.percentile(arr1, 99)),
                    "mismatches": 0,
                }
                continue

            bar = ctx.Barrier(n_procs)
            q_out = ctx.Queue()

            def _proc_entry(wid: int) -> None:
                res = _mp_cow_worker((wid, reqs_per_thread, bar))
                q_out.put(res)

            procs = [ctx.Process(target=_proc_entry, args=(wid,)) for wid in range(n_procs)]
            for p in procs:
                p.start()
            worker_outs = [q_out.get() for _ in range(n_procs)]
            for p in procs:
                p.join()

            max_wall = max(r[0] for r in worker_outs)
            total_mm_p = sum(r[2] for r in worker_outs)
            assert total_mm_p == 0, f"MP mismatch at {n_procs}: {total_mm_p}"
            all_p_lats = np.concatenate([np.asarray(r[1], dtype=np.float64) for r in worker_outs])
            total_reqs_p = int(n_procs * reqs_per_thread)
            mp_results[str(n_procs)] = {
                "num_processes": int(n_procs),
                "total_requests": total_reqs_p,
                "wall_sec": float(max_wall),
                "aggregate_qps": float(total_reqs_p / max(max_wall, 1e-9)),
                "per_request_mean_us": float(np.mean(all_p_lats)),
                "per_request_p50_us": float(np.percentile(all_p_lats, 50)),
                "per_request_p95_us": float(np.percentile(all_p_lats, 95)),
                "per_request_p99_us": float(np.percentile(all_p_lats, 99)),
                "mismatches": 0,
            }
        _FORK_CONC_CTX.clear()

    return {
        "multithread_python_ctypes": mt_results,
        "multiprocess_readonly_fork_cow": mp_results,
    }


# =============================================================================
# 5. Isolated Subprocess Workers
# =============================================================================

def worker_offline_dense(dataset: str, probe: bool, thread_counts: Sequence[int]) -> Dict[str, Any]:
    """Fresh-process isolated offline Dense pipeline + true peak RSS + cold/warm bundle E2E + concurrency."""
    cfg = DATASET_CONFIGS[dataset]
    m_samp = int(cfg["exp4_m"])
    kg, _rules, ds_meta = load_dataset_with_stage_timers(dataset, seed=42)
    stage_rss = ds_meta.pop("stage_rss")

    cal_dem = _generate_realistic_demand_log(kg, n_samples=300, seed=42)
    eps_arb = 3.0

    # Stage 1a: ConeCut
    t_s1a = time.perf_counter()
    idx_256, _, diag_256 = build_prism_index(kg, fact_values=None, demand_samples=cal_dem, num_samples=m_samp, seed=42)
    stage1_conecut_sec = time.perf_counter() - t_s1a
    stage_rss["after_stage1_conecut"] = read_process_rss_snapshot()

    # Stage 1b: SepCut (exact solver-aligned sample set; then `enable_sepcut=False` in `learn_prism` to avoid double-run)
    t_s1b = time.perf_counter()
    agg_samples = _build_solver_aligned_agg_samples(kg, cal_dem, eps_arb=eps_arb)
    idx_sep = augment_canonical_separating_cuts(kg, idx_256, agg_samples)
    stage1_sepcut_sec = time.perf_counter() - t_s1b
    added_sepcuts = int(idx_sep.num_samples - idx_256.num_samples)
    stage_rss["after_stage1_sepcut"] = read_process_rss_snapshot()

    # Stage 2: Synthesis
    st_cal: Dict[str, Any] = {}
    t_s2 = time.perf_counter()
    prism_cal = learn_prism(
        idx_sep,
        cal_dem,
        kg=kg,
        eps_arb=eps_arb,
        revenue_weight=0.58,
        mode="prism_full",
        splitter_rate=0.15,
        enable_sepcut=False,
        stats_out=st_cal,
    )
    stage2_sec = time.perf_counter() - t_s2
    stage_rss["after_stage2_synthesis"] = read_process_rss_snapshot()

    isolated_peak = read_process_rss_snapshot()
    mem_bd = {k.replace("_bytes", "_mb"): float(v / (1024.0 * 1024.0)) for k, v in prism_cal.memory_breakdown_bytes().items()}

    out: Dict[str, Any] = {
        "dataset": dataset,
        "index_type": "dense_m256",
        "m_base_cuts": int(m_samp),
        "added_sepcuts": int(added_sepcuts),
        "m_total_cuts": int(prism_cal.num_samples),
        "calibrated_conjunctions": int(len(prism_cal.conjunctions)),
        "max_conj_order": int(max((len(c) for c in prism_cal.conjunctions), default=1)),
        "regime_used": st_cal.get("regime_used", "unknown"),
        "stop_status": st_cal.get("stop_status", "unknown"),
        "objective": float(st_cal.get("objective", 0.0)),
        "certified_gap": float(st_cal.get("certified_gap", 0.0)),
        "mean_cone_size": float(diag_256.mean_cone_size),
        "max_cone_size": int(diag_256.max_cone_size),
        **ds_meta,
        "stage1_conecut_sec": float(stage1_conecut_sec),
        "stage1_sepcut_sec": float(stage1_sepcut_sec),
        "stage1_total_sec": float(stage1_conecut_sec + stage1_sepcut_sec),
        "stage2_synthesis_sec": float(stage2_sec),
        "offline_total_sec": float(
            ds_meta["tsv_load_sec"]
            + ds_meta["rule_load_or_mine_sec"]
            + ds_meta["datalog_closure_sec"]
            + stage1_conecut_sec
            + stage1_sepcut_sec
            + stage2_sec
        ),
        "isolated_offline_peak_rss": isolated_peak,
        "stage_rss_trajectory": stage_rss,
        "online_index_memory_breakdown_mb": mem_bd,
    }

    if dataset in ("FB15k-237", "PrimeKG-Det-1M"):
        n_q = 1000 if probe else 5000
        out["bundle_e2e_and_cold_warm"] = benchmark_bundle_e2e_cold_and_warm(
            kg, prism_cal, num_queries=n_q, cold_distinct_count=50 if probe else 100, warmup=50 if probe else 150, seed=42
        )

    if dataset == "PrimeKG-Det-1M":
        reqs_pt = 2000 if probe else 10000
        t_list = [1, 2, 4] if probe else list(thread_counts)
        out["concurrency_scaling"] = benchmark_concurrency_scaling(
            kg, prism_cal, thread_counts=t_list, reqs_per_thread=reqs_pt, seed=123
        )

    return out


def worker_offline_sparse(dataset: str, probe: bool, thread_counts: Sequence[int]) -> Dict[str, Any]:
    """Fresh-process isolated offline Sparse-CSR pipeline + true peak RSS + cold/warm bundle E2E + concurrency."""
    kg, _rules, ds_meta = load_dataset_with_stage_timers(dataset, seed=42)
    stage_rss = ds_meta.pop("stage_rss")

    cal_dem = _generate_realistic_demand_log(kg, n_samples=300, seed=42)
    m_base = 8192 if probe else 65536
    t_sp0 = time.perf_counter()
    sp_idx, sp_diag, sp_meta = build_sparse_prism_index(
        kg,
        fact_values=None,
        demand_samples=cal_dem,
        num_samples=m_base,
        ensure_full_catalog_coverage=True,
        seed=42,
    )
    sparse_build_sec = time.perf_counter() - t_sp0
    stage_rss["after_sparse_csr_build"] = read_process_rss_snapshot()

    dem_sp = _generate_realistic_demand_log(kg, n_samples=500, seed=77)
    t_cal0 = time.perf_counter()
    sp_cal, cal_meta = calibrate_sparse_by_component(sp_idx, dem_sp, eps_arb=3.0, mode="prism_full")
    sparse_cal_sec = time.perf_counter() - t_cal0
    stage_rss["after_sparse_csr_calibration"] = read_process_rss_snapshot()

    isolated_peak = read_process_rss_snapshot()
    mem_bd = {k.replace("_bytes", "_mb"): float(v / (1024.0 * 1024.0)) for k, v in sp_cal.memory_breakdown_bytes().items()}

    out: Dict[str, Any] = {
        "dataset": dataset,
        "index_type": "sparse_csr_full_catalog",
        "m_base_cuts": int(m_base),
        "total_cuts_m": int(sp_meta["total_cuts_m"]),
        "nnz_cut_entries": int(sp_meta["nnz_cut_entries"]),
        "covered_active_pct": float(sp_meta["covered_active_pct"]),
        "mean_cone_size": float(sp_diag.mean_cone_size),
        "max_cone_size": int(sp_diag.max_cone_size),
        **ds_meta,
        "sparse_csr_build_sec": float(sparse_build_sec),
        "sparse_csr_calibration_sec": float(sparse_cal_sec),
        "sparse_total_offline_sec": float(
            ds_meta["tsv_load_sec"]
            + ds_meta["rule_load_or_mine_sec"]
            + ds_meta["datalog_closure_sec"]
            + sparse_build_sec
            + sparse_cal_sec
        ),
        "block_calibration_meta": cal_meta,
        "isolated_offline_peak_rss": isolated_peak,
        "stage_rss_trajectory": stage_rss,
        "online_index_memory_breakdown_mb": mem_bd,
    }

    n_q = 1000 if probe else 5000
    out["bundle_e2e_and_cold_warm"] = benchmark_bundle_e2e_cold_and_warm(
        kg, sp_cal, num_queries=n_q, cold_distinct_count=50 if probe else 100, warmup=50 if probe else 150, seed=42
    )

    if dataset == "PrimeKG-Det-1M":
        reqs_pt = 2000 if probe else 10000
        t_list = [1, 2, 4] if probe else list(thread_counts)
        out["concurrency_scaling"] = benchmark_concurrency_scaling(
            kg, sp_cal, thread_counts=t_list, reqs_per_thread=reqs_pt, seed=123
        )

    return out


def generate_exp2_cq_specs(dataset: str, pricer_cache_path: Optional[Path] = None) -> Dict[str, Any]:
    """Generate the EXACT 30 2-hop CQs (`exp2:706-731`) and 90 1-3 hop CQs (`exp2:321-376`)
    in a preparation process so cold-start worker processes NEVER run DuckDB during query generation!
    Optionally caches the calibrated `prism_cal` arrays (`pricer_cache_path`) so fresh cold DuckDB
    subprocesses do not wastefully re-solve the identical Stage-2 MILP 3 times.
    """
    cfg = DATASET_CONFIGS[dataset]
    kg, vals, _rules, meta = load_real_kg_benchmark(
        cfg["dir_name"],
        min_support=cfg["min_support"],
        min_confidence=cfg["min_confidence"],
        max_closure_iters=None,
        include_chain3=cfg["include_chain3"],
        include_deterministic_star4=cfg["include_deterministic_star4"],
        seed=42,
    )
    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    tr_s, _, _, _, mean_delta, valid_targets = generate_three_tier_market_cohorts(kg, tids, seed=42)
    if pricer_cache_path is not None:
        base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=cfg["exp2_m"], seed=42)
        prism_cal = learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.80 * mean_delta, mode="prism_full", splitter_rate=0.15)
        np.savez(
            pricer_cache_path,
            masks=prism_cal.masks,
            weights=prism_cal.weights,
            gamma=prism_cal.gamma,
            syn_cap=np.array([prism_cal.syn_cap if prism_cal.syn_cap is not None else -1.0], dtype=np.float64),
            conj_json=np.array([json.dumps([list(c) for c in prism_cal.conjunctions])]),
        )

    # 1. Exact 30 2-hop CQs (`exp2_market_and_cq.py:706-731`)
    rng_30 = np.random.default_rng(42)
    active_fids = list(dict.fromkeys(list(valid_targets) + [int(x) for s in tr_s for x in s.query_ids]))
    bg_fids_30 = [int(t) for t in tids[:80] if not kg.is_internal_proj(int(t))] + [
        i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)
    ][:80]
    rng_30.shuffle(bg_fids_30)
    cand_fids_30 = list(dict.fromkeys(active_fids + bg_fids_30))
    cqs_30: List[Dict[str, Any]] = []
    for fid in cand_fids_30:
        if len(cqs_30) >= 30:
            break
        s_c, r1, y_c = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        for r2, mp_src in kg.rel_src_index.items():
            if r2.startswith(STAR_PROJ_PREFIX):
                continue
            if y_c in mp_src:
                cq2 = ConjunctiveQuery(("?z",), ((s_c, r1, "?y"), ("?y", r2, "?z")), name="cq_2hop")
                res2 = kg.evaluate_cq_duckdb_provenance(cq2)
                if len(res2.answers) >= 1 and len(res2.union_fact_ids) <= 4000:
                    cqs_30.append({"kind": "2-hop", "head_vars": list(cq2.head_vars), "atoms": [list(a) for a in cq2.atoms], "name": cq2.name})
                    break

    # 2. Exact 90 1-3 hop CQs (`exp2_market_and_cq.py:321-376`)
    rng_90 = np.random.default_rng(42)
    bg_fids_90 = [int(t) for t in tids[:90] if not kg.is_internal_proj(int(t))] + [
        i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)
    ][:90]
    rng_90.shuffle(bg_fids_90)
    cand_fids_90 = list(dict.fromkeys(active_fids + bg_fids_90))
    cqs_90: List[Dict[str, Any]] = []

    for fid in cand_fids_90:
        if sum(1 for x in cqs_90 if x["kind"] == "1-hop") >= 30:
            break
        s_c, r1, _ = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        cq1 = ConjunctiveQuery(("?o",), ((s_c, r1, "?o"),), name="cq_1hop")
        res1 = kg.evaluate_cq_duckdb_provenance(cq1)
        if len(res1.answers) >= 1:
            cqs_90.append({"kind": "1-hop", "head_vars": list(cq1.head_vars), "atoms": [list(a) for a in cq1.atoms], "name": cq1.name})

    for fid in cand_fids_90:
        if sum(1 for x in cqs_90 if x["kind"] == "2-hop") >= 30:
            break
        s_c, r1, y_c = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        for r2, mp_src in kg.rel_src_index.items():
            if r2.startswith(STAR_PROJ_PREFIX):
                continue
            if y_c in mp_src:
                cq2 = ConjunctiveQuery(("?z",), ((s_c, r1, "?y"), ("?y", r2, "?z")), name="cq_2hop")
                res2 = kg.evaluate_cq_duckdb_provenance(cq2)
                if len(res2.answers) >= 1 and len(res2.union_fact_ids) <= 4000:
                    cqs_90.append({"kind": "2-hop", "head_vars": list(cq2.head_vars), "atoms": [list(a) for a in cq2.atoms], "name": cq2.name})
                    break

    for fid in cand_fids_90:
        if sum(1 for x in cqs_90 if x["kind"] == "3-hop") >= 30:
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
                name="cq_3hop",
            )
            res3 = kg.evaluate_cq_duckdb_provenance(cq3)
            if len(res3.answers) >= 1 and len(res3.union_fact_ids) <= 4000:
                cqs_90.append({"kind": "3-hop", "head_vars": list(cq3.head_vars), "atoms": [list(a) for a in cq3.atoms], "name": cq3.name})

    return {
        "dataset": dataset,
        "num_30_2hop": len(cqs_30),
        "num_90_1to3hop": len(cqs_90),
        "cqs_30_2hop": cqs_30,
        "cqs_90_1to3hop": cqs_90,
    }


def _eval_cq_suite_split(
    kg: HornKG,
    pricer: PRISMBitsetPricer,
    cqs: Sequence[Tuple[str, ConjunctiveQuery]],
    num_passes: int = 1,
    include_yannakakis: bool = False,
) -> Dict[str, Any]:
    """Run `num_passes` over `cqs`, recording split timers for SQL exec, witness antichain extraction,
    `cq_hit_words` cut-mask build, C99 `_price_from_hit_words` kernel, and E2E total.
    """
    sql_compile: List[float] = []
    sql_exec: List[float] = []
    prov_ext: List[float] = []
    mask_build: List[float] = []
    c_kernel: List[float] = []
    e2e_tot: List[float] = []
    by_kind: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    yan_dp: List[float] = []
    yan_ck: List[float] = []
    yan_tot: List[float] = []
    max_price_diff = 0.0
    first_query_rec: Optional[Dict[str, float]] = None

    for p_idx in range(num_passes):
        for q_idx, (kind, cq) in enumerate(cqs):
            td: Dict[str, float] = {}
            t_all0 = time.perf_counter_ns()
            res = kg.evaluate_cq_duckdb_provenance(cq, timing_out=td)
            t_m0 = time.perf_counter_ns()
            hw = pricer.cq_hit_words(res)
            t_m1 = time.perf_counter_ns()
            p_val = pricer._price_from_hit_words(hw)
            t_m2 = time.perf_counter_ns()

            sc_u = float(td["sql_compile_us"])
            se_u = float(td["sql_exec_us"])
            pe_u = float(td["provenance_extract_us"])
            mb_u = (t_m1 - t_m0) / 1000.0
            ck_u = (t_m2 - t_m1) / 1000.0
            tot_u = (t_m2 - t_all0) / 1000.0

            sql_compile.append(sc_u)
            sql_exec.append(se_u)
            prov_ext.append(pe_u)
            mask_build.append(mb_u)
            c_kernel.append(ck_u)
            e2e_tot.append(tot_u)

            by_kind[kind]["sql_exec_us"].append(se_u)
            by_kind[kind]["provenance_extract_us"].append(pe_u)
            by_kind[kind]["cq_hit_words_us"].append(mb_u)
            by_kind[kind]["c_kernel_us"].append(ck_u)
            by_kind[kind]["e2e_total_us"].append(tot_u)

            if p_idx == 0 and q_idx == 0:
                first_query_rec = {
                    "sql_compile_us": sc_u,
                    "sql_exec_us": se_u,
                    "provenance_extract_us": pe_u,
                    "cq_hit_words_us": mb_u,
                    "c_kernel_us": ck_u,
                    "e2e_total_us": tot_u,
                    "num_sql_rows": int(td.get("num_sql_rows", 0)),
                    "num_answers": int(td.get("num_answers", 0)),
                }

            if p_idx == 0:
                p_ref = pricer.price_cq_provenance(res)
                max_price_diff = max(max_price_diff, abs(p_val - p_ref))

            if include_yannakakis:
                ty0 = time.perf_counter_ns()
                y_out = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq, pricer)
                ty1 = time.perf_counter_ns()
                if y_out is not None:
                    p_yan = pricer._price_from_hit_words(y_out[1])
                    ty2 = time.perf_counter_ns()
                    yan_dp.append((ty1 - ty0) / 1000.0)
                    yan_ck.append((ty2 - ty1) / 1000.0)
                    yan_tot.append((ty2 - ty0) / 1000.0)
                    if p_idx == 0:
                        max_price_diff = max(max_price_diff, abs(p_val - p_yan))

    out: Dict[str, Any] = {
        "num_queries": int(len(cqs)),
        "num_passes": int(num_passes),
        "max_abs_price_parity_diff": float(max_price_diff),
        "first_query": first_query_rec,
        "sql_compile_only": summarize_latencies_us(sql_compile),
        "duckdb_sql_exec_only": summarize_latencies_us(sql_exec),
        "python_witness_provenance_only": summarize_latencies_us(prov_ext),
        "cq_hit_words_mask_only": summarize_latencies_us(mask_build),
        "c99_price_from_hit_words_only": summarize_latencies_us(c_kernel),
        "e2e_total": summarize_latencies_us(e2e_tot),
        "by_hop_kind": {
            k: {stage: summarize_latencies_us(vals) for stage, vals in d_st.items()}
            for k, d_st in sorted(by_kind.items())
        },
    }
    if include_yannakakis and yan_tot:
        out["yannakakis_dp_breakdown"] = {
            "yannakakis_dp_only": summarize_latencies_us(yan_dp),
            "c99_price_from_hit_words_only": summarize_latencies_us(yan_ck),
            "yannakakis_e2e_total": summarize_latencies_us(yan_tot),
        }
    return out


def worker_cq_cold_warm(
    dataset: str,
    cq_spec_path: Path,
    run_warm: bool,
    probe: bool,
    pricer_cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fresh isolated Python process: builds `kg` & loads calibrated `prism_cal`, opens a BRAND-NEW
    cold DuckDB instance with ZERO prior queries executed, runs controlled cold first pass, and
    (when `run_warm=True`) warms up (3 full passes) and runs timed warm passes for both 30 2-hop
    and 90 1-3 hop CQ suites!
    """
    cfg = DATASET_CONFIGS[dataset]
    spec = json.loads(cq_spec_path.read_text(encoding="utf-8"))
    cqs_30 = [
        (item["kind"], ConjunctiveQuery(tuple(item["head_vars"]), tuple(tuple(a) for a in item["atoms"]), name=item["name"]))
        for item in spec["cqs_30_2hop"]
    ]
    cqs_90 = [
        (item["kind"], ConjunctiveQuery(tuple(item["head_vars"]), tuple(tuple(a) for a in item["atoms"]), name=item["name"]))
        for item in spec["cqs_90_1to3hop"]
    ]
    if probe:
        cqs_30 = cqs_30[:10]
        cqs_90 = cqs_90[:15]

    kg, _vals, _rules, meta = load_real_kg_benchmark(
        cfg["dir_name"],
        min_support=cfg["min_support"],
        min_confidence=cfg["min_confidence"],
        max_closure_iters=None,
        include_chain3=cfg["include_chain3"],
        include_deterministic_star4=cfg["include_deterministic_star4"],
        seed=42,
    )
    if pricer_cache_path is not None and pricer_cache_path.exists():
        z = np.load(pricer_cache_path, allow_pickle=False)
        conjs = [tuple(int(x) for x in c) for c in json.loads(str(z["conj_json"][0]))]
        sc_raw = float(z["syn_cap"][0])
        prism_cal = PRISMBitsetPricer(
            kg.fact_to_id,
            z["masks"],
            z["weights"],
            conjunctions=conjs,
            gamma=z["gamma"],
            syn_cap=None if sc_raw < 0.0 else sc_raw,
        )
    else:
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(kg, tids, seed=42)
        base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=cfg["exp2_m"], seed=42)
        prism_cal = learn_prism(base_idx, tr_s, kg=kg, eps_arb=0.80 * mean_delta, mode="prism_full", splitter_rate=0.15)

    # Cold DuckDB initialization (ZERO queries have been executed on this connection!)
    t_db0 = time.perf_counter()
    con = kg._ensure_duckdb()
    duckdb_init_sec = time.perf_counter() - t_db0
    assert con is not None, "DuckDB is required for exp9 CQ audit!"

    # Cold first pass on 30 2-hop CQs (brand-new DuckDB connection, zero warmup!)
    cold_30 = _eval_cq_suite_split(kg, prism_cal, cqs_30, num_passes=1, include_yannakakis=False)

    out: Dict[str, Any] = {
        "dataset": dataset,
        "m_cuts_total": int(prism_cal.num_samples),
        "duckdb_init_sec": float(duckdb_init_sec),
        "cold_first_pass_30_2hop": cold_30,
    }

    if run_warm:
        # Warm-up passes (3 full passes over 30 2-hop CQs -> 90 warmup calls; then 5 timed passes -> 150 obs)
        n_warm = 1 if probe else 3
        n_meas = 2 if probe else 5
        for _ in range(n_warm):
            for _k, cq in cqs_30:
                pv = kg.evaluate_cq_duckdb_provenance(cq)
                prism_cal.price_cq_provenance(pv)
        out["warm_30_2hop"] = _eval_cq_suite_split(kg, prism_cal, cqs_30, num_passes=n_meas, include_yannakakis=True)

        # Also measure 90 1-3 hop CQs: 1 un-warmed pass on 1-hop & 3-hop + warm-up + 5 timed warm passes
        out["first_pass_90_1to3hop"] = _eval_cq_suite_split(kg, prism_cal, cqs_90, num_passes=1, include_yannakakis=False)
        for _ in range(n_warm):
            for _k, cq in cqs_90:
                pv = kg.evaluate_cq_duckdb_provenance(cq)
                prism_cal.price_cq_provenance(pv)
        out["warm_90_1to3hop"] = _eval_cq_suite_split(kg, prism_cal, cqs_90, num_passes=n_meas, include_yannakakis=False)

    return out


# =============================================================================
# 6. Subprocess Launcher & Orchestrator
# =============================================================================

def _run_isolated_worker(worker_args: List[str], timeout_sec: int = 900) -> Dict[str, Any]:
    """Launch a fresh Python child process running `--worker ...` and parse its JSON result file."""
    with tempfile.NamedTemporaryFile(prefix="exp9_worker_", suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        cmd = [sys.executable, str(Path(__file__).resolve()), *worker_args, "--worker-out", str(tmp_out)]
        env = os.environ.copy()
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        proc = subprocess.run(cmd, env=env, timeout=timeout_sec, check=True)
        assert proc.returncode == 0
        return json.loads(tmp_out.read_text(encoding="utf-8"))
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except Exception:
            pass


def aggregate_cold_cq_runs(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate cold-start metrics across fresh isolated Python subprocess invocations."""
    if not runs:
        return {}
    init_secs = [r["duckdb_init_sec"] for r in runs]
    fq_e2e = [r["cold_first_pass_30_2hop"]["first_query"]["e2e_total_us"] for r in runs]
    fq_sql = [r["cold_first_pass_30_2hop"]["first_query"]["sql_exec_us"] for r in runs]
    fq_prov = [r["cold_first_pass_30_2hop"]["first_query"]["provenance_extract_us"] for r in runs]
    fq_mask = [r["cold_first_pass_30_2hop"]["first_query"]["cq_hit_words_us"] for r in runs]
    fq_ck = [r["cold_first_pass_30_2hop"]["first_query"]["c_kernel_us"] for r in runs]

    def _agg_stage(stage_key: str) -> Dict[str, float]:
        return {
            "mean_us_avg": float(np.mean([r["cold_first_pass_30_2hop"][stage_key]["mean_us"] for r in runs])),
            "p50_us_avg": float(np.mean([r["cold_first_pass_30_2hop"][stage_key]["p50_us"] for r in runs])),
            "p95_us_avg": float(np.mean([r["cold_first_pass_30_2hop"][stage_key]["p95_us"] for r in runs])),
            "p99_us_avg": float(np.mean([r["cold_first_pass_30_2hop"][stage_key]["p99_us"] for r in runs])),
        }

    return {
        "num_fresh_cold_processes": int(len(runs)),
        "duckdb_init_sec_mean": float(np.mean(init_secs)),
        "duckdb_init_sec_std": float(np.std(init_secs)),
        "very_first_query_cold_mean": {
            "duckdb_sql_exec_us": float(np.mean(fq_sql)),
            "python_witness_provenance_us": float(np.mean(fq_prov)),
            "cq_hit_words_mask_us": float(np.mean(fq_mask)),
            "c99_price_from_hit_words_us": float(np.mean(fq_ck)),
            "e2e_total_us": float(np.mean(fq_e2e)),
        },
        "cold_first_pass_30_2hop_avg": {
            "duckdb_sql_exec_only": _agg_stage("duckdb_sql_exec_only"),
            "python_witness_provenance_only": _agg_stage("python_witness_provenance_only"),
            "cq_hit_words_mask_only": _agg_stage("cq_hit_words_mask_only"),
            "c99_price_from_hit_words_only": _agg_stage("c99_price_from_hit_words_only"),
            "e2e_total": _agg_stage("e2e_total"),
        },
        "per_run_raw": [
            {
                "duckdb_init_sec": r["duckdb_init_sec"],
                "first_query": r["cold_first_pass_30_2hop"]["first_query"],
                "e2e_p50_us": r["cold_first_pass_30_2hop"]["e2e_total"]["p50_us"],
                "e2e_p99_us": r["cold_first_pass_30_2hop"]["e2e_total"]["p99_us"],
            }
            for r in runs
        ],
    }


def run_orchestrator(probe: bool = False) -> None:
    t_all = time.perf_counter()
    hw = read_cgroup_v2_and_hardware()
    soft_fuse = float(hw["memory_soft_fuse_gib"])
    check_memory_soft_fuse(soft_fuse, "exp9:start")

    max_threads_allowed = 16 if hw["cpu_avail_cores"] >= 16 else (8 if hw["cpu_avail_cores"] >= 8 else max(1, hw["cpu_avail_cores"]))
    thread_counts = [t for t in (1, 2, 4, 8, 16) if t <= max_threads_allowed]
    if 1 not in thread_counts:
        thread_counts = [1]

    print(
        f"[Exp9 Start] probe={probe} | CPU={hw['cpu_model']} | cgroup quota={hw['cpu_quota_cores']:.1f} vCPU "
        f"(used={hw['cpu_used_1s_cores']:.2f}, avail={hw['cpu_avail_cores']}) | "
        f"RAM quota={hw['memory_quota_gib']:.1f} GiB (used={hw['memory_used_gib']:.2f} GiB, fuse={soft_fuse:.1f} GiB) | "
        f"low_load_ok={hw['low_load_ok_for_timing']} | threads={thread_counts}"
    )

    results: Dict[str, Any] = {
        "experiment": "exp9_e2e_latency_audit",
        "probe_mode": bool(probe),
        "hardware_and_cgroup": hw,
        "part_a_isolated_offline_pipeline_and_rss": {
            "dense_m256": {},
            "sparse_csr_full_catalog": {},
        },
        "part_b_online_e2e_breakdown": {
            "positive_cq_workloads": {},
            "fact_bundle_pricing": {},
        },
        "part_c_cold_vs_warm_cache": {
            "positive_cq_cold_vs_warm": {},
            "fact_bundle_cold_vs_warm": {},
        },
        "part_d_concurrency_scaling_primekg": {},
    }

    # -------------------------------------------------------------------------
    # Part (a) + Bundle Part (b2)/(c2) + PrimeKG Part (d): Fresh isolated subprocesses
    # -------------------------------------------------------------------------
    dense_datasets = ["UMLS", "FB15k-237"] if probe else ["UMLS", "Kinship", "FB15k-237", "PrimeKG-Det-1M"]
    sparse_datasets = ["FB15k-237"] if probe else ["FB15k-237", "PrimeKG-Det-1M"]
    tc_csv = ",".join(str(t) for t in thread_counts)

    for ds in dense_datasets:
        check_memory_soft_fuse(soft_fuse, f"exp9:before_dense:{ds}")
        args = ["--worker", "offline_dense", "--dataset", ds, "--threads", tc_csv]
        if probe:
            args.append("--probe")
        res = _run_isolated_worker(args, timeout_sec=900)
        bundle_info = res.pop("bundle_e2e_and_cold_warm", None)
        conc_info = res.pop("concurrency_scaling", None)
        results["part_a_isolated_offline_pipeline_and_rss"]["dense_m256"][ds] = res
        pk = res["isolated_offline_peak_rss"]
        print(
            f"[Part A Dense - {ds}] |C|={res['canonical_triples']:,}, |R_gnd|={res['ground_derivations']:,} | "
            f"TSV={res['tsv_load_sec']:.3f}s, Rule={res['rule_load_or_mine_sec']:.3f}s, "
            f"Closure={res['datalog_closure_sec']:.3f}s, ConeCut={res['stage1_conecut_sec']:.3f}s, "
            f"SepCut={res['stage1_sepcut_sec']:.3f}s (+{res['added_sepcuts']}), Stage2={res['stage2_synthesis_sec']:.3f}s | "
            f"Isolated VmHWM={pk['vm_hwm_gib']:.3f} GiB ({pk['vm_hwm_mb']:.1f} MiB), ru_maxrss={pk['ru_maxrss_gib']:.3f} GiB"
        )
        if bundle_info is not None:
            results["part_b_online_e2e_breakdown"]["fact_bundle_pricing"][f"{ds}_dense_m256"] = bundle_info
            results["part_c_cold_vs_warm_cache"]["fact_bundle_cold_vs_warm"][f"{ds}_dense_m256"] = {
                "cold_start": bundle_info["cold_start"],
                "warm_after_150_list": bundle_info["warm_preindexed_int32_list"],
                "warm_after_150_ndarray": bundle_info["warm_preindexed_int32_ndarray"],
            }
            print(
                f"  [Bundle {ds} Dense] cold#1={bundle_info['cold_start']['cold_first_call_us']:.2f}us, "
                f"cold100 P50={bundle_info['cold_start']['cold_first_100_distinct']['p50_us']:.2f}us | "
                f"warm P50/P99={bundle_info['warm_preindexed_int32_list']['p50_us']:.2f}/{bundle_info['warm_preindexed_int32_list']['p99_us']:.2f}us | "
                f"dict_lookup P50={bundle_info['string_triple_dict_lookup_only']['p50_us']:.2f}us | "
                f"JSON-triples E2E P50={bundle_info['local_json_triples_payload']['e2e_local_json_triples']['p50_us']:.2f}us"
            )
        if conc_info is not None:
            results["part_d_concurrency_scaling_primekg"]["PrimeKG-Det-1M_dense_m256"] = conc_info
            mt_str = ", ".join(
                f"{k}T:{v['aggregate_qps']:,.0f}qps(P50={v['per_request_p50_us']:.1f}us,P99={v['per_request_p99_us']:.1f}us)"
                for k, v in conc_info["multithread_python_ctypes"].items()
            )
            print(f"  [Part D Dense Multi-Thread] {mt_str}")
            if conc_info["multiprocess_readonly_fork_cow"]:
                mp_str = ", ".join(
                    f"{k}P:{v['aggregate_qps']:,.0f}qps(P50={v['per_request_p50_us']:.1f}us)"
                    for k, v in conc_info["multiprocess_readonly_fork_cow"].items()
                )
                print(f"  [Part D Dense ReadOnly-Fork] {mp_str}")

    for ds in sparse_datasets:
        check_memory_soft_fuse(soft_fuse, f"exp9:before_sparse:{ds}")
        args = ["--worker", "offline_sparse", "--dataset", ds, "--threads", tc_csv]
        if probe:
            args.append("--probe")
        res_sp = _run_isolated_worker(args, timeout_sec=900)
        bundle_sp = res_sp.pop("bundle_e2e_and_cold_warm", None)
        conc_sp = res_sp.pop("concurrency_scaling", None)
        results["part_a_isolated_offline_pipeline_and_rss"]["sparse_csr_full_catalog"][ds] = res_sp
        pk = res_sp["isolated_offline_peak_rss"]
        print(
            f"[Part A Sparse-CSR - {ds}] m_tot={res_sp['total_cuts_m']:,} | "
            f"TSV={res_sp['tsv_load_sec']:.3f}s, Rule={res_sp['rule_load_or_mine_sec']:.3f}s, "
            f"Closure={res_sp['datalog_closure_sec']:.3f}s, SparseBuild={res_sp['sparse_csr_build_sec']:.3f}s, "
            f"SparseCal={res_sp['sparse_csr_calibration_sec']:.3f}s | "
            f"Isolated VmHWM={pk['vm_hwm_gib']:.3f} GiB ({pk['vm_hwm_mb']:.1f} MiB), ru_maxrss={pk['ru_maxrss_gib']:.3f} GiB"
        )
        if bundle_sp is not None:
            results["part_b_online_e2e_breakdown"]["fact_bundle_pricing"][f"{ds}_sparse_csr"] = bundle_sp
            results["part_c_cold_vs_warm_cache"]["fact_bundle_cold_vs_warm"][f"{ds}_sparse_csr"] = {
                "cold_start": bundle_sp["cold_start"],
                "warm_after_150_list": bundle_sp["warm_preindexed_int32_list"],
                "warm_after_150_ndarray": bundle_sp["warm_preindexed_int32_ndarray"],
            }
            print(
                f"  [Bundle {ds} Sparse] cold#1={bundle_sp['cold_start']['cold_first_call_us']:.2f}us, "
                f"cold100 P50={bundle_sp['cold_start']['cold_first_100_distinct']['p50_us']:.2f}us | "
                f"warm P50/P99={bundle_sp['warm_preindexed_int32_list']['p50_us']:.2f}/{bundle_sp['warm_preindexed_int32_list']['p99_us']:.2f}us | "
                f"dict_lookup P50={bundle_sp['string_triple_dict_lookup_only']['p50_us']:.2f}us | "
                f"JSON-triples E2E P50={bundle_sp['local_json_triples_payload']['e2e_local_json_triples']['p50_us']:.2f}us"
            )
        if conc_sp is not None:
            results["part_d_concurrency_scaling_primekg"]["PrimeKG-Det-1M_sparse_csr"] = conc_sp
            mt_str = ", ".join(
                f"{k}T:{v['aggregate_qps']:,.0f}qps(P50={v['per_request_p50_us']:.1f}us,P99={v['per_request_p99_us']:.1f}us)"
                for k, v in conc_sp["multithread_python_ctypes"].items()
            )
            print(f"  [Part D Sparse Multi-Thread] {mt_str}")
            if conc_sp["multiprocess_readonly_fork_cow"]:
                mp_str = ", ".join(
                    f"{k}P:{v['aggregate_qps']:,.0f}qps(P50={v['per_request_p50_us']:.1f}us)"
                    for k, v in conc_sp["multiprocess_readonly_fork_cow"].items()
                )
                print(f"  [Part D Sparse ReadOnly-Fork] {mp_str}")

    # -------------------------------------------------------------------------
    # Part (b1) + (c1): Positive CQ Fine-Grained E2E Breakdown & Controlled Cold-vs-Warm
    # -------------------------------------------------------------------------
    cq_datasets = ["UMLS"] if probe else ["UMLS", "Kinship", "FB15k-237"]
    n_cold_reps = 1 if probe else 3

    for ds in cq_datasets:
        check_memory_soft_fuse(soft_fuse, f"exp9:before_cq:{ds}")
        # Step 1: Generate exact exp2 CQ specs & calibrated pricer ONCE in an isolated preparation subprocess
        with tempfile.NamedTemporaryFile(prefix=f"exp9_pricer_{ds}_", suffix=".npz", delete=False) as tf_pr:
            pricer_cache_path = Path(tf_pr.name)
        spec_obj = _run_isolated_worker(
            ["--worker", "gen_cq_specs", "--dataset", ds, "--pricer-cache", str(pricer_cache_path)],
            timeout_sec=300,
        )
        with tempfile.NamedTemporaryFile(prefix=f"exp9_cq_{ds}_", suffix=".json", delete=False) as tf_spec:
            spec_path = Path(tf_spec.name)
            tf_spec.write(json.dumps(spec_obj).encode("utf-8"))

        try:
            cold_runs: List[Dict[str, Any]] = []
            warm_payload: Optional[Dict[str, Any]] = None
            for rep in range(n_cold_reps):
                is_last = (rep == n_cold_reps - 1)
                w_args = [
                    "--worker",
                    "cq_cold_warm",
                    "--dataset",
                    ds,
                    "--cq-spec",
                    str(spec_path),
                    "--pricer-cache",
                    str(pricer_cache_path),
                ]
                if is_last:
                    w_args.append("--run-warm")
                if probe:
                    w_args.append("--probe")
                w_out = _run_isolated_worker(w_args, timeout_sec=600)
                cold_runs.append(w_out)
                if is_last:
                    warm_payload = w_out

            assert warm_payload is not None
            results["part_b_online_e2e_breakdown"]["positive_cq_workloads"][ds] = {
                "num_30_2hop_generated": int(spec_obj["num_30_2hop"]),
                "num_90_1to3hop_generated": int(spec_obj["num_90_1to3hop"]),
                "duckdb_init_sec": float(warm_payload["duckdb_init_sec"]),
                "warm_30_2hop": warm_payload["warm_30_2hop"],
                "warm_90_1to3hop": warm_payload["warm_90_1to3hop"],
            }
            cold_agg = aggregate_cold_cq_runs(cold_runs)
            results["part_c_cold_vs_warm_cache"]["positive_cq_cold_vs_warm"][ds] = {
                "cold_isolated_processes": cold_agg,
                "warm_30_2hop_summary": {
                    "duckdb_sql_exec_only": warm_payload["warm_30_2hop"]["duckdb_sql_exec_only"],
                    "python_witness_provenance_only": warm_payload["warm_30_2hop"]["python_witness_provenance_only"],
                    "cq_hit_words_mask_only": warm_payload["warm_30_2hop"]["cq_hit_words_mask_only"],
                    "c99_price_from_hit_words_only": warm_payload["warm_30_2hop"]["c99_price_from_hit_words_only"],
                    "e2e_total": warm_payload["warm_30_2hop"]["e2e_total"],
                },
            }
            w30 = warm_payload["warm_30_2hop"]
            w90 = warm_payload["warm_90_1to3hop"]
            print(
                f"[Part B/C CQ - {ds}] DuckDB_init={cold_agg['duckdb_init_sec_mean']:.3f}s | "
                f"Cold#1 E2E={cold_agg['very_first_query_cold_mean']['e2e_total_us']:.1f}us, "
                f"Cold30 P50={cold_agg['cold_first_pass_30_2hop_avg']['e2e_total']['p50_us_avg']:.1f}us | "
                f"Warm30 P50(SQL={w30['duckdb_sql_exec_only']['p50_us']:.1f}, Prov={w30['python_witness_provenance_only']['p50_us']:.1f}, "
                f"Mask={w30['cq_hit_words_mask_only']['p50_us']:.1f}, C={w30['c99_price_from_hit_words_only']['p50_us']:.2f}, "
                f"E2E={w30['e2e_total']['p50_us']:.1f}us, P99={w30['e2e_total']['p99_us']:.1f}us) | "
                f"Warm90 P50/P99(Mask={w90['cq_hit_words_mask_only']['p50_us']:.1f}/{w90['cq_hit_words_mask_only']['p99_us']:.1f}us, "
                f"C={w90['c99_price_from_hit_words_only']['p50_us']:.2f}/{w90['c99_price_from_hit_words_only']['p99_us']:.2f}us, "
                f"E2E={w90['e2e_total']['p50_us']:.1f}/{w90['e2e_total']['p99_us']:.1f}us)"
            )
        finally:
            for p_tmp in (spec_path, pricer_cache_path):
                try:
                    p_tmp.unlink(missing_ok=True)
                except Exception:
                    pass

    results["total_elapsed_sec"] = float(time.perf_counter() - t_all)
    ds_shapes = {
        ds_k: (int(v["canonical_triples"]), int(v["ground_derivations"]))
        for ds_k, v in results["part_a_isolated_offline_pipeline_and_rss"]["dense_m256"].items()
    }
    results["lineage"] = build_run_lineage(ds_shapes)

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = "exp9_e2e_latency_audit_probe.json" if probe else "exp9_e2e_latency_audit.json"
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Exp9 Done] Total elapsed: {results['total_elapsed_sec']:.1f}s | Saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 9: Isolated E2E Latency, RSS, Cold-Warm & Concurrency Audit")
    parser.add_argument("--probe", action="store_true", help="Run fast single-slice pre-run probe")
    parser.add_argument("--worker", type=str, default=None, choices=["offline_dense", "offline_sparse", "gen_cq_specs", "cq_cold_warm"])
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--threads", type=str, default="1,2,4,8,16")
    parser.add_argument("--cq-spec", type=str, default=None)
    parser.add_argument("--pricer-cache", type=str, default=None)
    parser.add_argument("--run-warm", action="store_true")
    parser.add_argument("--worker-out", type=str, default=None)
    args = parser.parse_args()

    if args.worker is None:
        run_orchestrator(probe=args.probe)
        return

    assert args.worker_out is not None and args.dataset is not None
    tc = [int(x) for x in args.threads.split(",") if x.strip()]
    pc_path = Path(args.pricer_cache) if args.pricer_cache else None
    if args.worker == "offline_dense":
        res = worker_offline_dense(args.dataset, probe=args.probe, thread_counts=tc)
    elif args.worker == "offline_sparse":
        res = worker_offline_sparse(args.dataset, probe=args.probe, thread_counts=tc)
    elif args.worker == "gen_cq_specs":
        res = generate_exp2_cq_specs(args.dataset, pricer_cache_path=pc_path)
    elif args.worker == "cq_cold_warm":
        assert args.cq_spec is not None
        res = worker_cq_cold_warm(
            args.dataset, Path(args.cq_spec), run_warm=args.run_warm, probe=args.probe, pricer_cache_path=pc_path
        )
    else:
        raise ValueError(f"Unknown worker: {args.worker}")

    Path(args.worker_out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
