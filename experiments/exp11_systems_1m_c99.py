#!/usr/bin/env python3
"""
Experiment 11 (Stage 3B): Solo Low-Load Native C99 `SBMS-ME` Latency, 16-Process QPS,
Memory Breakdown, DuckDB CQ E2E Breakdown, Dynamic DRed + `OrderCut + SBMS-ME` Maintenance,
and Cold-Start / `(R_act, |J|)` Scaling Audit (up to 1M+ Triples `SF-1M` & `PrimeKG-Det-1M`).

Benchmarking protocol:
  - Dynamically inspects Linux `cgroup v2` CPU/RAM quotas and enforces low-load precondition
    (`C_used <= max(1.0, 0.15 * C_quota)`, `M_used <= 0.65 * M_quota`) before solo `w=1` timing.
  - Enforces `0.75 * M_quota` physical-memory soft fuse (`48 GiB` on a 64 GiB container).
  - Spawns fresh isolated Python subprocesses per dataset/part so `VmHWM` / `ru_maxrss` and
    cold-start measurements have zero cross-dataset memory or cache carryover.
  - Uses 3 independent short trials (reporting exact median + raw per-trial values) for all
    solo `w=1` microsecond timing suites, and verifies exact C99 vs. NumPy parity (`< 1e-11`)
    and `HAS_NATIVE_C_KERNELS == True`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import ctypes
import gc
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.horn_engine import (
    ConjunctiveQuery,
    FirstOrderHornRule,
    HornKG,
    STAR_PROJ_PREFIX,
    apply_dynamic_edge_update,
)
from code.prism_index import (
    HAS_NATIVE_C_KERNELS,
    BuyerDemandSample,
    PRISMBitsetPricer,
    _C_LIB,
    build_prism_index,
    check_memory_soft_fuse,
    estimate_demand_driven_quotas,
    evaluate_acyclic_bgp_cut_masks_yannakakis,
    get_peak_rss_mb,
    pack_cut_subsets_to_words,
    update_prism_index_incremental,
)
from code.prism_solver import learn_prism
from experiments.datasets import (
    DATA_ROOT,
    build_run_lineage,
    build_syn_equity_benchmark,
    build_syn_scalefree_benchmark,
    load_or_prepare_primekg_deterministic_benchmark,
    load_real_kg_benchmark,
)
from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts
from experiments.exp4_systems_and_updates import _generate_realistic_demand_log


# =============================================================================
# 1. Cgroup v2 Telemetry, Low-Load Guard, RSS Snapshot & Timing Utilities
# =============================================================================

def read_cgroup_v2_and_hardware(sample_cpu_sec: float = 1.0) -> Dict[str, Any]:
    """Read live Linux cgroup v2 CPU/RAM quotas and 1s CPU utilization."""
    info: Dict[str, Any] = {
        "os": platform.system(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "has_native_c_kernels": bool(HAS_NATIVE_C_KERNELS),
        "has_sbms_c_kernels": bool(
            _C_LIB is not None
            and hasattr(_C_LIB, "prism_price_from_hit_words_sbms")
            and hasattr(_C_LIB, "prism_price_bitset_sbms")
        ),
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

            if cpu_stat_p.exists() and sample_cpu_sec > 0.0:
                u1 = _read_usage_usec()
                time.sleep(sample_cpu_sec)
                u2 = _read_usage_usec()
                info["cpu_used_1s_cores"] = float(max(0.0, (u2 - u1) / (sample_cpu_sec * 1_000_000.0)))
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


def wait_for_low_load(max_wait_checks: int = 5, sleep_sec: float = 2.0) -> Dict[str, Any]:
    """Sample cgroup load; if momentarily elevated (> 0.15 * C_quota), wait briefly before solo timing."""
    hw = read_cgroup_v2_and_hardware(sample_cpu_sec=1.0)
    checks = 0
    while (not hw["low_load_ok_for_timing"]) and checks < max_wait_checks:
        checks += 1
        time.sleep(sleep_sec)
        hw = read_cgroup_v2_and_hardware(sample_cpu_sec=1.0)
    return hw


def read_process_rss_snapshot() -> Dict[str, float]:
    """Read `ru_maxrss` and Linux `/proc/self/status` `VmHWM` / `VmRSS`."""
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


def _mem_mb_dict(pricer: PRISMBitsetPricer) -> Dict[str, float]:
    bd = pricer.memory_breakdown_bytes()
    return {k.replace("_bytes", "_mb"): float(v / (1024.0 * 1024.0)) for k, v in bd.items()}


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


def measure_latency_3trial_median(
    fn: Callable[[Any], float],
    queries: Sequence[Any],
    warmup: int = 200,
    num_trials: int = 3,
) -> Dict[str, Any]:
    """Run `num_trials` independent short timing trials (after warmup) and return median summary + raw trials."""
    if len(queries) == 0:
        return {"count": 0, "mean_us": 0.0, "p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0, "throughput_qps": 0.0, "trials": []}
    for q in queries[: min(warmup, len(queries))]:
        fn(q)

    trials: List[Dict[str, float]] = []
    n_q = len(queries)
    for _ in range(num_trials):
        lats = np.empty(n_q, dtype=np.float64)
        t_b0 = time.perf_counter()
        for idx, q in enumerate(queries):
            t0 = time.perf_counter_ns()
            fn(q)
            lats[idx] = (time.perf_counter_ns() - t0) / 1000.0
        batch_s = max(time.perf_counter() - t_b0, 1e-9)
        trials.append(summarize_latencies_us(lats, wall_sec=batch_s))

    return {
        "count": int(n_q),
        "num_trials": int(num_trials),
        "mean_us": float(np.median([t["mean_us"] for t in trials])),
        "p50_us": float(np.median([t["p50_us"] for t in trials])),
        "p95_us": float(np.median([t["p95_us"] for t in trials])),
        "p99_us": float(np.median([t["p99_us"] for t in trials])),
        "throughput_qps": float(np.median([t["throughput_qps"] for t in trials])),
        "trials": trials,
    }


def _build_c99_unitprop_fn(kg: HornKG, unit_w: np.ndarray) -> Optional[Callable[[Sequence[int]], float]]:
    """Allocation-free dirty-reset C99 Dowling-Gallier forward-closure sum for C99-vs-C99 comparison."""
    if _C_LIB is None:
        return None
    n_f = kg.num_facts
    n_d = kg.num_derivations
    indptr = np.zeros(n_f + 1, dtype=np.int32)
    flat_d: List[int] = []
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

    w_arr = np.ascontiguousarray(unit_w, dtype=np.float64)
    w_ptr = w_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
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

    # Keep backing arrays alive via closure reference
    _keepalive = (w_arr, indptr, prem_derivs, deriv_heads, init_rem, in_cl, rem_buf, touched_f, touched_d, qbuf)

    def _run_c99_up(q_ids: Sequence[int]) -> float:
        _ = _keepalive
        nq = min(len(q_ids), 256)
        for idx_q in range(nq):
            qbuf[idx_q] = int(q_ids[idx_q])
        return float(c_fn(w_ptr, ip_ptr, pd_ptr, dh_ptr, ir_ptr, q_ptr, nq, cl_ptr, rm_ptr, tf_ptr, td_ptr))

    return _run_c99_up


def _assert_no_nan_inf(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{path}[{idx}]")


# =============================================================================
# 2. Shared Dataset Loader for Part 1 & Part 3
# =============================================================================

def _load_part1_dataset(dataset: str, probe: bool = False) -> Tuple[HornKG, List[FirstOrderHornRule], List[BuyerDemandSample], float, int, Dict[str, Any]]:
    """Load KG, rules, realistic 3-tier calibration demand log, exogenous eps, and base cut budget `m_base`."""
    if dataset == "Syn-Equity":
        kg, _vals, rules, meta = build_syn_equity_benchmark(num_groups=10, firms_per_group=6, seed=42)
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(kg, tids, n_train=240, n_test=80, seed=42)
        return kg, rules, tr_s, float(0.80 * mean_delta), 128, meta

    if dataset == "UMLS":
        kg, _vals, rules, meta = load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(kg, tids, n_train=300, n_test=100, seed=42)
        return kg, rules, tr_s, float(0.80 * mean_delta), 256, meta

    if dataset == "Kinship":
        kg, _vals, rules, meta = load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(kg, tids, n_train=300, n_test=100, seed=42)
        return kg, rules, tr_s, float(0.80 * mean_delta), 256, meta

    if dataset == "FB15k-237":
        kg, _vals, rules, meta = load_real_kg_benchmark(
            "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None,
            include_chain3=True, include_deterministic_star4=True, seed=42,
        )
        tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
        tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(kg, tids, n_train=300, n_test=100, seed=42)
        return kg, rules, tr_s, float(0.80 * mean_delta), 256, meta

    if dataset == "SF-1M":
        target_n = 50_000 if probe else 1_000_000
        kg, _vals, rules, meta = build_syn_scalefree_benchmark(
            target_triples=target_n, rule_density="medium", max_closure_iters=None, seed=42
        )
        deriv_multi = [
            i for i in sorted(kg.derivable_ids)
            if (not kg.is_internal_proj(i)) and any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[i])
        ]
        if len(deriv_multi) >= 10:
            tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(
                kg, deriv_multi[:2000], n_train=260, n_test=80, seed=42
            )
            eps = float(0.80 * mean_delta)
        else:
            tr_s = _generate_realistic_demand_log(kg, n_samples=260, seed=42)
            eps = 4.5
        return kg, rules, tr_s, eps, 256, meta

    if dataset == "PrimeKG-Det-1M":
        kg, _vals, rules, meta = load_or_prepare_primekg_deterministic_benchmark(smoke_test=probe, seed=42)
        deriv_multi = [
            i for i in sorted(kg.derivable_ids)
            if (not kg.is_internal_proj(i)) and any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[i])
        ]
        if len(deriv_multi) >= 10:
            tr_s, _, _, _, mean_delta, _ = generate_three_tier_market_cohorts(
                kg, deriv_multi[:2000], n_train=260, n_test=80, seed=42
            )
            eps = float(0.80 * mean_delta)
        else:
            tr_s = _generate_realistic_demand_log(kg, n_samples=260, seed=42)
            eps = 4.5
        return kg, rules, tr_s, eps, 256, meta

    raise ValueError(f"Unknown dataset: {dataset}")


# =============================================================================
# 3. Part 1 Worker: Native C99 Latency, Cold-Start, 16-Process QPS & Memory
# =============================================================================

_FORK_CTX: Dict[str, Any] = {}


def _mp_qps_worker(args: Tuple[int, int, Any]) -> Tuple[float, List[float], int]:
    wid, reqs_per_worker, barrier = args
    pricer = _FORK_CTX["pricer"]
    queries = _FORK_CTX["queries"]
    ref_prices = _FORK_CTX["ref_prices"]
    n_q = len(queries)

    for i in range(min(150, n_q)):
        pricer.price_ids(queries[i])

    mismatches = 0
    for k in range(min(256, n_q)):
        idx_k = (k + wid * 31) % n_q
        if abs(pricer.price_ids(queries[idx_k]) - ref_prices[idx_k]) > 1e-11:
            mismatches += 1

    barrier.wait()
    lats = np.empty(reqs_per_worker, dtype=np.float64)
    t0 = time.perf_counter()
    for i in range(reqs_per_worker):
        q = queries[(i + wid * 97) % n_q]
        ts = time.perf_counter_ns()
        pricer.price_ids(q)
        lats[i] = (time.perf_counter_ns() - ts) / 1000.0
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return float(elapsed), lats.tolist(), int(mismatches)


def _run_multiprocess_qps(
    pricer: PRISMBitsetPricer,
    queries_nd: Sequence[np.ndarray],
    proc_counts: Sequence[int],
    reqs_per_proc: int,
) -> Dict[str, Any]:
    ref_prices = [float(pricer.price_ids(q)) for q in queries_nd]
    _FORK_CTX["pricer"] = pricer
    _FORK_CTX["queries"] = queries_nd
    _FORK_CTX["ref_prices"] = ref_prices

    out: Dict[str, Any] = {}
    ctx = multiprocessing.get_context("fork")
    try:
        for n_p in proc_counts:
            if n_p == 1:
                bar1 = ctx.Barrier(1)
                el1, lats1, mm1 = _mp_qps_worker((0, reqs_per_proc, bar1))
                assert mm1 == 0
                arr1 = np.asarray(lats1, dtype=np.float64)
                out["1"] = {
                    "num_processes": 1,
                    "total_requests": int(reqs_per_proc),
                    "wall_sec": float(el1),
                    "aggregate_qps": float(reqs_per_proc / max(el1, 1e-9)),
                    "per_request_p50_us": float(np.percentile(arr1, 50)),
                    "per_request_p99_us": float(np.percentile(arr1, 99)),
                    "mismatches": 0,
                }
                continue

            bar = ctx.Barrier(n_p)
            q_out = ctx.Queue()

            def _entry(wid: int) -> None:
                q_out.put(_mp_qps_worker((wid, reqs_per_proc, bar)))

            procs = [ctx.Process(target=_entry, args=(wid,)) for wid in range(n_p)]
            for p in procs:
                p.start()
            w_outs = [q_out.get() for _ in range(n_p)]
            for p in procs:
                p.join()

            max_wall = max(r[0] for r in w_outs)
            total_mm = sum(r[2] for r in w_outs)
            assert total_mm == 0, f"MP mismatch at {n_p}: {total_mm}"
            all_lats = np.concatenate([np.asarray(r[1], dtype=np.float64) for r in w_outs])
            total_reqs = int(n_p * reqs_per_proc)
            out[str(n_p)] = {
                "num_processes": int(n_p),
                "total_requests": total_reqs,
                "wall_sec": float(max_wall),
                "aggregate_qps": float(total_reqs / max(max_wall, 1e-9)),
                "per_request_p50_us": float(np.percentile(all_lats, 50)),
                "per_request_p99_us": float(np.percentile(all_lats, 99)),
                "mismatches": 0,
            }
    finally:
        _FORK_CTX.clear()
    return out


def _verify_8thread_safety(pricer: PRISMBitsetPricer, queries_list: Sequence[List[int]]) -> int:
    """Confirm 0 mismatches across 8 concurrent reader threads on shared PRISMBitsetPricer."""
    n_chk = min(128, len(queries_list))
    refs = [float(pricer.price_ids(queries_list[i])) for i in range(n_chk)]
    mm_per_t = [0] * 8
    barrier = threading.Barrier(8)

    def _th(tid: int) -> None:
        barrier.wait()
        mm = 0
        for k in range(n_chk):
            idx = (k + tid * 17) % n_chk
            if abs(pricer.price_ids(queries_list[idx]) - refs[idx]) > 1e-11:
                mm += 1
        mm_per_t[tid] = mm

    threads = [threading.Thread(target=_th, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    total_mm = int(sum(mm_per_t))
    assert total_mm == 0, f"8-thread safety failure: {total_mm} mismatches!"
    return total_mm


def worker_part1_dataset(dataset: str, proc_counts: Sequence[int], probe: bool) -> Dict[str, Any]:
    """Fresh isolated subprocess for Part 1 + Cold-Start on a single dataset."""
    assert HAS_NATIVE_C_KERNELS, "HAS_NATIVE_C_KERNELS must be True!"
    t_load0 = time.perf_counter()
    kg, _rules, cal_dem, eps_arb, m_base, ds_meta = _load_part1_dataset(dataset, probe=probe)
    load_and_closure_sec = time.perf_counter() - t_load0

    # Stage 1: ConeCut
    t_s1 = time.perf_counter()
    idx_base, _, diag_s1 = build_prism_index(kg, fact_values=None, demand_samples=cal_dem, num_samples=m_base, seed=42)
    stage1_build_sec = time.perf_counter() - t_s1

    # Stage 2A: Flagship Plan A — CloPrice (SBMS-ME + OrderCut)
    st_sbms: Dict[str, Any] = {}
    t_sb0 = time.perf_counter()
    p_sbms = learn_prism(
        idx_base,
        cal_dem,
        kg=kg,
        eps_arb=eps_arb,
        mode="cloprice_qcsp",
        splitter_rate=0.15,
        enforce_time_limit=True,
        time_limit=10.0 if probe else 20.0,
        stats_out=st_sbms,
    )
    sbms_cal_sec = time.perf_counter() - t_sb0

    # Stage 2B: Legacy Eq. (5) — CloPrice-Legacy (prism_full)
    st_leg: Dict[str, Any] = {}
    t_lg0 = time.perf_counter()
    p_leg = learn_prism(
        idx_base,
        cal_dem,
        kg=kg,
        eps_arb=eps_arb,
        mode="prism_full",
        splitter_rate=0.15,
        enforce_time_limit=True,
        time_limit=10.0 if probe else 20.0,
        stats_out=st_leg,
    )
    leg_cal_sec = time.perf_counter() - t_lg0

    assert p_sbms._use_sbms_kernel and p_sbms.synergy_mode == "maxitive"

    # Build query workloads BEFORE any `price_ids` call on `p_sbms` / `p_leg` (preserves pure cold start!)
    rng = np.random.default_rng(2026)
    vis_ids = np.asarray(kg.visible_fact_ids(), dtype=np.int64)
    n_cold = 50 if probe else 100
    n_warm = 1500 if probe else 5000
    cold_qs = [rng.choice(vis_ids, size=int(rng.integers(2, 8)), replace=False).tolist() for _ in range(n_cold)]
    gen_qs_list = [rng.choice(vis_ids, size=int(rng.integers(2, 8)), replace=False).tolist() for _ in range(n_warm)]
    gen_qs_nd = [np.asarray(q, dtype=np.int32) for q in gen_qs_list]

    # Active-demand-region queries (directly exercise active R_act popcounts + early-exit |J| hits!)
    dem_qs_unique = [list(s.query_ids) for s in cal_dem if len(s.query_ids) >= 1]
    act_qs_list = [dem_qs_unique[int(rng.integers(0, len(dem_qs_unique)))] for _ in range(n_warm)]
    act_qs_nd = [np.asarray(q, dtype=np.int32) for q in act_qs_list]

    # 1. Controlled Cold-Start pass (ZERO prior `price_ids` calls on `p_sbms` / `p_leg`)
    def _cold_pass(pr: PRISMBitsetPricer) -> Dict[str, Any]:
        lats = np.empty(len(cold_qs), dtype=np.float64)
        t0 = time.perf_counter()
        for idx, q in enumerate(cold_qs):
            ts = time.perf_counter_ns()
            pr.price_ids(q)
            lats[idx] = (time.perf_counter_ns() - ts) / 1000.0
        wall = max(time.perf_counter() - t0, 1e-9)
        return {
            "cold_first_call_us": float(lats[0]),
            "cold_first_n_distinct": summarize_latencies_us(lats, wall_sec=wall),
        }

    sbms_cold = _cold_pass(p_sbms)
    leg_cold = _cold_pass(p_leg)

    # 2. Solo w=1 Warm Latencies (3 trials median) — General catalog & Active demand-region
    n_trials = 2 if probe else 3
    warmup_n = 100 if probe else 200
    sbms_gen_list = measure_latency_3trial_median(p_sbms.price_ids, gen_qs_list, warmup=warmup_n, num_trials=n_trials)
    sbms_gen_nd = measure_latency_3trial_median(p_sbms.price_ids, gen_qs_nd, warmup=warmup_n, num_trials=n_trials)
    sbms_act_list = measure_latency_3trial_median(p_sbms.price_ids, act_qs_list, warmup=warmup_n, num_trials=n_trials)
    sbms_act_nd = measure_latency_3trial_median(p_sbms.price_ids, act_qs_nd, warmup=warmup_n, num_trials=n_trials)

    leg_gen_list = measure_latency_3trial_median(p_leg.price_ids, gen_qs_list, warmup=warmup_n, num_trials=n_trials)
    leg_gen_nd = measure_latency_3trial_median(p_leg.price_ids, gen_qs_nd, warmup=warmup_n, num_trials=n_trials)
    leg_act_list = measure_latency_3trial_median(p_leg.price_ids, act_qs_list, warmup=warmup_n, num_trials=n_trials)
    leg_act_nd = measure_latency_3trial_median(p_leg.price_ids, act_qs_nd, warmup=warmup_n, num_trials=n_trials)

    # Apples-to-apples C99 Online UnitProp (closure-at-query-time) comparison
    n_facts_tot = int(kg.num_facts)
    n_deriv_only = int(len(kg.derived_only_ids))
    n_derivs_tot = int(kg.num_derivations)
    unit_w = np.ones(n_facts_tot, dtype=np.float64)
    c99_up_fn = _build_c99_unitprop_fn(kg, unit_w)
    up_qs = gen_qs_list[: (200 if probe else 500)]
    c99_up_lat = (
        measure_latency_3trial_median(c99_up_fn, up_qs, warmup=30, num_trials=n_trials)
        if c99_up_fn is not None
        else None
    )

    # Capture isolated true peak RSS before releasing offline KG and forking read-only QPS workers
    rss_snap = read_process_rss_snapshot()

    # 3. Exact C99 vs NumPy parity check (< 1e-11) on both general and active queries
    max_parity_diff = 0.0
    for q in gen_qs_list[:40] + act_qs_list[:40]:
        vc = p_sbms.price_ids(q)
        vn = p_sbms._price_from_hit_words_numpy(p_sbms.hit_words_ids(q))
        max_parity_diff = max(max_parity_diff, abs(vc - vn))
    assert max_parity_diff < 1e-11, f"SBMS-ME C99 vs NumPy parity diff={max_parity_diff}"

    # Free offline KG prior to multi-process fork so 16 read-only workers incur minimal CoW memory
    del kg, c99_up_fn, unit_w, idx_base, cal_dem
    gc.collect()

    # 4. 8-thread read-only thread safety + Multi-process (up to 16P) QPS scaling
    sbms_8t_mm = _verify_8thread_safety(p_sbms, gen_qs_list)
    leg_8t_mm = _verify_8thread_safety(p_leg, gen_qs_list)

    reqs_pp = 2000 if probe else 10000
    sbms_mp_qps = _run_multiprocess_qps(p_sbms, gen_qs_list[:2048], proc_counts, reqs_pp)
    leg_mp_qps = _run_multiprocess_qps(p_leg, gen_qs_list[:2048], proc_counts, reqs_pp)

    return {
        "dataset": dataset,
        "canonical_triples": n_facts_tot,
        "derived_only_triples": n_deriv_only,
        "ground_derivations": n_derivs_tot,
        "eps_arb": float(eps_arb),
        "m_base": int(m_base),
        "load_and_closure_sec": float(load_and_closure_sec),
        "closure_ground_sec_meta": float(ds_meta.get("closure_ground_sec", 0.0)),
        "stage1_conecut_sec": float(stage1_build_sec),
        "mean_cone_size": float(diag_s1.mean_cone_size),
        "has_native_c_kernels": bool(HAS_NATIVE_C_KERNELS),
        "c99_vs_numpy_max_abs_diff": float(max_parity_diff),
        "isolated_peak_rss": rss_snap,
        "cloprice_sbms_me": {
            "m_final": int(p_sbms.num_samples),
            "added_sepcuts": int(st_sbms.get("added_sepcuts", 0)),
            "added_ordercuts": int(st_sbms.get("added_ordercuts", 0)),
            "spurious_order_before": st_sbms.get("spurious_order_before"),
            "spurious_order_after": st_sbms.get("spurious_order_after"),
            "R_act": int(len(p_sbms.sub_features)),
            "num_jump_patterns": int(len(p_sbms.gamma)),
            "stage2_cal_sec": float(sbms_cal_sec),
            "mip_gap": float(st_sbms.get("mip_gap", 0.0)),
            "stop_status": str(st_sbms.get("stop_status", "unknown")),
            "incumbent_source": str(st_sbms.get("incumbent_source", "unknown")),
            "memory_bytes": int(p_sbms.memory_bytes()),
            "memory_breakdown_mb": _mem_mb_dict(p_sbms),
            "cold_start": sbms_cold,
            "w1_general_catalog_list": sbms_gen_list,
            "w1_general_catalog_int32": sbms_gen_nd,
            "w1_active_demand_list": sbms_act_list,
            "w1_active_demand_int32": sbms_act_nd,
            "thread_safety_8t_mismatches": int(sbms_8t_mm),
            "multiprocess_qps": sbms_mp_qps,
        },
        "cloprice_legacy_eq5": {
            "m_final": int(p_leg.num_samples),
            "added_sepcuts": int(p_leg.num_samples - m_base),
            "num_conjunctions": int(len(p_leg.conjunctions)),
            "max_conj_order": int(max((len(c) for c in p_leg.conjunctions), default=1)),
            "stage2_cal_sec": float(leg_cal_sec),
            "regime_used": str(st_leg.get("regime_used", "unknown")),
            "memory_bytes": int(p_leg.memory_bytes()),
            "memory_breakdown_mb": _mem_mb_dict(p_leg),
            "cold_start": leg_cold,
            "w1_general_catalog_list": leg_gen_list,
            "w1_general_catalog_int32": leg_gen_nd,
            "w1_active_demand_list": leg_act_list,
            "w1_active_demand_int32": leg_act_nd,
            "thread_safety_8t_mismatches": int(leg_8t_mm),
            "multiprocess_qps": leg_mp_qps,
        },
        "online_unitprop_c99_closure": c99_up_lat,
    }


# =============================================================================
# 4. Part 2 Worker: DuckDB CQ E2E Latency Breakdown (SBMS-ME vs Legacy + Yannakakis)
# =============================================================================

def _generate_cqs_for_dataset(kg: HornKG, tids: Sequence[int], tr_s: Sequence[BuyerDemandSample], valid_targets: Sequence[int], probe: bool) -> Tuple[List[Tuple[str, ConjunctiveQuery]], List[Tuple[str, ConjunctiveQuery]]]:
    """Generate exact 30 2-hop CQs and 90 1-3 hop CQs matching `exp2` & `exp9`."""
    rng_30 = np.random.default_rng(42)
    active_fids = list(dict.fromkeys(list(valid_targets) + [int(x) for s in tr_s for x in s.query_ids]))
    bg_fids = [int(t) for t in tids[:90] if not kg.is_internal_proj(int(t))] + [
        i for i in sorted(kg.base_ids) if not kg.is_internal_proj(i)
    ][:90]
    rng_30.shuffle(bg_fids)
    cand_fids = list(dict.fromkeys(active_fids + bg_fids))

    cap_30 = 10 if probe else 30
    cap_per_hop = 5 if probe else 30

    cqs_30: List[Tuple[str, ConjunctiveQuery]] = []
    for fid in cand_fids:
        if len(cqs_30) >= cap_30:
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
                    cqs_30.append(("2-hop", cq2))
                    break

    cqs_90: List[Tuple[str, ConjunctiveQuery]] = []
    # 1-hop
    for fid in cand_fids:
        if sum(1 for k, _ in cqs_90 if k == "1-hop") >= cap_per_hop:
            break
        s_c, r1, _ = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        cq1 = ConjunctiveQuery(("?o",), ((s_c, r1, "?o"),), name="cq_1hop")
        if len(kg.evaluate_cq_duckdb_provenance(cq1).answers) >= 1:
            cqs_90.append(("1-hop", cq1))
    # 2-hop
    for kind, cq2 in cqs_30[:cap_per_hop]:
        cqs_90.append((kind, cq2))
    # 3-hop
    for fid in cand_fids:
        if sum(1 for k, _ in cqs_90 if k == "3-hop") >= cap_per_hop:
            break
        s_c, r1, y_c = kg.facts[fid]
        if r1.startswith(STAR_PROJ_PREFIX):
            continue
        out_rels = [
            r_k for r_k, mp_s in kg.rel_src_index.items()
            if (not r_k.startswith(STAR_PROJ_PREFIX)) and (y_c in mp_s) and len(mp_s[y_c]) <= 40
        ]
        if len(out_rels) >= 2:
            cq3 = ConjunctiveQuery(("?z", "?w"), ((s_c, r1, "?y"), ("?y", out_rels[0], "?z"), ("?y", out_rels[1], "?w")), name="cq_3hop")
            res3 = kg.evaluate_cq_duckdb_provenance(cq3)
            if len(res3.answers) >= 1 and len(res3.union_fact_ids) <= 4000:
                cqs_90.append(("3-hop", cq3))

    return cqs_30, cqs_90


def _eval_cq_suite_3trials(
    kg: HornKG,
    p_sbms: PRISMBitsetPricer,
    p_leg: PRISMBitsetPricer,
    cqs: Sequence[Tuple[str, ConjunctiveQuery]],
    num_passes_per_trial: int,
    num_trials: int,
    include_yannakakis: bool,
) -> Dict[str, Any]:
    # Warm up DuckDB and both pricers
    for _k, cq in cqs:
        res = kg.evaluate_cq_duckdb_provenance(cq)
        p_sbms.price_cq_provenance(res)
        p_leg.price_cq_provenance(res)

    trial_summaries: List[Dict[str, Any]] = []
    max_sbms_parity_diff = 0.0
    max_yan_parity_diff = 0.0

    for t_idx in range(num_trials):
        sql_exec, prov_ext, mask_sbms, ck_sbms, ck_leg, e2e_sbms, e2e_leg = [], [], [], [], [], [], []
        yan_dp, yan_ck, yan_tot = [], [], []
        by_hop: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

        for p_idx in range(num_passes_per_trial):
            for kind, cq in cqs:
                td: Dict[str, float] = {}
                t_all0 = time.perf_counter_ns()
                res = kg.evaluate_cq_duckdb_provenance(cq, timing_out=td)
                t_m0 = time.perf_counter_ns()
                hw_s = p_sbms.cq_hit_words(res)
                t_m1 = time.perf_counter_ns()
                val_s = p_sbms._price_from_hit_words(hw_s)
                t_m2 = time.perf_counter_ns()

                hw_l = p_leg.cq_hit_words(res)
                t_l1 = time.perf_counter_ns()
                _val_l = p_leg._price_from_hit_words(hw_l)
                t_l2 = time.perf_counter_ns()

                se_u = float(td["sql_exec_us"])
                pe_u = float(td["provenance_extract_us"])
                mb_s = (t_m1 - t_m0) / 1000.0
                ck_s = (t_m2 - t_m1) / 1000.0
                ck_l = (t_l2 - t_l1) / 1000.0
                tot_s = (t_m2 - t_all0) / 1000.0
                tot_l = ((t_m0 - t_all0) + (t_l2 - t_m2)) / 1000.0

                sql_exec.append(se_u)
                prov_ext.append(pe_u)
                mask_sbms.append(mb_s)
                ck_sbms.append(ck_s)
                ck_leg.append(ck_l)
                e2e_sbms.append(tot_s)
                e2e_leg.append(tot_l)

                by_hop[kind]["sql_exec_us"].append(se_u)
                by_hop[kind]["prov_extract_us"].append(pe_u)
                by_hop[kind]["cq_hit_words_us"].append(mb_s)
                by_hop[kind]["c99_sbms_us"].append(ck_s)
                by_hop[kind]["e2e_sbms_us"].append(tot_s)

                if t_idx == 0 and p_idx == 0:
                    val_np = p_sbms._price_from_hit_words_numpy(hw_s)
                    max_sbms_parity_diff = max(max_sbms_parity_diff, abs(val_s - val_np))

                if include_yannakakis:
                    ty0 = time.perf_counter_ns()
                    y_out = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq, p_sbms)
                    ty1 = time.perf_counter_ns()
                    if y_out is not None:
                        val_y = p_sbms._price_from_hit_words(y_out[1])
                        ty2 = time.perf_counter_ns()
                        yan_dp.append((ty1 - ty0) / 1000.0)
                        yan_ck.append((ty2 - ty1) / 1000.0)
                        yan_tot.append((ty2 - ty0) / 1000.0)
                        if t_idx == 0 and p_idx == 0:
                            max_yan_parity_diff = max(max_yan_parity_diff, abs(val_s - val_y))

        t_sum: Dict[str, Any] = {
            "duckdb_sql_exec_only": summarize_latencies_us(sql_exec),
            "python_witness_provenance_only": summarize_latencies_us(prov_ext),
            "cq_hit_words_mask_only": summarize_latencies_us(mask_sbms),
            "c99_sbms_price_from_hit_words_only": summarize_latencies_us(ck_sbms),
            "c99_legacy_price_from_hit_words_only": summarize_latencies_us(ck_leg),
            "e2e_total_sbms": summarize_latencies_us(e2e_sbms),
            "e2e_total_legacy": summarize_latencies_us(e2e_leg),
            "by_hop_kind": {
                k: {st: summarize_latencies_us(vs) for st, vs in d_st.items()}
                for k, d_st in sorted(by_hop.items())
            },
        }
        if include_yannakakis and yan_tot:
            t_sum["yannakakis_dp_only"] = summarize_latencies_us(yan_dp)
            t_sum["yannakakis_c99_sbms_only"] = summarize_latencies_us(yan_ck)
            t_sum["yannakakis_e2e_total"] = summarize_latencies_us(yan_tot)
        trial_summaries.append(t_sum)

    assert max_sbms_parity_diff < 1e-11, f"CQ SBMS C99 vs NumPy mismatch: {max_sbms_parity_diff}"
    assert max_yan_parity_diff < 1e-11, f"CQ Yannakakis vs DuckDB mismatch: {max_yan_parity_diff}"

    def _med_stage(key: str) -> Dict[str, float]:
        return {
            "mean_us": float(np.median([ts[key]["mean_us"] for ts in trial_summaries])),
            "p50_us": float(np.median([ts[key]["p50_us"] for ts in trial_summaries])),
            "p95_us": float(np.median([ts[key]["p95_us"] for ts in trial_summaries])),
            "p99_us": float(np.median([ts[key]["p99_us"] for ts in trial_summaries])),
            "p50_ms": float(np.median([ts[key]["p50_us"] for ts in trial_summaries]) / 1000.0),
            "p99_ms": float(np.median([ts[key]["p99_us"] for ts in trial_summaries]) / 1000.0),
        }

    e2e_s = _med_stage("e2e_total_sbms")
    ck_s_med = _med_stage("c99_sbms_price_from_hit_words_only")
    mask_med = _med_stage("cq_hit_words_mask_only")

    out: Dict[str, Any] = {
        "num_queries": int(len(cqs)),
        "num_trials": int(num_trials),
        "passes_per_trial": int(num_passes_per_trial),
        "max_sbms_c99_vs_numpy_diff": float(max_sbms_parity_diff),
        "max_yannakakis_vs_duckdb_diff": float(max_yan_parity_diff),
        "duckdb_sql_exec_only": _med_stage("duckdb_sql_exec_only"),
        "python_witness_provenance_only": _med_stage("python_witness_provenance_only"),
        "cq_hit_words_mask_only": mask_med,
        "c99_sbms_price_from_hit_words_only": ck_s_med,
        "c99_legacy_price_from_hit_words_only": _med_stage("c99_legacy_price_from_hit_words_only"),
        "e2e_total_sbms": e2e_s,
        "e2e_total_legacy": _med_stage("e2e_total_legacy"),
        "sbms_c99_kernel_share_of_e2e_p50_pct": float(100.0 * ck_s_med["p50_us"] / max(e2e_s["p50_us"], 1e-9)),
        "sbms_mask_plus_kernel_share_of_e2e_p50_pct": float(
            100.0 * (mask_med["p50_us"] + ck_s_med["p50_us"]) / max(e2e_s["p50_us"], 1e-9)
        ),
        "sbms_c99_kernel_share_of_e2e_mean_pct": float(100.0 * ck_s_med["mean_us"] / max(e2e_s["mean_us"], 1e-9)),
    }
    if include_yannakakis and "yannakakis_e2e_total" in trial_summaries[0]:
        out["yannakakis_dp_breakdown"] = {
            "yannakakis_dp_only": _med_stage("yannakakis_dp_only"),
            "c99_sbms_price_from_hit_words_only": _med_stage("yannakakis_c99_sbms_only"),
            "yannakakis_e2e_total": _med_stage("yannakakis_e2e_total"),
        }
    return out


def worker_part2_cq_e2e(dataset: str, probe: bool) -> Dict[str, Any]:
    """Fresh isolated subprocess for Part 2 DuckDB CQ E2E latency breakdown."""
    assert HAS_NATIVE_C_KERNELS
    if dataset == "UMLS":
        kg, _vals, _rules, meta = load_real_kg_benchmark("umls", min_support=12, min_confidence=0.82, max_closure_iters=None, seed=42)
        m_cq = 192
    elif dataset == "Kinship":
        kg, _vals, _rules, meta = load_real_kg_benchmark("kinship", min_support=15, min_confidence=0.82, max_closure_iters=None, seed=42)
        m_cq = 192
    elif dataset == "FB15k-237":
        kg, _vals, _rules, meta = load_real_kg_benchmark(
            "fb15k237", min_support=30, min_confidence=0.85, max_closure_iters=None,
            include_chain3=True, include_deterministic_star4=True, seed=42,
        )
        m_cq = 256
    else:
        raise ValueError(f"Unsupported CQ dataset: {dataset}")

    tids = meta.get("amplified_target_ids", sorted(kg.derivable_ids))
    tr_s, _, _, _, mean_delta, valid_targets = generate_three_tier_market_cohorts(kg, tids, seed=42)
    eps = float(0.80 * mean_delta)

    idx_base, _, _ = build_prism_index(kg, fact_values=None, demand_samples=tr_s, num_samples=m_cq, seed=42)
    st_s: Dict[str, Any] = {}
    p_sbms = learn_prism(
        idx_base, tr_s, kg=kg, eps_arb=eps, mode="cloprice_qcsp", splitter_rate=0.15,
        enforce_time_limit=True, time_limit=15.0, stats_out=st_s,
    )
    p_leg = learn_prism(
        idx_base, tr_s, kg=kg, eps_arb=eps, mode="prism_full", splitter_rate=0.15,
        enforce_time_limit=True, time_limit=15.0,
    )

    t_db0 = time.perf_counter()
    con = kg._ensure_duckdb()
    duckdb_init_sec = time.perf_counter() - t_db0
    assert con is not None, "DuckDB is required for Part 2!"

    cqs_30, cqs_90 = _generate_cqs_for_dataset(kg, tids, tr_s, valid_targets, probe=probe)
    n_trials = 2 if probe else 3
    res_30 = _eval_cq_suite_3trials(kg, p_sbms, p_leg, cqs_30, num_passes_per_trial=2 if probe else 3, num_trials=n_trials, include_yannakakis=True)
    res_90 = _eval_cq_suite_3trials(kg, p_sbms, p_leg, cqs_90, num_passes_per_trial=1 if probe else 2, num_trials=n_trials, include_yannakakis=False)

    return {
        "dataset": dataset,
        "canonical_triples": int(kg.num_facts),
        "ground_derivations": int(kg.num_derivations),
        "m_base": int(m_cq),
        "sbms_m_final": int(p_sbms.num_samples),
        "sbms_R_act": int(len(p_sbms.sub_features)),
        "sbms_num_jump_patterns": int(len(p_sbms.gamma)),
        "legacy_m_final": int(p_leg.num_samples),
        "legacy_num_conjunctions": int(len(p_leg.conjunctions)),
        "duckdb_init_sec": float(duckdb_init_sec),
        "warm_30_2hop": res_30,
        "warm_90_1to3hop": res_90,
        "isolated_peak_rss": read_process_rss_snapshot(),
    }


# =============================================================================
# 5. Part 3 Worker: Dynamic Store Maintenance (Bit-Exact DRed + OrderCut + SBMS-ME)
# =============================================================================

def worker_part3_dynamic(dataset: str, probe: bool) -> Dict[str, Any]:
    """Fresh isolated subprocess verifying bit-exact Stage-1 DRed + ConeCut incremental speedup
    and Stage-2 `OrderCut + SBMS-ME` recalibration under tuple deletions, insertions, and mixed updates.
    Uses the exact `exp4` Suite C demand-log protocol (`_generate_realistic_demand_log(n_samples=240)`).
    """
    assert HAS_NATIVE_C_KERNELS
    kg, fo_rules, _cal_tier, _eps_tier, m_samp, _meta = _load_part1_dataset(dataset, probe=probe)
    cal_dem_init = _generate_realistic_demand_log(kg, n_samples=240, seed=42)
    eps_arb = 3.5
    quotas_init = estimate_demand_driven_quotas(kg, cal_dem_init)

    t_init0 = time.perf_counter()
    pricer_init, _, _ = build_prism_index(kg, quotas_init, num_samples=m_samp, seed_mode="local_cone")
    st_init: Dict[str, Any] = {}
    _cal_init = learn_prism(
        pricer_init, cal_dem_init, kg=kg, eps_arb=eps_arb, mode="cloprice_qcsp", splitter_rate=0.15,
        enforce_time_limit=True, time_limit=12.0, stats_out=st_init,
    )
    init_full_sec = time.perf_counter() - t_init0

    base_list = [kg.facts[i] for i in sorted(kg.base_ids)]
    seeds = [42] if probe else ([42, 59] if dataset == "PrimeKG-Det-1M" else [42, 59, 76])
    batch_sz = 5

    # A. Tuple Deletions (`delta = -5`)
    dred_ms_l, bcbs_ms_l, s1_inc_ms_l, s1_full_ms_l = [], [], [], []
    s2_sbms_ms_l, e2e_inc_ms_l, e2e_full_ms_l = [], [], []
    reused_l, aff_l, dc_l, oc_l, r_act_l, j_cnt_l = [], [], [], [], [], []
    all_bit_exact = True

    for s_seed in seeds:
        rng_s = np.random.default_rng(s_seed + batch_sz * 101)
        del_idx = rng_s.choice(len(base_list), size=min(batch_sz, max(1, len(base_list) // 10)), replace=False)
        del_triples = [base_list[int(i)] for i in del_idx]
        del_set = set(del_triples)
        rem_base = [t for t in base_list if t not in del_set]

        # Incremental Stage-1 (DRed + ConeCut)
        t_d0 = time.perf_counter()
        kg_new, delta_c, aff_ids = apply_dynamic_edge_update(kg, fo_rules, deleted_triples=del_triples)
        dred_s = time.perf_counter() - t_d0

        cal_new: List[BuyerDemandSample] = []
        for samp in cal_dem_init:
            mapped = tuple(
                kg_new.fact_to_id[kg.facts[old_fid]]
                for old_fid in samp.query_ids
                if kg.facts[old_fid] in kg_new.fact_to_id
            )
            if mapped:
                cal_new.append(BuyerDemandSample(mapped, samp.valuation, samp.weight))

        quotas_new = np.ones(kg_new.num_facts, dtype=np.float64)
        for fid_n, tr_n in enumerate(kg_new.facts):
            oid = kg.fact_to_id.get(tr_n)
            if oid is not None:
                quotas_new[fid_n] = quotas_init[oid]

        t_b0 = time.perf_counter()
        p_inc, inc_meta = update_prism_index_incremental(pricer_init, kg_new, quotas_new, aff_ids, num_samples=m_samp)
        bcbs_s = time.perf_counter() - t_b0

        # Stage-2 `OrderCut + SBMS-ME` recalibration
        st_rec: Dict[str, Any] = {}
        t_s20 = time.perf_counter()
        p_cal_inc = learn_prism(
            p_inc, cal_new, kg=kg_new, eps_arb=eps_arb, mode="cloprice_qcsp", splitter_rate=0.15,
            enforce_time_limit=True, time_limit=10.0 if probe else 12.0, stats_out=st_rec,
        )
        s2_s = time.perf_counter() - t_s20

        inc_masks_copy = p_inc.masks.copy()
        n_aff = len(aff_ids)
        n_dc = len(delta_c)
        oc_l.append(int(st_rec.get("added_ordercuts", 0)))
        r_act_l.append(int(len(p_cal_inc.sub_features)))
        j_cnt_l.append(int(len(p_cal_inc.gamma)))
        del kg_new, p_inc, p_cal_inc
        gc.collect()

        # Full from-scratch rebuild (`local_cone`)
        t_f0 = time.perf_counter()
        kg_scr = HornKG.from_first_order_rules(rem_base, fo_rules, max_closure_iters=None)
        p_full, _, _ = build_prism_index(kg_scr, quotas_new, num_samples=m_samp, seed_mode="local_cone")
        s1_full_s = time.perf_counter() - t_f0

        bit_exact = bool(np.array_equal(inc_masks_copy, p_full.masks))
        assert bit_exact, f"Dynamic Stage-1 bit-identity failed on {dataset} seed={s_seed}!"
        all_bit_exact = all_bit_exact and bit_exact

        # Estimate both totals with one measured refit. Only the incremental
        # path executes Stage 2. Equal masks do not imply equal runtimes.
        s1_inc_s = dred_s + bcbs_s
        e2e_inc_s = s1_inc_s + s2_s
        e2e_full_s = s1_full_s + s2_s

        del kg_scr, p_full, inc_masks_copy, rem_base
        gc.collect()

        dred_ms_l.append(dred_s * 1000.0)
        bcbs_ms_l.append(bcbs_s * 1000.0)
        s1_inc_ms_l.append(s1_inc_s * 1000.0)
        s1_full_ms_l.append(s1_full_s * 1000.0)
        s2_sbms_ms_l.append(s2_s * 1000.0)
        e2e_inc_ms_l.append(e2e_inc_s * 1000.0)
        e2e_full_ms_l.append(e2e_full_s * 1000.0)
        reused_l.append(float(inc_meta["reused_targets"] / max(inc_meta["active_targets_total"], 1) * 100.0))
        aff_l.append(float(n_aff))
        dc_l.append(float(n_dc))

    mean_s1_inc = float(np.mean(s1_inc_ms_l))
    mean_s1_full = float(np.mean(s1_full_ms_l))
    mean_e2e_inc = float(np.mean(e2e_inc_ms_l))
    mean_e2e_full = float(np.mean(e2e_full_ms_l))

    res: Dict[str, Any] = {
        "dataset": dataset,
        "canonical_triples": int(kg.num_facts),
        "ground_derivations": int(kg.num_derivations),
        "m_samples": int(m_samp),
        "initial_full_build_sec": float(init_full_sec),
        "delete_5": {
            "num_seeds": int(len(seeds)),
            "delta_closure_size_mean": float(np.mean(dc_l)),
            "affected_targets_mean": float(np.mean(aff_l)),
            "unaffected_reused_pct_mean": float(np.mean(reused_l)),
            "dred_closure_ms_mean": float(np.mean(dred_ms_l)),
            "bcbs_inc_ms_mean": float(np.mean(bcbs_ms_l)),
            "stage1_inc_ms_mean": mean_s1_inc,
            "stage1_full_lc_ms_mean": mean_s1_full,
            "stage1_speedup_x": float(mean_s1_full / max(mean_s1_inc, 1e-6)),
            "stage2_ordercut_sbms_recal_ms_mean": float(np.mean(s2_sbms_ms_l)),
            "e2e_inc_ms_mean": mean_e2e_inc,
            "e2e_full_lc_ms_mean": mean_e2e_full,
            "e2e_speedup_x": float(mean_e2e_full / max(mean_e2e_inc, 1e-6)),
            "added_ordercuts_mean": float(np.mean(oc_l)),
            "R_act_mean": float(np.mean(r_act_l)),
            "num_jump_patterns_mean": float(np.mean(j_cnt_l)),
            "bit_identical_to_full_rebuild": bool(all_bit_exact),
        },
    }

    # B. Pure Insertions (+5) and Mixed (+5 ins, -5 del) on UMLS & FB15k-237
    if dataset in ("UMLS", "FB15k-237"):
        rng_m = np.random.default_rng(123)
        holdout_idx = set(int(x) for x in rng_m.choice(len(base_list), size=10, replace=False))
        held_out = [base_list[i] for i in sorted(holdout_idx)]
        kept_base = [base_list[i] for i in range(len(base_list)) if i not in holdout_idx]
        kg0 = HornKG.from_first_order_rules(kept_base, fo_rules, max_closure_iters=None)
        cal0 = _generate_realistic_demand_log(kg0, n_samples=200, seed=42)
        quotas0 = estimate_demand_driven_quotas(kg0, cal0)
        pricer0, _, _ = build_prism_index(kg0, quotas0, num_samples=m_samp, seed_mode="local_cone")

        for mode_label, add_t, del_t in [
            ("insert_5", held_out[:5], []),
            ("mixed_ins5_del5", held_out[5:10], kept_base[:5]),
        ]:
            t_i0 = time.perf_counter()
            kg_u, dc_u, aff_u = apply_dynamic_edge_update(kg0, fo_rules, added_triples=add_t, deleted_triples=del_t)
            q_u = np.ones(kg_u.num_facts, dtype=np.float64)
            for fid_u in range(kg_u.num_facts):
                oid = kg0.fact_to_id.get(kg_u.facts[fid_u])
                if oid is not None:
                    q_u[fid_u] = quotas0[oid]
            p_inc_u, im_u = update_prism_index_incremental(pricer0, kg_u, q_u, aff_u, num_samples=m_samp)
            s1_inc_u = time.perf_counter() - t_i0

            cal_u = []
            for samp in cal0:
                mp = tuple(kg_u.fact_to_id[kg0.facts[o]] for o in samp.query_ids if kg0.facts[o] in kg_u.fact_to_id)
                if mp:
                    cal_u.append(BuyerDemandSample(mp, samp.valuation, samp.weight))
            t_s2u = time.perf_counter()
            st_u: Dict[str, Any] = {}
            _cal_u = learn_prism(
                p_inc_u, cal_u, kg=kg_u, eps_arb=eps_arb, mode="cloprice_qcsp", splitter_rate=0.15,
                enforce_time_limit=True, time_limit=10.0, stats_out=st_u,
            )
            s2_u = time.perf_counter() - t_s2u

            new_base_scr = [t for t in kept_base if t not in set(del_t)] + list(add_t)
            t_f0 = time.perf_counter()
            kg_scr_u = HornKG.from_first_order_rules(new_base_scr, fo_rules, max_closure_iters=None)
            p_full_u, _, _ = build_prism_index(kg_scr_u, q_u, num_samples=m_samp, seed_mode="local_cone")
            s1_full_u = time.perf_counter() - t_f0
            b_ex = bool(np.array_equal(p_inc_u.masks, p_full_u.masks))
            assert b_ex, f"{mode_label} bit-identity failed on {dataset}!"

            res[mode_label] = {
                "delta_closure_size": int(len(dc_u)),
                "affected_targets": int(len(aff_u)),
                "unaffected_reused_pct": float(im_u["reused_targets"] / max(im_u["active_targets_total"], 1) * 100.0),
                "stage1_inc_ms": float(s1_inc_u * 1000.0),
                "stage1_full_lc_ms": float(s1_full_u * 1000.0),
                "stage1_speedup_x": float(s1_full_u / max(s1_inc_u, 1e-6)),
                "stage2_ordercut_sbms_recal_ms": float(s2_u * 1000.0),
                "added_ordercuts": int(st_u.get("added_ordercuts", 0)),
                "bit_identical_to_full_rebuild": bool(b_ex),
            }

    res["isolated_peak_rss"] = read_process_rss_snapshot()
    return res


# =============================================================================
# 6. Part 4 Worker: C99 Latency Sensitivity vs. `R_act` and `|J|`
# =============================================================================

def worker_part4_scaling(probe: bool) -> Dict[str, Any]:
    """Isolated C99 latency sweep across `R_act` and `|J|` at `|C| = 100,000`, `m = 256` (4 words)."""
    assert HAS_NATIVE_C_KERNELS
    rng = np.random.default_rng(777)
    n_facts = 20_000 if probe else 100_000
    m_cuts = 256
    n_words = (m_cuts + 63) // 64

    # Sparse realistic cut-hit density (~4-8 bits per fact so bundles of 2..7 facts hit ~15..45 cuts)
    masks = np.zeros((n_facts, n_words), dtype=np.uint64)
    for w in range(n_words):
        # ~1/16 bit density per word via bitwise AND of 4 uniform uint64 words
        r1 = rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) | (rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) << np.uint64(32))
        r2 = rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) | (rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) << np.uint64(32))
        r3 = rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) | (rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) << np.uint64(32))
        r4 = rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) | (rng.integers(0, 1 << 32, size=n_facts, dtype=np.uint64) << np.uint64(32))
        masks[:, w] = r1 & r2 & r3 & r4
    f2id = {("e", "r", str(i)): i for i in range(min(n_facts, 100))}  # lightweight dict (price_ids uses masks directly)
    weights = rng.uniform(0.05, 0.5, size=m_cuts)

    n_q = 1500 if probe else 5000
    n_trials = 2 if probe else 3
    warmup_n = 100 if probe else 200
    queries_nd = [np.asarray(rng.choice(n_facts, size=int(rng.integers(2, 8)), replace=False), dtype=np.int32) for _ in range(n_q)]
    queries_list = [q.tolist() for q in queries_nd]

    def _make_sub(r_cnt: int) -> Tuple[List[Tuple[Tuple[int, ...], int]], np.ndarray]:
        feats = []
        for _ in range(r_cnt):
            g_sz = int(rng.integers(4, 24))
            grp = tuple(sorted(rng.choice(m_cuts, size=g_sz, replace=False).tolist()))
            cap = int(rng.integers(1, max(2, g_sz // 2)))
            feats.append((grp, cap))
        betas = rng.uniform(0.2, 1.5, size=r_cnt) if r_cnt > 0 else np.empty(0, dtype=np.float64)
        return feats, betas

    def _make_jumps(j_cnt: int, worst_case_miss: bool) -> Tuple[np.ndarray, np.ndarray]:
        if j_cnt == 0:
            return np.zeros((0, n_words), dtype=np.uint64), np.empty(0, dtype=np.float64)
        subsets = []
        for idx in range(j_cnt):
            if worst_case_miss:
                # 12 random bits -> virtually 0% match rate -> forces full scan of all |J| masks
                k_bits = 12
            else:
                # 2-4 bits -> ~30-50% queries early-exit inside jump list
                k_bits = int(rng.integers(2, 5))
            subsets.append(tuple(sorted(rng.choice(m_cuts, size=k_bits, replace=False).tolist())))
        vm = pack_cut_subsets_to_words(subsets, n_words)
        gam = np.linspace(5.0, 0.5, j_cnt, dtype=np.float64)
        return vm, gam

    def _bench_point(r_cnt: int, j_cnt: int, worst_case_miss: bool) -> Dict[str, Any]:
        s_feats, s_betas = _make_sub(r_cnt)
        vm, gam = _make_jumps(j_cnt, worst_case_miss=worst_case_miss)
        pr = PRISMBitsetPricer(
            f2id, masks, weights, gamma=gam, syn_cap=5.0,
            sub_features=s_feats, sub_betas=s_betas,
            synergy_mode="maxitive", virt_masks_override=vm,
        )
        c_nd = measure_latency_3trial_median(pr.price_ids, queries_nd, warmup=warmup_n, num_trials=n_trials)
        c_ls = measure_latency_3trial_median(pr.price_ids, queries_list, warmup=warmup_n, num_trials=n_trials)
        # NumPy baseline on 400 queries + parity check
        np_qs = queries_list[: (150 if probe else 400)]
        np_lat = measure_latency_3trial_median(
            lambda q: pr._price_from_hit_words_numpy(pr.hit_words_ids(q)),
            np_qs,
            warmup=20,
            num_trials=n_trials,
        )
        max_diff = max(
            abs(pr.price_ids(q) - pr._price_from_hit_words_numpy(pr.hit_words_ids(q)))
            for q in np_qs[:50]
        )
        assert max_diff < 1e-11, f"Part 4 parity mismatch: {max_diff}"
        return {
            "R_act": int(len(pr.sub_features)),
            "num_jump_patterns": int(len(pr.gamma)),
            "worst_case_full_scan": bool(worst_case_miss),
            "c99_list_p50_us": float(c_ls["p50_us"]),
            "c99_list_p99_us": float(c_ls["p99_us"]),
            "c99_list_qps": float(c_ls["throughput_qps"]),
            "c99_int32_p50_us": float(c_nd["p50_us"]),
            "c99_int32_p99_us": float(c_nd["p99_us"]),
            "c99_int32_qps": float(c_nd["throughput_qps"]),
            "numpy_p50_us": float(np_lat["p50_us"]),
            "c99_vs_numpy_speedup_x": float(np_lat["p50_us"] / max(c_ls["p50_us"], 1e-9)),
            "max_abs_parity_diff": float(max_diff),
        }

    r_grid = [0, 16, 64] if probe else [0, 8, 16, 32, 64, 128]
    j_grid = [0, 10, 50] if probe else [0, 5, 10, 25, 50, 100, 250]

    sweep_r = {str(r): _bench_point(r, 10, worst_case_miss=False) for r in r_grid}
    sweep_j_typ = {str(j): _bench_point(16, j, worst_case_miss=False) for j in j_grid}
    sweep_j_wc = {str(j): _bench_point(16, j, worst_case_miss=True) for j in j_grid}

    return {
        "n_facts": int(n_facts),
        "m_cuts": int(m_cuts),
        "num_words": int(n_words),
        "num_queries": int(n_q),
        "sweep_R_act_at_J10": sweep_r,
        "sweep_J_typical_at_R16": sweep_j_typ,
        "sweep_J_worst_case_full_scan_at_R16": sweep_j_wc,
        "isolated_peak_rss": read_process_rss_snapshot(),
    }


# =============================================================================
# 7. Subprocess Orchestrator & CLI
# =============================================================================

def _run_isolated_worker(worker_args: List[str], timeout_sec: int = 1200) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix="exp11_worker_", suffix=".json", delete=False) as tf:
        tmp_out = Path(tf.name)
    try:
        cmd = [sys.executable, str(Path(__file__).resolve()), *worker_args, "--worker-out", str(tmp_out)]
        env = os.environ.copy()
        # Scope OMP/BLAS single-thread pinning strictly inside worker subprocesses
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        subprocess.run(cmd, env=env, timeout=timeout_sec, check=True)
        return json.loads(tmp_out.read_text(encoding="utf-8"))
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except Exception:
            pass


def run_orchestrator(probe: bool = False) -> None:
    t_all = time.perf_counter()
    assert HAS_NATIVE_C_KERNELS, "HAS_NATIVE_C_KERNELS must be True before running Exp11!"

    hw = wait_for_low_load(max_wait_checks=3 if probe else 6, sleep_sec=2.0)
    soft_fuse = float(hw["memory_soft_fuse_gib"])
    check_memory_soft_fuse(soft_fuse, "exp11:start")

    max_procs = min(16, int(hw["cpu_avail_cores"]))
    proc_counts = [p for p in (1, 4, 8, 16) if p <= max_procs]
    if 1 not in proc_counts:
        proc_counts = [1]
    if probe:
        proc_counts = [p for p in (1, 4) if p <= max_procs] or [1]
    pc_csv = ",".join(str(p) for p in proc_counts)

    print(
        f"[Exp11 Start] probe={probe} | C99={hw['has_native_c_kernels']} (SBMS={hw['has_sbms_c_kernels']}) | "
        f"CPU={hw['cpu_model']} | quota={hw['cpu_quota_cores']:.1f} vCPU (used={hw['cpu_used_1s_cores']:.2f}, avail={hw['cpu_avail_cores']}) | "
        f"RAM={hw['memory_used_gib']:.2f}/{hw['memory_quota_gib']:.1f} GiB (fuse={soft_fuse:.1f}) | "
        f"low_load_ok={hw['low_load_ok_for_timing']} | mp_procs={proc_counts}"
    )

    has_primekg = (DATA_ROOT / "primekg" / "base_triples.tsv").exists()
    p1_datasets = ["Syn-Equity", "UMLS", "SF-1M"] if probe else (
        ["Syn-Equity", "UMLS", "FB15k-237", "SF-1M", "PrimeKG-Det-1M"] if has_primekg else ["Syn-Equity", "UMLS", "FB15k-237", "SF-1M"]
    )
    p2_datasets = ["UMLS"] if probe else ["UMLS", "Kinship", "FB15k-237"]
    p3_datasets = ["UMLS"] if probe else (
        ["UMLS", "Kinship", "FB15k-237", "PrimeKG-Det-1M"] if has_primekg else ["UMLS", "Kinship", "FB15k-237"]
    )

    results: Dict[str, Any] = {
        "experiment": "exp11_systems_1m_c99",
        "probe_mode": bool(probe),
        "hardware_and_cgroup": hw,
        "primekg_1m_available": bool(has_primekg),
        "part1_c99_latency_qps_memory_1m": {},
        "part2_duckdb_cq_e2e_breakdown": {},
        "part3_dynamic_dred_ordercut_sbms": {},
        "part4_cold_start_and_scaling": {},
    }

    # --- Part 1: C99 Native Latency, Cold-Start, 16-Process QPS & Memory (1M-scale) ---
    for ds in p1_datasets:
        check_memory_soft_fuse(soft_fuse, f"exp11:part1:{ds}")
        w_args = ["--worker", "part1", "--dataset", ds, "--procs", pc_csv]
        if probe:
            w_args.append("--probe")
        r1 = _run_isolated_worker(w_args, timeout_sec=900)
        results["part1_c99_latency_qps_memory_1m"][ds] = r1
        sb = r1["cloprice_sbms_me"]
        lg = r1["cloprice_legacy_eq5"]
        top_p = str(proc_counts[-1])
        qps_sb = sb["multiprocess_qps"][top_p]["aggregate_qps"]
        qps_lg = lg["multiprocess_qps"][top_p]["aggregate_qps"]
        print(
            f"[Part 1 - {ds}] |C|={r1['canonical_triples']:,} | "
            f"SBMS-ME (m={sb['m_final']}, +OC={sb['added_ordercuts']}, R={sb['R_act']}, |J|={sb['num_jump_patterns']}): "
            f"P50={sb['w1_general_catalog_list']['p50_us']:.2f}us / P99={sb['w1_general_catalog_list']['p99_us']:.2f}us "
            f"(act P50={sb['w1_active_demand_list']['p50_us']:.2f}us), {top_p}P={qps_sb:,.0f} QPS, "
            f"mem={sb['memory_breakdown_mb']['core_arrays_mb']:.2f}MB (sub={sb['memory_breakdown_mb']['submodular_arrays_mb']:.4f}MB) | "
            f"Legacy (m={lg['m_final']}, conj={lg['num_conjunctions']}): "
            f"P50={lg['w1_general_catalog_list']['p50_us']:.2f}us / P99={lg['w1_general_catalog_list']['p99_us']:.2f}us, "
            f"{top_p}P={qps_lg:,.0f} QPS | VmHWM={r1['isolated_peak_rss']['vm_hwm_gib']:.3f} GiB"
        )

    # --- Part 2: DuckDB CQ E2E Latency Breakdown ---
    for ds in p2_datasets:
        check_memory_soft_fuse(soft_fuse, f"exp11:part2:{ds}")
        w_args = ["--worker", "part2", "--dataset", ds]
        if probe:
            w_args.append("--probe")
        r2 = _run_isolated_worker(w_args, timeout_sec=600)
        results["part2_duckdb_cq_e2e_breakdown"][ds] = r2
        w30 = r2["warm_30_2hop"]
        w90 = r2["warm_90_1to3hop"]
        print(
            f"[Part 2 CQ - {ds}] 2-hop(30) E2E P50={w30['e2e_total_sbms']['p50_ms']:.3f}ms "
            f"(SQL={w30['duckdb_sql_exec_only']['p50_us']:.1f}us, Prov={w30['python_witness_provenance_only']['p50_us']:.1f}us, "
            f"Mask={w30['cq_hit_words_mask_only']['p50_us']:.1f}us, C99-SBMS={w30['c99_sbms_price_from_hit_words_only']['p50_us']:.2f}us "
            f"[{w30['sbms_c99_kernel_share_of_e2e_p50_pct']:.3f}%], Mask+C99={w30['sbms_mask_plus_kernel_share_of_e2e_p50_pct']:.3f}%) | "
            f"1-3hop(90) E2E P50={w90['e2e_total_sbms']['p50_ms']:.3f}ms (C99-SBMS={w90['c99_sbms_price_from_hit_words_only']['p50_us']:.2f}us)"
        )

    # --- Part 3: Dynamic Store Maintenance (Bit-Exact DRed + OrderCut + SBMS-ME) ---
    for ds in p3_datasets:
        check_memory_soft_fuse(soft_fuse, f"exp11:part3:{ds}")
        w_args = ["--worker", "part3", "--dataset", ds]
        if probe:
            w_args.append("--probe")
        r3 = _run_isolated_worker(w_args, timeout_sec=900)
        results["part3_dynamic_dred_ordercut_sbms"][ds] = r3
        d5 = r3["delete_5"]
        print(
            f"[Part 3 Dynamic - {ds}] del=5: S1 inc={d5['stage1_inc_ms_mean']:.1f}ms vs full={d5['stage1_full_lc_ms_mean']:.1f}ms "
            f"({d5['stage1_speedup_x']:.2f}x, bit_exact={d5['bit_identical_to_full_rebuild']}), "
            f"S2 OrderCut+SBMS={d5['stage2_ordercut_sbms_recal_ms_mean']:.1f}ms (+OC={d5['added_ordercuts_mean']:.1f}, "
            f"R={d5['R_act_mean']:.1f}, |J|={d5['num_jump_patterns_mean']:.1f})"
        )

    # --- Part 4: Cold-Start Summary + Online Scaling vs. `R_act` and `|J|` ---
    check_memory_soft_fuse(soft_fuse, "exp11:part4")
    w_args = ["--worker", "part4"]
    if probe:
        w_args.append("--probe")
    r4 = _run_isolated_worker(w_args, timeout_sec=600)
    results["part4_cold_start_and_scaling"] = {
        "cold_start_by_dataset": {
            ds: {
                "sbms_me_cold_start": v["cloprice_sbms_me"]["cold_start"],
                "sbms_me_warm_p50_us": v["cloprice_sbms_me"]["w1_general_catalog_list"]["p50_us"],
                "legacy_cold_start": v["cloprice_legacy_eq5"]["cold_start"],
                "legacy_warm_p50_us": v["cloprice_legacy_eq5"]["w1_general_catalog_list"]["p50_us"],
            }
            for ds, v in results["part1_c99_latency_qps_memory_1m"].items()
        },
        "online_c99_scaling_sweep": r4,
    }
    print(
        "[Part 4 Scaling] R_act sweep P50(us): "
        + ", ".join(f"R={k}:{v['c99_list_p50_us']:.2f}us" for k, v in r4["sweep_R_act_at_J10"].items())
        + " | |J| worst-case scan P50(us): "
        + ", ".join(f"J={k}:{v['c99_list_p50_us']:.2f}us" for k, v in r4["sweep_J_worst_case_full_scan_at_R16"].items())
    )

    results["post_run_cgroup_check"] = read_cgroup_v2_and_hardware(sample_cpu_sec=0.5)
    results["total_elapsed_sec"] = float(time.perf_counter() - t_all)
    ds_shapes = {
        ds_k: (int(v["canonical_triples"]), int(v["ground_derivations"]))
        for ds_k, v in results["part1_c99_latency_qps_memory_1m"].items()
    }
    results["lineage"] = build_run_lineage(ds_shapes)

    _assert_no_nan_inf(results)

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = "exp11_systems_1m_c99_probe.json" if probe else "exp11_systems_1m_c99.json"
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Exp11 Done] Total elapsed: {results['total_elapsed_sec']:.1f}s | Saved to {out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 11: Solo Low-Load C99 SBMS-ME & 1M-Scale Systems Audit")
    parser.add_argument("--probe", action="store_true", help="Fast single-slice pre-run probe")
    parser.add_argument("--worker", type=str, default=None, choices=["part1", "part2", "part3", "part4"])
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--procs", type=str, default="1,4,8,16")
    parser.add_argument("--worker-out", type=str, default=None)
    args = parser.parse_args()

    if args.worker is None:
        run_orchestrator(probe=args.probe)
        return

    assert args.worker_out is not None
    if args.worker == "part1":
        assert args.dataset is not None
        pc = [int(x) for x in args.procs.split(",") if x.strip()]
        out = worker_part1_dataset(args.dataset, proc_counts=pc, probe=args.probe)
    elif args.worker == "part2":
        assert args.dataset is not None
        out = worker_part2_cq_e2e(args.dataset, probe=args.probe)
    elif args.worker == "part3":
        assert args.dataset is not None
        out = worker_part3_dynamic(args.dataset, probe=args.probe)
    elif args.worker == "part4":
        out = worker_part4_scaling(probe=args.probe)
    else:
        raise ValueError(f"Unknown worker: {args.worker}")

    Path(args.worker_out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
