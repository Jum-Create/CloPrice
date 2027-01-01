"""
§5 & §6.3: Stage 1 Closure-Invariant Cut Indexing (`BCBS + SepCut`, Demand-Driven Quotas & Incremental Maintenance)
and Stage 3 Sub-Microsecond Hardware Bitwise / Sparse Pricers (`PRISMBitsetPricer` & `SparseCutListPricer`).

ARCHITECTURAL INVARIANT:
Online pricers perform ZERO Datalog / Horn closure operations. They evaluate:
  - Fact-bundle / subgraph queries Q subseteq C via compiled C99 64-bit bitwise OR, hardware `__builtin_popcountll`
    / `__builtin_ctzll`, and word-level inclusion `(hit_words & virt_masks) == virt_masks`;
  - SPARQL BGP / Conjunctive Queries via either pre-extracted Why-Provenance witness families (Proposition 3.2)
    or bit-parallel Yannakakis `uint64` survival-mask propagation for acyclic BGPs.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import threading
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np

from .horn_engine import CQProvenanceResult, ConjunctiveQuery, HornKG, Triple

_BYTE_LUT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little").astype(np.float64)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def get_peak_rss_mb() -> float:
    """Return peak resident set size (RSS) of the current process in MB (cross-platform macOS bytes vs Linux KB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def get_cgroup_or_rss_gib() -> float:
    """Return container physical memory usage in GiB from Linux cgroup (`memory.current`),
    falling back to process RSS when cgroup files are unavailable (e.g., macOS).
    """
    rss_gib = get_peak_rss_mb() / 1024.0
    for cg_path in (
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            if cg_path.exists():
                raw = cg_path.read_text(encoding="utf-8").strip()
                if raw.isdigit():
                    return max(rss_gib, float(int(raw)) / (1024.0 ** 3))
        except Exception:
            pass
    return rss_gib


def check_memory_soft_fuse(soft_limit_gib: float = 48.0, context: str = "") -> float:
    """Enforce the 48 GiB physical-memory soft fuse: gracefully abort before hitting 64 GiB."""
    used_gib = get_cgroup_or_rss_gib()
    if used_gib >= float(soft_limit_gib):
        tag = f" [{context}]" if context else ""
        raise MemoryError(
            f"Physical memory soft fuse triggered{tag}: {used_gib:.2f} GiB >= {float(soft_limit_gib):.1f} GiB limit."
        )
    return used_gib


def _load_c_pricing_kernels():
    """Compile and load `code/_prism_kernels.c` via clang/gcc (-O3, plus -mpopcnt on x86_64) for native POPCNT/CTZ pricing."""
    c_src = Path(__file__).resolve().parent / "_prism_kernels.c"
    if not c_src.exists():
        return None
    mach = platform.machine().lower()
    arch_tag = f"{sys.platform}_{platform.machine()}"
    ext = "dylib" if sys.platform == "darwin" else "so"
    so_path = c_src.parent / f"_prism_kernels_{arch_tag}.{ext}"
    if (not so_path.exists()) or (so_path.stat().st_mtime < c_src.stat().st_mtime):
        cc = shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")
        if cc is None:
            return None
        tmp_so = so_path.with_name(f"{so_path.stem}.{os.getpid()}.tmp.{ext}")
        flag_sets = (
            [["-O3", "-mpopcnt", "-shared", "-fPIC"], ["-O3", "-shared", "-fPIC"]]
            if mach in ("x86_64", "amd64")
            else [["-O3", "-shared", "-fPIC"]]
        )
        compiled = False
        for flags in flag_sets:
            try:
                subprocess.run(
                    [cc, *flags, str(c_src), "-o", str(tmp_so)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.replace(tmp_so, so_path)
                compiled = True
                break
            except Exception:
                try:
                    tmp_so.unlink(missing_ok=True)
                except Exception:
                    pass
        if (not compiled) and (not so_path.exists()):
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        f64_p = ctypes.POINTER(ctypes.c_double)

        lib.prism_price_bitset_uniform.argtypes = [u64_p, ctypes.c_int32, i32_p, ctypes.c_int32, ctypes.c_double]
        lib.prism_price_bitset_uniform.restype = ctypes.c_double

        lib.prism_price_from_hit_words.argtypes = [
            u64_p, ctypes.c_int32, f64_p, u64_p, f64_p, ctypes.c_int32, ctypes.c_double, ctypes.c_int32
        ]
        lib.prism_price_from_hit_words.restype = ctypes.c_double

        lib.prism_price_bitset_general.argtypes = [
            u64_p, ctypes.c_int32, i32_p, ctypes.c_int32, f64_p, u64_p, f64_p, ctypes.c_int32, ctypes.c_double, ctypes.c_int32
        ]
        lib.prism_price_bitset_general.restype = ctypes.c_double

        lib.prism_price_from_hit_words_sbms.argtypes = [
            u64_p,
            ctypes.c_int32,
            f64_p,
            u64_p,
            f64_p,
            f64_p,
            ctypes.c_int32,
            u64_p,
            f64_p,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.prism_price_from_hit_words_sbms.restype = ctypes.c_double

        lib.prism_price_bitset_sbms.argtypes = [
            u64_p,
            ctypes.c_int32,
            i32_p,
            ctypes.c_int32,
            f64_p,
            u64_p,
            f64_p,
            f64_p,
            ctypes.c_int32,
            u64_p,
            f64_p,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.prism_price_bitset_sbms.restype = ctypes.c_double

        lib.prism_price_csr_linear.argtypes = [i32_p, i32_p, f64_p, i32_p, ctypes.c_int32]
        lib.prism_price_csr_linear.restype = ctypes.c_double

        lib.prism_price_csr_general.argtypes = [
            i32_p,
            i32_p,
            f64_p,
            i32_p,
            ctypes.c_int32,
            i32_p,
            i32_p,
            i32_p,
            f64_p,
            ctypes.c_double,
            ctypes.c_int32,
        ]
        lib.prism_price_csr_general.restype = ctypes.c_double

        lib.prism_csr_collect_unique_cuts.argtypes = [i32_p, i32_p, i32_p, ctypes.c_int32, i32_p, ctypes.c_int32]
        lib.prism_csr_collect_unique_cuts.restype = ctypes.c_int32

        u8_p = ctypes.POINTER(ctypes.c_uint8)
        u16_p = ctypes.POINTER(ctypes.c_uint16)
        i64_p = ctypes.POINTER(ctypes.c_int64)
        lib.prism_dg_closure_utility.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            f64_p,
            i32_p,
            i32_p,
            i32_p,
            u16_p,
            i64_p,
            ctypes.c_int32,
            ctypes.c_double,
            u8_p,
            u16_p,
            i32_p,
        ]
        lib.prism_dg_closure_utility.restype = ctypes.c_double

        lib.prism_dg_pair_diff.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            f64_p,
            i32_p,
            i32_p,
            i32_p,
            u16_p,
            i64_p,
            ctypes.c_int32,
            i64_p,
            ctypes.c_int32,
            i64_p,
            ctypes.c_int32,
            ctypes.c_double,
            u8_p,
            u16_p,
            i32_p,
            i32_p,
        ]
        lib.prism_dg_pair_diff.restype = ctypes.c_double

        lib.prism_dg_sparse_closure_sum.argtypes = [
            f64_p,
            i32_p,
            i32_p,
            i32_p,
            u16_p,
            i32_p,
            ctypes.c_int32,
            u8_p,
            u16_p,
            i32_p,
            i32_p,
        ]
        lib.prism_dg_sparse_closure_sum.restype = ctypes.c_double
        return lib
    except Exception:
        return None


_C_LIB = _load_c_pricing_kernels()
HAS_NATIVE_C_KERNELS: bool = _C_LIB is not None


@dataclass(frozen=True)
class BuyerDemandSample:
    """Historical or elicited buyer willingness-to-pay sample (Q_i, v_i, omega_i)."""

    query_ids: Tuple[int, ...]
    valuation: float
    weight: float = 1.0


@dataclass
class BCBSSampleDiagnostics:
    num_samples: int
    mean_cone_size: float
    max_cone_size: int
    mean_cut_size: float
    non_collapse_rate: float
    total_rollbacks: int = 0
    total_candidate_trials: int = 0
    rollback_rate: float = 0.0


def _estimate_compact_fact_table_bytes(fact_to_id: Dict[Triple, int]) -> Tuple[int, int]:
    """Compute both:
      1. `compact_fact_table_bytes`: production integer-interned triple table (`int32[N, 3]` + UTF-8 vocab table);
      2. `python_dict_bytes`: raw CPython `Dict[Triple, int]` + 3-tuple wrapper memory if un-interned.
    """
    n_f = len(fact_to_id)
    if n_f == 0:
        return 0, 0
    ents: Set[str] = set()
    rels: Set[str] = set()
    for s_e, r_e, o_e in fact_to_id.keys():
        ents.add(s_e)
        ents.add(o_e)
        rels.add(r_e)
    vocab_utf8_bytes = sum(len(x.encode("utf-8")) + 4 for x in ents) + sum(len(r.encode("utf-8")) + 4 for r in rels)
    # Compact CSR/hash integer triple table: 12 bytes per triple (s_id, r_id, o_id) + hash table load factor 1.5 * 8B + vocab
    compact_bytes = int(n_f * 12 + int(n_f * 1.5) * 8 + vocab_utf8_bytes)
    # Raw CPython dict + tuple objects estimate (~72B tuple + ~36B dict bucket + shared interned string refs)
    py_dict_bytes = int(sys.getsizeof(fact_to_id) + n_f * 88 + vocab_utf8_bytes)
    return compact_bytes, py_dict_bytes


def _estimate_cone_records_bytes(
    cone_cut_records: Optional[Dict[Triple, Tuple[int, List[Tuple[Triple, ...]]]]]
) -> int:
    if not cone_cut_records:
        return 0
    # Compact integer representation: per active target (8B seed + 4B offset) + 4B per saved cut fact ID
    total_cut_elems = sum(sum(len(c_tup) for c_tup in cuts) for _, cuts in cone_cut_records.values())
    return int(len(cone_cut_records) * 16 + total_cut_elems * 4)


def pack_cut_subsets_to_words(cut_subsets: Sequence[Tuple[int, ...]], num_words: int) -> np.ndarray:
    """Pack arbitrary-order cut conjunctions S_v subseteq [m] into uint64 bitmasks of shape (K, num_words)."""
    k_virt = len(cut_subsets)
    if k_virt == 0:
        return np.zeros((0, num_words), dtype=np.uint64)
    v_masks = np.zeros((k_virt, num_words), dtype=np.uint64)
    for idx_v, cut_tuple in enumerate(cut_subsets):
        for c in cut_tuple:
            v_masks[idx_v, int(c) >> 6] |= np.uint64(1) << np.uint64(int(c) & 63)
    return v_masks


def _unpack_words_to_cut_tuple(row: np.ndarray, num_samples: int) -> Tuple[int, ...]:
    """Unpack a single packed uint64 bitmask row (W,) into a sorted tuple of active cut indices in [0, num_samples)."""
    cuts: List[int] = []
    for w_idx in range(int(row.shape[0])):
        word = int(row[w_idx])
        base = w_idx << 6
        while word:
            lsb = word & -word
            bit = lsb.bit_length() - 1
            c = base + bit
            if c < num_samples:
                cuts.append(c)
            word ^= lsb
    return tuple(cuts)


def estimate_demand_driven_quotas(
    kg: HornKG,
    demand_samples: Optional[Sequence[BuyerDemandSample]] = None,
    exploration_mix: float = 0.20,
) -> np.ndarray:
    """Compute Stage-1 target sampling weights `q_f` strictly from `(C, R_gnd)` and observed historical `D_cal`
    with ZERO access to ground-truth oracle valuations `vals` (preserving exact Representation Invariance `PID == 0%`!).
      - Allocates `(1 - exploration_mix)` weight proportionally to empirical closure-attributed demand value in `D_cal`
        (or structural multi-premise derivation density if `D_cal` is not yet provided);
      - Allocates `exploration_mix` uniform weight across all canonical facts `f in C` for exploration coverage.
    """
    n_f = kg.num_facts
    if n_f == 0:
        return np.empty(0, dtype=np.float64)
    unif = np.ones(n_f, dtype=np.float64) / float(n_f)
    alpha_exp = float(np.clip(exploration_mix, 0.01, 1.0))

    emp = np.zeros(n_f, dtype=np.float64)
    unit_vals: List[float] = []
    if demand_samples:
        for s in demand_samples:
            if not s.query_ids:
                continue
            cl_ids = kg.forward_closure_ids(s.query_ids)
            if not cl_ids:
                continue
            cl_len = float(len(cl_ids))
            unit_vals.append(float(s.valuation) / cl_len)
            share = (float(s.weight) * max(0.05, float(s.valuation))) / cl_len
            for fid in cl_ids:
                emp[int(fid)] += share

    emp_sum = float(np.sum(emp))
    if emp_sum > 1e-12:
        emp_dist = emp / emp_sum
        est_scale = float(np.median(unit_vals)) * n_f if unit_vals else float(n_f)
        # Even a zero median should leave a well-defined sampling distribution.
        # Use unit mass per fact, as in the no-demand case, only for the scale.
        if est_scale <= 0.0:
            est_scale = float(n_f)
        return est_scale * ((1.0 - alpha_exp) * emp_dist + alpha_exp * unif)

    # Pure structural prior over canonical (C, R_gnd) when no historical demand log is passed to Stage 1:
    struct_w = np.ones(n_f, dtype=np.float64)
    for fid in range(n_f):
        if any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[fid]):
            struct_w[fid] = 4.0
        elif kg.head_to_derivs[fid]:
            struct_w[fid] = 2.0
    struct_dist = struct_w / float(np.sum(struct_w))
    return float(n_f) * ((1.0 - alpha_exp) * struct_dist + alpha_exp * unif)


class PRISMBitsetPricer:
    """Unified closure-free 64-bit pricer evaluating SBMS (Submodular Capped-Modular Base + Monotone Envelope
    or Capped Posiform Synergy):
        P(Q) = sum_{c=1}^m w_c z_c(Q) + sum_{r=1}^R beta_r min(b_r, sum_{c in Lambda_r} z_c(Q)) + Psi(z(Q)),
    where Psi(z) is either a descending early-exit Monotone Envelope (`synergy_mode="maxitive"`) or a legacy
    capped nonnegative sum-posiform (`synergy_mode="sum"`).

    Executes compiled C99 hardware `__builtin_popcountll` / `__builtin_ctzll` and 64-bit word-inclusion kernels
    when available (`HAS_NATIVE_C_KERNELS == True`), with exact NumPy fallback.
    """

    def __init__(
        self,
        fact_to_id: Dict[Triple, int],
        masks: np.ndarray,
        weights: np.ndarray,
        conjunctions: Optional[Sequence[Tuple[int, ...]]] = None,
        gamma: Optional[np.ndarray] = None,
        syn_cap: Optional[float] = None,
        cone_cut_records: Optional[Dict[Triple, Tuple[int, List[Tuple[Triple, ...]]]]] = None,
        sub_features: Optional[Sequence[Tuple[Tuple[int, ...], int]]] = None,
        sub_betas: Optional[np.ndarray] = None,
        synergy_mode: str = "sum",
        virt_masks_override: Optional[np.ndarray] = None,
    ) -> None:
        assert masks.dtype == np.uint64 and masks.ndim == 2
        if synergy_mode not in ("sum", "maxitive"):
            raise ValueError(f"Unsupported synergy_mode={synergy_mode!r}; expected 'sum' or 'maxitive'.")

        self.fact_to_id = fact_to_id
        self.masks = np.ascontiguousarray(masks, dtype=np.uint64)
        self.num_facts, self.num_words = self.masks.shape
        self.num_samples = int(weights.shape[0])
        assert self.num_words * 64 >= self.num_samples

        self.weights = np.maximum(np.ascontiguousarray(weights, dtype=np.float64), 0.0)
        self._padded_weights = np.ascontiguousarray(np.zeros(self.num_words * 64, dtype=np.float64))
        self._padded_weights[: self.num_samples] = self.weights
        self.cone_cut_records = cone_cut_records
        self.synergy_mode: str = synergy_mode

        # 1. Capped-modular submodular base features: phi_r(z) = min(b_r, sum_{c in Lambda_r} z_c)
        self.sub_features: List[Tuple[Tuple[int, ...], int]] = []
        self.sub_betas = np.ascontiguousarray(np.empty(0, dtype=np.float64))
        self.sub_caps = np.ascontiguousarray(np.empty(0, dtype=np.float64))
        self.sub_group_masks = np.ascontiguousarray(np.zeros((0, self.num_words), dtype=np.uint64))
        self._has_submodular = False

        if sub_features is not None and sub_betas is not None and len(sub_features) > 0:
            raw_b = np.maximum(np.asarray(sub_betas, dtype=np.float64), 0.0)
            if len(raw_b) != len(sub_features):
                raise ValueError(
                    f"sub_betas length ({len(raw_b)}) must match sub_features length ({len(sub_features)})."
                )
            kept_feats: List[Tuple[Tuple[int, ...], int]] = []
            kept_caps: List[float] = []
            kept_betas: List[float] = []
            for ft, bv in zip(sub_features, raw_b):
                bv_f = float(bv)
                if bv_f <= 1e-11:
                    continue
                grp_norm = tuple(sorted(set(int(c) for c in ft[0])))
                cap_f = float(ft[1])
                if not grp_norm or cap_f <= 0.0:
                    continue
                if grp_norm[0] < 0 or grp_norm[-1] >= self.num_samples:
                    raise ValueError(
                        f"sub_features cut index out of range [0, {self.num_samples}): {grp_norm}"
                    )
                kept_feats.append((grp_norm, ft[1]))
                kept_caps.append(cap_f)
                kept_betas.append(bv_f)
            if kept_feats:
                self.sub_features = kept_feats
                self.sub_betas = np.ascontiguousarray(kept_betas, dtype=np.float64)
                self.sub_caps = np.ascontiguousarray(kept_caps, dtype=np.float64)
                self.sub_group_masks = np.ascontiguousarray(
                    pack_cut_subsets_to_words([ft[0] for ft in self.sub_features], self.num_words),
                    dtype=np.uint64,
                )
                self._has_submodular = True

        # 2. Synergy layer: either descending early-exit Monotone Envelope ("maxitive") or legacy capped sum ("sum")
        self.syn_cap: Optional[float] = max(0.0, float(syn_cap)) if syn_cap is not None else None
        can_have_syn = (self.syn_cap is None) or (self.syn_cap > 0.0)

        self.conjunctions: List[Tuple[int, ...]] = []
        self.gamma = np.ascontiguousarray(np.empty(0, dtype=np.float64))
        self.virt_masks = np.ascontiguousarray(np.zeros((0, self.num_words), dtype=np.uint64))
        self._has_conjunctions = False

        if virt_masks_override is not None:
            vm_ov = np.ascontiguousarray(virt_masks_override, dtype=np.uint64)
            if vm_ov.ndim != 2 or vm_ov.shape[1] != self.num_words:
                raise ValueError(
                    f"virt_masks_override must have shape (K, {self.num_words}), got {vm_ov.shape}."
                )
            if can_have_syn and vm_ov.shape[0] > 0 and gamma is not None:
                raw_g = np.maximum(np.asarray(gamma, dtype=np.float64), 0.0)
                if len(raw_g) != vm_ov.shape[0]:
                    raise ValueError(
                        f"gamma length ({len(raw_g)}) must match virt_masks_override rows ({vm_ov.shape[0]})."
                    )
                # Filter inactive weights (<= 1e-11) and zero-bitmask patterns (preserves Psi(0) = 0, Axiom A1)
                keep = [
                    i
                    for i in range(vm_ov.shape[0])
                    if float(raw_g[i]) > 1e-11 and bool(np.any(vm_ov[i] != 0))
                ]
                if keep:
                    if self.synergy_mode == "maxitive":
                        keep.sort(
                            key=lambda i: (-float(raw_g[i]), tuple(int(x) for x in vm_ov[i].tolist()))
                        )
                    self.virt_masks = np.ascontiguousarray(vm_ov[keep], dtype=np.uint64)
                    self.gamma = np.ascontiguousarray(raw_g[keep], dtype=np.float64)
                    self.conjunctions = [
                        _unpack_words_to_cut_tuple(self.virt_masks[k], self.num_samples)
                        for k in range(len(keep))
                    ]
                    self._has_conjunctions = True
        elif can_have_syn and conjunctions is not None and gamma is not None:
            min_conj_len = 1 if self.synergy_mode == "maxitive" else 2
            raw_conjs = [tuple(sorted(set(int(c) for c in ev))) for ev in conjunctions]
            raw_g = np.maximum(np.asarray(gamma, dtype=np.float64), 0.0)
            paired: List[Tuple[Tuple[int, ...], float]] = []
            if len(raw_g) == len(raw_conjs):
                paired = [
                    (c_tup, float(g_val))
                    for c_tup, g_val in zip(raw_conjs, raw_g)
                    if len(c_tup) >= min_conj_len and float(g_val) > 1e-11
                ]
            else:
                valid_conjs = [c_tup for c_tup in raw_conjs if len(c_tup) >= min_conj_len]
                if len(raw_g) == len(valid_conjs):
                    paired = [
                        (c_tup, float(g_val))
                        for c_tup, g_val in zip(valid_conjs, raw_g)
                        if float(g_val) > 1e-11
                    ]
            if paired:
                for c_tup, _ in paired:
                    if c_tup[0] < 0 or c_tup[-1] >= self.num_samples:
                        raise ValueError(
                            f"conjunction cut index out of range [0, {self.num_samples}): {c_tup}"
                        )
                vm_packed = pack_cut_subsets_to_words([c_tup for c_tup, _ in paired], self.num_words)
                keep_idx = [k for k in range(len(paired)) if bool(np.any(vm_packed[k] != 0))]
                if keep_idx:
                    if self.synergy_mode == "maxitive":
                        keep_idx.sort(
                            key=lambda k: (-paired[k][1], tuple(int(x) for x in vm_packed[k].tolist()))
                        )
                    self.conjunctions = [paired[k][0] for k in keep_idx]
                    self.gamma = np.ascontiguousarray([paired[k][1] for k in keep_idx], dtype=np.float64)
                    self.virt_masks = np.ascontiguousarray(vm_packed[keep_idx], dtype=np.uint64)
                    self._has_conjunctions = True

        w0 = float(self.weights[0]) if self.num_samples > 0 else 0.0
        self._is_uniform_pure = (
            (not self._has_conjunctions)
            and (not self._has_submodular)
            and (self.num_samples > 0 and np.all(self.weights == w0))
        )
        self._uniform_scale = w0
        self._use_sbms_kernel = self._has_submodular or (self.synergy_mode == "maxitive")

        # Pre-bind C pointers for zero-overhead ctypes calls
        self._masks_ptr = self.masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
        self._pw_ptr = self._padded_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._sub_masks_ptr = (
            self.sub_group_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            if self._has_submodular
            else ctypes.POINTER(ctypes.c_uint64)()
        )
        self._sub_caps_ptr = (
            self.sub_caps.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if self._has_submodular
            else ctypes.POINTER(ctypes.c_double)()
        )
        self._sub_betas_ptr = (
            self.sub_betas.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if self._has_submodular
            else ctypes.POINTER(ctypes.c_double)()
        )
        self._num_sub_c = ctypes.c_int32(int(self.sub_betas.shape[0]))
        self._vm_ptr = (
            self.virt_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            if self._has_conjunctions
            else ctypes.POINTER(ctypes.c_uint64)()
        )
        self._gam_ptr = (
            self.gamma.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if self._has_conjunctions
            else ctypes.POINTER(ctypes.c_double)()
        )
        self._num_conj_c = ctypes.c_int32(int(self.gamma.shape[0]))
        self._has_cap_c = ctypes.c_int32(1 if self.syn_cap is not None else 0)
        self._syn_cap_c = ctypes.c_double(self.syn_cap if self.syn_cap is not None else 0.0)
        self._maxitive_mode_c = ctypes.c_int32(1 if self.synergy_mode == "maxitive" else 0)
        # Thread-local query-ID scratch buffer: zero shared mutable state across concurrent reader threads!
        self._tls = threading.local()

    def hit_words_ids(self, query_ids: Sequence[int]) -> np.ndarray:
        n_q = len(query_ids)
        if n_q == 0:
            return np.zeros(self.num_words, dtype=np.uint64)
        if n_q == 1:
            return self.masks[int(query_ids[0])]
        if n_q == 2:
            return np.bitwise_or(self.masks[int(query_ids[0])], self.masks[int(query_ids[1])])
        return np.bitwise_or.reduce(self.masks[np.asarray(query_ids, dtype=np.int64)], axis=0)

    def hit_vector_ids(self, query_ids: Sequence[int]) -> np.ndarray:
        if not query_ids:
            return np.zeros(self.num_samples, dtype=np.float64)
        hw = self.hit_words_ids(query_ids)
        bits = _BYTE_LUT[hw.view(np.uint8)].ravel()
        return bits[: self.num_samples]

    def _price_from_hit_words_numpy(self, hit_words: np.ndarray) -> float:
        if self.num_words == 0:
            return 0.0
        hw = np.ascontiguousarray(hit_words, dtype=np.uint64)
        if self._is_uniform_pure:
            pop = int(_POPCOUNT_LUT[hw.view(np.uint8)].sum())
            return self._uniform_scale * pop

        bits_full = _BYTE_LUT[hw.view(np.uint8)].ravel()
        base_val = float(np.dot(bits_full, self._padded_weights))

        if self._has_submodular:
            inter = self.sub_group_masks & hw[None, :]
            pop = _POPCOUNT_LUT[inter.view(np.uint8)].reshape(len(self.sub_betas), -1).sum(axis=1)
            base_val += float(np.dot(self.sub_betas, np.minimum(self.sub_caps, pop.astype(np.float64))))

        if self._has_conjunctions:
            if self.synergy_mode == "maxitive":
                syn_val = 0.0
                if self.num_words == 1:
                    hw0 = hw[0]
                    vm0 = self.virt_masks[:, 0]
                    hits = np.flatnonzero((vm0 & hw0) == vm0)
                    if hits.size > 0:
                        syn_val = float(self.gamma[int(hits[0])])
                else:
                    for j in range(len(self.gamma)):
                        jm = self.virt_masks[j]
                        if np.all((jm & hw) == jm):
                            syn_val = float(self.gamma[j])
                            break
                if self.syn_cap is not None and syn_val > self.syn_cap:
                    syn_val = self.syn_cap
                return base_val + syn_val

            if self.num_words == 1:
                hw0 = hw[0]
                vm0 = self.virt_masks[:, 0]
                fired = (vm0 & hw0) == vm0
            elif self.num_words == 2:
                fired = ((self.virt_masks[:, 0] & hw[0]) == self.virt_masks[:, 0]) & (
                    (self.virt_masks[:, 1] & hw[1]) == self.virt_masks[:, 1]
                )
            else:
                fired = np.all((self.virt_masks & hw) == self.virt_masks, axis=1)
            syn_val = float(np.dot(self.gamma, fired))
            if self.syn_cap is not None and syn_val > self.syn_cap:
                syn_val = self.syn_cap
            return base_val + syn_val
        return base_val

    def _price_from_hit_words(self, hit_words: np.ndarray) -> float:
        if _C_LIB is not None and self.num_words > 0:
            hw_c = np.ascontiguousarray(hit_words, dtype=np.uint64)
            hw_ptr = hw_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            if self._use_sbms_kernel:
                return float(
                    _C_LIB.prism_price_from_hit_words_sbms(
                        hw_ptr,
                        self.num_words,
                        self._pw_ptr,
                        self._sub_masks_ptr,
                        self._sub_caps_ptr,
                        self._sub_betas_ptr,
                        self._num_sub_c,
                        self._vm_ptr,
                        self._gam_ptr,
                        self._num_conj_c,
                        self._syn_cap_c,
                        self._has_cap_c,
                        self._maxitive_mode_c,
                    )
                )
            return float(
                _C_LIB.prism_price_from_hit_words(
                    hw_ptr,
                    self.num_words,
                    self._pw_ptr,
                    self._vm_ptr,
                    self._gam_ptr,
                    self._num_conj_c,
                    self._syn_cap_c,
                    self._has_cap_c,
                )
            )
        return self._price_from_hit_words_numpy(hit_words)

    def price_ids(self, query_ids: Sequence[int]) -> float:
        n_q = len(query_ids)
        if n_q == 0:
            return 0.0
        if _C_LIB is not None and self.num_words > 0:
            if type(query_ids) is np.ndarray and query_ids.dtype == np.int32 and query_ids.flags.c_contiguous:
                q_ptr = query_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            elif n_q <= 256:
                try:
                    qbuf, q_ptr = self._tls.qpair
                except AttributeError:
                    qbuf = (ctypes.c_int32 * 256)()
                    q_ptr = ctypes.cast(qbuf, ctypes.POINTER(ctypes.c_int32))
                    self._tls.qpair = (qbuf, q_ptr)
                for i in range(n_q):
                    qbuf[i] = int(query_ids[i])
            else:
                q_arr = np.ascontiguousarray(query_ids, dtype=np.int32)
                q_ptr = q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            if self._is_uniform_pure:
                return float(
                    _C_LIB.prism_price_bitset_uniform(
                        self._masks_ptr, self.num_words, q_ptr, n_q, self._uniform_scale
                    )
                )
            if self._use_sbms_kernel:
                return float(
                    _C_LIB.prism_price_bitset_sbms(
                        self._masks_ptr,
                        self.num_words,
                        q_ptr,
                        n_q,
                        self._pw_ptr,
                        self._sub_masks_ptr,
                        self._sub_caps_ptr,
                        self._sub_betas_ptr,
                        self._num_sub_c,
                        self._vm_ptr,
                        self._gam_ptr,
                        self._num_conj_c,
                        self._syn_cap_c,
                        self._has_cap_c,
                        self._maxitive_mode_c,
                    )
                )
            return float(
                _C_LIB.prism_price_bitset_general(
                    self._masks_ptr,
                    self.num_words,
                    q_ptr,
                    n_q,
                    self._pw_ptr,
                    self._vm_ptr,
                    self._gam_ptr,
                    self._num_conj_c,
                    self._syn_cap_c,
                    self._has_cap_c,
                )
            )

        if n_q == 1:
            hit_words = self.masks[int(query_ids[0])]
        elif n_q == 2:
            hit_words = np.bitwise_or(self.masks[int(query_ids[0])], self.masks[int(query_ids[1])])
        else:
            hit_words = np.bitwise_or.reduce(self.masks[np.asarray(query_ids, dtype=np.int64)], axis=0)
        return self._price_from_hit_words_numpy(hit_words)

    def cq_hit_words(self, cq_res: CQProvenanceResult) -> np.ndarray:
        """Compute exact Proposition 3.2 CQ disagreement bitmask across all m cuts in bitwise word operations:
            z_M^CQ(q) = OR_{t in q(C)}  AND_{W in Wit(q, t; C)}  OR_{e in W} z_M({e}).
        """
        if not cq_res.answer_witnesses:
            return np.zeros(self.num_words, dtype=np.uint64)
        total_or = np.zeros(self.num_words, dtype=np.uint64)
        for wit_family in cq_res.answer_witnesses:
            if not wit_family:
                continue
            ans_and = self.hit_words_ids(wit_family[0]).copy()
            for w_tup in wit_family[1:]:
                ans_and &= self.hit_words_ids(w_tup)
            total_or |= ans_and
        rem_bits = self.num_samples & 63
        if rem_bits != 0:
            total_or[-1] &= (np.uint64(1) << np.uint64(rem_bits)) - np.uint64(1)
        return total_or

    def cq_hit_vector(self, cq_res: CQProvenanceResult) -> np.ndarray:
        """Unpack Proposition 3.2 CQ disagreement bitmask into a length-m float64 indicator vector."""
        if not cq_res.answer_witnesses:
            return np.zeros(self.num_samples, dtype=np.float64)
        hw = self.cq_hit_words(cq_res)
        bits = _BYTE_LUT[hw.view(np.uint8)].ravel()
        return bits[: self.num_samples]

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        """Closure-free pricing of a SPARQL BGP / Conjunctive Query via Proposition 3.2."""
        if not cq_res.answer_witnesses:
            return 0.0
        return self._price_from_hit_words(self.cq_hit_words(cq_res))

    def price(self, query_triples: Iterable[Triple]) -> float:
        q_ids = [self.fact_to_id[t] for t in query_triples if t in self.fact_to_id]
        return self.price_ids(q_ids)

    def memory_bytes(self) -> int:
        """Core online pricing arrays (`masks`, `weights`, `sub_group_masks`, `sub_caps`, `sub_betas`, `virt_masks`, `gamma`)."""
        return int(
            self.masks.nbytes
            + self.weights.nbytes
            + self.sub_group_masks.nbytes
            + self.sub_caps.nbytes
            + self.sub_betas.nbytes
            + self.virt_masks.nbytes
            + self.gamma.nbytes
        )

    def memory_breakdown_bytes(self) -> Dict[str, int]:
        """Complete memory breakdown separating core bitwise arrays, submodular base arrays, compact interned
        fact-ID table, optional dynamic cone-seed cache (`cone_cut_records`), and raw CPython wrapper dict.
        """
        core_b = self.memory_bytes()
        sub_b = int(self.sub_group_masks.nbytes + self.sub_caps.nbytes + self.sub_betas.nbytes)
        compact_f_b, py_dict_b = _estimate_compact_fact_table_bytes(self.fact_to_id)
        cone_b = _estimate_cone_records_bytes(self.cone_cut_records)
        return {
            "core_arrays_bytes": core_b,
            "submodular_arrays_bytes": sub_b,
            "compact_fact_table_bytes": compact_f_b,
            "cone_cache_bytes": cone_b,
            "total_compact_online_bytes": core_b + compact_f_b,
            "total_with_dynamic_cache_bytes": core_b + compact_f_b + cone_b,
            "python_fact_dict_bytes": py_dict_b,
        }


class SparseCutListPricer:
    """Closure-free CSR inverted cut-list pricer for massive full-catalog workloads (m = Omega(|C|), 1M+ triples).
    Stores cuts(e) = {c in [m] : e in H_c} in O(sum_c |H_c|) memory and executes allocation-free C99 CSR merging!
    """

    def __init__(
        self,
        fact_to_id: Dict[Triple, int],
        indptr: np.ndarray,
        indices: np.ndarray,
        weights: np.ndarray,
        conjunctions_by_anchor: Optional[Dict[int, List[Tuple[Tuple[int, ...], float]]]] = None,
        syn_cap: Optional[float] = None,
    ) -> None:
        self.fact_to_id = fact_to_id
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.num_facts = int(len(self.indptr) - 1)
        self.weights = np.maximum(np.ascontiguousarray(weights, dtype=np.float64), 0.0)
        self.num_samples = int(len(self.weights))
        self.conjunctions_by_anchor = conjunctions_by_anchor or {}
        self.syn_cap = max(0.0, float(syn_cap)) if syn_cap is not None else None
        self._has_synergy = bool(self.conjunctions_by_anchor) and (self.syn_cap is None or self.syn_cap > 0.0)

        # Flatten anchored conjunction table into contiguous CSR arrays for allocation-free C99 evaluation
        self._conj_anchor_indptr: Optional[np.ndarray] = None
        self._conj_rest_indptr: Optional[np.ndarray] = None
        self._conj_rest_cuts: Optional[np.ndarray] = None
        self._conj_gamma: Optional[np.ndarray] = None
        if self._has_synergy and self.num_samples > 0:
            anc_indptr = np.zeros(self.num_samples + 1, dtype=np.int32)
            rest_indptr_list: List[int] = [0]
            rest_cuts_list: List[int] = []
            gamma_list: List[float] = []
            for c_anc in range(self.num_samples):
                entries = self.conjunctions_by_anchor.get(c_anc)
                if entries:
                    for rest_cuts, g_val in entries:
                        if g_val > 1e-12:
                            s_rest = sorted(int(c) for c in rest_cuts)
                            rest_cuts_list.extend(s_rest)
                            rest_indptr_list.append(len(rest_cuts_list))
                            gamma_list.append(float(g_val))
                anc_indptr[c_anc + 1] = len(gamma_list)
            if gamma_list:
                self._conj_anchor_indptr = np.ascontiguousarray(anc_indptr, dtype=np.int32)
                self._conj_rest_indptr = np.ascontiguousarray(rest_indptr_list, dtype=np.int32)
                self._conj_rest_cuts = np.ascontiguousarray(rest_cuts_list, dtype=np.int32)
                self._conj_gamma = np.ascontiguousarray(gamma_list, dtype=np.float64)
            else:
                self._has_synergy = False

        if _C_LIB is not None:
            self._indptr_ptr = self.indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            self._indices_ptr = self.indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            self._w_ptr = self.weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            # Thread-local query-ID scratch buffer: zero shared mutable state across concurrent reader threads!
            self._tls = threading.local()
            if self._has_synergy and self._conj_anchor_indptr is not None:
                self._conj_anc_ptr = self._conj_anchor_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                self._conj_rind_ptr = self._conj_rest_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                self._conj_rcut_ptr = self._conj_rest_cuts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                self._conj_gam_ptr = self._conj_gamma.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            else:
                self._conj_anc_ptr = ctypes.POINTER(ctypes.c_int32)()
                self._conj_rind_ptr = ctypes.POINTER(ctypes.c_int32)()
                self._conj_rcut_ptr = ctypes.POINTER(ctypes.c_int32)()
                self._conj_gam_ptr = ctypes.POINTER(ctypes.c_double)()

    def hit_cuts_ids(self, query_ids: Sequence[int]) -> np.ndarray:
        n_q = len(query_ids)
        if n_q == 0:
            return np.empty(0, dtype=np.int32)
        if n_q == 1:
            fid = int(query_ids[0])
            return self.indices[self.indptr[fid] : self.indptr[fid + 1]]
        slices = [self.indices[self.indptr[int(fid)] : self.indptr[int(fid) + 1]] for fid in query_ids]
        non_empty = [s for s in slices if len(s) > 0]
        if not non_empty:
            return np.empty(0, dtype=np.int32)
        if len(non_empty) == 1:
            return non_empty[0]
        return np.unique(np.concatenate(non_empty))

    def price_ids(self, query_ids: Sequence[int]) -> float:
        n_q = len(query_ids)
        if n_q == 0:
            return 0.0

        if _C_LIB is not None and n_q <= 256:
            if type(query_ids) is np.ndarray and query_ids.dtype == np.int32 and query_ids.flags.c_contiguous:
                q_ptr = query_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            else:
                try:
                    qbuf, q_ptr = self._tls.qpair
                except AttributeError:
                    qbuf = (ctypes.c_int32 * 256)()
                    q_ptr = ctypes.cast(qbuf, ctypes.POINTER(ctypes.c_int32))
                    self._tls.qpair = (qbuf, q_ptr)
                for i in range(n_q):
                    qbuf[i] = int(query_ids[i])
            if not self._has_synergy:
                c_res = float(
                    _C_LIB.prism_price_csr_linear(
                        self._indptr_ptr, self._indices_ptr, self._w_ptr, q_ptr, n_q
                    )
                )
                if c_res >= 0.0:
                    return c_res
            else:
                c_res = float(
                    _C_LIB.prism_price_csr_general(
                        self._indptr_ptr,
                        self._indices_ptr,
                        self._w_ptr,
                        q_ptr,
                        n_q,
                        self._conj_anc_ptr,
                        self._conj_rind_ptr,
                        self._conj_rcut_ptr,
                        self._conj_gam_ptr,
                        0.0 if self.syn_cap is None else self.syn_cap,
                        1 if self.syn_cap is not None else 0,
                    )
                )
                if c_res >= 0.0:
                    return c_res

        if n_q == 1:
            fid = int(query_ids[0])
            s, e = int(self.indptr[fid]), int(self.indptr[fid + 1])
            if s == e:
                return 0.0
            cuts = self.indices[s:e]
        else:
            cuts = self.hit_cuts_ids(query_ids)
            if len(cuts) == 0:
                return 0.0

        base_val = float(self.weights[cuts].sum())
        if not self._has_synergy:
            return base_val

        hit_lookup = set(cuts.tolist())
        syn_val = 0.0
        for c_anchor in hit_lookup:
            for rest_cuts, gamma_val in self.conjunctions_by_anchor.get(c_anchor, ()):
                if all(c_other in hit_lookup for c_other in rest_cuts):
                    syn_val += gamma_val
        if self.syn_cap is not None and syn_val > self.syn_cap:
            syn_val = self.syn_cap
        return base_val + syn_val

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        if not cq_res.answer_witnesses:
            return 0.0
        total_cuts: Set[int] = set()
        for wit_fam in cq_res.answer_witnesses:
            if not wit_fam:
                continue
            ans_cuts = set(self.hit_cuts_ids(wit_fam[0]).tolist())
            for w_tup in wit_fam[1:]:
                ans_cuts.intersection_update(self.hit_cuts_ids(w_tup).tolist())
                if not ans_cuts:
                    break
            total_cuts.update(ans_cuts)
        if not total_cuts:
            return 0.0
        cuts_arr = np.fromiter(total_cuts, dtype=np.int32, count=len(total_cuts))
        base_val = float(self.weights[cuts_arr].sum())
        if not self._has_synergy:
            return base_val
        syn_val = 0.0
        for c_anchor in total_cuts:
            for rest_cuts, gamma_val in self.conjunctions_by_anchor.get(c_anchor, ()):
                if all(c_other in total_cuts for c_other in rest_cuts):
                    syn_val += gamma_val
        if self.syn_cap is not None and syn_val > self.syn_cap:
            syn_val = self.syn_cap
        return base_val + syn_val

    def price(self, query_triples: Iterable[Triple]) -> float:
        q_ids = [self.fact_to_id[t] for t in query_triples if t in self.fact_to_id]
        return self.price_ids(q_ids)

    def memory_bytes(self) -> int:
        if self._conj_anchor_indptr is not None and self._conj_rest_indptr is not None and self._conj_rest_cuts is not None and self._conj_gamma is not None:
            syn_bytes = int(
                self._conj_anchor_indptr.nbytes
                + self._conj_rest_indptr.nbytes
                + self._conj_rest_cuts.nbytes
                + self._conj_gamma.nbytes
            )
        else:
            syn_bytes = sum(sum((len(rest) + 1) * 8 for rest, _ in v) for v in self.conjunctions_by_anchor.values())
        return int(self.indptr.nbytes + self.indices.nbytes + self.weights.nbytes + syn_bytes)

    def memory_breakdown_bytes(self) -> Dict[str, int]:
        core_b = self.memory_bytes()
        compact_f_b, py_dict_b = _estimate_compact_fact_table_bytes(self.fact_to_id)
        return {
            "core_arrays_bytes": core_b,
            "compact_fact_table_bytes": compact_f_b,
            "cone_cache_bytes": 0,
            "total_compact_online_bytes": core_b + compact_f_b,
            "python_fact_dict_bytes": py_dict_b,
        }


# =============================================================================
# Core BCBS + SepCut Minimal Cut Extractors & Incremental Update Engine
# =============================================================================


def _greedy_local_minimal_cut(
    cone_size: int,
    local_derivs: Sequence[Tuple[Tuple[int, ...], int]],
    target_loc: int,
    rng: Optional[np.random.Generator] = None,
    candidates_order: Optional[Sequence[int]] = None,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[int]:
    """Incremental unit-propagation greedy maximal target-avoiding closed world inside Cone_R(f),
    accelerated with monotone backward `doomed` propagation (`doomed[v] == True` when rem == 1) and
    exact rollback when multi-premise diamond derivations fire (worst-case Theta(|Cone_R(f)| * ||R_cone(f)||)).
    """
    if cone_size == 1 or not local_derivs:
        if stats_out is not None:
            stats_out["rollbacks"] = 0
            stats_out["prop_steps"] = 0
        return [target_loc]

    prem_to_d: List[List[int]] = [[] for _ in range(cone_size)]
    head_to_d: List[List[int]] = [[] for _ in range(cone_size)]
    norm_bodies = [tuple(dict.fromkeys(b)) for b, _ in local_derivs]
    heads = [h for _, h in local_derivs]
    rem = [len(b) for b in norm_bodies]
    prem_sum = [sum(b) for b in norm_bodies]
    for d_idx, (body, h) in enumerate(zip(norm_bodies, heads)):
        head_to_d[h].append(d_idx)
        for p in body:
            prem_to_d[p].append(d_idx)

    if candidates_order is not None:
        candidates = [i for i in candidates_order if i != target_loc]
    else:
        assert rng is not None
        candidates = [i for i in range(cone_size) if i != target_loc]
        rng.shuffle(candidates)

    in_M = [False] * cone_size
    doomed = [False] * cone_size
    prop_steps = 0
    rollbacks = 0

    def _propagate_doomed(seed_node: int) -> None:
        nonlocal prop_steps
        if doomed[seed_node]:
            return
        doomed[seed_node] = True
        dq = [seed_node]
        q_idx = 0
        while q_idx < len(dq):
            v = dq[q_idx]
            q_idx += 1
            for d_idx in head_to_d[v]:
                prop_steps += 1
                if rem[d_idx] == 1:
                    last_p = prem_sum[d_idx]
                    if not in_M[last_p] and not doomed[last_p]:
                        doomed[last_p] = True
                        dq.append(last_p)

    _propagate_doomed(target_loc)

    for x in candidates:
        if in_M[x] or doomed[x]:
            continue
        added = [x]
        rem_deltas: List[Tuple[int, int]] = []
        hit_doomed = False
        idx = 0
        in_M[x] = True
        while idx < len(added):
            u = added[idx]
            idx += 1
            for d_idx in prem_to_d[u]:
                prop_steps += 1
                old_r = rem[d_idx]
                rem_deltas.append((d_idx, old_r))
                new_r = old_r - 1
                rem[d_idx] = new_r
                if new_r == 0:
                    h = heads[d_idx]
                    if doomed[h]:
                        hit_doomed = True
                        break
                    if not in_M[h]:
                        in_M[h] = True
                        added.append(h)
            if hit_doomed:
                break

        if hit_doomed:
            rollbacks += 1
            for u in added:
                in_M[u] = False
            for d_idx, old_r in reversed(rem_deltas):
                rem[d_idx] = old_r
            _propagate_doomed(x)
        else:
            newly_doomed: List[int] = []
            for u in added:
                for d_idx in prem_to_d[u]:
                    prem_sum[d_idx] -= u
            for u in added:
                for d_idx in prem_to_d[u]:
                    if rem[d_idx] == 1 and doomed[heads[d_idx]]:
                        newly_doomed.append(prem_sum[d_idx])
            for p_node in newly_doomed:
                if not in_M[p_node] and not doomed[p_node]:
                    _propagate_doomed(p_node)

    if stats_out is not None:
        stats_out["rollbacks"] = rollbacks
        stats_out["prop_steps"] = prop_steps

    return [i for i in range(cone_size) if not in_M[i]]


def _greedy_seeded_minimal_cut_with_init(
    cone_size: int,
    local_derivs: List[Tuple[Tuple[int, ...], int]],
    target_loc: int,
    init_in_M_locs: Sequence[int],
    rng: np.random.Generator,
) -> Optional[List[int]]:
    """Extend M_0 = Cl_R(B \\ {e_r}) greedily into M in M(f*), returning H = Cone_R(f*) \\ M (Theorem 5.1(3))."""
    rem = [len(b) for b, _ in local_derivs]
    prem_sum = [sum(b) for b, _ in local_derivs]
    heads = [h for _, h in local_derivs]
    prem_to_d: List[List[int]] = [[] for _ in range(cone_size)]
    head_to_d: List[List[int]] = [[] for _ in range(cone_size)]
    for d_idx, (b, h) in enumerate(local_derivs):
        head_to_d[h].append(d_idx)
        for p in b:
            prem_to_d[p].append(d_idx)

    in_M = [False] * cone_size
    doomed = [False] * cone_size

    queue: List[int] = []
    for loc_i in init_in_M_locs:
        if loc_i == target_loc:
            return None
        if not in_M[loc_i]:
            in_M[loc_i] = True
            queue.append(loc_i)

    q_ptr = 0
    while q_ptr < len(queue):
        u = queue[q_ptr]
        q_ptr += 1
        for d_idx in prem_to_d[u]:
            rem[d_idx] -= 1
            prem_sum[d_idx] -= u
            if rem[d_idx] == 0:
                h = heads[d_idx]
                if h == target_loc:
                    return None
                if not in_M[h]:
                    in_M[h] = True
                    queue.append(h)

    def _propagate_doomed(seed_node: int) -> None:
        if doomed[seed_node]:
            return
        doomed[seed_node] = True
        dq = [seed_node]
        qi = 0
        while qi < len(dq):
            v = dq[qi]
            qi += 1
            for d_idx in head_to_d[v]:
                if rem[d_idx] == 1:
                    last_p = prem_sum[d_idx]
                    if 0 <= last_p < cone_size and not in_M[last_p] and not doomed[last_p]:
                        doomed[last_p] = True
                        dq.append(last_p)

    _propagate_doomed(target_loc)
    candidates = [i for i in range(cone_size) if i != target_loc and not in_M[i] and not doomed[i]]
    rng.shuffle(candidates)

    for x in candidates:
        if in_M[x] or doomed[x]:
            continue
        added = [x]
        rem_deltas: List[Tuple[int, int]] = []
        hit_doomed = False
        idx = 0
        in_M[x] = True
        while idx < len(added):
            u = added[idx]
            idx += 1
            for d_idx in prem_to_d[u]:
                old_r = rem[d_idx]
                rem_deltas.append((d_idx, old_r))
                new_r = old_r - 1
                rem[d_idx] = new_r
                if new_r == 0:
                    h = heads[d_idx]
                    if doomed[h]:
                        hit_doomed = True
                        break
                    if not in_M[h]:
                        in_M[h] = True
                        added.append(h)
            if hit_doomed:
                break

        if hit_doomed:
            for u in added:
                in_M[u] = False
            for d_idx, old_r in reversed(rem_deltas):
                rem[d_idx] = old_r
            _propagate_doomed(x)
        else:
            newly_doomed: List[int] = []
            for u in added:
                for d_idx in prem_to_d[u]:
                    prem_sum[d_idx] -= u
            for u in added:
                for d_idx in prem_to_d[u]:
                    if rem[d_idx] == 1 and doomed[heads[d_idx]]:
                        newly_doomed.append(prem_sum[d_idx])
            for p_node in newly_doomed:
                if 0 <= p_node < cone_size and not in_M[p_node] and not doomed[p_node]:
                    _propagate_doomed(p_node)

    return [i for i in range(cone_size) if not in_M[i]]


def derive_canonical_seed(kg: HornKG) -> int:
    """Derive a deterministic 64-bit seed from canonical (C, R_gnd) via SHA-256 (PID == 0.00%)."""
    h = hashlib.sha256()
    for s_e, r_e, o_e in kg.facts:
        h.update(s_e.encode("utf-8") + b"\x00" + r_e.encode("utf-8") + b"\x00" + o_e.encode("utf-8") + b"\n")
    h.update(b"---DERIVS---\n")
    for body, head in sorted(zip(kg.deriv_bodies, kg.deriv_heads)):
        h.update(",".join(str(p) for p in body).encode("ascii") + b"->" + str(head).encode("ascii") + b"\n")
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)


def derive_local_cone_seed(
    kg: HornKG,
    global_ids: Sequence[int],
    local_derivs: Sequence[Tuple[Tuple[int, ...], int]],
    target_loc: int,
) -> int:
    """Derive a deterministic 64-bit seed solely from target f's local backward cone (Cone_R(f), R_cone(f))."""
    if len(global_ids) == 1 and not local_derivs:
        # Fast O(1) deterministic SHA-256 seed for EDB base facts with singleton cones
        s_t, r_t, o_t = kg.facts[global_ids[0]]
        payload = (
            b"TARGET:" + s_t.encode("utf-8") + b"\x00" + r_t.encode("utf-8") + b"\x00" + o_t.encode("utf-8") + b"\n"
            + s_t.encode("utf-8") + b"\x00" + r_t.encode("utf-8") + b"\x00" + o_t.encode("utf-8") + b"\n---CONE-DERIVS---\n"
        )
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little", signed=False)

    h = hashlib.sha256()
    s_t, r_t, o_t = kg.facts[global_ids[target_loc]]
    h.update(b"TARGET:" + s_t.encode("utf-8") + b"\x00" + r_t.encode("utf-8") + b"\x00" + o_t.encode("utf-8") + b"\n")
    for gid in global_ids:
        s_e, r_e, o_e = kg.facts[gid]
        h.update(s_e.encode("utf-8") + b"\x00" + r_e.encode("utf-8") + b"\x00" + o_e.encode("utf-8") + b"\n")
    h.update(b"---CONE-DERIVS---\n")
    for body, head in sorted((tuple(sorted(b)), hd) for b, hd in local_derivs):
        h.update(",".join(str(p) for p in body).encode("ascii") + b"->" + str(head).encode("ascii") + b"\n")
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)


def _forbid_cone_truncation(
    max_cone_depth: Optional[int],
    max_cone_size: Optional[int],
    caller: str,
    size_param_name: str = "max_cone_size",
) -> None:
    """Enforce untruncated backward cones in all CloPrice cut-index builders.

    Truncating Cone_R(f) to a proper subset T drops derivations crossing the boundary of T, so the
    lifted complement M_loc U (C \\ T) is not globally R-closed and breaks Axioms A2, A3, and A4_eps.
    """
    if max_cone_depth is not None or max_cone_size is not None:
        raise ValueError(
            f"{caller} forbids cone truncation (got max_cone_depth={max_cone_depth!r}, "
            f"{size_param_name}={max_cone_size!r}): truncating Cone_R(f) violates global R-closure "
            "and breaks Axioms A2, A3, and A4_eps. Pass None (default) for exact untruncated cones."
        )


def build_prism_index(
    kg: HornKG,
    fact_values: Optional[np.ndarray] = None,
    num_samples: int = 256,
    max_cone_depth: Optional[int] = None,
    max_cone_size: Optional[int] = None,
    seed: Optional[int] = None,
    seed_mode: str = "global",
    demand_samples: Optional[Sequence[BuyerDemandSample]] = None,
    exploration_mix: float = 0.20,
) -> Tuple[PRISMBitsetPricer, List[int], BCBSSampleDiagnostics]:
    """Offline Stage 1 of PRISM: sample minimal proof cuts via local backward cones and pack uint64 bitsets.
    When `fact_values is None`, target sampling quotas `q_f` are computed strictly from `(kg, demand_samples)`
    via `estimate_demand_driven_quotas` with ZERO oracle per-fact valuation input!
    """
    _forbid_cone_truncation(max_cone_depth, max_cone_size, "build_prism_index")
    if fact_values is None:
        v = estimate_demand_driven_quotas(kg, demand_samples=demand_samples, exploration_mix=exploration_mix)
    else:
        v = np.asarray(fact_values, dtype=np.float64)
    assert v.shape == (kg.num_facts,) and np.all(v >= 0.0)

    active_ids = np.flatnonzero(v > 0.0)
    v_tot = float(np.sum(v[active_ids]))
    assert v_tot > 0.0, "At least one fact must have positive quota weight"
    probs = v[active_ids] / v_tot

    num_words = (num_samples + 63) // 64
    masks = np.zeros((kg.num_facts, num_words), dtype=np.uint64)

    cone_cache: Dict[int, Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int]] = {}
    sampled_targets: List[int] = []
    cone_sizes: List[int] = []
    cut_sizes: List[int] = []
    total_rollbacks = 0
    total_trials = 0
    cone_records: Optional[Dict[Triple, Tuple[int, List[Tuple[Triple, ...]]]]] = None

    if seed_mode == "local_cone":
        exact_quotas = probs * num_samples
        quotas = np.floor(exact_quotas + 1e-12).astype(np.int64)
        rem_slots = int(num_samples - int(np.sum(quotas)))
        frac_rems = exact_quotas - quotas

        # Exact candidate pruning: any ia with quotas[ia] == 0 and frac_rems[ia] strictly below the rem_slots-th
        # largest fractional remainder can NEVER win remainder tie-breaking, avoiding O(|C|) unused cone extractions!
        if rem_slots <= 0 or len(active_ids) == 0:
            cand_indices = np.flatnonzero(quotas > 0)
            theta_rem = 2.0
        elif rem_slots >= len(active_ids):
            cand_indices = np.arange(len(active_ids), dtype=np.int64)
            theta_rem = -1.0
        else:
            theta_rem = float(np.partition(frac_rems, len(frac_rems) - rem_slots)[len(frac_rems) - rem_slots])
            cand_indices = np.flatnonzero((quotas > 0) | (frac_rems >= theta_rem - 1e-15))

        cand_seeds: Dict[int, int] = {}
        for idx_a_raw in cand_indices:
            idx_a = int(idx_a_raw)
            gid = int(active_ids[idx_a])
            if not kg.head_to_derivs[gid]:
                cand_seeds[idx_a] = derive_local_cone_seed(kg, [gid], [], 0)
            else:
                cached = kg.extract_backward_cone(gid, max_depth=max_cone_depth, max_cone_size=max_cone_size)
                cone_cache[gid] = cached
                cand_seeds[idx_a] = derive_local_cone_seed(kg, *cached)

        if rem_slots > 0 and len(cand_indices) > 0:
            rems = [
                (float(frac_rems[int(ia)]), cand_seeds[int(ia)], int(active_ids[int(ia)]), int(ia))
                for ia in cand_indices
                if float(frac_rems[int(ia)]) >= theta_rem - 1e-15
            ]
            rems.sort(reverse=True)
            for _, _, _, idx_a in rems[:rem_slots]:
                quotas[idx_a] += 1

        cone_records = {}
        ordered_draws: List[Tuple[int, Triple, int, int, List[int], List[int]]] = []
        nonzero_indices = np.flatnonzero(quotas > 0)
        for idx_a_raw in cand_indices:
            idx_a = int(idx_a_raw)
            target_gid = int(active_ids[idx_a])
            cone_records[kg.facts[target_gid]] = (cand_seeds[idx_a], [])

        for idx_a_raw in nonzero_indices:
            idx_a = int(idx_a_raw)
            count = int(quotas[idx_a])
            target_gid = int(active_ids[idx_a])
            t_triple = kg.facts[target_gid]
            xi_f = cand_seeds[idx_a]
            if not kg.head_to_derivs[target_gid]:
                saved_cuts = [(t_triple,)] * count
                for rep in range(count):
                    ordered_draws.append((xi_f, t_triple, rep, target_gid, [target_gid], [0]))
                cone_records[t_triple] = (xi_f, saved_cuts)
                continue

            if target_gid not in cone_cache:
                cone_cache[target_gid] = kg.extract_backward_cone(
                    target_gid, max_depth=max_cone_depth, max_cone_size=max_cone_size
                )
            global_ids, local_derivs, target_loc = cone_cache[target_gid]
            local_rng = np.random.default_rng(xi_f)
            c_size = len(global_ids)
            saved_cuts = []
            for rep in range(count):
                st_loc: Dict[str, int] = {}
                local_cut = _greedy_local_minimal_cut(c_size, local_derivs, target_loc, local_rng, stats_out=st_loc)
                total_rollbacks += st_loc.get("rollbacks", 0)
                total_trials += max(0, c_size - 1)
                ordered_draws.append((xi_f, t_triple, rep, target_gid, global_ids, local_cut))
                saved_cuts.append(tuple(kg.facts[global_ids[li]] for li in local_cut))
            cone_records[t_triple] = (xi_f, saved_cuts)

        # Canonical column order `(xi_f, f, r)` matching Theorem 5.1(3)
        ordered_draws.sort(key=lambda item: (item[0], item[1], item[2]))
        for j, (_, _, _, target_gid, global_ids, local_cut) in enumerate(ordered_draws):
            sampled_targets.append(target_gid)
            cone_sizes.append(len(global_ids))
            cut_sizes.append(len(local_cut))
            word_idx = j >> 6
            bit_mask = np.uint64(1) << np.uint64(j & 63)
            for loc_i in local_cut:
                masks[global_ids[loc_i], word_idx] |= bit_mask
    else:
        eff_seed = derive_canonical_seed(kg) if seed is None else int(seed)
        rng = np.random.default_rng(eff_seed)
        sampled_targets_idx = rng.choice(len(active_ids), size=num_samples, p=probs)

        for j, t_idx in enumerate(sampled_targets_idx):
            target_gid = int(active_ids[t_idx])
            sampled_targets.append(target_gid)
            if not kg.head_to_derivs[target_gid]:
                cone_sizes.append(1)
                cut_sizes.append(1)
                masks[target_gid, j >> 6] |= np.uint64(1) << np.uint64(j & 63)
                continue
            cached = cone_cache.get(target_gid)
            if cached is None:
                cached = kg.extract_backward_cone(target_gid, max_depth=max_cone_depth, max_cone_size=max_cone_size)
                cone_cache[target_gid] = cached
            global_ids, local_derivs, target_loc = cached
            c_size = len(global_ids)
            cone_sizes.append(c_size)

            st_loc = {}
            local_cut = _greedy_local_minimal_cut(c_size, local_derivs, target_loc, rng, stats_out=st_loc)
            total_rollbacks += st_loc.get("rollbacks", 0)
            total_trials += max(0, c_size - 1)
            cut_sizes.append(len(local_cut))

            word_idx = j >> 6
            bit_mask = np.uint64(1) << np.uint64(j & 63)
            for loc_i in local_cut:
                masks[global_ids[loc_i], word_idx] |= bit_mask

    weights = np.full(num_samples, v_tot / num_samples, dtype=np.float64)
    pricer = PRISMBitsetPricer(kg.fact_to_id, masks, weights, cone_cut_records=cone_records)
    diag = BCBSSampleDiagnostics(
        num_samples=num_samples,
        mean_cone_size=float(np.mean(cone_sizes)) if cone_sizes else 1.0,
        max_cone_size=int(np.max(cone_sizes)) if cone_sizes else 1,
        mean_cut_size=float(np.mean(cut_sizes)) if cut_sizes else 1.0,
        non_collapse_rate=1.0,
        total_rollbacks=total_rollbacks,
        total_candidate_trials=total_trials,
        rollback_rate=float(total_rollbacks / max(total_trials, 1)),
    )
    return pricer, sampled_targets, diag


def update_prism_index_incremental(
    prev_pricer: PRISMBitsetPricer,
    new_kg: HornKG,
    new_fact_values: Optional[np.ndarray] = None,
    affected_new_target_ids: Optional[Set[int]] = None,
    num_samples: int = 256,
    max_cone_depth: Optional[int] = None,
    max_cone_size: Optional[int] = None,
    demand_samples: Optional[Sequence[BuyerDemandSample]] = None,
    exploration_mix: float = 0.20,
) -> Tuple[PRISMBitsetPricer, dict]:
    """Incremental maintenance of a `local_cone`-seeded PRISM cut index under dynamic KG updates (Theorem 5.1(4)).
    Pass a superset of targets whose backward cones changed, in the new graph's IDs.
    With no such information (None), recompute all candidate cones. An explicit empty
    set certifies that all retained cones are unchanged. For a valid supplied delta this
    avoids cone traversals over unaffected targets and skips sampling on zero-quota targets,
    while producing a BIT-FOR-BIT IDENTICAL index to a full from-scratch `build_prism_index(..., seed_mode='local_cone')`!
    """
    _forbid_cone_truncation(max_cone_depth, max_cone_size, "update_prism_index_incremental")
    assert prev_pricer.cone_cut_records is not None, "Previous pricer must be built with seed_mode='local_cone'"
    # An unknown delta never establishes that a matching old fact has the same cone.
    # The caller can explicitly certify that no retained cone changed with set().
    prev_records = prev_pricer.cone_cut_records if affected_new_target_ids is not None else {}
    affected_set = affected_new_target_ids if affected_new_target_ids is not None else set()

    if new_fact_values is None:
        v = estimate_demand_driven_quotas(new_kg, demand_samples=demand_samples, exploration_mix=exploration_mix)
    else:
        v = np.asarray(new_fact_values, dtype=np.float64)
    if v.shape != (new_kg.num_facts,) or not np.all(np.isfinite(v) & (v >= 0.0)):
        raise ValueError("Expected one finite nonnegative quota per fact")
    active_ids = np.flatnonzero(v > 0.0)
    v_tot = float(np.sum(v[active_ids]))
    if not 0.0 < v_tot < float("inf"):
        raise ValueError("Expected a finite positive total quota")
    probs = v[active_ids] / v_tot

    exact_quotas = probs * num_samples
    quotas = np.floor(exact_quotas + 1e-12).astype(np.int64)
    rem_slots = int(num_samples - int(np.sum(quotas)))
    frac_rems = exact_quotas - quotas

    if rem_slots <= 0 or len(active_ids) == 0:
        cand_indices = np.flatnonzero(quotas > 0)
        theta_rem = 2.0
    elif rem_slots >= len(active_ids):
        cand_indices = np.arange(len(active_ids), dtype=np.int64)
        theta_rem = -1.0
    else:
        theta_rem = float(np.partition(frac_rems, len(frac_rems) - rem_slots)[len(frac_rems) - rem_slots])
        cand_indices = np.flatnonzero((quotas > 0) | (frac_rems >= theta_rem - 1e-15))

    cone_cache: Dict[int, Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int]] = {}
    reused_targets = 0
    recomputed_cones = 0

    f2id = new_kg.fact_to_id
    facts_list = new_kg.facts
    head_derivs = new_kg.head_to_derivs
    # Retain unaffected cached records in O(|prev_records|) without iterating over O(|C|) zero-quota facts!
    new_records: Dict[Triple, Tuple[int, List[Tuple[Triple, ...]]]] = {
        tr_k: rec_v for tr_k, rec_v in prev_records.items() if (tr_k in f2id) and (f2id[tr_k] not in affected_set)
    }

    cand_seeds: Dict[int, int] = {}
    for idx_a_raw in cand_indices:
        idx_a = int(idx_a_raw)
        gid = int(active_ids[idx_a])
        t_triple = facts_list[gid]
        if (gid not in affected_set) and (t_triple in prev_records):
            rec = prev_records[t_triple]
            cand_seeds[idx_a] = rec[0]
            new_records[t_triple] = rec
            reused_targets += 1
        elif not head_derivs[gid]:
            xi_s = derive_local_cone_seed(new_kg, [gid], [], 0)
            cand_seeds[idx_a] = xi_s
            new_records[t_triple] = (xi_s, [])
            recomputed_cones += 1
        else:
            cached = new_kg.extract_backward_cone(gid, max_depth=max_cone_depth, max_cone_size=max_cone_size)
            cone_cache[gid] = cached
            xi_s = derive_local_cone_seed(new_kg, *cached)
            cand_seeds[idx_a] = xi_s
            new_records[t_triple] = (xi_s, [])
            recomputed_cones += 1

    if rem_slots > 0 and len(cand_indices) > 0:
        rems = [
            (float(frac_rems[int(ia)]), cand_seeds[int(ia)], int(active_ids[int(ia)]), int(ia))
            for ia in cand_indices
            if float(frac_rems[int(ia)]) >= theta_rem - 1e-15
        ]
        rems.sort(reverse=True)
        for _, _, _, idx_a in rems[:rem_slots]:
            quotas[idx_a] += 1

    ordered_draws: List[Tuple[int, Triple, int, Tuple[Triple, ...]]] = []
    # Strictly iterate ONLY over the <= m positive-quota targets (O(m) instead of O(|C|)!)
    for idx_a_raw in np.flatnonzero(quotas > 0):
        idx_a = int(idx_a_raw)
        count = int(quotas[idx_a])
        target_gid = int(active_ids[idx_a])
        t_triple = facts_list[target_gid]
        xi_f = cand_seeds[idx_a]

        if (target_gid not in affected_set) and (t_triple in prev_records) and len(prev_records[t_triple][1]) >= count:
            saved_cuts = list(prev_records[t_triple][1][:count])
            for rep, cut_triples in enumerate(saved_cuts):
                ordered_draws.append((xi_f, t_triple, rep, cut_triples))
            new_records[t_triple] = (xi_f, saved_cuts)
        elif not head_derivs[target_gid]:
            saved_cuts = [(t_triple,)] * count
            for rep in range(count):
                ordered_draws.append((xi_f, t_triple, rep, (t_triple,)))
            new_records[t_triple] = (xi_f, saved_cuts)
        else:
            if target_gid not in cone_cache:
                cone_cache[target_gid] = new_kg.extract_backward_cone(
                    target_gid, max_depth=max_cone_depth, max_cone_size=max_cone_size
                )
                recomputed_cones += 1
            global_ids, local_derivs, target_loc = cone_cache[target_gid]
            local_rng = np.random.default_rng(xi_f)
            c_size = len(global_ids)
            saved_cuts = []
            for rep in range(count):
                local_cut = _greedy_local_minimal_cut(c_size, local_derivs, target_loc, local_rng)
                cut_triples = tuple(facts_list[global_ids[li]] for li in local_cut)
                ordered_draws.append((xi_f, t_triple, rep, cut_triples))
                saved_cuts.append(cut_triples)
            new_records[t_triple] = (xi_f, saved_cuts)

    # Canonical column order `(xi_f, f, r)` matching Theorem 5.1(3)
    ordered_draws.sort(key=lambda item: (item[0], item[1], item[2]))
    num_words = (num_samples + 63) // 64
    masks = np.zeros((new_kg.num_facts, num_words), dtype=np.uint64)
    for j, (_, _, _, cut_triples) in enumerate(ordered_draws):
        word_idx = j >> 6
        bit_mask = np.uint64(1) << np.uint64(j & 63)
        for tr in cut_triples:
            masks[f2id[tr], word_idx] |= bit_mask

    weights = np.full(num_samples, v_tot / num_samples, dtype=np.float64)
    updated_pricer = PRISMBitsetPricer(f2id, masks, weights, cone_cut_records=new_records)
    return updated_pricer, {
        "active_targets_total": int(len(cand_indices)),
        "reused_targets": int(reused_targets),
        "recomputed_cones": int(recomputed_cones),
        "positive_quota_targets": int(np.sum(quotas > 0)),
    }


def _derive_branch_seed(
    kg: HornKG,
    global_ids: Sequence[int],
    local_derivs: Sequence[Tuple[Tuple[int, ...], int]],
    target_gid: int,
    support_gids: Sequence[int],
    branch_gid: int,
) -> int:
    h = hashlib.sha256()
    h.update(repr(kg.facts[target_gid]).encode("utf-8") + b"\n")
    for gid in support_gids:
        h.update(repr(kg.facts[gid]).encode("utf-8") + b"|")
    h.update(b"\nBRANCH:" + repr(kg.facts[branch_gid]).encode("utf-8") + b"\n")
    for gid in global_ids:
        h.update(repr(kg.facts[gid]).encode("utf-8") + b";")
    for body, hd in sorted((tuple(sorted(b)), hd) for b, hd in local_derivs):
        h.update(f"{body}->{hd}\n".encode("ascii"))
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)


def _prune_to_minimal_support(kg: HornKG, body_ids: Sequence[int], head_id: int) -> Tuple[int, ...]:
    cur = list(sorted(set(int(x) for x in body_ids)))
    if len(cur) < 2:
        return tuple(cur)
    other_deriv_possible = False
    cur_set = set(cur)
    for p in cur:
        for d_id in kg.prem_to_derivs[p]:
            b_d = kg.deriv_bodies[d_id]
            if len(b_d) < len(cur) and set(b_d).issubset(cur_set):
                other_deriv_possible = True
                break
        if other_deriv_possible:
            break
    if not other_deriv_possible:
        return tuple(cur)

    changed = True
    while changed and len(cur) >= 2:
        changed = False
        for idx in range(len(cur)):
            sub = cur[:idx] + cur[idx + 1 :]
            if head_id in kg.forward_closure_ids(sub):
                cur = sub
                changed = True
                break
    return tuple(cur)


def _direct_entailed_targets(kg: HornKG, query_ids: Sequence[int]) -> List[int]:
    cl_set = kg.forward_closure_ids(query_ids)
    return sorted(fid for fid in cl_set if kg.head_to_derivs[fid])


def augment_canonical_separating_cuts(
    kg: HornKG,
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    max_added_cuts: int = 1024,
    max_cone_depth: Optional[int] = None,
    min_cone_size: Optional[int] = None,
) -> PRISMBitsetPricer:
    """Unbounded-arity canonical separating cut augmentation (`SepCut`, Theorem 5.1(3)).
    Tries the first six ordered multi-premise derivations per candidate, up to the cut budget.
    """
    _forbid_cone_truncation(
        max_cone_depth, min_cone_size, "augment_canonical_separating_cuts", size_param_name="min_cone_size"
    )
    m_orig = base_pricer.num_samples
    uniq_q_weights: Dict[Tuple[int, ...], float] = {}
    for s in demand_samples:
        if not s.query_ids:
            continue
        q_key = tuple(sorted(set(int(x) for x in s.query_ids)))
        uniq_q_weights[q_key] = uniq_q_weights.get(q_key, 0.0) + float(s.weight)

    target_weights: Dict[int, float] = {}
    for q_key, w_q in uniq_q_weights.items():
        for t_id in _direct_entailed_targets(kg, q_key):
            target_weights[t_id] = target_weights.get(t_id, 0.0) + w_q

    cand_targets = set(target_weights.keys())
    if not cand_targets or max_added_cuts <= 0:
        return base_pricer

    max_arity = max(
        (len(kg.deriv_bodies[d]) for h in cand_targets for d in kg.head_to_derivs[h]),
        default=2,
    )
    eff_depth = max_cone_depth
    eff_cone_size: Optional[int] = None if min_cone_size is None else max(min_cone_size, 3 * max_arity + 32)
    eff_max_cuts = int(max_added_cuts)

    if len(cand_targets) * max_arity <= eff_max_cuts:
        ordered_targets = sorted(cand_targets)
    else:
        ordered_targets = sorted(cand_targets, key=lambda h: (-target_weights[h], h))

    added_cuts_global: List[List[int]] = []

    for h_gid in ordered_targets:
        if len(added_cuts_global) >= eff_max_cuts:
            break
        cone_h: Optional[Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int]] = None
        gid_to_loc_h: Optional[Dict[int, int]] = None
        deriv_ids = sorted(
            [d for d in kg.head_to_derivs[h_gid] if len(kg.deriv_bodies[d]) >= 2],
            key=lambda d: (-len(kg.deriv_bodies[d]), kg.deriv_bodies[d]),
        )
        for d_id in deriv_ids[:6]:
            if len(added_cuts_global) >= eff_max_cuts:
                break
            min_sup = _prune_to_minimal_support(kg, kg.deriv_bodies[d_id], h_gid)
            if len(min_sup) < 2:
                continue

            z_h = base_pricer.hit_vector_ids([h_gid]) > 0.5
            z_sup = [base_pricer.hit_vector_ids([p]) > 0.5 for p in min_sup]
            sup_mat = np.vstack(z_sup)
            total_sup_hits = np.sum(sup_mat, axis=0)

            for r_idx, p_r in enumerate(min_sup):
                if len(added_cuts_global) >= eff_max_cuts:
                    break
                if np.any(z_h & sup_mat[r_idx] & (total_sup_hits == 1)):
                    continue

                other_set = {min_sup[o] for o in range(len(min_sup)) if o != r_idx}
                found_in_added = False
                for cut_set in added_cuts_global:
                    c_s = set(cut_set)
                    if (h_gid in c_s) and (p_r in c_s) and c_s.isdisjoint(other_set):
                        found_in_added = True
                        break
                if found_in_added:
                    continue

                if cone_h is None:
                    cone_h = kg.extract_backward_cone(
                        h_gid, max_depth=eff_depth, max_cone_size=eff_cone_size
                    )
                    gid_to_loc_h = {g: li for li, g in enumerate(cone_h[0])}
                global_ids, local_derivs, target_loc = cone_h
                assert gid_to_loc_h is not None
                if p_r not in gid_to_loc_h or not all(p in gid_to_loc_h for p in min_sup):
                    continue

                init_locs = [gid_to_loc_h[min_sup[o]] for o in range(len(min_sup)) if o != r_idx]
                b_seed = _derive_branch_seed(kg, global_ids, local_derivs, h_gid, min_sup, p_r)
                loc_cut = _greedy_seeded_minimal_cut_with_init(
                    len(global_ids), local_derivs, target_loc, init_locs, np.random.default_rng(b_seed)
                )
                if loc_cut is not None and len(loc_cut) > 0:
                    added_cuts_global.append([global_ids[li] for li in loc_cut])

    if not added_cuts_global:
        return base_pricer

    m_new = m_orig + len(added_cuts_global)
    n_words_new = (m_new + 63) // 64
    new_masks = np.zeros((base_pricer.num_facts, n_words_new), dtype=np.uint64)
    new_masks[:, : base_pricer.num_words] = base_pricer.masks
    for idx_add, cut_gids in enumerate(added_cuts_global):
        j = m_orig + idx_add
        w_idx = j >> 6
        b_mask = np.uint64(1) << np.uint64(j & 63)
        for gid in cut_gids:
            new_masks[gid, w_idx] |= b_mask

    new_weights = np.zeros(m_new, dtype=np.float64)
    new_weights[:m_orig] = base_pricer.weights
    return PRISMBitsetPricer(
        base_pricer.fact_to_id,
        new_masks,
        new_weights,
        cone_cut_records=base_pricer.cone_cut_records,
    )


def _canonical_order_seed(f_gid: int, x_u: FrozenSet[int], x_v: FrozenSet[int], salt: int = 0) -> int:
    """Deterministic canonical 64-bit SHA-256 seed depending solely on (f_gid, X_u, X_v, salt) -> PID == 0.00%."""
    h = hashlib.sha256()
    h.update(f"ordercut:{int(f_gid)}:{int(salt)}:".encode("ascii"))
    h.update(",".join(map(str, sorted(x_u))).encode("ascii"))
    h.update(b"|")
    h.update(",".join(map(str, sorted(x_v))).encode("ascii"))
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)


def compute_poset_and_hasse_from_words(sig_words: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Given U uint64 signature rows (U, W), return boolean partial-order matrix `leq[i, j] = (sig_i <= sig_j)`
    and the transitive reduction (Hasse covering edges `(i, j)` with strict order `sig_i < sig_j`).
    """
    sig_arr = np.ascontiguousarray(sig_words, dtype=np.uint64)
    if sig_arr.ndim != 2:
        raise ValueError(f"sig_words must be 2D (U, W), got shape {sig_arr.shape}.")
    U, W = sig_arr.shape
    if U == 0:
        return np.zeros((0, 0), dtype=bool), []

    leq = np.ones((U, U), dtype=bool)
    for w in range(W):
        col = sig_arr[:, w]
        leq &= (col[:, None] & col[None, :]) == col[:, None]

    # Strict order sig_i < sig_j (acyclic even if duplicate signature rows exist)
    strict = leq & (~leq.T)
    strict_i = strict.astype(np.int32)
    has_mid = (strict_i @ strict_i) > 0
    hasse_mat = strict & (~has_mid)
    src, dst = np.nonzero(hasse_mat)
    edges = [(int(i), int(j)) for i, j in zip(src.tolist(), dst.tolist())]
    return leq, edges


def measure_order_embedding_deficit(
    kg: HornKG,
    pricer: PRISMBitsetPricer,
    unique_queries: Sequence[Sequence[int]],
) -> Dict[str, float]:
    """Compute exact signature collision rate and spurious order collapse rate on distinct canonical closures."""
    uniq_cl: List[FrozenSet[int]] = []
    cl_to_idx: Dict[FrozenSet[int], int] = {}
    rep_q: List[Tuple[int, ...]] = []
    for q in unique_queries:
        q_tup = tuple(sorted(set(int(x) for x in q)))
        cl = frozenset(kg.forward_closure_ids(q_tup))
        if cl not in cl_to_idx:
            cl_to_idx[cl] = len(uniq_cl)
            uniq_cl.append(cl)
            rep_q.append(q_tup)

    U = len(uniq_cl)
    if U <= 1:
        return {
            "num_unique_closures": U,
            "collision_pairs": 0,
            "collision_rate": 0.0,
            "spurious_order_pairs": 0,
            "non_inclusion_pairs": 0,
            "spurious_order_rate": 0.0,
        }

    sig_words = np.vstack([pricer.hit_words_ids(q) for q in rep_q])
    sig_leq, _ = compute_poset_and_hasse_from_words(sig_words)

    non_incl = 0
    spurious = 0
    collisions = 0
    for i in range(U):
        xi = uniq_cl[i]
        for j in range(U):
            if i == j:
                continue
            xj = uniq_cl[j]
            if not (xi <= xj):
                non_incl += 1
                if sig_leq[i, j]:
                    spurious += 1
            if i < j and sig_leq[i, j] and sig_leq[j, i]:
                collisions += 1

    total_unordered = U * (U - 1) // 2
    return {
        "num_unique_closures": U,
        "collision_pairs": collisions,
        "collision_rate": collisions / max(1, total_unordered),
        "spurious_order_pairs": spurious,
        "non_inclusion_pairs": non_incl,
        "spurious_order_rate": spurious / max(1, non_incl),
    }


def augment_order_preserving_cuts(
    kg: HornKG,
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    max_added_cuts: int = 128,
    prioritize_value_conflicts: bool = True,
    max_cone_depth: Optional[int] = None,
    min_cone_size: Optional[int] = None,
) -> Tuple[PRISMBitsetPricer, Dict[str, int]]:
    """Cone-Localized Order-Preserving Cut Refinement (`OrderCut`, Theorem 5.X).

    For every spurious order collapse `(X_u not subseteq X_v)` with `z(Q_u) <= z(Q_v)`, selects canonical
    witness `f in X_u \\ X_v`, seeds `M_0 = X_v cap Cone(f)` inside untruncated `Cone(f)`, and runs
    `_greedy_seeded_minimal_cut_with_init` to obtain a minimal cone-local proof cut `M* in M_cut(f)`
    (`H_M* subseteq Cone(f)`) satisfying `z_{M*}(X_u) = 1 > 0 = z_{M*}(X_v)`.

    Guarantees:
      - Strictly forbids cone truncation (`_forbid_cone_truncation`);
      - Global A1-A3 (`PID == 0.00%`) and A4_eps via canonical ordering & SHA-256 seeding;
      - Minimal cuts confined to Cone(f), which may itself be dense;
      - Repairs workload order collapses up to the stated budget. Check remaining_spurious.
    """
    _forbid_cone_truncation(
        max_cone_depth,
        min_cone_size,
        "augment_order_preserving_cuts",
        size_param_name="min_cone_size",
    )
    # A zero refinement budget leaves every initial conflict unresolved.
    if max_added_cuts < 0:
        raise ValueError("The refinement budget must be nonnegative")
    if not demand_samples:
        return base_pricer, {"added_order_cuts": 0, "remaining_spurious": 0, "initial_spurious": 0}

    # Aggregate unique canonical closures deterministically (invariant under G -> G' and Q -> Cl_R(Q))
    cl_map: Dict[FrozenSet[int], Dict[str, object]] = {}
    for s in demand_samples:
        q_tup = tuple(sorted(set(int(x) for x in s.query_ids)))
        cl = frozenset(kg.forward_closure_ids(q_tup))
        rec = cl_map.get(cl)
        if rec is None:
            cl_map[cl] = {
                "rep_q": q_tup,
                "max_v": float(s.valuation),
                "min_v": float(s.valuation),
                "w_list": [float(s.weight)],
            }
        else:
            rec["max_v"] = max(float(rec["max_v"]), float(s.valuation))
            rec["min_v"] = min(float(rec["min_v"]), float(s.valuation))
            rec["w_list"].append(float(s.weight))  # type: ignore[union-attr]
            if q_tup < rec["rep_q"]:
                rec["rep_q"] = q_tup

    # Canonical deterministic ordering of distinct closures
    uniq_items = sorted(cl_map.items(), key=lambda kv: (len(kv[0]), sorted(kv[0])))
    U = len(uniq_items)
    if U <= 1:
        return base_pricer, {"added_order_cuts": 0, "remaining_spurious": 0, "initial_spurious": 0}

    closures = [kv[0] for kv in uniq_items]
    rep_qs = [kv[1]["rep_q"] for kv in uniq_items]
    max_vs = [float(kv[1]["max_v"]) for kv in uniq_items]
    min_vs = [float(kv[1]["min_v"]) for kv in uniq_items]
    ws = [math.fsum(sorted(kv[1]["w_list"])) for kv in uniq_items]  # type: ignore[arg-type]

    sig_words = np.vstack([base_pricer.hit_words_ids(q) for q in rep_qs])
    sig_leq, _ = compute_poset_and_hasse_from_words(sig_words)

    spurious_pairs: List[Tuple[int, int]] = []
    for i in range(U):
        xi = closures[i]
        for j in range(U):
            if i != j and sig_leq[i, j] and not (xi <= closures[j]):
                spurious_pairs.append((i, j))

    initial_spurious = len(spurious_pairs)
    if initial_spurious == 0:
        return base_pricer, {"added_order_cuts": 0, "remaining_spurious": 0, "initial_spurious": 0}

    cone_cache: Dict[int, Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int, Dict[int, int]]] = {}
    added_cuts_global: List[List[int]] = []
    seen_added_cuts: Set[FrozenSet[int]] = set()
    active_spurious = set(spurious_pairs)

    while active_spurious and len(added_cuts_global) < max_added_cuts:
        def pair_priority(pair: Tuple[int, int]) -> Tuple[int, float, int, float, int, int]:
            i, j = pair
            is_collision = 1 if (j, i) in active_spurious else 0
            val_gap = max(0.0, max_vs[i] - min_vs[j]) if prioritize_value_conflicts else 0.0
            has_conflict = 1 if val_gap > 1e-9 else 0
            return (-has_conflict, -round(val_gap, 6), -is_collision, -round(ws[i] + ws[j], 6), i, j)

        best_i, best_j = min(active_spurious, key=pair_priority)
        xi, xj = closures[best_i], closures[best_j]
        diff = sorted(xi - xj)

        # Canonical witness selection: prefer visible derived fact, then any derived fact, else canonical min
        vis_derived = [f for f in diff if kg.head_to_derivs[f] and not kg.is_internal_proj(f)]
        if vis_derived:
            f_wit = vis_derived[0]
        else:
            derived_diff = [f for f in diff if kg.head_to_derivs[f]]
            f_wit = derived_diff[0] if derived_diff else diff[0]

        if f_wit not in cone_cache:
            gids, lderivs, tloc = kg.extract_backward_cone(f_wit, max_depth=None, max_cone_size=None)
            cone_cache[f_wit] = (gids, sorted(lderivs), tloc, {g: li for li, g in enumerate(gids)})
        gids, lderivs, tloc, gid_to_loc = cone_cache[f_wit]
        init_locs = [gid_to_loc[g] for g in sorted(xj) if g in gid_to_loc]
        seed = _canonical_order_seed(f_wit, xi, xj, salt=len(added_cuts_global))
        loc_cut = _greedy_seeded_minimal_cut_with_init(
            len(gids), lderivs, tloc, init_locs, np.random.default_rng(seed)
        )
        if loc_cut is None or len(loc_cut) == 0:
            raise RuntimeError("OrderCut failed to separate a verified non-inclusion")

        cut_gids = sorted(gids[li] for li in loc_cut)
        cut_set = frozenset(cut_gids)
        if cut_set in seen_added_cuts or not (cut_set & xi) or (cut_set & xj):
            raise RuntimeError("OrderCut returned a duplicate or non-separating cut")
        seen_added_cuts.add(cut_set)
        added_cuts_global.append(cut_gids)

        hits = [bool(closures[u] & cut_set) for u in range(U)]
        to_remove = [p for p in active_spurious if hits[p[0]] and not hits[p[1]]]
        for p in to_remove:
            active_spurious.discard(p)
        active_spurious.discard((best_i, best_j))

    if not added_cuts_global:
        return base_pricer, {
            "added_order_cuts": 0,
            "remaining_spurious": len(active_spurious),
            "initial_spurious": initial_spurious,
        }

    m_orig = base_pricer.num_samples
    m_new = m_orig + len(added_cuts_global)
    n_words_new = (m_new + 63) // 64
    new_masks = np.zeros((base_pricer.num_facts, n_words_new), dtype=np.uint64)
    if base_pricer.num_words > 0:
        new_masks[:, : base_pricer.num_words] = base_pricer.masks
    for idx_add, cut_gids in enumerate(added_cuts_global):
        j = m_orig + idx_add
        w_idx = j >> 6
        b_mask = np.uint64(1) << np.uint64(j & 63)
        for gid in cut_gids:
            new_masks[gid, w_idx] |= b_mask

    new_weights = np.zeros(m_new, dtype=np.float64)
    new_weights[:m_orig] = base_pricer.weights

    new_pricer = PRISMBitsetPricer(
        base_pricer.fact_to_id,
        new_masks,
        new_weights,
        conjunctions=base_pricer.conjunctions if base_pricer._has_conjunctions else None,
        gamma=base_pricer.gamma if base_pricer._has_conjunctions else None,
        syn_cap=base_pricer.syn_cap,
        cone_cut_records=base_pricer.cone_cut_records,
        sub_features=base_pricer.sub_features if base_pricer._has_submodular else None,
        sub_betas=base_pricer.sub_betas if base_pricer._has_submodular else None,
        synergy_mode=base_pricer.synergy_mode,
    )
    return new_pricer, {
        "added_order_cuts": len(added_cuts_global),
        "remaining_spurious": len(active_spurious),
        "initial_spurious": initial_spurious,
    }


def build_sparse_prism_index(
    kg: HornKG,
    fact_values: Optional[np.ndarray] = None,
    num_samples: int = 65536,
    max_cone_depth: Optional[int] = None,
    max_cone_size: Optional[int] = None,
    seed: Optional[int] = None,
    demand_samples: Optional[Sequence[BuyerDemandSample]] = None,
    exploration_mix: float = 0.20,
    ensure_full_catalog_coverage: bool = True,
) -> Tuple[SparseCutListPricer, BCBSSampleDiagnostics, dict]:
    """Build CSR sparse inverted cut-list pricer for full-catalog demand (m = Omega(|C|), 1M+ triples).
    When `ensure_full_catalog_coverage=True` (default), appends exact O(1) singleton minimal cuts for any
    uncovered EDB base facts and 1 deterministic local-cone minimal cut for any uncovered derived facts,
    guaranteeing `covered_active_pct == 100.0%` (`0.00%` unpriced $0.00 facts across the entire catalog)!
    """
    _forbid_cone_truncation(max_cone_depth, max_cone_size, "build_sparse_prism_index")
    if fact_values is None:
        v = estimate_demand_driven_quotas(kg, demand_samples=demand_samples, exploration_mix=exploration_mix)
    else:
        v = np.asarray(fact_values, dtype=np.float64)
    active_ids = np.flatnonzero(v > 0.0)
    v_tot = float(np.sum(v[active_ids]))
    probs = v[active_ids] / v_tot

    eff_seed = derive_canonical_seed(kg) if seed is None else int(seed)
    rng = np.random.default_rng(eff_seed)
    sampled_targets_idx = rng.choice(len(active_ids), size=num_samples, p=probs)

    cone_cache: Dict[int, Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int]] = {}
    fact_buckets: List[List[int]] = [[] for _ in range(kg.num_facts)]
    cone_sizes: List[int] = []
    cut_sizes: List[int] = []
    total_rollbacks = 0
    total_trials = 0

    for j, t_idx in enumerate(sampled_targets_idx):
        target_gid = int(active_ids[t_idx])
        if not kg.head_to_derivs[target_gid]:
            cone_sizes.append(1)
            cut_sizes.append(1)
            fact_buckets[target_gid].append(j)
            continue
        cached = cone_cache.get(target_gid)
        if cached is None:
            cached = kg.extract_backward_cone(target_gid, max_depth=max_cone_depth, max_cone_size=max_cone_size)
            cone_cache[target_gid] = cached
        global_ids, local_derivs, target_loc = cached
        c_size = len(global_ids)
        cone_sizes.append(c_size)
        st_loc: Dict[str, int] = {}
        local_cut = _greedy_local_minimal_cut(c_size, local_derivs, target_loc, rng, stats_out=st_loc)
        total_rollbacks += st_loc.get("rollbacks", 0)
        total_trials += max(0, c_size - 1)
        cut_sizes.append(len(local_cut))
        for loc_i in local_cut:
            fact_buckets[global_ids[loc_i]].append(j)

    added_coverage_cuts = 0
    cur_cut_id = num_samples
    if ensure_full_catalog_coverage:
        for fid_raw in active_ids:
            fid = int(fid_raw)
            if fact_buckets[fid]:
                continue
            if not kg.head_to_derivs[fid]:
                # Exact unique minimal proof cut of an EDB base fact is the singleton {fid}
                fact_buckets[fid].append(cur_cut_id)
                cone_sizes.append(1)
                cut_sizes.append(1)
            else:
                cached = cone_cache.get(fid)
                if cached is None:
                    cached = kg.extract_backward_cone(fid, max_depth=max_cone_depth, max_cone_size=max_cone_size)
                    cone_cache[fid] = cached
                global_ids, local_derivs, target_loc = cached
                xi_cov = derive_local_cone_seed(kg, *cached)
                loc_cut = _greedy_local_minimal_cut(len(global_ids), local_derivs, target_loc, np.random.default_rng(xi_cov))
                cone_sizes.append(len(global_ids))
                cut_sizes.append(len(loc_cut))
                for loc_i in loc_cut:
                    fact_buckets[global_ids[loc_i]].append(cur_cut_id)
            cur_cut_id += 1
            added_coverage_cuts += 1

    total_m = cur_cut_id
    indptr = np.zeros(kg.num_facts + 1, dtype=np.int32)
    nnz = sum(len(b) for b in fact_buckets)
    indices = np.empty(nnz, dtype=np.int32)
    pos = 0
    covered_facts = 0
    for fid, b in enumerate(fact_buckets):
        indptr[fid] = pos
        if b:
            covered_facts += 1
            n_b = len(b)
            if n_b > 1:
                b_uniq = sorted(set(b))
                n_b = len(b_uniq)
                indices[pos : pos + n_b] = b_uniq
            else:
                indices[pos] = b[0]
            pos += n_b
    indptr[kg.num_facts] = pos
    indices = indices[:pos]
    nnz = pos

    covered_active = sum(1 for fid in active_ids if indptr[int(fid) + 1] > indptr[int(fid)])
    deriv_ids = sorted(kg.derived_only_ids)
    covered_deriv = sum(1 for fid in deriv_ids if indptr[int(fid) + 1] > indptr[int(fid)])

    weights = np.full(total_m, v_tot / max(total_m, 1), dtype=np.float64)
    pricer = SparseCutListPricer(kg.fact_to_id, indptr, indices, weights)
    mem_bd = pricer.memory_breakdown_bytes()
    diag = BCBSSampleDiagnostics(
        num_samples=total_m,
        mean_cone_size=float(np.mean(cone_sizes)) if cone_sizes else 1.0,
        max_cone_size=int(np.max(cone_sizes)) if cone_sizes else 1,
        mean_cut_size=float(np.mean(cut_sizes)) if cut_sizes else 1.0,
        non_collapse_rate=1.0,
        total_rollbacks=total_rollbacks,
        total_candidate_trials=total_trials,
        rollback_rate=float(total_rollbacks / max(total_trials, 1)),
    )
    meta = {
        "base_sampled_cuts": int(num_samples),
        "added_coverage_cuts": int(added_coverage_cuts),
        "total_cuts_m": int(total_m),
        "nnz_cut_entries": int(nnz),
        "covered_facts_total": int(covered_facts),
        "covered_active_pct": float(covered_active / max(len(active_ids), 1) * 100.0),
        "covered_derived_pct": float(covered_deriv / max(len(deriv_ids), 1) * 100.0) if deriv_ids else 100.0,
        "equivalent_dense_bitmask_mb": float(kg.num_facts * ((total_m + 63) // 64) * 8 / (1024 * 1024)),
        "sparse_index_mb": float(mem_bd["core_arrays_bytes"] / (1024 * 1024)),
        "compact_fact_table_mb": float(mem_bd["compact_fact_table_bytes"] / (1024 * 1024)),
        "total_compact_online_mb": float(mem_bd["total_compact_online_bytes"] / (1024 * 1024)),
        "python_fact_dict_mb": float(mem_bd["python_fact_dict_bytes"] / (1024 * 1024)),
    }
    return pricer, diag, meta


def evaluate_acyclic_bgp_cut_masks_yannakakis(
    kg: HornKG,
    cq: ConjunctiveQuery,
    pricer: PRISMBitsetPricer,
    allowed_fact_ids: Optional[Set[int]] = None,
) -> Optional[Tuple[Tuple[Tuple[str, ...], ...], np.ndarray]]:
    """Bit-parallel Yannakakis bottom-up DP over the distributive idempotent Boolean survival semiring B^m (`uint64[W]`)
    for free-connex acyclic SPARQL BGPs (returns `None` if `cq` is cyclic or non-free-connex, signaling DuckDB witness fallback).
    Computes the 100% EXACT untruncated Proposition 3.2 cut-disagreement bitmask `z_M^CQ(q)` in
    O(|atoms| * |C| * ceil(m/64)) time with ZERO witness-blowup enumeration and ZERO atom-ordering sensitivity!
    """
    n_atoms = len(cq.atoms)
    w_words = pricer.num_words
    if n_atoms == 0 or w_words == 0:
        return (), np.zeros(w_words, dtype=np.uint64)

    head_set = set(cq.head_vars)
    all_ones = np.full(w_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    rem_bits = pricer.num_samples & 63
    valid_mask = all_ones.copy()
    if rem_bits != 0:
        valid_mask[-1] = (np.uint64(1) << np.uint64(rem_bits)) - np.uint64(1)

    # Materialize each atom's relation table: vars_tup -> list of (val_tup, survival_words = ~mask[fid])
    # Deduplicating identical variable bindings within an atom by BIT_OR of survival masks
    atom_vars: List[Tuple[str, ...]] = []
    atom_tables: List[Dict[Tuple[str, ...], np.ndarray]] = []

    for term_s, rel, term_o in cq.atoms:
        s_var = term_s.startswith("?")
        o_var = term_o.startswith("?")
        if s_var and o_var:
            if term_s == term_o:
                v_tup = (term_s,)
            else:
                v_tup = (term_s, term_o)
        elif s_var:
            v_tup = (term_s,)
        elif o_var:
            v_tup = (term_o,)
        else:
            v_tup = ()

        tbl: Dict[Tuple[str, ...], np.ndarray] = {}
        if not s_var and not o_var:
            fid = kg.fact_to_id.get((term_s, rel, term_o))
            if fid is not None and (allowed_fact_ids is None or fid in allowed_fact_ids):
                tbl[()] = (~pricer.masks[fid]) & valid_mask
        elif not s_var and o_var:
            for cand_o, fid in kg.rel_src_index.get(rel, {}).get(term_s, ()):
                if allowed_fact_ids is not None and fid not in allowed_fact_ids:
                    continue
                surv = (~pricer.masks[fid]) & valid_mask
                key = (cand_o,)
                if key in tbl:
                    tbl[key] |= surv
                else:
                    tbl[key] = surv.copy()
        elif s_var and not o_var:
            for cand_s, fid in kg.rel_dst_index.get(rel, {}).get(term_o, ()):
                if allowed_fact_ids is not None and fid not in allowed_fact_ids:
                    continue
                surv = (~pricer.masks[fid]) & valid_mask
                key = (cand_s,)
                if key in tbl:
                    tbl[key] |= surv
                else:
                    tbl[key] = surv.copy()
        else:
            for cand_s, cand_o, fid in kg.rel_to_edges.get(rel, ()):
                if allowed_fact_ids is not None and fid not in allowed_fact_ids:
                    continue
                if term_s == term_o:
                    if cand_s != cand_o:
                        continue
                    key = (cand_s,)
                else:
                    key = (cand_s, cand_o)
                surv = (~pricer.masks[fid]) & valid_mask
                if key in tbl:
                    tbl[key] |= surv
                else:
                    tbl[key] = surv.copy()

        if not tbl:
            return (), np.zeros(w_words, dtype=np.uint64)
        atom_vars.append(v_tup)
        atom_tables.append(tbl)

    # GYO ear elimination: repeatedly eliminate an atom `leaf` whose non-head variables not shared with any OTHER
    # remaining atom can be projected out via BIT_OR, and whose remaining shared variables are all contained in a
    # single parent atom `par` (ensuring free-connex acyclicity so no non-head variable is projected after head vars!).
    active = list(range(n_atoms))
    while len(active) > 1:
        found_ear = False
        for idx_pos, leaf in enumerate(active):
            v_leaf = set(atom_vars[leaf])
            other_union: Set[str] = set()
            for oth in active:
                if oth != leaf:
                    other_union.update(atom_vars[oth])
            shared = v_leaf & other_union
            priv = v_leaf - other_union
            # Free-connex check: cannot project out a head variable if leaf still joins on non-head variables
            if (priv & head_set) and not shared.issubset(head_set):
                continue
            # Find a parent atom containing all `shared` variables (and if `priv & head_set`, only merge at final head step)
            if priv & head_set:
                continue
            parent_cand = None
            for oth in active:
                if oth != leaf and shared.issubset(set(atom_vars[oth])):
                    parent_cand = oth
                    break
            if parent_cand is None:
                continue

            # Project `leaf` onto `shared_tup` by BIT_OR over eliminated private non-head variables
            shared_tup = tuple(v for v in atom_vars[leaf] if v in shared)
            pos_in_leaf = [atom_vars[leaf].index(v) for v in shared_tup]
            proj_map: Dict[Tuple[str, ...], np.ndarray] = {}
            for row_k, surv_w in atom_tables[leaf].items():
                pk = tuple(row_k[p] for p in pos_in_leaf)
                if pk in proj_map:
                    proj_map[pk] |= surv_w
                else:
                    proj_map[pk] = surv_w.copy()

            # Semijoin-and-multiply (`BIT_AND`) into `parent_cand`
            pos_in_par = [atom_vars[parent_cand].index(v) for v in shared_tup]
            new_par_tbl: Dict[Tuple[str, ...], np.ndarray] = {}
            for par_k, par_surv in atom_tables[parent_cand].items():
                jk = tuple(par_k[p] for p in pos_in_par)
                leaf_surv = proj_map.get(jk)
                if leaf_surv is not None:
                    new_par_tbl[par_k] = par_surv & leaf_surv

            if not new_par_tbl:
                return (), np.zeros(w_words, dtype=np.uint64)
            atom_tables[parent_cand] = new_par_tbl
            active.pop(idx_pos)
            found_ear = True
            break

        if not found_ear:
            # Remaining active atoms either all contain only head_vars (cartesian/join over head_vars) or form a cycle
            if all(set(atom_vars[a]).issubset(head_set) for a in active):
                # Join remaining head-only tables directly
                cur_v = list(atom_vars[active[0]])
                cur_tbl = atom_tables[active[0]]
                for nxt in active[1:]:
                    nxt_v = list(atom_vars[nxt])
                    common_v = [v for v in nxt_v if v in cur_v]
                    new_v = cur_v + [v for v in nxt_v if v not in cur_v]
                    c_pos_1 = [cur_v.index(v) for v in common_v]
                    c_pos_2 = [nxt_v.index(v) for v in common_v]
                    add_pos_2 = [nxt_v.index(v) for v in nxt_v if v not in cur_v]
                    idx_2: Dict[Tuple[str, ...], List[Tuple[Tuple[str, ...], np.ndarray]]] = {}
                    for k2, s2 in atom_tables[nxt].items():
                        jk2 = tuple(k2[p] for p in c_pos_2)
                        idx_2.setdefault(jk2, []).append((tuple(k2[p] for p in add_pos_2), s2))
                    merged_tbl: Dict[Tuple[str, ...], np.ndarray] = {}
                    for k1, s1 in cur_tbl.items():
                        jk1 = tuple(k1[p] for p in c_pos_1)
                        for ext_k, s2 in idx_2.get(jk1, ()):
                            merged_tbl[k1 + ext_k] = s1 & s2
                    if not merged_tbl:
                        return (), np.zeros(w_words, dtype=np.uint64)
                    cur_v = new_v
                    cur_tbl = merged_tbl
                atom_vars[active[0]] = tuple(cur_v)
                atom_tables[active[0]] = cur_tbl
                active = [active[0]]
                break
            return None

    root = active[0]
    root_vars = atom_vars[root]
    if not head_set.issubset(set(root_vars)):
        return None
    head_pos = [root_vars.index(hv) for hv in cq.head_vars]
    ans_surv: Dict[Tuple[str, ...], np.ndarray] = {}
    for rk, r_surv in atom_tables[root].items():
        ak = tuple(rk[p] for p in head_pos)
        if ak in ans_surv:
            ans_surv[ak] |= r_surv
        else:
            ans_surv[ak] = r_surv.copy()

    if not ans_surv:
        return (), np.zeros(w_words, dtype=np.uint64)

    sorted_ans = tuple(sorted(ans_surv.keys()))
    total_disagree = np.zeros(w_words, dtype=np.uint64)
    for ak in sorted_ans:
        disagree_t = (~ans_surv[ak]) & valid_mask
        total_disagree |= disagree_t
    return sorted_ans, total_disagree
