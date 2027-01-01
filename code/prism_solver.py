"""
§6: Stage 2 Unified Global Unbounded-Order & Quality-Certified Calibration Engine (`CloPrice` / `PRISM`).

Implements Theorems 6.1 (`SBMS-ME`), 6.2 (`UB_Lat`), 6.5 (`SBMS-Posiform`), and Propositions 6.3--6.4:
  - Unified `learn_prism(...)` supporting both Plan A flagship & backward-compatible legacy/ablation modes:
      * `mode="cloprice_qcsp"` / `"sbms_me"`: Flagship Plan A (`SepCut` + Cone-Localized `OrderCut` +
        Capped-Modular Submodular Base + Hasse-Isotonic Monotone Envelope `SBMS-ME` + Empirical-Bayes EDB Prior);
      * `mode="sbms_me_no_oc"`: Plan A ablation without `OrderCut`;
      * `mode="sbms_posiform"` / `"sbms_posiform_oc"`: Plan B ablation (Submodular Base + Posiform `LCM`/`PolarCG`);
      * `mode="prism_full"`: Legacy Eq. (5) (`SepCut` + `LCM` Regime I + `BCG-Polar` Regime II + EDB Prior);
      * `mode="prism_no_eb"`: Legacy Eq. (5) without Empirical-Bayes EDB Prior;
      * `mode="prism_2"`: Pairwise order-2 truncated `PRISM-2` (demonstrating fixed-r collapse);
      * `mode="prism_1_eps0"`: Pure 1-additive strict zero-arbitrage `PRISM-1` (`eps = 0`).
  - `compute_full_lattice_certificate(...)`: Exact Finite-Workload Projection Theorem (`UB_Lat >= OPT_Lat(T)`)
    with acyclic proof-order `Theorem 4.3(2)` MILP separation and a numerical `certified_exact` tightness flag.
  - `calibrate_sparse_by_component(...)`: Connected-component block-approximation calibration for sparse indexes.
  - `evaluate_market_metrics(...)`: Unified market revenue, posted/effective DWL, partial-bundle loss, & CQ evaluator.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import bmat, coo_matrix, csc_matrix, diags

from .horn_engine import CQProvenanceResult, HornKG
from .prism_index import (
    BuyerDemandSample,
    PRISMBitsetPricer,
    SparseCutListPricer,
    _BYTE_LUT,
    _direct_entailed_targets,
    _prune_to_minimal_support,
    augment_canonical_separating_cuts,
    augment_order_preserving_cuts,
    compute_poset_and_hasse_from_words,
    measure_order_embedding_deficit,
)

# Unified SSOT deterministic solver precision & work-budget defaults shared across `learn_prism` & ALL MILP baselines
DEFAULT_MIP_REL_GAP: float = 1e-4
DEFAULT_MILP_NODE_LIMIT: int = 1200
DEFAULT_MAX_BCG_OUTER_ITERS: int = 6
DEFAULT_BCG_MILP_NODE_LIMIT: int = 400
DEFAULT_UB_MILP_NODE_LIMIT: int = 200
DEFAULT_BCG_ROOT_CG_ITERS: int = 40
DEFAULT_BCG_NODE_CG_ITERS: int = 20


def _int_mask_to_tuple(mask: int) -> Tuple[int, ...]:
    out: List[int] = []
    cur = mask
    while cur:
        lsb = cur & -cur
        out.append(lsb.bit_length() - 1)
        cur ^= lsb
    return tuple(out)


def aggregate_demand_samples(
    demand_samples: Sequence[BuyerDemandSample],
    bin_width: float = 0.05,
) -> List[BuyerDemandSample]:
    """Bounded O(bin_width) floor-bucketed demand aggregation (`v_bucket = min_{i in bin} v_i`, default $0.05)
    for deduplicating identical query sets within narrow valuation bins prior to MILP calibration.
    """
    if bin_width <= 0.0:
        return [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in demand_samples
        ]
    inv_w = 1.0 / float(bin_width)
    bucket_w: Dict[Tuple[Tuple[int, ...], int], float] = {}
    bucket_min_v: Dict[Tuple[Tuple[int, ...], int], float] = {}
    for s in demand_samples:
        vf = float(s.valuation)
        b_idx = int(np.floor(vf * inv_w + 1e-9))
        key = (tuple(sorted(set(int(x) for x in s.query_ids))), b_idx)
        bucket_w[key] = bucket_w.get(key, 0.0) + float(s.weight)
        if key not in bucket_min_v or vf < bucket_min_v[key]:
            bucket_min_v[key] = vf
    return [
        BuyerDemandSample(q_ids, bucket_min_v[(q_ids, b_idx)], weight=w)
        for (q_ids, b_idx), w in sorted(bucket_w.items())
    ]


# =============================================================================
# 1. Exact FCA Galois Closed Cut-Set Enumeration (`LCM`, Uno et al., 2004)
# =============================================================================


def lcm_enumerate_closed_cutsets(
    Z_uniq_bool: np.ndarray,
    max_closed_sets: int = 2500,
) -> Optional[List[Tuple[int, ...]]]:
    """Exact duplicate-free enumeration of L_{>=2}(K_cal) = {C subseteq [m] : C = C''_cal, |C| >= 2, C'_cal != empty}
    via Prefix-Preserving Closure (`ppc`) extension over arbitrary-precision Python bitmasks.
    Returns `None` immediately if |L_{>=2}(K_cal)| > `max_closed_sets`, triggering Regime II (`BCG-Polar`).
    """
    n_uniq, m = Z_uniq_bool.shape
    if n_uniq == 0 or m < 2:
        return []

    all_cuts_mask = (1 << m) - 1
    query_intent: List[int] = []
    for q in range(n_uniq):
        row_mask = 0
        for c in np.flatnonzero(Z_uniq_bool[q]):
            row_mask |= 1 << int(c)
        query_intent.append(row_mask)

    col_ext: List[int] = []
    for c in range(m):
        ext_mask = 0
        for q in np.flatnonzero(Z_uniq_bool[:, c]):
            ext_mask |= 1 << int(q)
        col_ext.append(ext_mask)

    def _closure_intent(ext_mask: int) -> int:
        res = all_cuts_mask
        cur = ext_mask
        while cur:
            lsb = cur & -cur
            res &= query_intent[lsb.bit_length() - 1]
            cur ^= lsb
        return res

    closed_list: List[Tuple[int, ...]] = []
    aborted = False

    def _dfs(c_mask: int, ext_mask: int, tail_start: int) -> None:
        nonlocal aborted
        if aborted:
            return
        if c_mask.bit_count() >= 2:
            if len(closed_list) >= max_closed_sets:
                aborted = True
                return
            closed_list.append(_int_mask_to_tuple(c_mask))

        for e in range(tail_start, m):
            if (c_mask >> e) & 1:
                continue
            new_ext = ext_mask & col_ext[e]
            if new_ext == 0:
                continue
            c_new = _closure_intent(new_ext)
            if ((c_new ^ c_mask) & ((1 << e) - 1)) == 0:
                _dfs(c_new, new_ext, e + 1)
                if aborted:
                    return

    ext_all = (1 << n_uniq) - 1
    c_root = _closure_intent(ext_all)
    _dfs(c_root, ext_all, 0)

    if aborted:
        return None
    return closed_list


def galois_closure_on_queries(cut_subset: Iterable[int], Z_uniq_bool: np.ndarray) -> Tuple[int, ...]:
    """Project S subseteq [m] onto its unique Demand-Only Galois Closure S''_cal (Theorem 6.1(1))."""
    s_list = sorted(set(int(c) for c in cut_subset))
    if not s_list:
        return ()
    cov = np.all(Z_uniq_bool[:, s_list], axis=1)
    if not np.any(cov):
        return tuple(s_list)
    closed_vec = np.all(Z_uniq_bool[cov], axis=0)
    return tuple(int(c) for c in np.flatnonzero(closed_vec))


def select_pairwise_synergy_candidates(
    Z_dem: np.ndarray,
    vals: np.ndarray,
    omegas: np.ndarray,
    max_pairs: int = 96,
    eligible_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """Select top co-hit cut pairs (a, b) with |S| == 2 for the `PRISM-2` fixed-order ablation.
    When `eligible_mask` is provided, excludes pairs hitting any pure-linear (`eps_i == 0`) query so
    the top-`max_pairs` budget is dedicated strictly to feasible synergy-eligible pairs.
    """
    n_dem, m = Z_dem.shape
    if m < 2 or max_pairs <= 0:
        return []
    Z_bool_d = Z_dem > 0.5
    if eligible_mask is not None:
        elig = np.asarray(eligible_mask, dtype=bool)
        if not np.any(elig):
            return []
        Z_forbid = Z_bool_d[~elig]
    else:
        elig = np.ones(n_dem, dtype=bool)
        Z_forbid = np.zeros((0, m), dtype=bool)
    Z_b = np.where(elig[:, None], Z_bool_d, False).astype(np.float64)
    hit_counts = np.maximum(np.sum(Z_b, axis=1), 1.0)
    unit_excess = np.maximum(0.0, vals / hit_counts - float(np.median(vals / np.maximum(np.sum(Z_bool_d, axis=1), 1.0))))
    row_w = omegas * elig.astype(np.float64) * (1.0 + unit_excess)
    W_Z = Z_b * row_w[:, None]
    co_mat = Z_b.T @ W_Z
    np.fill_diagonal(co_mat, 0.0)
    iu, ju = np.triu_indices(m, k=1)
    scores = co_mat[iu, ju]
    pos = np.flatnonzero(scores > 1e-12)
    if len(pos) == 0:
        return []
    top_pos = pos[np.argsort(-scores[pos])]
    seen_sigs: Set[bytes] = set()
    uniq_pairs: List[Tuple[int, int]] = []
    for idx in top_pos:
        a_i, b_i = int(iu[idx]), int(ju[idx])
        if Z_forbid.shape[0] > 0 and np.any(Z_forbid[:, a_i] & Z_forbid[:, b_i]):
            continue
        cov_ab = Z_bool_d[:, a_i] & Z_bool_d[:, b_i]
        if not np.any(cov_ab):
            continue
        sig = np.packbits(cov_ab).tobytes()
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            uniq_pairs.append((a_i, b_i))
            if len(uniq_pairs) >= max_pairs:
                break
    return uniq_pairs


# =============================================================================
# 2. Galois-Closed IP Pricing Subproblem (`PRISM-PSP`, Theorem 6.1(2))
# =============================================================================


def solve_galois_pricing_ip(
    Z_uniq_bool: np.ndarray,
    pi_uniq: np.ndarray,
    U_sing_bool: np.ndarray,
    eta_sing: np.ndarray,
    anchor_reg: float,
    time_limit: float = 2.0,
    node_limit: Optional[int] = None,
    uniq_eps_mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[Tuple[int, ...]], float, List[Tuple[int, ...]]]:
    """Solve the exact m-binary-variable Galois-Closed Pricing Subproblem `(PRISM-PSP)` over ALL 2^m - m - 1
    conjunctions S in F_{>=2} (restricted to avoiding pure-linear queries `~uniq_eps_mask` where `eps_q == 0`),
    returning `(best_col, certified_dual_ub, top_cols)` where `certified_dual_ub` is ALWAYS a mathematically
    valid upper bound on bar_pi* (preserving soundness of Polar Cuts Eq. 14).
    """
    n_uniq, m = Z_uniq_bool.shape
    if m < 2 or n_uniq == 0:
        return None, -anchor_reg, []

    elig_q = np.ones(n_uniq, dtype=bool) if uniq_eps_mask is None else np.asarray(uniq_eps_mask, dtype=bool)
    forbid_q_idx = np.flatnonzero(~elig_q)
    Z_forbid = Z_uniq_bool[forbid_q_idx] if len(forbid_q_idx) > 0 else np.zeros((0, m), dtype=bool)
    if Z_forbid.shape[0] > 0 and np.any(np.all(Z_forbid, axis=1)):
        # A forbidden eps_q == 0 query hits all m cuts, so every subset S subseteq [m] covers it -> no valid column exists
        return None, -anchor_reg, []

    row_pop = np.sum(Z_uniq_bool, axis=1)
    pos_idx = np.flatnonzero((pi_uniq > 0.) & (row_pop >= 2) & elig_q)
    if len(pos_idx) == 0:
        return None, -anchor_reg, []

    max_pos_sum = float(np.sum(pi_uniq[pos_idx])) - anchor_reg
    if max_pos_sum <= 1e-9:
        return None, max_pos_sum, []

    neg_q_idx = np.flatnonzero((pi_uniq < -1e-11) & (row_pop >= 2) & elig_q)
    if len(eta_sing) > 0 and U_sing_bool.shape[0] > 0:
        sing_pop = np.sum(U_sing_bool, axis=1)
        act_u_idx = np.flatnonzero((eta_sing > 1e-11) & (sing_pop >= 2))
    else:
        act_u_idx = np.empty(0, dtype=np.int64)

    def _eval_reduced_profit(col_tuple: Tuple[int, ...]) -> float:
        if len(col_tuple) < 2:
            return -anchor_reg
        if Z_forbid.shape[0] > 0 and np.any(np.all(Z_forbid[:, col_tuple], axis=1)):
            return -np.inf
        cov_q = np.all(Z_uniq_bool[:, col_tuple], axis=1) & elig_q
        val = -anchor_reg + float(np.dot(pi_uniq, cov_q))
        if len(act_u_idx) > 0:
            cov_u = np.all(U_sing_bool[act_u_idx][:, col_tuple], axis=1)
            val -= float(np.dot(eta_sing[act_u_idx], cov_u))
        return val

    cand_profits: Dict[Tuple[int, ...], float] = {}
    top_pos_order = pos_idx[np.argsort(-pi_uniq[pos_idx])[:64]]
    for q in top_pos_order:
        c_tup = tuple(int(c) for c in np.flatnonzero(Z_uniq_bool[q]))
        if len(c_tup) >= 2 and c_tup not in cand_profits:
            pv = _eval_reduced_profit(c_tup)
            if np.isfinite(pv):
                cand_profits[c_tup] = pv
    for i_p in range(min(len(top_pos_order), 12)):
        z_i = Z_uniq_bool[top_pos_order[i_p]]
        for j_p in range(i_p + 1, min(len(top_pos_order), 12)):
            inter = tuple(int(c) for c in np.flatnonzero(z_i & Z_uniq_bool[top_pos_order[j_p]]))
            if len(inter) >= 2 and inter not in cand_profits:
                pv = _eval_reduced_profit(inter)
                if np.isfinite(pv):
                    cand_profits[inter] = pv

    if len(pos_idx) == 1:
        only_c = tuple(int(c) for c in np.flatnonzero(Z_uniq_bool[pos_idx[0]]))
        best_p = _eval_reduced_profit(only_c)
        if not np.isfinite(best_p):
            return None, -anchor_reg, []
        # A column missing the only positive row can still earn -anchor_reg.
        return (only_c if best_p > 1e-9 else None), max(-anchor_reg, best_p), ([only_c] if best_p > 1e-9 else [])

    # Order positive queries by descending pi_uniq so top-K_core use tight disaggregated rows
    # and any excess tail queries (> K_core) use exact integer-equivalent 1-row big-M constraints
    pos_sorted_local = np.argsort(-pi_uniq[pos_idx])
    pos_idx = pos_idx[pos_sorted_local]

    n_p = len(pos_idx)
    n_n = len(neg_q_idx)
    n_u = len(act_u_idx)
    tot_v = m + n_p + n_n + n_u
    off_p = m
    off_n = m + n_p
    off_u = m + n_p + n_n

    c_obj = np.zeros(tot_v, dtype=np.float64)
    c_obj[off_p : off_p + n_p] = -pi_uniq[pos_idx]
    if n_n > 0:
        c_obj[off_n : off_n + n_n] = np.abs(pi_uniq[neg_q_idx])
    if n_u > 0:
        c_obj[off_u : off_u + n_u] = eta_sing[act_u_idx]

    k_core = min(n_p, max(64, 24000 // max(m, 1)))
    integrality = np.zeros(tot_v, dtype=np.int8)
    integrality[:m] = 1
    if k_core < n_p:
        integrality[off_p + k_core : off_p + n_p] = 1

    lb = np.zeros(tot_v, dtype=np.float64)
    ub = np.ones(tot_v, dtype=np.float64)

    r_chunks: List[np.ndarray] = []
    c_chunks: List[np.ndarray] = []
    v_chunks: List[np.ndarray] = []
    b_chunks: List[np.ndarray] = []
    row_cursor = 0

    Z_pos = Z_uniq_bool[pos_idx]
    p_nz_all, c_nz_all = np.nonzero(~Z_pos)
    k_pos_zero_all = len(p_nz_all)

    Z_pos_core = Z_pos[:k_core]
    p_nz_core, c_nz_core = np.nonzero(~Z_pos_core)
    k_pos_zero_core = len(p_nz_core)
    if k_pos_zero_core > 0:
        rr = np.arange(row_cursor, row_cursor + k_pos_zero_core, dtype=np.int64)
        r_chunks.extend([rr, rr])
        c_chunks.extend([c_nz_core.astype(np.int64), off_p + p_nz_core.astype(np.int64)])
        v_chunks.extend([np.ones(k_pos_zero_core, dtype=np.float64), np.ones(k_pos_zero_core, dtype=np.float64)])
        b_chunks.append(np.ones(k_pos_zero_core, dtype=np.float64))
        row_cursor += k_pos_zero_core

    if k_core < n_p:
        Z_pos_tail = Z_pos[k_core:]
        tail_zero_cnt = np.sum(~Z_pos_tail, axis=1)
        keep_tail = np.flatnonzero(tail_zero_cnt > 0)
        if len(keep_tail) > 0:
            t_loc_r, t_loc_c = np.nonzero(~Z_pos_tail[keep_tail])
            n_t_kept = len(keep_tail)
            d0_vals = tail_zero_cnt[keep_tail].astype(np.float64)
            rr_ts = row_cursor + t_loc_r.astype(np.int64)
            rr_ta = np.arange(row_cursor, row_cursor + n_t_kept, dtype=np.int64)
            r_chunks.extend([rr_ts, rr_ta])
            c_chunks.extend([t_loc_c.astype(np.int64), off_p + k_core + keep_tail.astype(np.int64)])
            v_chunks.extend([np.ones(len(t_loc_r), dtype=np.float64), d0_vals])
            b_chunks.append(d0_vals)
            row_cursor += n_t_kept

    if n_n > 0:
        Z_neg = Z_uniq_bool[neg_q_idx]
        neg_zero_cnt = np.sum(~Z_neg, axis=1)
        full_n = np.flatnonzero(neg_zero_cnt == 0)
        if len(full_n) > 0:
            lb[off_n + full_n] = 1.0
        keep_n_idx = np.flatnonzero(neg_zero_cnt > 0)
        if len(keep_n_idx) > 0:
            loc_r, loc_c = np.nonzero(~Z_neg[keep_n_idx])
            n_kept = len(keep_n_idx)
            rr_s = row_cursor + loc_r.astype(np.int64)
            rr_b = np.arange(row_cursor, row_cursor + n_kept, dtype=np.int64)
            r_chunks.extend([rr_s, rr_b])
            c_chunks.extend([loc_c.astype(np.int64), off_n + keep_n_idx.astype(np.int64)])
            v_chunks.extend([-np.ones(len(loc_r), dtype=np.float64), -np.ones(n_kept, dtype=np.float64)])
            b_chunks.append(-np.ones(n_kept, dtype=np.float64))
            row_cursor += n_kept

    if n_u > 0:
        U_act = U_sing_bool[act_u_idx]
        u_zero_cnt = np.sum(~U_act, axis=1)
        full_u = np.flatnonzero(u_zero_cnt == 0)
        if len(full_u) > 0:
            lb[off_u + full_u] = 1.0
        keep_u_idx = np.flatnonzero(u_zero_cnt > 0)
        if len(keep_u_idx) > 0:
            loc_ur, loc_uc = np.nonzero(~U_act[keep_u_idx])
            u_kept = len(keep_u_idx)
            rr_us = row_cursor + loc_ur.astype(np.int64)
            rr_ud = np.arange(row_cursor, row_cursor + u_kept, dtype=np.int64)
            r_chunks.extend([rr_us, rr_ud])
            c_chunks.extend([loc_uc.astype(np.int64), off_u + keep_u_idx.astype(np.int64)])
            v_chunks.extend([-np.ones(len(loc_ur), dtype=np.float64), -np.ones(u_kept, dtype=np.float64)])
            b_chunks.append(-np.ones(u_kept, dtype=np.float64))
            row_cursor += u_kept

    # Hard zero-coverage rows for pure-linear queries (eps_q == 0): sum_{c: Z[q,c]==0} s_c >= 1
    if Z_forbid.shape[0] > 0:
        f_pop = np.sum(Z_forbid, axis=1)
        Z_f_multi = Z_forbid[f_pop >= 2]
        if Z_f_multi.shape[0] > 0:
            loc_fr, loc_fc = np.nonzero(~Z_f_multi)
            n_fm = Z_f_multi.shape[0]
            r_chunks.append(row_cursor + loc_fr.astype(np.int64))
            c_chunks.append(loc_fc.astype(np.int64))
            v_chunks.append(-np.ones(len(loc_fr), dtype=np.float64))
            b_chunks.append(-np.ones(n_fm, dtype=np.float64))
            row_cursor += n_fm

    rr_gal_diag = np.arange(row_cursor, row_cursor + m, dtype=np.int64)
    r_chunks.append(rr_gal_diag)
    c_chunks.append(np.arange(m, dtype=np.int64))
    v_chunks.append(-np.ones(m, dtype=np.float64))
    if k_pos_zero_all > 0:
        r_chunks.append(row_cursor + c_nz_all.astype(np.int64))
        c_chunks.append(off_p + p_nz_all.astype(np.int64))
        v_chunks.append(-np.ones(k_pos_zero_all, dtype=np.float64))
    b_chunks.append(-np.ones(m, dtype=np.float64))
    row_cursor += m

    r_chunks.extend(
        [
            np.full(m, row_cursor, dtype=np.int64),
            np.full(n_p, row_cursor + 1, dtype=np.int64),
        ]
    )
    c_chunks.extend(
        [
            np.arange(m, dtype=np.int64),
            off_p + np.arange(n_p, dtype=np.int64),
        ]
    )
    v_chunks.extend(
        [
            -np.ones(m, dtype=np.float64),
            -np.ones(n_p, dtype=np.float64),
        ]
    )
    b_chunks.append(np.array([-2.0, -1.0], dtype=np.float64))
    row_cursor += 2

    A_mat = coo_matrix(
        (np.concatenate(v_chunks), (np.concatenate(r_chunks), np.concatenate(c_chunks))),
        shape=(row_cursor, tot_v),
        dtype=np.float64,
    ).tocsc()
    b_vec = np.concatenate(b_chunks)
    lin_con = LinearConstraint(A_mat, -np.inf, b_vec)
    bnds = Bounds(lb, ub)

    def _certify_max_obj_ub(res_obj, rel_tol_used: float) -> float:
        """Compute a guaranteed valid dual upper bound on max(-c_obj^T x) - anchor_reg from a HiGHS MILP result.
        Reads `res_obj.mip_dual_bound` directly whenever finite (even when `res_obj.x is None` on timeout),
        preserving strict timeout soundness (Appendix A.5).
        """
        has_primal = (
            res_obj.x is not None
            and res_obj.fun is not None
            and np.isfinite(float(res_obj.fun))
        )
        primal_max = -float(res_obj.fun) if has_primal else -np.inf
        dual_bnd = getattr(res_obj, "mip_dual_bound", None)
        if dual_bnd is not None and np.isfinite(float(dual_bnd)):
            # `milp` minimizes c_obj^T x, so dual_bnd <= min c_obj^T x => -dual_bnd >= max(-c_obj^T x)
            dual_max_ub = max(primal_max, -float(dual_bnd)) if has_primal else (-float(dual_bnd))
            return min(max_pos_sum, dual_max_ub - anchor_reg)
        if not has_primal:
            return max_pos_sum
        raw_gap = getattr(res_obj, "mip_gap", None)
        status = int(getattr(res_obj, "status", -1))
        abs_slack = 1e-6  # HiGHS default mip_abs_gap safeguard when mip_dual_bound is unavailable
        if raw_gap is not None and np.isfinite(float(raw_gap)):
            eff_gap = max(0.0, float(raw_gap))
            if status == 0 and rel_tol_used > 0.0:
                eff_gap = max(eff_gap, rel_tol_used)
            return min(max_pos_sum, primal_max + abs(float(res_obj.fun)) * eff_gap + abs_slack - anchor_reg)
        if status == 0:
            return min(max_pos_sum, primal_max + abs(float(res_obj.fun)) * max(0.0, rel_tol_used) + abs_slack - anchor_reg)
        return max_pos_sum

    if (node_limit is not None and node_limit >= 40) or (node_limit is None and time_limit > 0.22):
        fast_tol = 0.05
        fast_opts = (
            {"node_limit": max(15, int(node_limit) // 4), "mip_rel_gap": fast_tol}
            if node_limit is not None
            else {"time_limit": 0.15, "mip_rel_gap": fast_tol}
        )
        res_fast = milp(
            c=c_obj,
            integrality=integrality,
            bounds=bnds,
            constraints=lin_con,
            options=fast_opts,
        )
        if res_fast.x is not None:
            raw_sf = tuple(int(c) for c in np.flatnonzero(res_fast.x[:m] > 0.5))
            if len(raw_sf) >= 2:
                cf_cal = galois_closure_on_queries(raw_sf, Z_pos)
                if len(cf_cal) >= 2:
                    pv = _eval_reduced_profit(cf_cal)
                    if np.isfinite(pv):
                        cand_profits[cf_cal] = pv
                cov_pf = np.all(Z_pos[:, raw_sf], axis=1)
                if np.any(cov_pf):
                    cf_pos = tuple(int(c) for c in np.flatnonzero(np.all(Z_pos[cov_pf], axis=0)))
                    if len(cf_pos) >= 2:
                        pv = _eval_reduced_profit(cf_pos)
                        if np.isfinite(pv):
                            cand_profits[cf_pos] = pv
            ranked_fast = sorted(((pv, col) for col, pv in cand_profits.items() if np.isfinite(pv) and pv > 1e-4), reverse=True)
            if ranked_fast:
                f_ub = _certify_max_obj_ub(res_fast, fast_tol)
                return ranked_fast[0][1], max(ranked_fast[0][0], f_ub), [c for _, c in ranked_fast[:4]]

    exact_opts = (
        {"node_limit": int(node_limit), "mip_rel_gap": 0.0}
        if node_limit is not None
        else {"time_limit": time_limit, "mip_rel_gap": 0.0}
    )
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bnds,
        constraints=lin_con,
        options=exact_opts,
    )

    if res.x is not None:
        raw_s = tuple(int(c) for c in np.flatnonzero(res.x[:m] > 0.5))
        if len(raw_s) >= 2:
            c_cal = galois_closure_on_queries(raw_s, Z_pos)
            if len(c_cal) >= 2:
                pv = _eval_reduced_profit(c_cal)
                if np.isfinite(pv):
                    cand_profits[c_cal] = pv
            cov_p = np.all(Z_pos[:, raw_s], axis=1)
            if np.any(cov_p):
                c_pos = tuple(int(c) for c in np.flatnonzero(np.all(Z_pos[cov_p], axis=0)))
                if len(c_pos) >= 2:
                    pv = _eval_reduced_profit(c_pos)
                    if np.isfinite(pv):
                        cand_profits[c_pos] = pv
    exact_ub = _certify_max_obj_ub(res, 0.0)

    ranked = sorted(((p_val, col) for col, p_val in cand_profits.items() if np.isfinite(p_val) and p_val > 1e-9), reverse=True)
    if not ranked:
        return None, min(max_pos_sum, max(exact_ub, -anchor_reg)), []

    best_profit, best_col = ranked[0]
    extra_cols = [col for _, col in ranked[:4]]
    return best_col, min(max_pos_sum, max(best_profit, exact_ub)), extra_cols


# =============================================================================
# 3. Shared Priors, Sparse Master Matrix Builder & Unified `learn_prism` Solver
# =============================================================================


def extract_dedup_singleton_cut_matrix(pricer: PRISMBitsetPricer) -> np.ndarray:
    m = pricer.num_samples
    if pricer.num_facts == 0 or m < 2:
        return np.zeros((0, m), dtype=bool)
    raw_bits = _BYTE_LUT[pricer.masks.view(np.uint8)].reshape(pricer.num_facts, -1)[:, :m] > 0
    multi_hit = np.sum(raw_bits, axis=1) >= 2
    if not np.any(multi_hit):
        return np.zeros((0, m), dtype=bool)
    uniq_words = np.unique(pricer.masks[multi_hit], axis=0)
    uniq_bits = _BYTE_LUT[uniq_words.view(np.uint8)].reshape(uniq_words.shape[0], -1)[:, :m] > 0
    return uniq_bits


def compute_edb_anchor_constraints(
    kg: Optional[HornKG],
    work_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    Z_dem_bool: np.ndarray,
    edb_quantile: float = 0.85,
    strict_edb_only: bool = True,
) -> Tuple[Optional[np.ndarray], float]:
    """Compute Proposition 6.2 Empirical-Bayes unobserved-EDB linear anchor rows `(Z_edb_anchor, edb_cap_val)`.
    Shared identically across `PRISM` and capacity baselines (`Dual-IRLS-Cap*`, `ProxySPEX-Cap*`).
    When `strict_edb_only=True` (default), `C_EDB` matches Definition (`03_model.tex`): facts that never appear
    as the head of any active ground derivation (`len(kg.head_to_derivs[fid]) == 0`).
    """
    if kg is None or work_pricer.num_samples == 0:
        return None, 0.0

    m = work_pricer.num_samples
    if strict_edb_only:
        is_edb_fn = lambda fid_c: len(kg.head_to_derivs[fid_c]) == 0
    else:
        is_edb_fn = lambda fid_c: not any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[fid_c])

    pure_edb_unit_vals: List[float] = []
    fallback_unit_vals: List[float] = []
    obs_sing_ids: Set[int] = set()
    cl_cache: Dict[Tuple[int, ...], Set[int]] = {}
    for s in demand_samples:
        if not s.query_ids:
            continue
        q_key = tuple(sorted(set(int(x) for x in s.query_ids)))
        cl_s = cl_cache.get(q_key)
        if cl_s is None:
            cl_s = kg.forward_closure_ids(q_key)
            cl_cache[q_key] = cl_s
        if not cl_s:
            continue
        # Exclude internal `__exist_*` existential-projection auxiliary facts so real EDB facts feeding
        # `star_k` rules are recognized as strict EDB singletons with true unit valuation `v / |vis_cl_s|`.
        vis_cl_s = {fid_c for fid_c in cl_s if not kg.is_internal_proj(fid_c)}
        if not vis_cl_s:
            continue
        if len(vis_cl_s) == 1:
            obs_sing_ids.add(next(iter(vis_cl_s)))
        if all(is_edb_fn(fid_c) for fid_c in vis_cl_s):
            pure_edb_unit_vals.append(float(s.valuation) / float(len(vis_cl_s)))
        if all(not any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[fid_c]) for fid_c in vis_cl_s):
            fallback_unit_vals.append(float(s.valuation) / float(len(vis_cl_s)))

    if not pure_edb_unit_vals:
        pure_edb_unit_vals = fallback_unit_vals
    if not pure_edb_unit_vals:
        return None, 0.0

    edb_cap_val = float(np.quantile(pure_edb_unit_vals, edb_quantile))
    unobs_edb = np.array(
        [fid for fid in range(kg.num_facts) if (not kg.is_internal_proj(fid)) and is_edb_fn(fid) and fid not in obs_sing_ids],
        dtype=np.int64,
    )
    if len(unobs_edb) == 0:
        return None, edb_cap_val

    dem_active_cuts = np.any(Z_dem_bool, axis=0)
    if not np.any(dem_active_cuts):
        return None, edb_cap_val
    act_word_mask = np.zeros(work_pricer.num_words, dtype=np.uint64)
    for c_idx in np.flatnonzero(dem_active_cuts):
        act_word_mask[int(c_idx) >> 6] |= np.uint64(1) << np.uint64(int(c_idx) & 63)
    proj_masks = work_pricer.masks[unobs_edb] & act_word_mask[None, :]
    nonzero_m = np.any(proj_masks != 0, axis=1)
    if not np.any(nonzero_m):
        return None, edb_cap_val

    uniq_m = np.unique(proj_masks[nonzero_m], axis=0)
    Z_edb_anchor = _BYTE_LUT[uniq_m.view(np.uint8)].reshape(uniq_m.shape[0], -1)[:, :m] > 0
    return Z_edb_anchor, edb_cap_val


def compute_soft_partial_guard_samples(
    kg: HornKG,
    demand_samples: Sequence[BuyerDemandSample],
    unit_base_val: float,
    guard_total_weight_share: float = 0.04,
) -> List[BuyerDemandSample]:
    """Optional explicit soft-IR partial-bundle guard samples (decoupled from `Theorem 6.1` and `enable_edb_prior`):
    synthesizes low-weight IR demand rows ONLY for `(k-1)`-premise subsets `B \\ {e_r}` whose full forward closure
    `Cl_R(B \\ {e_r})` entails ZERO multi-premise derived facts in `C` (never mutating `K_cal` or deleting columns).
    """
    obs_multi = {tuple(sorted(set(int(x) for x in s.query_ids))) for s in demand_samples if len(s.query_ids) >= 2}
    cand_t: Set[int] = set()
    for s in demand_samples:
        cand_t.update(_direct_entailed_targets(kg, s.query_ids))

    raw_guards: List[Tuple[int, ...]] = []
    seen_g: Set[Tuple[int, ...]] = set()
    for h_gid in sorted(cand_t):
        deriv_ids = [d for d in kg.head_to_derivs[h_gid] if len(kg.deriv_bodies[d]) >= 2]
        for d_id in deriv_ids[:4]:
            vis_body = kg.expand_visible_body(kg.deriv_bodies[d_id])
            min_sup = _prune_to_minimal_support(kg, vis_body, h_gid)
            if len(min_sup) < 2:
                continue
            for r_i in range(len(min_sup)):
                sub_b = tuple(min_sup[j] for j in range(len(min_sup)) if j != r_i)
                if sub_b in obs_multi or sub_b in seen_g:
                    continue
                cl_sub = kg.forward_closure_ids(sub_b)
                # Strict safety check: closure must contain NO multi-premise derived target anywhere in C!
                has_any_multihop = any(
                    len(kg.deriv_bodies[d_chk]) >= 2 for f_c in cl_sub for d_chk in kg.head_to_derivs[f_c]
                )
                if not has_any_multihop:
                    seen_g.add(sub_b)
                    raw_guards.append(sub_b)

    if not raw_guards:
        return []
    tot_obs_w = sum(float(s.weight) for s in demand_samples)
    per_g_w = max(1e-4, (tot_obs_w * guard_total_weight_share) / len(raw_guards))
    u_val = max(0.05, float(unit_base_val))
    return [BuyerDemandSample(sub_b, len(sub_b) * u_val, weight=per_g_w) for sub_b in raw_guards]


def compute_deductive_synergy_caps(
    kg: Optional[HornKG],
    samples: Sequence[BuyerDemandSample],
    eff_eps: float,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
) -> np.ndarray:
    """Compute closure-invariant per-query calibration synergy caps `eps_i in {0, eff_eps}` (Eq. 9d):
      - Ground bundle query `Q_i`: `eps_i = eff_eps` iff `Cl_R(Q_i)` contains at least one multi-premise
        derived fact `f in C_{>=2}` (`exists (B => f) in R_gnd` with `|B| >= 2`, excluding internal
        `__exist_*` auxiliary atoms); otherwise `eps_i = 0.0` (pure EDB / unary-only additive bundle).
      - SPARQL BGP / CQ query `q_i`: `eps_i = eff_eps` iff `U(q_i) cap C_{>=2} != empty` or `q_i` joins
        `>= 2` witness atoms; otherwise `eps_i = 0.0`.
      - Abstract matrix runs (`kg is None`): `eps_i = eff_eps` uniformly across all rows.
    Because `C_{>=2}` and `Cl_R(Q_i)` depend solely on the canonical deductive closure `(C, R_gnd)`,
    `eps_i` is 100% invariant under shortcut materialization `G -> G'` and query padding `Q -> Cl_R(Q)`.
    """
    n_s = len(samples)
    if n_s == 0:
        return np.empty(0, dtype=np.float64)
    if eff_eps <= 1e-12:
        return np.zeros(n_s, dtype=np.float64)
    if kg is None:
        return np.full(n_s, float(eff_eps), dtype=np.float64)

    c_ge2: Set[int] = {
        fid
        for fid in range(kg.num_facts)
        if (not kg.is_internal_proj(fid))
        and any(len(kg.deriv_bodies[d]) >= 2 for d in kg.head_to_derivs[fid])
    }
    out = np.zeros(n_s, dtype=np.float64)
    if cq_results is not None:
        for i, cq_r in enumerate(cq_results):
            if any(int(f) in c_ge2 for f in cq_r.union_fact_ids) or any(
                len(w) >= 2 for aw in cq_r.answer_witnesses for w in aw
            ):
                out[i] = float(eff_eps)
        return out

    if not c_ge2:
        return out

    cl_cache: Dict[Tuple[int, ...], bool] = {}
    for i, s in enumerate(samples):
        q_key = tuple(sorted(set(int(x) for x in s.query_ids)))
        if not q_key:
            continue
        elig = cl_cache.get(q_key)
        if elig is None:
            elig = any(int(f) in c_ge2 for f in kg.forward_closure_ids(q_key))
            cl_cache[q_key] = elig
        if elig:
            out[i] = float(eff_eps)
    return out


def build_master_matrices(
    Z_dem: np.ndarray,
    vals: np.ndarray,
    omegas: np.ndarray,
    per_query_M: np.ndarray,
    w_ub: float,
    eps_pos: float,
    revenue_weight: float,
    anchor_reg: float,
    rho_split: float,
    columns: Sequence[Tuple[int, ...]],
    U_sing_active: np.ndarray,
    Z_edb_anchor: Optional[np.ndarray] = None,
    edb_cap: float = 0.0,
    per_query_eps: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, csc_matrix, np.ndarray]:
    """Build `(Master-∞)` sparse CSC linear constraint system for a given column pool `columns`
    without dense O(n_dem^2) matrix allocation (scaling cleanly to |D_cal| >= 10,000 queries).
    """
    n_dem, m = Z_dem.shape
    k_col = len(columns)
    d_theta = m + k_col
    total_vars = d_theta + 2 * n_dem
    idx_r = d_theta
    idx_y = d_theta + n_dem

    Z_sp = csc_matrix(Z_dem)
    if k_col > 0:
        S_dem_dense = np.column_stack([np.all(Z_dem[:, col] > 0.5, axis=1).astype(np.float64) for col in columns])
        S_sp = csc_matrix(S_dem_dense)
    else:
        S_sp = csc_matrix((n_dem, 0), dtype=np.float64)

    c = np.zeros(total_vars, dtype=np.float64)
    c[:d_theta] = anchor_reg
    c[idx_r : idx_r + n_dem] = -revenue_weight * omegas
    c[idx_y : idx_y + n_dem] = -(1.0 - revenue_weight) * omegas * vals

    lb = np.zeros(total_vars, dtype=np.float64)
    ub = np.full(total_vars, w_ub, dtype=np.float64)
    if k_col > 0:
        # Every synergy column hits >= 1 calibration query capped at eps_pos, so gamma_S <= eps_pos is exact & finite
        ub[m:d_theta] = max(0.0, float(eps_pos))
    ub[idx_r : idx_r + n_dem] = vals
    ub[idx_y : idx_y + n_dem] = 1.0

    n_sing = U_sing_active.shape[0] if k_col > 0 else 0
    n_edb = Z_edb_anchor.shape[0] if (Z_edb_anchor is not None and Z_edb_anchor.shape[0] > 0) else 0

    I_r = diags(np.ones(n_dem, dtype=np.float64), format="csc")
    D_M = diags(per_query_M, format="csc")
    D_neg_v = diags(-vals, format="csc")
    Z_zero_r = csc_matrix((n_dem, n_dem), dtype=np.float64)
    Z_zero_m = csc_matrix((n_dem, m), dtype=np.float64)

    # Block 0 (IR), Block 1 (Split-aware revenue), Block 2 (r_i - v_i y_i <= 0), Block 3 (Calibration eps-cap)
    grid_rows: List[List[Optional[csc_matrix]]] = [
        [Z_sp, S_sp if k_col > 0 else None, Z_zero_r, D_M],
        [-Z_sp, (-(1.0 - rho_split) * S_sp) if k_col > 0 else None, I_r, Z_zero_r],
        [Z_zero_m, csc_matrix((n_dem, k_col), dtype=np.float64) if k_col > 0 else None, I_r, D_neg_v],
        [Z_zero_m, S_sp if k_col > 0 else None, Z_zero_r, Z_zero_r],
    ]
    eps_rhs = (
        np.asarray(per_query_eps, dtype=np.float64)
        if per_query_eps is not None
        else np.full(n_dem, eps_pos, dtype=np.float64)
    )
    b_parts: List[np.ndarray] = [
        vals + per_query_M,
        np.zeros(n_dem, dtype=np.float64),
        np.zeros(n_dem, dtype=np.float64),
        eps_rhs,
    ]

    if n_sing > 0 and k_col > 0:
        S_sing_sp = csc_matrix(
            np.column_stack([np.all(U_sing_active[:, col], axis=1).astype(np.float64) for col in columns])
        )
        grid_rows.append(
            [
                csc_matrix((n_sing, m), dtype=np.float64),
                S_sing_sp,
                csc_matrix((n_sing, n_dem), dtype=np.float64),
                csc_matrix((n_sing, n_dem), dtype=np.float64),
            ]
        )
        b_parts.append(np.full(n_sing, eps_pos, dtype=np.float64))

    if n_edb > 0 and Z_edb_anchor is not None:
        Z_edb_sp = csc_matrix(Z_edb_anchor.astype(np.float64))
        grid_rows.append(
            [
                Z_edb_sp,
                csc_matrix((n_edb, k_col), dtype=np.float64) if k_col > 0 else None,
                csc_matrix((n_edb, n_dem), dtype=np.float64),
                csc_matrix((n_edb, n_dem), dtype=np.float64),
            ]
        )
        b_parts.append(np.full(n_edb, edb_cap, dtype=np.float64))

    if k_col == 0:
        grid_rows = [[r[0], r[2], r[3]] for r in grid_rows]

    A_ub = bmat(grid_rows, format="csc")
    b_ub = np.concatenate(b_parts)

    integrality = np.zeros(total_vars, dtype=np.int8)
    integrality[idx_y : idx_y + n_dem] = 1
    return c, lb, ub, integrality, A_ub, b_ub


def learn_prism(
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    kg: Optional[HornKG] = None,
    eps_arb: float = 0.0,
    mode: str = "prism_full",
    revenue_weight: float = 0.58,
    anchor_reg: float = 1e-4,
    tv_reg: float = 1e-4,
    enable_sepcut: Optional[bool] = None,
    enable_ordercut: Optional[bool] = None,
    ordercut_budget: int = 128,
    enable_edb_prior: Optional[bool] = None,
    enable_deductive_guard: bool = True,
    enable_partial_guard: bool = False,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    splitter_rate: float = 0.0,
    solver_regime: str = "auto",
    lcm_max_closed: int = 2500,
    max_pairs_order2: int = 96,
    objective_mode: str = "surrogate",
    exact_zero_gap: bool = False,
    time_limit: float = 10.0,
    deterministic_work_budget: bool = True,
    enforce_time_limit: bool = False,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    max_bcg_outer_iters: int = DEFAULT_MAX_BCG_OUTER_ITERS,
    bcg_milp_node_limit: Optional[int] = None,
    ub_milp_node_limit: Optional[int] = None,
    max_root_cg_iters: int = DEFAULT_BCG_ROOT_CG_ITERS,
    max_node_cg_iters: int = DEFAULT_BCG_NODE_CG_ITERS,
    aggregate_bins: bool = True,
    bin_width: float = 0.05,
    warm_start_pricer: Optional[PRISMBitsetPricer] = None,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
) -> PRISMBitsetPricer:
    """Unified Stage 2 CloPrice/PRISM calibration engine across Plan A flagship and legacy/ablation modes:
      - `mode="cloprice_qcsp"` / `"sbms_me"`: Flagship Plan A (`SepCut` + `OrderCut` + `SBMS-ME` + EDB Prior);
      - `mode="sbms_me_no_oc"`: Plan A ablation without `OrderCut`;
      - `mode="sbms_posiform"` / `"sbms_posiform_oc"`: Plan B ablation (Submodular Base + Posiform `LCM`/`PolarCG`);
      - `mode="prism_full"`: Legacy Eq. (5) (`SepCut` + `LCM`/`BCG-Polar` + Empirical-Bayes EDB Prior);
      - `mode="prism_no_eb"`: Legacy Eq. (5) without Empirical-Bayes EDB Prior;
      - `mode="prism_2"`: Pairwise order-2 truncated `PRISM-2` (`|S| == 2`);
      - `mode="prism_1_eps0"`: Pure 1-additive strict zero-arbitrage `PRISM-1` (`eps = 0`).
    """
    valid_modes = (
        "cloprice_qcsp",
        "sbms_me",
        "sbms_me_no_oc",
        "sbms_posiform",
        "sbms_posiform_oc",
        "prism_full",
        "prism_no_eb",
        "prism_2",
        "prism_1_eps0",
    )
    if mode not in valid_modes:
        raise ValueError(f"Unknown PRISM mode: {mode}")

    if mode in ("cloprice_qcsp", "sbms_me", "sbms_me_no_oc"):
        use_oc = (mode != "sbms_me_no_oc") if enable_ordercut is None else bool(enable_ordercut)
        return learn_sbms_me(
            base_pricer=base_pricer,
            demand_samples=demand_samples,
            kg=kg,
            eps_arb=eps_arb,
            revenue_weight=revenue_weight,
            anchor_reg=anchor_reg,
            tv_reg=tv_reg,
            splitter_rate=splitter_rate,
            enable_submodular_base=True,
            enable_sepcut=True if enable_sepcut is None else bool(enable_sepcut),
            enable_ordercut=use_oc,
            ordercut_budget=ordercut_budget,
            enable_edb_prior=True if enable_edb_prior is None else bool(enable_edb_prior),
            enable_deductive_guard=enable_deductive_guard,
            strict_edb_only=strict_edb_only,
            edb_quantile=edb_quantile,
            objective_mode=objective_mode,
            exact_zero_gap=exact_zero_gap,
            deterministic_work_budget=deterministic_work_budget,
            enforce_time_limit=enforce_time_limit,
            node_limit=node_limit,
            time_limit=time_limit,
            aggregate_bins=aggregate_bins,
            bin_width=bin_width,
            cq_results=cq_results,
            stats_out=stats_out,
        )

    if mode in ("sbms_posiform", "sbms_posiform_oc"):
        use_oc = (mode == "sbms_posiform_oc") if enable_ordercut is None else bool(enable_ordercut)
        return learn_sbms_posiform(
            base_pricer=base_pricer,
            demand_samples=demand_samples,
            kg=kg,
            eps_arb=eps_arb,
            revenue_weight=revenue_weight,
            anchor_reg=anchor_reg,
            splitter_rate=splitter_rate,
            enable_submodular_base=True,
            enable_sepcut=True if enable_sepcut is None else bool(enable_sepcut),
            enable_ordercut=use_oc,
            ordercut_budget=ordercut_budget,
            enable_edb_prior=True if enable_edb_prior is None else bool(enable_edb_prior),
            enable_deductive_guard=enable_deductive_guard,
            strict_edb_only=strict_edb_only,
            edb_quantile=edb_quantile,
            objective_mode=objective_mode,
            lcm_max_closed=lcm_max_closed,
            exact_zero_gap=exact_zero_gap,
            deterministic_work_budget=deterministic_work_budget,
            enforce_time_limit=enforce_time_limit,
            node_limit=node_limit,
            time_limit=time_limit,
            max_bcg_outer_iters=max_bcg_outer_iters,
            aggregate_bins=aggregate_bins,
            bin_width=bin_width,
            cq_results=cq_results,
            stats_out=stats_out,
        )

    t0 = time.perf_counter()
    eff_eps = 0.0 if mode == "prism_1_eps0" else max(0.0, float(eps_arb))
    use_sepcut = True if enable_sepcut is None else bool(enable_sepcut)
    use_edb = (mode in ("prism_full", "prism_2", "prism_1_eps0")) if enable_edb_prior is None else bool(enable_edb_prior)
    rho_split = float(np.clip(splitter_rate, 0.0, 1.0))

    raw_samples = list(demand_samples)
    if cq_results is not None:
        if len(cq_results) != len(raw_samples):
            raise ValueError(f"cq_results length ({len(cq_results)}) != demand_samples length ({len(raw_samples)})")
        agg_samples = [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in raw_samples
        ]
    else:
        if enable_partial_guard and kg is not None and eff_eps > 1e-12:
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
            raw_samples.extend(compute_soft_partial_guard_samples(kg, demand_samples, unit_base_val=u_med))

        if aggregate_bins:
            agg_samples = aggregate_demand_samples(raw_samples, bin_width=bin_width)
        else:
            agg_samples = [
                BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
                for s in raw_samples
            ]

    work_pricer = base_pricer
    added_sepcuts = 0
    if use_sepcut and kg is not None:
        m_before = work_pricer.num_samples
        work_pricer = augment_canonical_separating_cuts(kg, work_pricer, agg_samples)
        added_sepcuts = work_pricer.num_samples - m_before
    # Start Stage-2 solver budget after Stage-1 SepCut so SepCut never starves MILP/PolarCG (`total_sec` still covers `t0`)
    t_solve0 = time.perf_counter()

    n_dem = len(agg_samples)
    m = work_pricer.num_samples
    assert n_dem > 0 and m > 0

    if cq_results is not None:
        Z_dem_bool = np.vstack([work_pricer.cq_hit_vector(cq_r) > 0.5 for cq_r in cq_results])
    else:
        Z_dem_bool = np.vstack([work_pricer.hit_vector_ids(s.query_ids) > 0.5 for s in agg_samples])
    Z_dem = Z_dem_bool.astype(np.float64)
    vals = np.array([s.valuation for s in agg_samples], dtype=np.float64)
    omegas = np.array([s.weight for s in agg_samples], dtype=np.float64)
    omegas = omegas / np.sum(omegas)
    max_val = float(np.max(vals))

    w_ub = max_val
    per_query_eps = (
        compute_deductive_synergy_caps(kg, agg_samples, eff_eps, cq_results=cq_results)
        if (enable_deductive_guard and eff_eps > 1e-12)
        else np.full(n_dem, eff_eps, dtype=np.float64)
    )
    dem_elig_mask = per_query_eps > 1e-12
    per_query_M = np.sum(Z_dem, axis=1) * max_val + per_query_eps
    mip_gap_tol = 0.0 if exact_zero_gap else DEFAULT_MIP_REL_GAP
    opt_abs_tol = 1e-7 if exact_zero_gap else 1e-4
    # Strictly deterministic node budget on standard calibration logs (n_dem <= 320, ZERO wall-clock drift);
    # on large logs (n_dem > 320, e.g. n_train >= 1000 where each B&B node is heavier), pair node_limit with time_limit.
    eff_node_limit = max(int(node_limit), 50000) if exact_zero_gap else int(node_limit)
    use_pure_det_nl = bool(deterministic_work_budget) and (n_dem <= 320) and (not bool(enforce_time_limit))

    def _milp_opts(
        gap_tol: float,
        nl: Optional[int] = None,
        tl: Optional[float] = None,
        presolve: bool = True,
    ) -> dict:
        if use_pure_det_nl:
            opts: dict = {"node_limit": int(eff_node_limit if nl is None else nl), "mip_rel_gap": float(gap_tol)}
        elif deterministic_work_budget:
            opts = {
                "node_limit": int(eff_node_limit if nl is None else nl),
                "time_limit": float(time_limit if tl is None else tl),
                "mip_rel_gap": float(gap_tol),
            }
        else:
            opts = {"time_limit": float(time_limit if tl is None else tl), "mip_rel_gap": float(gap_tol)}
        if not presolve:
            opts["presolve"] = False
        return opts

    # Pure Demand-Only Formal Context K_cal (100% unmutated per Theorem 6.1(1))
    uniq_q_map: Dict[bytes, int] = {}
    Z_uniq_list: List[np.ndarray] = []
    dem_to_uniq = np.zeros(n_dem, dtype=np.int64)
    for i in range(n_dem):
        b_key = np.packbits(Z_dem_bool[i]).tobytes()
        if b_key not in uniq_q_map:
            uniq_q_map[b_key] = len(Z_uniq_list)
            Z_uniq_list.append(Z_dem_bool[i])
        dem_to_uniq[i] = uniq_q_map[b_key]
    Z_uniq_bool = np.vstack(Z_uniq_list)
    n_uniq = Z_uniq_bool.shape[0]
    uniq_eps = np.full(n_uniq, eff_eps, dtype=np.float64)
    np.minimum.at(uniq_eps, dem_to_uniq, per_query_eps)
    uniq_pos_mask = uniq_eps > 1e-12

    U_sing_all = extract_dedup_singleton_cut_matrix(work_pricer) if (eff_eps > 1e-12 and np.any(uniq_pos_mask)) else np.zeros((0, m), dtype=bool)

    Z_edb_anchor: Optional[np.ndarray] = None
    edb_cap_val = 0.0
    if use_edb and kg is not None:
        Z_edb_anchor, edb_cap_val = compute_edb_anchor_constraints(
            kg, work_pricer, demand_samples, Z_dem_bool, edb_quantile=edb_quantile, strict_edb_only=strict_edb_only
        )

    # Pure 1-additive / eps == 0 (or zero synergy-eligible queries) fast path
    if eff_eps <= 1e-12 or m < 2 or not np.any(uniq_pos_mask):
        lin_M = np.sum(Z_dem, axis=1) * max_val
        c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
            Z_dem, vals, omegas, lin_M, w_ub, 0.0, revenue_weight, anchor_reg, rho_split, [], np.zeros((0, m), dtype=bool),
            Z_edb_anchor=Z_edb_anchor, edb_cap=edb_cap_val,
        )
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_ub, -np.inf, b_ub),
            options=_milp_opts(mip_gap_tol, tl=time_limit, presolve=True),
        )
        if res.x is None:
            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options=_milp_opts(mip_gap_tol, tl=max(2.0, time_limit), presolve=False),
            )
        sol = res.x if res.x is not None else np.zeros_like(c)
        rel_gap = float(getattr(res, "mip_gap", 0.0) or 0.0) if res.x is not None else 1.0
        stop_status_p1 = "optimal" if (res.x is not None and int(getattr(res, "status", 0)) == 0) else "node_or_time_limit"
        if stats_out is not None:
            stats_out.update(
                {
                    "mode": mode,
                    "regime_used": "prism_1_eps0",
                    "stop_status": stop_status_p1,
                    "m_cuts": int(m),
                    "added_sepcuts": int(added_sepcuts),
                    "total_columns": 0,
                    "active_columns": 0,
                    "max_active_order": 1,
                    "objective": float(-res.fun) if res.x is not None else 0.0,
                    "certified_gap": float(rel_gap),
                    "total_sec": float(time.perf_counter() - t0),
                }
            )
        return PRISMBitsetPricer(
            work_pricer.fact_to_id, work_pricer.masks, sol[:m], [], None, eff_eps if mode != "prism_1_eps0" else 0.0, cone_cut_records=work_pricer.cone_cut_records
        )

    # Choose columns / solver regime
    chosen_regime = solver_regime
    closed_cols: Optional[List[Tuple[int, ...]]] = None
    t_enum0 = time.perf_counter()

    if mode == "prism_2":
        closed_cols = select_pairwise_synergy_candidates(
            Z_dem, vals, omegas, max_pairs=max_pairs_order2, eligible_mask=dem_elig_mask
        )
        chosen_regime = "order2_direct"
    elif solver_regime == "brute_force_2m":
        if m > 15:
            raise ValueError(f"brute_force_2m only allowed for m <= 15 (got m={m})")
        closed_cols = [_int_mask_to_tuple(mask) for mask in range(1, 1 << m) if mask.bit_count() >= 2]
        chosen_regime = "brute_force_2m"
    elif solver_regime in ("auto", "lcm_direct"):
        lim = lcm_max_closed if solver_regime == "auto" else 200_000
        pos_closed = lcm_enumerate_closed_cutsets(Z_uniq_bool[uniq_pos_mask], max_closed_sets=lim)
        if pos_closed is not None:
            Z_zero_u = Z_uniq_bool[~uniq_pos_mask]
            if Z_zero_u.shape[0] > 0 and len(pos_closed) > 0:
                closed_cols = [col for col in pos_closed if not np.any(np.all(Z_zero_u[:, col], axis=1))]
            else:
                closed_cols = pos_closed
            chosen_regime = "lcm_direct"
        else:
            if solver_regime == "lcm_direct":
                raise RuntimeError(f"|L_{{>=2}}(K_cal)| exceeded hard cap {lim}")
            chosen_regime = "bcg_polar"
    elif solver_regime in ("bcg_polar", "branch_and_price"):
        chosen_regime = "bcg_polar"
    else:
        raise ValueError(f"Unknown solver_regime: {solver_regime}")
    enum_sec = time.perf_counter() - t_enum0

    # =========================================================================
    # REGIME I (or Order-2 / Brute-Force): Direct Master MILP with Convergent Lazy Singleton Separation
    # =========================================================================
    if chosen_regime in ("lcm_direct", "order2_direct", "brute_force_2m"):
        assert closed_cols is not None
        cols = closed_cols
        if len(cols) > 0 and U_sing_all.shape[0] > 0 and len(cols) <= 4096:
            S_u_all = np.column_stack([np.all(U_sing_all[:, col], axis=1) for col in cols])
            has_hit = np.any(S_u_all, axis=1)
            if np.any(has_hit):
                _, uniq_idx = np.unique(np.packbits(S_u_all[has_hit], axis=1), axis=0, return_index=True)
                dedup_all_u = list(np.flatnonzero(has_hit)[np.sort(uniq_idx)])
                act_u_indices = dedup_all_u[:128]
            else:
                dedup_all_u = []
                act_u_indices = []
        else:
            dedup_all_u = list(range(U_sing_all.shape[0]))
            act_u_indices = []

        act_u_set = set(act_u_indices)
        milp_sec = 0.0
        sol = None
        best_obj = 0.0
        cert_gap = 0.0
        stop_status_r1 = "optimal"

        while True:
            U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
            c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
                Z_dem, vals, omegas, per_query_M, w_ub, eff_eps, revenue_weight, anchor_reg, rho_split, cols, U_act,
                Z_edb_anchor=Z_edb_anchor, edb_cap=edb_cap_val, per_query_eps=per_query_eps,
            )
            t_m0 = time.perf_counter()
            rem_t = max(0.5, time_limit - (t_m0 - t_solve0))
            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options=_milp_opts(mip_gap_tol, tl=rem_t, presolve=True),
            )
            milp_sec += time.perf_counter() - t_m0
            if res.x is None:
                # Retry without presolve in case HiGHS 1.2.0 presolve falsely flags a feasible Big-M MILP
                t_m1 = time.perf_counter()
                rem_t2 = max(2.0, time_limit - (t_m1 - t_solve0))
                res = milp(
                    c=c,
                    integrality=integrality,
                    bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                    options=_milp_opts(mip_gap_tol, tl=rem_t2, presolve=False),
                )
                milp_sec += time.perf_counter() - t_m1
            if res.x is None:
                # Conservative strictly A4_eps-safe fallback: solve 1-additive gamma=0 MILP (trivially satisfies ALL singletons!)
                c0, lb0, ub0, int0, A0, b0 = build_master_matrices(
                    Z_dem, vals, omegas, per_query_M, w_ub, 0.0, revenue_weight, anchor_reg, rho_split, [],
                    np.zeros((0, m), dtype=bool), Z_edb_anchor=Z_edb_anchor, edb_cap=edb_cap_val,
                )
                res0 = milp(
                    c=c0,
                    integrality=int0,
                    bounds=Bounds(lb0, ub0),
                    constraints=LinearConstraint(A0, -np.inf, b0),
                    options=_milp_opts(mip_gap_tol, tl=max(2.0, time_limit), presolve=False),
                )
                sol = np.zeros_like(c)
                if res0.x is not None:
                    sol[:m] = np.maximum(res0.x[:m], 0.0)
                    best_obj = float(-res0.fun)
                else:
                    best_obj = 0.0
                cert_gap = 1.0
                stop_status_r1 = "milp_linear_fallback"
                break
            sol = res.x
            best_obj = float(-res.fun)
            cert_gap = float(getattr(res, "mip_gap", 0.0) or 0.0)
            stop_status_r1 = "optimal" if int(getattr(res, "status", 0)) == 0 else "node_or_time_limit"

            if len(cols) > 0 and len(dedup_all_u) > len(act_u_indices):
                g_pos_idx = np.flatnonzero(sol[m : m + len(cols)] > 1e-10)
                if len(g_pos_idx) > 0:
                    pos_cols = [cols[j] for j in g_pos_idx]
                    pos_gam = sol[m + g_pos_idx]
                    cand_rem = [u_i for u_i in dedup_all_u if u_i not in act_u_set]
                    if cand_rem:
                        u_syn = np.column_stack([np.all(U_sing_all[cand_rem][:, col], axis=1) for col in pos_cols]) @ pos_gam
                        viol_order = np.argsort(-u_syn)
                        viol = [cand_rem[int(k_v)] for k_v in viol_order if u_syn[int(k_v)] > eff_eps + 1e-8]
                        if viol:
                            batch_add = viol[:256]
                            act_u_indices.extend(batch_add)
                            act_u_set.update(batch_add)
                            continue
            break

        w_star = np.maximum(sol[:m], 0.0)
        gamma_star = np.maximum(sol[m : m + len(cols)], 0.0) if len(cols) > 0 else np.empty(0, dtype=np.float64)
        act_cnt = int(np.sum(gamma_star > 1e-9))
        max_ord = max((len(cols[j]) for j in range(len(cols)) if gamma_star[j] > 1e-9), default=1)

        if stats_out is not None:
            stats_out.update(
                {
                    "mode": mode,
                    "regime_used": chosen_regime,
                    "stop_status": stop_status_r1,
                    "m_cuts": int(m),
                    "added_sepcuts": int(added_sepcuts),
                    "n_dem": int(n_dem),
                    "n_uniq_queries": int(n_uniq),
                    "total_columns": int(len(cols)),
                    "active_columns": act_cnt,
                    "max_active_order": int(max_ord),
                    "objective": float(best_obj),
                    "certified_gap": float(cert_gap),
                    "enum_sec": float(enum_sec),
                    "milp_sec": float(milp_sec),
                    "total_sec": float(time.perf_counter() - t0),
                }
            )
        return PRISMBitsetPricer(
            work_pricer.fact_to_id, work_pricer.masks, w_star, cols, gamma_star, eff_eps, cone_cut_records=work_pricer.cone_cut_records
        )

    # =========================================================================
    # REGIME II: Exact Master Benders-Column-Generation (`BCG-Polar` + `PRISM-PSP`)
    # =========================================================================
    col_pool: List[Tuple[int, ...]] = []
    col_set: Set[Tuple[int, ...]] = set()
    act_u_indices: List[int] = []
    act_u_set: Set[int] = set()
    polar_cuts: List[Tuple[np.ndarray, List[int], np.ndarray, float]] = []
    polar_cut_keys: Set[bytes] = set()

    def _append_polar_cut(cut_tup: Tuple[np.ndarray, List[int], np.ndarray, float]) -> bool:
        pi_v, u_l, eta_v, kap = cut_tup
        key = (
            np.round(pi_v, 9).tobytes()
            + np.asarray(u_l, dtype=np.int64).tobytes()
            + np.round(eta_v, 9).tobytes()
            + np.round(np.array([kap], dtype=np.float64), 9).tobytes()
        )
        if key in polar_cut_keys:
            return False
        polar_cut_keys.add(key)
        polar_cuts.append(cut_tup)
        return True

    Z_zero_u_bcg = Z_uniq_bool[~uniq_pos_mask]
    Z_pos_u_bcg = Z_uniq_bool[uniq_pos_mask]
    if warm_start_pricer is not None and warm_start_pricer.conjunctions:
        for c_ws in warm_start_pricer.conjunctions:
            if all(int(idx_c) < m for idx_c in c_ws) and len(c_ws) >= 2:
                closed_ws = galois_closure_on_queries(c_ws, Z_pos_u_bcg)
                if (
                    len(closed_ws) >= 2
                    and closed_ws not in col_set
                    and (Z_zero_u_bcg.shape[0] == 0 or not np.any(np.all(Z_zero_u_bcg[:, closed_ws], axis=1)))
                ):
                    col_set.add(closed_ws)
                    col_pool.append(closed_ws)

    cg_calls = 0
    bcg_outer_iters = 0
    gamma_l1_cap = float(max(1, int(np.sum(uniq_pos_mask)))) * eff_eps

    q_pop = np.sum(Z_uniq_bool, axis=1)
    zero_psi_queries = [q for q in range(n_uniq) if int(q_pop[q]) < 2 or not bool(uniq_pos_mask[q])]
    dom_pairs: List[Tuple[int, int]] = []
    if n_uniq <= 160:
        for q1 in range(n_uniq):
            if q_pop[q1] < 2:
                continue
            z1 = Z_uniq_bool[q1]
            for q2 in range(n_uniq):
                if q1 != q2 and q_pop[q1] <= q_pop[q2] and np.all(Z_uniq_bool[q2, z1]):
                    dom_pairs.append((q1, q2))

    def _add_columns(new_cols: Iterable[Tuple[int, ...]]) -> int:
        added = 0
        for col in new_cols:
            if len(col) >= 2 and col not in col_set:
                col_set.add(col)
                col_pool.append(col)
                added += 1
        return added

    def _check_and_add_lazy_singletons(gamma_vec: np.ndarray, cols_ref: Sequence[Tuple[int, ...]]) -> bool:
        if len(cols_ref) == 0 or U_sing_all.shape[0] == 0:
            return False
        g_pos = np.flatnonzero(gamma_vec > 1e-10)
        if len(g_pos) == 0:
            return False
        pos_cols = [cols_ref[j] for j in g_pos]
        pos_g = gamma_vec[g_pos]
        u_syn = np.column_stack([np.all(U_sing_all[:, col], axis=1) for col in pos_cols]) @ pos_g
        viol_order = np.argsort(-u_syn)
        new_u = [int(u_i) for u_i in viol_order if u_syn[int(u_i)] > eff_eps + 1e-8 and int(u_i) not in act_u_set]
        if new_u:
            for u_i in new_u[:256]:
                act_u_set.add(u_i)
                act_u_indices.append(u_i)
            return True
        return False

    def _max_singleton_violation(sol_vec: np.ndarray, cols_ref: Sequence[Tuple[int, ...]]) -> float:
        if len(cols_ref) == 0 or U_sing_all.shape[0] == 0:
            return 0.0
        gam = sol_vec[m : m + len(cols_ref)]
        g_pos = np.flatnonzero(gam > 1e-10)
        if len(g_pos) == 0:
            return 0.0
        u_syn = np.column_stack([np.all(U_sing_all[:, cols_ref[j]], axis=1) for j in g_pos]) @ gam[g_pos]
        return float(max(0.0, float(np.max(u_syn)) - eff_eps))

    def _incumbent_violates_singletons(sol_vec: np.ndarray, cols_ref: Sequence[Tuple[int, ...]]) -> bool:
        return _max_singleton_violation(sol_vec, cols_ref) > 1e-8

    def _solve_node_cg(
        fixed_zero: Tuple[int, ...],
        fixed_one: Tuple[int, ...],
        max_cg_iters: int = 80,
    ) -> Tuple[bool, float, float, Optional[np.ndarray]]:
        nonlocal cg_calls
        rmlp_val = -np.inf
        lagrangian_ub = np.inf
        y_vec = None

        last_polar_cut: Optional[Tuple[np.ndarray, List[int], np.ndarray, float]] = None
        for _it in range(max_cg_iters):
            u_snap = list(act_u_indices)
            U_act = U_sing_all[u_snap] if u_snap else np.zeros((0, m), dtype=bool)
            c, lb, ub, _, A_ub, b_ub = build_master_matrices(
                Z_dem, vals, omegas, per_query_M, w_ub, eff_eps, revenue_weight, anchor_reg, rho_split, col_pool, U_act,
                Z_edb_anchor=Z_edb_anchor, edb_cap=edb_cap_val, per_query_eps=per_query_eps,
            )
            k_col = len(col_pool)
            idx_y = m + k_col + n_dem
            if fixed_zero:
                ub[idx_y + np.asarray(fixed_zero, dtype=np.int64)] = 0.0
            if fixed_one:
                lb[idx_y + np.asarray(fixed_one, dtype=np.int64)] = 1.0

            res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb, ub)), method="highs")
            if not res_lp.success or res_lp.x is None:
                return False, -np.inf, -np.inf, None

            rmlp_val = float(-res_lp.fun)
            sol_x = res_lp.x
            if k_col > 0 and _check_and_add_lazy_singletons(sol_x[m : m + k_col], col_pool):
                continue

            marg = np.asarray(res_lp.ineqlin.marginals, dtype=np.float64)
            mu_ir = np.maximum(-marg[0:n_dem], 0.0)
            nu_rev = np.maximum(-marg[n_dem : 2 * n_dem], 0.0)
            eta_cal = np.maximum(-marg[3 * n_dem : 4 * n_dem], 0.0)
            n_u_in_lp = len(u_snap) if k_col > 0 else 0
            eta_sing = (
                np.maximum(-marg[4 * n_dem : 4 * n_dem + n_u_in_lp], 0.0)
                if n_u_in_lp > 0
                else np.empty(0, dtype=np.float64)
            )

            pi_dem = (1.0 - rho_split) * nu_rev - mu_ir - eta_cal
            pi_uniq = np.bincount(dem_to_uniq, weights=pi_dem, minlength=n_uniq)

            cg_calls += 1
            if use_pure_det_nl:
                psp_nl = max(4000, eff_node_limit) if exact_zero_gap else max(200, min(600, eff_node_limit // 2))
                best_col, pi_ub, extra_cols = solve_galois_pricing_ip(
                    Z_uniq_bool,
                    pi_uniq,
                    U_act,
                    eta_sing,
                    anchor_reg=anchor_reg,
                    node_limit=psp_nl,
                    uniq_eps_mask=uniq_pos_mask,
                )
            else:
                rem_psp = max(0.25, min(2.0, time_limit - (time.perf_counter() - t_solve0)))
                best_col, pi_ub, extra_cols = solve_galois_pricing_ip(
                    Z_uniq_bool, pi_uniq, U_act, eta_sing, anchor_reg=anchor_reg, time_limit=rem_psp, uniq_eps_mask=uniq_pos_mask
                )
            lagrangian_ub = rmlp_val + gamma_l1_cap * max(0.0, pi_ub)
            y_vec = sol_x[idx_y : idx_y + n_dem].copy()
            kappa = max(0.0, anchor_reg + max(0.0, pi_ub))
            last_polar_cut = (pi_uniq.copy(), u_snap, eta_sing.copy(), kappa)

            if pi_ub <= 1e-8:
                _append_polar_cut(last_polar_cut)
                return True, rmlp_val, rmlp_val, y_vec
            if best_col is None:
                # Pricing timed out / hit node limit with positive dual bound pi_ub > 0: MUST return lagrangian_ub!
                _append_polar_cut(last_polar_cut)
                return True, rmlp_val, lagrangian_ub, y_vec

            added = _add_columns([best_col] + extra_cols)
            time_expired = (not use_pure_det_nl) and (time.perf_counter() - t_solve0 > time_limit)
            if added == 0 or time_expired:
                _append_polar_cut(last_polar_cut)
                return True, rmlp_val, lagrangian_ub, y_vec

        if last_polar_cut is not None:
            _append_polar_cut(last_polar_cut)
        return True, rmlp_val, lagrangian_ub, y_vec

    def _solve_restricted_milp_and_reprice() -> Tuple[float, np.ndarray, List[Tuple[int, ...]]]:
        best_local_lb = -np.inf
        best_local_sol = np.zeros(m, dtype=np.float64)
        best_local_cols: List[Tuple[int, ...]] = []
        reprice_iters = 0
        max_reprice = 6 if (exact_zero_gap or not use_pure_det_nl) else 4
        eff_bcg_nl = DEFAULT_BCG_MILP_NODE_LIMIT if bcg_milp_node_limit is None else int(bcg_milp_node_limit)
        bcg_milp_nl = eff_node_limit if exact_zero_gap else min(eff_node_limit, eff_bcg_nl)
        while reprice_iters < max_reprice:
            reprice_iters += 1
            cur_cols_snap = list(col_pool)
            U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
            c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
                Z_dem, vals, omegas, per_query_M, w_ub, eff_eps, revenue_weight, anchor_reg, rho_split, cur_cols_snap, U_act,
                Z_edb_anchor=Z_edb_anchor, edb_cap=edb_cap_val, per_query_eps=per_query_eps,
            )
            rem_t = max(0.4, min(4.0, time_limit - (time.perf_counter() - t_solve0)))
            res_m = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options=_milp_opts(mip_gap_tol, nl=bcg_milp_nl, tl=rem_t, presolve=True),
            )
            if res_m.x is None:
                res_m = milp(
                    c=c,
                    integrality=integrality,
                    bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                    options=_milp_opts(mip_gap_tol, nl=bcg_milp_nl, tl=max(1.5, rem_t), presolve=False),
                )
            if res_m.x is None:
                break
            k_col = len(cur_cols_snap)
            # Converge ALL lazy singleton constraints before accepting any incumbent
            if k_col > 0 and _check_and_add_lazy_singletons(res_m.x[m : m + k_col], cur_cols_snap):
                continue
            cur_obj = float(-res_m.fun)
            if cur_obj > best_local_lb or best_local_lb == -np.inf:
                best_local_lb = cur_obj
                best_local_sol = res_m.x.copy()
                best_local_cols = cur_cols_snap

            idx_y = m + k_col + n_dem
            y_int = np.rint(res_m.x[idx_y : idx_y + n_dem]).astype(np.int64)
            if (not use_pure_det_nl) and (time.perf_counter() - t_solve0 >= time_limit):
                break
            f0 = tuple(int(i) for i in np.flatnonzero(y_int == 0))
            f1 = tuple(int(i) for i in np.flatnonzero(y_int == 1))
            cols_before = len(col_pool)
            feas_y, _, _, _ = _solve_node_cg(f0, f1, max_cg_iters=8)
            budget_ok = use_pure_det_nl or (time.perf_counter() - t_solve0 < time_limit)
            if feas_y and len(col_pool) > cols_before and budget_ok:
                continue
            break
        if best_local_lb == -np.inf:
            best_local_lb = 0.0
        return best_local_lb, best_local_sol, best_local_cols

    def _solve_optimistic_upper_bound_milp() -> Tuple[float, Optional[np.ndarray]]:
        cur_cols = list(col_pool)
        u_snap = list(act_u_indices)
        u_pos_map = {u_gid: loc_i for loc_i, u_gid in enumerate(u_snap)}
        n_sing = len(u_snap)
        U_act = U_sing_all[u_snap] if n_sing > 0 else np.zeros((0, m), dtype=bool)

        c_base, lb_base, ub_base, int_base, A_base, b_base = build_master_matrices(
            Z_dem, vals, omegas, per_query_M, w_ub, eff_eps, revenue_weight, anchor_reg, rho_split, cur_cols, U_act,
            Z_edb_anchor=Z_edb_anchor, edb_cap=edb_cap_val, per_query_eps=per_query_eps,
        )
        has_sing_block_in_base = (len(cur_cols) > 0) and (n_sing > 0)

        base_vars = len(c_base)
        off_psi_q = base_vars
        off_psi_u = off_psi_q + n_uniq
        off_grem = off_psi_u + n_sing
        tot_vars = off_grem + 1
        n_ext_cols = tot_vars - base_vars

        c_ext = np.zeros(tot_vars, dtype=np.float64)
        c_ext[:base_vars] = c_base
        c_ext[off_grem] = anchor_reg

        lb_ext = np.zeros(tot_vars, dtype=np.float64)
        lb_ext[:base_vars] = lb_base
        ub_ext = np.zeros(tot_vars, dtype=np.float64)
        ub_ext[:base_vars] = ub_base
        ub_ext[off_psi_q : off_psi_q + n_uniq] = eff_eps
        for q_z in zero_psi_queries:
            ub_ext[off_psi_q + q_z] = 0.0
        if n_sing > 0:
            ub_ext[off_psi_u : off_psi_u + n_sing] = eff_eps
        ub_ext[off_grem] = gamma_l1_cap

        int_ext = np.zeros(tot_vars, dtype=np.int8)
        int_ext[:base_vars] = int_base

        n_base_rows = A_base.shape[0]
        dem_arange = np.arange(n_dem, dtype=np.int64)
        dem_psi_rel = dem_to_uniq.astype(np.int64)
        et_r = [dem_arange, n_dem + dem_arange, 3 * n_dem + dem_arange]
        et_c = [dem_psi_rel, dem_psi_rel, dem_psi_rel]
        et_v = [
            np.ones(n_dem, dtype=np.float64),
            np.full(n_dem, -(1.0 - rho_split), dtype=np.float64),
            np.ones(n_dem, dtype=np.float64),
        ]
        if has_sing_block_in_base:
            s_arange = np.arange(n_sing, dtype=np.int64)
            et_r.append(4 * n_dem + s_arange)
            et_c.append(n_uniq + s_arange)
            et_v.append(np.ones(n_sing, dtype=np.float64))
        ext_top_sp = coo_matrix(
            (np.concatenate(et_v), (np.concatenate(et_r), np.concatenate(et_c))),
            shape=(n_base_rows, n_ext_cols),
            dtype=np.float64,
        ).tocsc()

        A_top = bmat([[A_base, ext_top_sp]], format="csc")
        extra_blocks: List[csc_matrix] = [A_top]
        extra_rhs: List[float] = []

        if (not has_sing_block_in_base) and n_sing > 0:
            s_arange = np.arange(n_sing, dtype=np.int64)
            s_block_sp = coo_matrix(
                (np.ones(n_sing, dtype=np.float64), (s_arange, off_psi_u + s_arange)),
                shape=(n_sing, tot_vars),
                dtype=np.float64,
            ).tocsc()
            extra_blocks.append(s_block_sp)
            extra_rhs.extend([eff_eps] * n_sing)

        n_gb = n_uniq + n_sing
        gb_diag_cols = (
            np.concatenate([off_psi_q + np.arange(n_uniq, dtype=np.int64), off_psi_u + np.arange(n_sing, dtype=np.int64)])
            if n_sing > 0
            else (off_psi_q + np.arange(n_uniq, dtype=np.int64))
        )
        gb_arange = np.arange(n_gb, dtype=np.int64)
        g_bound_sp = coo_matrix(
            (
                np.concatenate([np.ones(n_gb, dtype=np.float64), -np.ones(n_gb, dtype=np.float64)]),
                (np.concatenate([gb_arange, gb_arange]), np.concatenate([gb_diag_cols, np.full(n_gb, off_grem, dtype=np.int64)])),
            ),
            shape=(n_gb, tot_vars),
            dtype=np.float64,
        ).tocsc()
        extra_blocks.append(g_bound_sp)
        extra_rhs.extend([0.0] * n_gb)

        if dom_pairs:
            n_dom = len(dom_pairs)
            d_arange = np.arange(n_dom, dtype=np.int64)
            q1_arr = np.array([off_psi_q + q1 for q1, _ in dom_pairs], dtype=np.int64)
            q2_arr = np.array([off_psi_q + q2 for _, q2 in dom_pairs], dtype=np.int64)
            dom_sp = coo_matrix(
                (
                    np.concatenate([np.ones(n_dom, dtype=np.float64), -np.ones(n_dom, dtype=np.float64)]),
                    (np.concatenate([d_arange, d_arange]), np.concatenate([q1_arr, q2_arr])),
                ),
                shape=(n_dom, tot_vars),
                dtype=np.float64,
            ).tocsc()
            extra_blocks.append(dom_sp)
            extra_rhs.extend([0.0] * n_dom)

        if polar_cuts:
            pr_list: List[int] = []
            pc_list: List[int] = []
            pv_list: List[float] = []
            for idx_p, (pi_v, u_list_p, eta_v, kap) in enumerate(polar_cuts):
                nz_pi = np.flatnonzero(np.abs(pi_v) > 1e-15)
                for q_i in nz_pi:
                    pr_list.append(idx_p)
                    pc_list.append(off_psi_q + int(q_i))
                    pv_list.append(float(pi_v[int(q_i)]))
                for u_gid, eta_val in zip(u_list_p, eta_v):
                    if eta_val > 1e-12 and u_gid in u_pos_map:
                        pr_list.append(idx_p)
                        pc_list.append(off_psi_u + u_pos_map[u_gid])
                        pv_list.append(-float(eta_val))
                if abs(kap) > 1e-15:
                    pr_list.append(idx_p)
                    pc_list.append(off_grem)
                    pv_list.append(-float(kap))
            p_sp = coo_matrix(
                (np.asarray(pv_list, dtype=np.float64), (np.asarray(pr_list, dtype=np.int64), np.asarray(pc_list, dtype=np.int64))),
                shape=(len(polar_cuts), tot_vars),
                dtype=np.float64,
            ).tocsc()
            extra_blocks.append(p_sp)
            extra_rhs.extend([0.0] * len(polar_cuts))

        A_full = bmat([[blk] for blk in extra_blocks], format="csc")
        b_full = np.concatenate([b_base, np.asarray(extra_rhs, dtype=np.float64)]) if extra_rhs else b_base

        rem_t = max(0.5, min(4.0, time_limit - (time.perf_counter() - t_solve0)))
        ub_rel_gap = min(mip_gap_tol, 1e-8)
        eff_ub_nl = DEFAULT_UB_MILP_NODE_LIMIT if ub_milp_node_limit is None else int(ub_milp_node_limit)
        ub_milp_nl = eff_node_limit if exact_zero_gap else min(eff_node_limit, eff_ub_nl)
        res_ub = milp(
            c=c_ext,
            integrality=int_ext,
            bounds=Bounds(lb_ext, ub_ext),
            constraints=LinearConstraint(A_full, -np.inf, b_full),
            options=_milp_opts(ub_rel_gap, nl=ub_milp_nl, tl=rem_t, presolve=True),
        )
        if res_ub.x is None:
            # Extract finite dual bound even when UB-MILP hits limit without a primal solution!
            dual_bnd = getattr(res_ub, "mip_dual_bound", None)
            if dual_bnd is not None and np.isfinite(float(dual_bnd)):
                return -float(dual_bnd), None
            return np.inf, None

        dual_bnd = getattr(res_ub, "mip_dual_bound", None)
        if dual_bnd is not None and np.isfinite(float(dual_bnd)):
            val_ub = max(-float(res_ub.fun), -float(dual_bnd))
        else:
            val_ub = -float(res_ub.fun)
            ugap = float(getattr(res_ub, "mip_gap", 0.0) or 0.0)
            if np.isfinite(ugap) and ugap > 0.0:
                val_ub = val_ub + abs(float(res_ub.fun)) * ugap + 1e-6
            elif int(getattr(res_ub, "status", 0)) == 0 and ub_rel_gap > 0.0:
                val_ub = val_ub + abs(float(res_ub.fun)) * ub_rel_gap + 1e-6
        idx_y = m + len(cur_cols) + n_dem
        y_ub = np.rint(res_ub.x[idx_y : idx_y + n_dem]).astype(np.int64)
        return val_ub, y_ub

    feas_root, _, ub_root, _ = _solve_node_cg((), (), max_cg_iters=int(max_root_cg_iters) if use_pure_det_nl else 80)
    if not feas_root:
        return PRISMBitsetPricer(
            work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], None, eff_eps, cone_cut_records=work_pricer.cone_cut_records
        )

    incumbent_lb, incumbent_sol, incumbent_cols = _solve_restricted_milp_and_reprice()
    global_ub = ub_root
    ub_source = "root_lagrangian_dual"
    stop_status = "optimal" if (global_ub - incumbent_lb <= opt_abs_tol) else ("node_limit" if use_pure_det_nl else "time_limit")

    visited_y_keys: Set[bytes] = set()
    outer_cap = max(int(max_bcg_outer_iters), 100) if exact_zero_gap else int(max_bcg_outer_iters)
    while (global_ub - incumbent_lb > opt_abs_tol) and (
        (bcg_outer_iters < outer_cap) if use_pure_det_nl else (time.perf_counter() - t_solve0 < time_limit)
    ):
        bcg_outer_iters += 1
        cand_ub, y_ub = _solve_optimistic_upper_bound_milp()
        if cand_ub < global_ub:
            global_ub = cand_ub
            ub_source = "highs_mip_dual_bound"
        if global_ub <= incumbent_lb + opt_abs_tol:
            global_ub = max(incumbent_lb, global_ub)
            stop_status = "optimal"
            break
        if y_ub is None:
            # Strict timeout soundness (Appendix A.5): NEVER clamp global_ub down when UB-MILP returns no primal y_ub!
            stop_status = "ub_milp_limit" if use_pure_det_nl else "ub_milp_time_limit"
            break

        y_key = np.packbits(y_ub.astype(np.uint8)).tobytes()
        f0 = tuple(int(i) for i in np.flatnonzero(y_ub == 0))
        f1 = tuple(int(i) for i in np.flatnonzero(y_ub == 1))
        cols_before = len(col_pool)
        cuts_before = len(polar_cuts)
        u_before = len(act_u_indices)
        feas_y, rmlp_y, _, _ = _solve_node_cg(f0, f1, max_cg_iters=int(max_node_cg_iters) if use_pure_det_nl else 40)

        inc_invalid = (len(act_u_indices) > u_before) and _incumbent_violates_singletons(incumbent_sol, incumbent_cols)
        if inc_invalid or len(col_pool) > cols_before or (feas_y and rmlp_y > incumbent_lb + 1e-11):
            new_lb, new_sol, new_cols = _solve_restricted_milp_and_reprice()
            if (not _incumbent_violates_singletons(new_sol, new_cols)) and (inc_invalid or new_lb > incumbent_lb + 1e-11):
                incumbent_lb = new_lb
                incumbent_sol = new_sol
                incumbent_cols = new_cols

        if (y_key in visited_y_keys) and (len(col_pool) == cols_before) and (len(polar_cuts) == cuts_before):
            stop_status = "fixed_point_stall"
            break
        visited_y_keys.add(y_key)
    else:
        stop_status = "optimal" if (global_ub - incumbent_lb <= opt_abs_tol) else ("node_limit" if use_pure_det_nl else "time_limit")

    # Final full-catalog singleton feasibility verification before certifying LB
    if _incumbent_violates_singletons(incumbent_sol, incumbent_cols):
        incumbent_lb, incumbent_sol, incumbent_cols = _solve_restricted_milp_and_reprice()
        if _incumbent_violates_singletons(incumbent_sol, incumbent_cols):
            # Conservative fallback to strictly feasible all-zero solution if budget expired mid-separation
            incumbent_lb = 0.0
            incumbent_sol = np.zeros(m, dtype=np.float64)
            incumbent_cols = []

    max_sing_viol = _max_singleton_violation(incumbent_sol, incumbent_cols)
    incumbent_verified_feasible = bool(max_sing_viol <= 1e-8)

    k_inc = len(incumbent_cols)
    w_star = np.maximum(incumbent_sol[:m], 0.0)
    gamma_star = (
        np.maximum(incumbent_sol[m : m + k_inc], 0.0) if k_inc > 0 and len(incumbent_sol) >= m + k_inc else np.empty(0)
    )
    act_cnt = int(np.sum(gamma_star > 1e-9))
    max_ord = max((len(incumbent_cols[j]) for j in range(k_inc) if gamma_star[j] > 1e-9), default=1)
    cert_rel_gap = max(0.0, global_ub - incumbent_lb) / max(abs(incumbent_lb), 1e-9)

    if stats_out is not None:
        stats_out.update(
            {
                "mode": mode,
                "regime_used": "bcg_polar",
                "m_cuts": int(m),
                "added_sepcuts": int(added_sepcuts),
                "n_dem": int(n_dem),
                "n_uniq_queries": int(n_uniq),
                "total_columns": int(len(col_pool)),
                "active_columns": act_cnt,
                "max_active_order": int(max_ord),
                "cg_pricing_calls": int(cg_calls),
                "bb_nodes": int(bcg_outer_iters),
                "polar_cuts": int(len(polar_cuts)),
                "objective": float(incumbent_lb),
                "global_upper_bound": float(global_ub),
                "ub_source": ub_source,
                "certified_gap": float(cert_rel_gap),
                "max_singleton_violation": float(max_sing_viol),
                "incumbent_verified_feasible": incumbent_verified_feasible,
                "n_singletons_checked": int(U_sing_all.shape[0]),
                "stop_status": stop_status,
                "enum_sec": float(enum_sec),
                "total_sec": float(time.perf_counter() - t0),
            }
        )

    return PRISMBitsetPricer(
        work_pricer.fact_to_id,
        work_pricer.masks,
        w_star,
        incumbent_cols,
        gamma_star,
        eff_eps,
        cone_cut_records=work_pricer.cone_cut_records,
    )


# =============================================================================
# 3B. Quality-Certified SBMS-ME (Plan A), SBMS-Posiform (Plan B), & UB_Lat Oracle
#     (Theorems 4.5, 5.2, 6.1, 6.2, and 6.5)
# =============================================================================


def _extract_milp_gap_and_status(res, obj_val: float) -> Tuple[float, str]:
    """Soundly extract `(mip_gap, stop_status)` from a SciPy HiGHS `milp` result.
    Never fabricates `mip_gap == 0.0` when `status != 0` and `mip_dual_bound` is missing/non-finite.
    """
    status = int(getattr(res, "status", -1))
    dual_b = getattr(res, "mip_dual_bound", None)
    if dual_b is not None and np.isfinite(float(dual_b)):
        ub_obj = -float(dual_b)
        gap = max(0.0, (ub_obj - obj_val) / max(abs(obj_val), 1e-9))
    elif status == 0:
        gap = 0.0
    else:
        gap = 1.0
    stop_st = "optimal" if status == 0 else "node_or_time_limit"
    return float(gap), stop_st


def _dedup_canonical_signatures(
    W_dem: np.ndarray,
    Z_dem: np.ndarray,
    omegas: np.ndarray,
    per_q_eps: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate calibration signatures into a 100% canonical deterministic order
    (independent of raw query_ids arrival order, shortcut materialization, or query padding -> PID == 0.00%).
    Returns `(uniq_words, uniq_Z, uniq_w, uniq_eps, sample_to_u)`.
    """
    n_dem = W_dem.shape[0]
    sig_map: Dict[Tuple[int, ...], Dict[str, object]] = {}
    sample_keys: List[Tuple[int, ...]] = []
    for i in range(n_dem):
        key = tuple(int(x) for x in W_dem[i].tolist())
        sample_keys.append(key)
        rec = sig_map.get(key)
        if rec is None:
            sig_map[key] = {
                "w_row": W_dem[i],
                "z_row": Z_dem[i],
                "omega": float(omegas[i]),
                "eps": float(per_q_eps[i]),
            }
        else:
            rec["omega"] = float(rec["omega"]) + float(omegas[i])
            rec["eps"] = min(float(rec["eps"]), float(per_q_eps[i]))

    sorted_keys = sorted(sig_map.keys())
    key_to_u = {k: u for u, k in enumerate(sorted_keys)}
    uniq_words = np.vstack([sig_map[k]["w_row"] for k in sorted_keys])
    uniq_Z = np.vstack([sig_map[k]["z_row"] for k in sorted_keys])
    uniq_w = np.asarray([float(sig_map[k]["omega"]) for k in sorted_keys], dtype=np.float64)
    uniq_eps = np.asarray([float(sig_map[k]["eps"]) for k in sorted_keys], dtype=np.float64)
    for u, k in enumerate(sorted_keys):
        if all(x == 0 for x in k):
            uniq_eps[u] = 0.0
    sample_to_u = np.asarray([key_to_u[k] for k in sample_keys], dtype=np.int32)
    return uniq_words, uniq_Z, uniq_w, uniq_eps, sample_to_u


def build_submodular_base_dictionary(
    base_pricer: PRISMBitsetPricer,
    Z_unique: np.ndarray,
    unique_weights: np.ndarray,
    kg: Optional[HornKG] = None,
    max_groups: int = 96,
) -> List[Tuple[Tuple[int, ...], int]]:
    """Construct a canonical, closure-invariant dictionary of capped-modular submodular features:
        phi_d(z) = min(b_d, sum_{c in Lambda_d} z_c),   1 <= b_d < |Lambda_d|.
    Deduplicates identical BCBS cut columns prior to group construction so sampling multiplicity
    never distorts cap counts, and isolates canonical singleton-EDB cut groups.
    Depends solely on (M_m, canonically sorted Z_unique, unique_weights, C), guaranteeing PID == 0.00%.
    """
    U, m = Z_unique.shape
    if m < 2 or U == 0:
        return []

    Z_bool = Z_unique > 0.5
    active_raw = [int(c) for c in np.nonzero(np.any(Z_bool, axis=0))[0].tolist()]
    if len(active_raw) < 2:
        return []

    # 0. Exact cut-column deduplication (pre-grouped by Z_unique[:, c] for O(|C|) speed on 300k+ KGs)
    z_col_groups: Dict[bytes, List[int]] = {}
    for c in active_raw:
        z_col_groups.setdefault(Z_bool[:, c].tobytes(), []).append(c)

    masks = base_pricer.masks
    rep_cols: List[int] = []
    for grp_cs in z_col_groups.values():
        if len(grp_cs) == 1:
            rep_cols.append(grp_cs[0])
            continue
        kept_in_grp: List[int] = []
        kept_vecs: List[np.ndarray] = []
        for c in grp_cs:
            col_vec = (masks[:, c >> 6] >> np.uint64(c & 63)) & np.uint64(1)
            if not any(np.array_equal(col_vec, kv) for kv in kept_vecs):
                kept_in_grp.append(c)
                kept_vecs.append(col_vec)
        rep_cols.extend(kept_in_grp)
    rep_cols.sort()
    if len(rep_cols) < 2:
        return []

    # Canonical singleton-fact cuts (hits exactly 1 fact in C, e.g. M_cut(e) = {C \ {e}} for EDB e)
    singleton_cut_set: Set[int] = set()
    for c in rep_cols:
        cnt_f = int(np.count_nonzero((masks[:, c >> 6] >> np.uint64(c & 63)) & np.uint64(1)))
        if cnt_f == 1:
            singleton_cut_set.add(c)

    cand_groups: Dict[Tuple[int, ...], float] = {}

    # 1. Global deduplicated group & global singleton-EDB diminishing-returns group
    cand_groups[tuple(rep_cols)] = 1e9
    if len(singleton_cut_set) >= 2:
        cand_groups[tuple(sorted(singleton_cut_set))] = 9e8

    # 2. Unique query signature supports (deduplicated & singleton-EDB projected)
    for u in range(U):
        supp = tuple(c for c in rep_cols if Z_bool[u, c])
        if len(supp) >= 2:
            cand_groups[supp] = cand_groups.get(supp, 0.0) + float(unique_weights[u])
        if singleton_cut_set:
            supp_s = tuple(c for c in supp if c in singleton_cut_set)
            if len(supp_s) >= 2:
                cand_groups[supp_s] = cand_groups.get(supp_s, 0.0) + 1.1 * float(unique_weights[u])

    # 3. Pairwise intersections of deduplicated query supports (shared substitute clusters)
    top_u = sorted(range(U), key=lambda u: (-round(float(unique_weights[u]), 10), u))[:40]
    supp_sets = [set(c for c in rep_cols if Z_bool[u, c]) for u in top_u]
    for a in range(len(top_u)):
        if len(supp_sets[a]) < 2:
            continue
        for b in range(a + 1, len(top_u)):
            inter = supp_sets[a] & supp_sets[b]
            if len(inter) >= 2:
                key = tuple(sorted(inter))
                cand_groups[key] = cand_groups.get(key, 0.0) + 0.5 * min(
                    float(unique_weights[top_u[a]]), float(unique_weights[top_u[b]])
                )

    # 4. Pairwise unions of small deduplicated query supports (critical for 2- and 3-element substitutes)
    small_u = [u for u in top_u if 1 <= len([c for c in rep_cols if Z_bool[u, c]]) <= 6][:24]
    small_sets = [set(c for c in rep_cols if Z_bool[u, c]) for u in small_u]
    for a in range(len(small_u)):
        for b in range(a + 1, len(small_u)):
            uni = small_sets[a] | small_sets[b]
            if 2 <= len(uni) <= 12:
                key = tuple(sorted(uni))
                cand_groups[key] = cand_groups.get(key, 0.0) + 0.25 * (
                    float(unique_weights[small_u[a]]) + float(unique_weights[small_u[b]])
                )
            if singleton_cut_set:
                uni_s = uni & singleton_cut_set
                if 2 <= len(uni_s) <= 12:
                    key_s = tuple(sorted(uni_s))
                    cand_groups[key_s] = cand_groups.get(key_s, 0.0) + 0.30 * (
                        float(unique_weights[small_u[a]]) + float(unique_weights[small_u[b]])
                    )

    # 5. Pairwise asymmetric differences S_a \ S_b (isolating EDB-only groups from derived-target cuts)
    diff_lim = min(len(top_u), 24)
    for a in range(diff_lim):
        sa = supp_sets[a]
        if len(sa) < 3:
            continue
        for b in range(diff_lim):
            if a == b:
                continue
            sb = supp_sets[b]
            if not (sa & sb):
                continue
            diff = sa - sb
            if 2 <= len(diff) <= 12:
                key = tuple(sorted(diff))
                cand_groups[key] = cand_groups.get(key, 0.0) + 0.20 * min(
                    float(unique_weights[top_u[a]]), float(unique_weights[top_u[b]])
                )

    ranked_groups = sorted(cand_groups.items(), key=lambda kv: (-round(kv[1], 8), len(kv[0]), kv[0]))[:max_groups]

    features: List[Tuple[Tuple[int, ...], int]] = []
    seen_feat: Set[Tuple[Tuple[int, ...], int]] = set()
    max_pop = int(np.max(np.sum(Z_bool[:, rep_cols], axis=1))) if U > 0 else 1

    for grp, score in ranked_groups:
        g_len = len(grp)
        if g_len < 2:
            continue
        if score >= 1e8:
            caps = [1]
            if g_len >= 3 and 2 <= max_pop:
                caps.append(2)
            if g_len >= 4 and 3 <= max_pop:
                caps.append(3)
            b_val = 4
            while b_val < min(g_len, max_pop + 1):
                if b_val not in caps:
                    caps.append(b_val)
                b_val *= 2
            if 1 < g_len - 1 and (g_len - 1) <= max_pop and (g_len - 1) not in caps:
                caps.append(g_len - 1)
        elif g_len <= 5:
            caps = list(range(1, g_len))
        else:
            caps = sorted({1, 2, 3, max(1, g_len // 2), g_len - 1})

        for b_cap in caps:
            if 1 <= b_cap < g_len:
                ft = (grp, int(b_cap))
                if ft not in seen_feat:
                    seen_feat.add(ft)
                    features.append(ft)

    return features


def eval_submodular_features(Z: np.ndarray, features: Sequence[Tuple[Tuple[int, ...], int]]) -> np.ndarray:
    """Evaluate capped-modular dictionary matrix Phi (N, D): Phi[i, d] = min(b_d, sum_{c in Lambda_d} Z[i, c])."""
    N = Z.shape[0]
    D = len(features)
    if D == 0 or N == 0:
        return np.zeros((N, D), dtype=np.float64)
    cols = []
    for grp, b_cap in features:
        cnt = np.sum(Z[:, list(grp)], axis=1)
        cols.append(np.minimum(float(b_cap), cnt))
    return np.column_stack(cols)


def eval_functional_surrogate(
    price_fn: Callable[[Sequence[int]], float],
    demand_samples: Sequence[BuyerDemandSample],
    revenue_weight: float = 0.58,
) -> float:
    """Evaluate the common parameterization-free unregularized functional objective (Theorem 6.2(2)):
        J_T(P) = sum_i omega_i * [ alpha * P(Q_i) + (1 - alpha) * v_i ] * I[P(Q_i) <= v_i + 1e-6].
    """
    tot_w = sum(float(s.weight) for s in demand_samples)
    if tot_w <= 0.0:
        return 0.0
    total = 0.0
    for s in demand_samples:
        w = float(s.weight) / tot_w
        v = float(s.valuation)
        p = max(0.0, float(price_fn(s.query_ids)))
        if p <= v + 1e-6:
            total += w * (revenue_weight * min(p, v) + (1.0 - revenue_weight) * v)
    return float(total)


def _canonicalize_samples_for_sbms(
    kg: Optional[HornKG],
    demand_samples: Sequence[BuyerDemandSample],
    aggregate_bins: bool,
    bin_width: float,
    objective_mode: str,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
) -> List[BuyerDemandSample]:
    """Closure-canonicalize and optionally bin demand samples so calibration is 100% invariant
    to query-closure padding Q -> Cl_R(Q) and shortcut materialization G -> G' (PID == 0.00%).
    """
    if cq_results is not None:
        if len(cq_results) != len(demand_samples):
            raise ValueError(f"cq_results length ({len(cq_results)}) != demand_samples length ({len(demand_samples)})")
        return [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in demand_samples
        ]

    if kg is not None:
        cl_cache: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        canon_raw: List[BuyerDemandSample] = []
        for s in demand_samples:
            q_raw = tuple(sorted(set(int(x) for x in s.query_ids)))
            q_cl = cl_cache.get(q_raw)
            if q_cl is None:
                q_cl = tuple(sorted(kg.forward_closure_ids(q_raw))) if q_raw else ()
                cl_cache[q_raw] = q_cl
            canon_raw.append(BuyerDemandSample(q_cl, float(s.valuation), float(s.weight)))
    else:
        canon_raw = [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in demand_samples
        ]

    if aggregate_bins and objective_mode == "surrogate":
        return aggregate_demand_samples(canon_raw, bin_width=bin_width)
    return canon_raw


def _build_y_mono_matrix(sample_to_u: np.ndarray, vals: np.ndarray) -> Optional[csc_matrix]:
    """Build exact lossless buyer-monotone dominance rows `y_{i_a} - y_{i_{a+1}} <= 0`
    for samples sharing identical signature `u` sorted by valuation `v_i`.
    """
    n_dem = len(vals)
    u_to_samples: Dict[int, List[int]] = {}
    for idx_i in range(n_dem):
        u_to_samples.setdefault(int(sample_to_u[idx_i]), []).append(idx_i)
    pairs: List[Tuple[int, int]] = []
    for u_k in sorted(u_to_samples.keys()):
        idxs = u_to_samples[u_k]
        if len(idxs) >= 2:
            idxs_sorted = sorted(idxs, key=lambda idx_j: (float(vals[idx_j]), idx_j))
            for k_m in range(len(idxs_sorted) - 1):
                pairs.append((idxs_sorted[k_m], idxs_sorted[k_m + 1]))
    if not pairs:
        return None
    ny = len(pairs)
    ry = np.arange(ny, dtype=np.int32)
    ylo = np.asarray([p[0] for p in pairs], dtype=np.int32)
    yhi = np.asarray([p[1] for p in pairs], dtype=np.int32)
    return csc_matrix(
        (np.concatenate([np.ones(ny), -np.ones(ny)]), (np.concatenate([ry, ry]), np.concatenate([ylo, yhi]))),
        shape=(ny, n_dem),
    )


def _order_diagnostics(kg, index, samples, oc_stats, is_cq):
    """Ordered non-inclusions among observed bundle closures.

    For the separate test including bottom, check the final refined index for
    nonempty closures mapped to zero. Never add pairs to the observed counts.

    Reuse the counts found during refinement. For a large workload without
    refinement, leave the diagnostic absent instead of implying zero errors.
    """
    info = dict(spurious_order_before=None, spurious_order_after=None,
                spurious_pairs_before=None, spurious_pairs_after=None,
                non_inclusion_pairs=None, nonempty_zero_signatures=None,
                embeds_with_empty=None)
    if kg is None or is_cq:
        return info
    queries = list(dict.fromkeys(s.query_ids for s in samples))
    if oc_stats is not None:
        closures = {frozenset(kg.forward_closure_ids(q)) for q in queries}
        denom = sum(not x <= y for x in closures for y in closures)
        before, after = oc_stats["initial_spurious"], oc_stats["remaining_spurious"]
    elif len(queries) <= 400:
        counts = measure_order_embedding_deficit(kg, index, queries)
        before = after = counts["spurious_order_pairs"]
        denom = counts["non_inclusion_pairs"]
    else:
        return info
    zero_count = len({frozenset(kg.forward_closure_ids(q)) for q in queries
                      if q and not np.any(index.hit_words_ids(q))})
    return dict(nonempty_zero_signatures=zero_count,
                embeds_with_empty=bool(after == 0 and zero_count == 0),
                spurious_order_before=before / max(denom, 1),
                spurious_order_after=after / max(denom, 1),
                spurious_pairs_before=before, spurious_pairs_after=after,
                non_inclusion_pairs=denom)


def learn_sbms_me(
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    kg: Optional[HornKG] = None,
    eps_arb: float = 0.0,
    revenue_weight: float = 0.58,
    anchor_reg: float = 1e-4,
    tv_reg: float = 1e-4,
    splitter_rate: float = 0.15,
    enable_submodular_base: bool = True,
    enable_sepcut: bool = True,
    enable_ordercut: bool = True,
    ordercut_budget: int = 128,
    enable_edb_prior: bool = True,
    enable_deductive_guard: bool = True,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    objective_mode: str = "surrogate",  # "surrogate" (target-ceiling MILP) or "mae" (bounded residual LP, with supplied penalties)
    exact_zero_gap: bool = False,
    deterministic_work_budget: bool = True,
    enforce_time_limit: bool = False,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    time_limit: float = 15.0,
    aggregate_bins: bool = True,
    bin_width: float = 0.05,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
) -> PRISMBitsetPricer:
    """Flagship Plan A Calibration Engine (`SBMS-ME`, Theorem 6.1):
    Calibrates Capped-Modular Submodular Base + Hasse-Isotonic Monotone Envelope with:
      - Cone-Localized `OrderCut` refinement (Theorem 5.2),
      - Exact unique-signature factored MILP + lossless buyer-monotone dominance `y_{i_a} <= y_{i_{a+1}}`,
      - Exact lossless Theorem 6.1(3) weight box bounds `w_c <= v_max`, `beta_d <= v_max / min(b_d, 1)` & valid `M_i^SBMS`,
      - Convex Jump-TV regularization and descending Jump-Set early-exit compilation into native C99 `PRISMBitsetPricer`,
      - Compare the two fitted objectives when refinement adds cuts and the primary solve is capped.
    """
    t0 = time.perf_counter()
    eff_eps = max(0.0, float(eps_arb))
    rho_split = float(np.clip(splitter_rate, 0.0, 1.0))

    if not demand_samples or base_pricer.num_samples == 0:
        return PRISMBitsetPricer(
            base_pricer.fact_to_id,
            base_pricer.masks,
            np.zeros(base_pricer.num_samples, dtype=np.float64),
            syn_cap=eff_eps,
            cone_cut_records=base_pricer.cone_cut_records,
            synergy_mode="maxitive",
        )

    raw_samples = list(demand_samples)
    agg_samples = _canonicalize_samples_for_sbms(
        kg, raw_samples, aggregate_bins=aggregate_bins, bin_width=bin_width,
        objective_mode=objective_mode, cq_results=cq_results,
    )

    work_pricer = base_pricer
    added_sepcuts = 0
    added_ordercuts = 0
    if enable_sepcut and kg is not None:
        m0 = work_pricer.num_samples
        work_pricer = augment_canonical_separating_cuts(kg, work_pricer, agg_samples)
        added_sepcuts = work_pricer.num_samples - m0

    sepcut_pricer = work_pricer
    oc_stats = None
    if enable_ordercut and kg is not None and cq_results is None:
        work_pricer, oc_stats = augment_order_preserving_cuts(
            kg, sepcut_pricer, agg_samples, max_added_cuts=ordercut_budget
        )
        added_ordercuts = int(oc_stats["added_order_cuts"])
    order_info = {}
    if stats_out is not None:
        order_info = _order_diagnostics(kg, work_pricer, agg_samples, oc_stats, cq_results is not None)

    n_dem = len(agg_samples)
    vals_raw = np.asarray([float(s.valuation) for s in agg_samples], dtype=np.float64)
    w_raw = np.asarray([float(s.weight) for s in agg_samples], dtype=np.float64)
    omegas_raw = w_raw / max(float(np.sum(w_raw)), 1e-12)

    if enable_deductive_guard and kg is not None and eff_eps > 1e-12:
        per_q_eps_raw = compute_deductive_synergy_caps(kg, agg_samples, eff_eps, cq_results=cq_results)
    else:
        per_q_eps_raw = np.full(n_dem, eff_eps, dtype=np.float64)

    mip_gap_tol = 0.0 if exact_zero_gap else DEFAULT_MIP_REL_GAP
    eff_nl = max(int(node_limit), 50000) if exact_zero_gap else int(node_limit)
    use_pure_det_nl = bool(deterministic_work_budget) and (n_dem <= 320) and (not bool(enforce_time_limit))

    def _milp_opts(presolve: bool = True) -> dict:
        if use_pure_det_nl:
            opts: dict = {"node_limit": eff_nl, "mip_rel_gap": mip_gap_tol}
        elif deterministic_work_budget:
            opts = {"node_limit": eff_nl, "time_limit": float(time_limit), "mip_rel_gap": mip_gap_tol}
        else:
            opts = {"time_limit": float(time_limit), "mip_rel_gap": mip_gap_tol}
        if not presolve:
            opts["presolve"] = False
        return opts

    def _solve_me_on_pricer(p_cur: PRISMBitsetPricer) -> Dict[str, object]:
        m_cur = p_cur.num_samples
        if cq_results is not None:
            Z_raw = np.vstack([p_cur.cq_hit_vector(cq_r) for cq_r in cq_results])
            W_raw = np.vstack([p_cur.cq_hit_words(cq_r) for cq_r in cq_results])
        else:
            Z_raw = np.vstack([p_cur.hit_vector_ids(s.query_ids) for s in agg_samples])
            W_raw = np.vstack([p_cur.hit_words_ids(s.query_ids) for s in agg_samples])

        # Canonical row ordering (guarantees bit-exact HiGHS input under G -> G' and Q -> Cl_R(Q) -> PID == 0.00%)
        row_order = sorted(
            range(n_dem),
            key=lambda i: (tuple(int(x) for x in W_raw[i].tolist()), round(float(vals_raw[i]), 12), round(float(omegas_raw[i]), 12), float(per_q_eps_raw[i])),
        )
        Z_dem = Z_raw[row_order]
        W_dem = W_raw[row_order]
        vals = vals_raw[row_order]
        omegas = omegas_raw[row_order]
        per_q_eps = per_q_eps_raw[row_order]

        uniq_words, uniq_Z, uniq_w, uniq_eps, sample_to_u = _dedup_canonical_signatures(
            W_dem, Z_dem, omegas, per_q_eps
        )
        U = uniq_words.shape[0]
        sig_leq, hasse_edges = compute_poset_and_hasse_from_words(uniq_words)

        sub_features = (
            build_submodular_base_dictionary(p_cur, uniq_Z, uniq_w, kg=kg)
            if enable_submodular_base
            else []
        )
        R = len(sub_features)
        d_base = m_cur + R
        Phi_uniq = eval_submodular_features(uniq_Z, sub_features)
        B_uniq_sp = csc_matrix(np.hstack([uniq_Z, Phi_uniq]) if R > 0 else uniq_Z)
        E_syn_sp = csc_matrix(
            (np.ones(n_dem, dtype=np.float64), (np.arange(n_dem), sample_to_u)),
            shape=(n_dem, U),
        )

        # EDB base anchoring over B_{w, beta} (linear in [w, beta])
        B_edb_sp: Optional[csc_matrix] = None
        edb_cap = 0.0
        if enable_edb_prior and kg is not None and objective_mode == "surrogate":
            Z_edb_anchor, edb_cap = compute_edb_anchor_constraints(
                kg, p_cur, raw_samples, Z_dem > 0.5, edb_quantile=edb_quantile, strict_edb_only=strict_edb_only
            )
            if Z_edb_anchor is not None and Z_edb_anchor.shape[0] > 0:
                Phi_edb = eval_submodular_features(Z_edb_anchor.astype(np.float64), sub_features)
                B_edb_sp = csc_matrix(
                    np.hstack([Z_edb_anchor.astype(np.float64), Phi_edb]) if R > 0 else Z_edb_anchor.astype(np.float64)
                )

        v_max = float(np.max(vals)) if n_dem > 0 else 0.0
        # Exact lossless Theorem 6.1(3) box bounds: w_c <= v_max, beta_d <= v_max / min(b_d, 1)
        w_ub = max(v_max, 0.0)
        beta_ub = (
            np.asarray([w_ub / min(float(ft[1]), 1.0) for ft in sub_features], dtype=np.float64)
            if R > 0
            else np.empty(0, dtype=np.float64)
        )

        if objective_mode == "mae":
            Phi_dem = eval_submodular_features(Z_dem, sub_features)
            B_dem_sp = csc_matrix(np.hstack([Z_dem, Phi_dem]) if R > 0 else Z_dem)
            idx_s = d_base
            idx_d = idx_s + U
            idx_e = idx_d + U
            total_vars = idx_e + n_dem

            c = np.zeros(total_vars, dtype=np.float64)
            c[:d_base] = anchor_reg
            c[idx_d : idx_d + U] = tv_reg
            c[idx_e : idx_e + n_dem] = omegas

            mae_ub = max(v_max, 1.0) * 4.0
            lb = np.zeros(total_vars, dtype=np.float64)
            ub = np.full(total_vars, mae_ub, dtype=np.float64)
            ub[idx_s : idx_s + U] = uniq_eps
            ub[idx_d : idx_d + U] = eff_eps
            ub[idx_e : idx_e + n_dem] = max(v_max, 1.0) * 10.0

            I_n = diags(np.ones(n_dem, dtype=np.float64), format="csc")
            Z_n_U = csc_matrix((n_dem, U), dtype=np.float64)
            rows = [
                [B_dem_sp, E_syn_sp, Z_n_U, -I_n],
                [-B_dem_sp, -E_syn_sp, Z_n_U, -I_n],
            ]
            b_parts = [vals, -vals]
            if hasse_edges:
                n_he = len(hasse_edges)
                r_idx = np.arange(n_he)
                p_arr = np.asarray([e[0] for e in hasse_edges], dtype=np.int32)
                q_arr = np.asarray([e[1] for e in hasse_edges], dtype=np.int32)
                H_mono = csc_matrix(
                    (np.concatenate([np.ones(n_he), -np.ones(n_he)]), (np.concatenate([r_idx, r_idx]), np.concatenate([p_arr, q_arr]))),
                    shape=(n_he, U),
                )
                H_tv_d = csc_matrix((-np.ones(n_he), (r_idx, q_arr)), shape=(n_he, U))
                rows.append([csc_matrix((n_he, d_base)), H_mono, csc_matrix((n_he, U)), csc_matrix((n_he, n_dem))])
                b_parts.append(np.zeros(n_he, dtype=np.float64))
                rows.append([csc_matrix((n_he, d_base)), -H_mono, H_tv_d, csc_matrix((n_he, n_dem))])
                b_parts.append(np.zeros(n_he, dtype=np.float64))
            has_pred = {q for _, q in hasse_edges}
            min_nodes = [u for u in range(U) if u not in has_pred]
            if min_nodes:
                n_mn = len(min_nodes)
                rm = np.arange(n_mn)
                mn_arr = np.asarray(min_nodes, dtype=np.int32)
                M_s = csc_matrix((np.ones(n_mn), (rm, mn_arr)), shape=(n_mn, U))
                rows.append([csc_matrix((n_mn, d_base)), M_s, -M_s, csc_matrix((n_mn, n_dem))])
                b_parts.append(np.zeros(n_mn, dtype=np.float64))

            A_ub = bmat(rows, format="csc")
            b_ub = np.concatenate(b_parts)
            res = milp(
                c=c,
                integrality=np.zeros(total_vars, dtype=np.int8),
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"time_limit": float(time_limit), "presolve": True},
            )
            x = res.x if res.x is not None else np.zeros(total_vars)
            w_sol = np.maximum(x[:m_cur], 0.0)
            beta_sol = np.maximum(x[m_cur:d_base], 0.0) if R > 0 else np.empty(0, dtype=np.float64)
            s_sol = np.clip(x[idx_s : idx_s + U], 0.0, uniq_eps)
            obj_val = float(res.fun) if res.x is not None else float("inf")
            mip_gap = 0.0
            stop_status = "optimal" if (res.x is not None and int(getattr(res, "status", 0)) == 0) else "lp_limit"
        else:
            # Target-Ceiling Surrogate MILP (100% exact unique-signature factored formulation, Thm 6.1(3)):
            # Variables: [w (m_cur), beta (R), b (U), s (U), delta (U), r (n_dem), y (n_dem)]
            idx_b = d_base
            idx_s = idx_b + U
            idx_d = idx_s + U
            idx_r = idx_d + U
            idx_y = idx_r + n_dem
            total_vars = idx_y + n_dem

            c = np.zeros(total_vars, dtype=np.float64)
            c[:d_base] = anchor_reg
            c[idx_d : idx_d + U] = tv_reg
            c[idx_r : idx_r + n_dem] = -revenue_weight * omegas
            c[idx_y : idx_y + n_dem] = -(1.0 - revenue_weight) * omegas * vals

            theta_ub = np.concatenate([np.full(m_cur, w_ub, dtype=np.float64), beta_ub]) if R > 0 else np.full(m_cur, w_ub, dtype=np.float64)
            b_var_ub = np.asarray(B_uniq_sp @ theta_ub, dtype=np.float64).ravel()
            M_u_sbms = b_var_ub + uniq_eps
            per_q_M = np.maximum(0.0, M_u_sbms[sample_to_u] - vals)

            lb = np.zeros(total_vars, dtype=np.float64)
            ub = np.zeros(total_vars, dtype=np.float64)
            ub[:d_base] = theta_ub
            ub[idx_b : idx_b + U] = b_var_ub
            ub[idx_s : idx_s + U] = uniq_eps
            ub[idx_d : idx_d + U] = eff_eps
            ub[idx_r : idx_r + n_dem] = vals
            ub[idx_y : idx_y + n_dem] = 1.0

            I_U = diags(np.ones(U, dtype=np.float64), format="csc")
            I_n = diags(np.ones(n_dem, dtype=np.float64), format="csc")
            D_M = diags(per_q_M, format="csc")
            D_neg_v = diags(-vals, format="csc")
            Z_U_U = csc_matrix((U, U), dtype=np.float64)
            Z_U_n = csc_matrix((U, n_dem), dtype=np.float64)
            Z_n_B = csc_matrix((n_dem, d_base), dtype=np.float64)
            Z_n_U = csc_matrix((n_dem, U), dtype=np.float64)
            Z_n_n = csc_matrix((n_dem, n_dem), dtype=np.float64)

            rows = [
                # Exact base equality: B_uniq * theta - b == 0
                [B_uniq_sp, -I_U, Z_U_U, Z_U_U, Z_U_n, Z_U_n],
                # IR: b_{u(i)} + s_{u(i)} + M_i y_i <= v_i + M_i
                [Z_n_B, E_syn_sp, E_syn_sp, Z_n_U, Z_n_n, D_M],
                # Rev: -b_{u(i)} - (1 - rho)*s_{u(i)} + r_i <= 0
                [Z_n_B, -E_syn_sp, -(1.0 - rho_split) * E_syn_sp, Z_n_U, I_n, Z_n_n],
                # Cap: r_i - v_i y_i <= 0
                [Z_n_B, Z_n_U, Z_n_U, Z_n_U, I_n, D_neg_v],
            ]
            lb_parts = [np.zeros(U), np.full(n_dem, -np.inf), np.full(n_dem, -np.inf), np.full(n_dem, -np.inf)]
            ub_parts = [np.zeros(U), vals + per_q_M, np.zeros(n_dem), np.zeros(n_dem)]

            Y_mono = _build_y_mono_matrix(sample_to_u, vals)
            if Y_mono is not None:
                ny = Y_mono.shape[0]
                rows.append([csc_matrix((ny, d_base)), csc_matrix((ny, U)), csc_matrix((ny, U)), csc_matrix((ny, U)), csc_matrix((ny, n_dem)), Y_mono])
                lb_parts.append(np.full(ny, -np.inf))
                ub_parts.append(np.zeros(ny))

            if hasse_edges:
                n_he = len(hasse_edges)
                r_idx = np.arange(n_he)
                p_arr = np.asarray([e[0] for e in hasse_edges], dtype=np.int32)
                q_arr = np.asarray([e[1] for e in hasse_edges], dtype=np.int32)
                H_mono = csc_matrix(
                    (np.concatenate([np.ones(n_he), -np.ones(n_he)]), (np.concatenate([r_idx, r_idx]), np.concatenate([p_arr, q_arr]))),
                    shape=(n_he, U),
                )
                H_tv_d = csc_matrix((-np.ones(n_he), (r_idx, q_arr)), shape=(n_he, U))
                rows.append([csc_matrix((n_he, d_base)), csc_matrix((n_he, U)), H_mono, csc_matrix((n_he, U)), csc_matrix((n_he, n_dem)), csc_matrix((n_he, n_dem))])
                lb_parts.append(np.full(n_he, -np.inf))
                ub_parts.append(np.zeros(n_he))
                rows.append([csc_matrix((n_he, d_base)), csc_matrix((n_he, U)), -H_mono, H_tv_d, csc_matrix((n_he, n_dem)), csc_matrix((n_he, n_dem))])
                lb_parts.append(np.full(n_he, -np.inf))
                ub_parts.append(np.zeros(n_he))

            has_pred = {q for _, q in hasse_edges}
            min_nodes = [u for u in range(U) if u not in has_pred]
            if min_nodes:
                n_mn = len(min_nodes)
                rm = np.arange(n_mn)
                mn_arr = np.asarray(min_nodes, dtype=np.int32)
                M_s = csc_matrix((np.ones(n_mn), (rm, mn_arr)), shape=(n_mn, U))
                rows.append([csc_matrix((n_mn, d_base)), csc_matrix((n_mn, U)), M_s, -M_s, csc_matrix((n_mn, n_dem)), csc_matrix((n_mn, n_dem))])
                lb_parts.append(np.full(n_mn, -np.inf))
                ub_parts.append(np.zeros(n_mn))

            if B_edb_sp is not None and B_edb_sp.shape[0] > 0:
                n_edb = B_edb_sp.shape[0]
                rows.append([B_edb_sp, csc_matrix((n_edb, U)), csc_matrix((n_edb, U)), csc_matrix((n_edb, U)), csc_matrix((n_edb, n_dem)), csc_matrix((n_edb, n_dem))])
                lb_parts.append(np.full(n_edb, -np.inf))
                ub_parts.append(np.full(n_edb, edb_cap, dtype=np.float64))

            A_con = bmat(rows, format="csc")
            lb_con = np.concatenate(lb_parts)
            ub_con = np.concatenate(ub_parts)
            integrality = np.zeros(total_vars, dtype=np.int8)
            integrality[idx_y : idx_y + n_dem] = 1

            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_con, lb_con, ub_con),
                options=_milp_opts(presolve=True),
            )
            if res.x is None:
                res = milp(
                    c=c,
                    integrality=integrality,
                    bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_con, lb_con, ub_con),
                    options=_milp_opts(presolve=False),
                )
            if res.x is None:
                x = np.zeros(total_vars)
                obj_val = -np.inf
                mip_gap = 1.0
                stop_status = "infeasible_or_failed"
            else:
                x = res.x
                obj_val = -float(res.fun)
                mip_gap, stop_status = _extract_milp_gap_and_status(res, obj_val)

            w_sol = np.maximum(x[:m_cur], 0.0)
            beta_sol = np.maximum(x[m_cur:d_base], 0.0) if R > 0 else np.empty(0, dtype=np.float64)
            s_sol = np.clip(x[idx_s : idx_s + U], 0.0, uniq_eps)

        # Extract minimal Jump-Set J_ME sorted strictly descending by s_u (canonical tie-break, Thm 6.1(2))
        strict_leq = sig_leq.copy()
        np.fill_diagonal(strict_leq, False)
        jump_items: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
        for u in range(U):
            sv = float(s_sol[u])
            if sv <= 1e-10:
                continue
            preds = np.nonzero(strict_leq[:, u])[0]
            max_pred = float(np.max(s_sol[preds])) if len(preds) > 0 else 0.0
            if sv > max_pred + 1e-10:
                jump_items.append((sv, tuple(int(v) for v in uniq_words[u].tolist()), uniq_words[u]))
        jump_items.sort(key=lambda it: (-round(it[0], 12), it[1]))

        if jump_items:
            jm_masks = np.vstack([it[2] for it in jump_items]).astype(np.uint64, copy=False)
            jm_vals = np.asarray([it[0] for it in jump_items], dtype=np.float64)
        else:
            jm_masks = np.zeros((0, p_cur.num_words), dtype=np.uint64)
            jm_vals = np.empty(0, dtype=np.float64)

        return {
            "w_sol": w_sol,
            "beta_sol": beta_sol,
            "sub_features": sub_features,
            "jm_masks": jm_masks,
            "jm_vals": jm_vals,
            "obj_val": float(obj_val),
            "mip_gap": float(mip_gap),
            "stop_status": stop_status,
            "U": U,
            "n_hasse": len(hasse_edges),
            "R": R,
        }

    sol = _solve_me_on_pricer(work_pricer)
    incumbent_source = "primary"

    # Each index has its own dictionary and TV graph. Compare the fitted values,
    # then report the source. This is not a guarantee on the unpenalized score.
    if enable_ordercut and added_ordercuts > 0 and objective_mode == "surrogate" and sol["stop_status"] != "optimal":
        sol_sep = _solve_me_on_pricer(sepcut_pricer)
        if sol_sep["stop_status"] != "infeasible_or_failed" and float(sol_sep["obj_val"]) > float(sol["obj_val"]) + 1e-9:
            w_lift = np.zeros(work_pricer.num_samples, dtype=np.float64)
            w_lift[: sepcut_pricer.num_samples] = sol_sep["w_sol"]
            jm_sep = sol_sep["jm_masks"]
            if len(sol_sep["jm_vals"]) > 0:
                jm_lift = np.zeros((len(sol_sep["jm_vals"]), work_pricer.num_words), dtype=np.uint64)
                jm_lift[:, : sepcut_pricer.num_words] = jm_sep
            else:
                jm_lift = np.zeros((0, work_pricer.num_words), dtype=np.uint64)
            sol = {
                **sol_sep,
                "w_sol": w_lift,
                "jm_masks": jm_lift,
            }
            incumbent_source = "sepcut_fallback_beats_capped_oc"

    w_final: np.ndarray = sol["w_sol"]  # type: ignore
    beta_final: np.ndarray = sol["beta_sol"]  # type: ignore
    sub_feats_final: List[Tuple[Tuple[int, ...], int]] = sol["sub_features"]  # type: ignore
    jm_masks_final: np.ndarray = sol["jm_masks"]  # type: ignore
    jm_vals_final: np.ndarray = sol["jm_vals"]  # type: ignore

    pricer = PRISMBitsetPricer(
        work_pricer.fact_to_id,
        work_pricer.masks,
        w_final,
        conjunctions=None,
        gamma=jm_vals_final if len(jm_vals_final) > 0 else None,
        syn_cap=eff_eps,
        cone_cut_records=work_pricer.cone_cut_records,
        sub_features=sub_feats_final if len(sub_feats_final) > 0 else None,
        sub_betas=beta_final if len(sub_feats_final) > 0 else None,
        synergy_mode="maxitive",
        virt_masks_override=jm_masks_final if len(jm_vals_final) > 0 else None,
    )

    n_sub_act = int(np.sum(beta_final > 1e-11)) if len(beta_final) > 0 else 0
    n_jumps = int(len(jm_vals_final))
    if stats_out is not None:
        stats_out.update(
            {
                "mode": "sbms_me" if enable_ordercut else "sbms_me_no_oc",
                "regime_used": "hasse_me",
                "m_final": int(work_pricer.num_samples),
                "m_cuts": int(work_pricer.num_samples),
                "added_sepcuts": int(added_sepcuts),
                "added_ordercuts": int(added_ordercuts),
                "num_unique_sigs": int(sol["U"]),
                "num_hasse_edges": int(sol["n_hasse"]),
                "num_sub_features_cand": int(sol["R"]),
                "num_sub_features_act": n_sub_act,
                "num_jump_patterns": n_jumps,
                "active_columns": n_jumps,
                "objective": float(sol["obj_val"]),
                "mip_gap": float(sol["mip_gap"]),
                "certified_gap": float(sol["mip_gap"]),
                **order_info,
                "incumbent_source": incumbent_source,
                "stop_status": str(sol["stop_status"]),
                "total_sec": float(time.perf_counter() - t0),
            }
        )
    return pricer


def learn_sbms_posiform(
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    kg: Optional[HornKG] = None,
    eps_arb: float = 0.0,
    revenue_weight: float = 0.58,
    anchor_reg: float = 1e-4,
    splitter_rate: float = 0.15,
    enable_submodular_base: bool = True,
    enable_sepcut: bool = True,
    enable_ordercut: bool = False,
    ordercut_budget: int = 128,
    enable_edb_prior: bool = True,
    enable_deductive_guard: bool = True,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    objective_mode: str = "surrogate",  # "surrogate" (target-ceiling MILP) or "mae" (bounded residual LP, with supplied penalties)
    lcm_max_closed: int = 2500,
    exact_zero_gap: bool = False,
    deterministic_work_budget: bool = True,
    enforce_time_limit: bool = False,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    time_limit: float = 15.0,
    max_bcg_outer_iters: int = DEFAULT_MAX_BCG_OUTER_ITERS,
    aggregate_bins: bool = True,
    bin_width: float = 0.05,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
) -> PRISMBitsetPricer:
    """Ablation Calibration Engine (`SBMS-Posiform`):
    Capped-Modular Submodular Base + Capped-Sum Posiform Synergy calibrated via exact FCA Galois Quotient
    (`LCM`, Regime I) and restricted-column search (Regime II), returning a native C99 `PRISMBitsetPricer`.
    """
    t0 = time.perf_counter()
    eff_eps = max(0.0, float(eps_arb))
    rho_split = float(np.clip(splitter_rate, 0.0, 1.0))

    if not demand_samples or base_pricer.num_samples == 0:
        return PRISMBitsetPricer(
            base_pricer.fact_to_id,
            base_pricer.masks,
            np.zeros(base_pricer.num_samples, dtype=np.float64),
            syn_cap=eff_eps,
            cone_cut_records=base_pricer.cone_cut_records,
            synergy_mode="sum",
        )

    raw_samples = list(demand_samples)
    agg_samples = _canonicalize_samples_for_sbms(
        kg, raw_samples, aggregate_bins=aggregate_bins, bin_width=bin_width,
        objective_mode=objective_mode, cq_results=cq_results,
    )

    work_pricer = base_pricer
    added_sepcuts = 0
    added_ordercuts = 0
    if enable_sepcut and kg is not None:
        m0 = work_pricer.num_samples
        work_pricer = augment_canonical_separating_cuts(kg, work_pricer, agg_samples)
        added_sepcuts = work_pricer.num_samples - m0

    sepcut_pricer = work_pricer
    oc_stats = None
    if enable_ordercut and kg is not None and cq_results is None:
        work_pricer, oc_stats = augment_order_preserving_cuts(
            kg, sepcut_pricer, agg_samples, max_added_cuts=ordercut_budget
        )
        added_ordercuts = int(oc_stats["added_order_cuts"])
    order_info = {}
    if stats_out is not None:
        order_info = _order_diagnostics(kg, work_pricer, agg_samples, oc_stats, cq_results is not None)

    t_solve0 = time.perf_counter()
    m = work_pricer.num_samples
    n_dem = len(agg_samples)
    vals_raw = np.asarray([float(s.valuation) for s in agg_samples], dtype=np.float64)
    w_raw = np.asarray([float(s.weight) for s in agg_samples], dtype=np.float64)
    omegas_raw = w_raw / max(float(np.sum(w_raw)), 1e-12)

    if cq_results is not None:
        Z_raw = np.vstack([work_pricer.cq_hit_vector(cq_r) for cq_r in cq_results])
        W_raw = np.vstack([work_pricer.cq_hit_words(cq_r) for cq_r in cq_results])
    else:
        Z_raw = np.vstack([work_pricer.hit_vector_ids(s.query_ids) for s in agg_samples])
        W_raw = np.vstack([work_pricer.hit_words_ids(s.query_ids) for s in agg_samples])

    if enable_deductive_guard and kg is not None and eff_eps > 1e-12:
        per_q_eps_raw = compute_deductive_synergy_caps(kg, agg_samples, eff_eps, cq_results=cq_results)
    else:
        per_q_eps_raw = np.full(n_dem, eff_eps, dtype=np.float64)

    row_order = sorted(
        range(n_dem),
        key=lambda i: (tuple(int(x) for x in W_raw[i].tolist()), round(float(vals_raw[i]), 12), round(float(omegas_raw[i]), 12), float(per_q_eps_raw[i])),
    )
    Z_dem = Z_raw[row_order]
    Z_dem_bool = Z_dem > 0.5
    W_dem = W_raw[row_order]
    vals = vals_raw[row_order]
    omegas = omegas_raw[row_order]
    per_q_eps = per_q_eps_raw[row_order]

    uniq_words, uniq_Z, uniq_w, uniq_eps, sample_to_u = _dedup_canonical_signatures(
        W_dem, Z_dem, omegas, per_q_eps
    )
    U = uniq_words.shape[0]
    uniq_Z_bool = uniq_Z > 0.5
    uniq_pos_mask = uniq_eps > 1e-12

    sub_features = (
        build_submodular_base_dictionary(work_pricer, uniq_Z, uniq_w, kg=kg)
        if enable_submodular_base
        else []
    )
    R = len(sub_features)
    d_base = m + R
    Phi_dem = eval_submodular_features(Z_dem, sub_features)
    Phi_uniq = eval_submodular_features(uniq_Z, sub_features)
    B_dem_sp = csc_matrix(np.hstack([Z_dem, Phi_dem]) if R > 0 else Z_dem)
    B_uniq_sp = csc_matrix(np.hstack([uniq_Z, Phi_uniq]) if R > 0 else uniq_Z)
    E_syn_sp = csc_matrix(
        (np.ones(n_dem, dtype=np.float64), (np.arange(n_dem), sample_to_u)),
        shape=(n_dem, U),
    )
    Y_mono_sp = _build_y_mono_matrix(sample_to_u, vals)

    B_edb_sp: Optional[csc_matrix] = None
    edb_cap = 0.0
    if enable_edb_prior and kg is not None and objective_mode == "surrogate":
        Z_edb_anchor, edb_cap = compute_edb_anchor_constraints(
            kg, work_pricer, raw_samples, Z_dem_bool, edb_quantile=edb_quantile, strict_edb_only=strict_edb_only
        )
        if Z_edb_anchor is not None and Z_edb_anchor.shape[0] > 0:
            Phi_edb = eval_submodular_features(Z_edb_anchor.astype(np.float64), sub_features)
            B_edb_sp = csc_matrix(
                np.hstack([Z_edb_anchor.astype(np.float64), Phi_edb]) if R > 0 else Z_edb_anchor.astype(np.float64)
            )

    U_sing_all = (
        extract_dedup_singleton_cut_matrix(work_pricer)
        if (eff_eps > 1e-12 and np.any(uniq_pos_mask))
        else np.zeros((0, m), dtype=bool)
    )

    v_max = float(np.max(vals)) if n_dem > 0 else 0.0
    w_ub = max(v_max, 0.0)
    beta_ub = (
        np.asarray([w_ub / min(float(ft[1]), 1.0) for ft in sub_features], dtype=np.float64)
        if R > 0
        else np.empty(0, dtype=np.float64)
    )
    theta_ub = np.concatenate([np.full(m, w_ub, dtype=np.float64), beta_ub]) if R > 0 else np.full(m, w_ub, dtype=np.float64)
    b_var_ub = np.asarray(B_uniq_sp @ theta_ub, dtype=np.float64).ravel()
    M_u_sbms = b_var_ub + uniq_eps
    per_q_M = np.maximum(0.0, M_u_sbms[sample_to_u] - vals)

    mip_gap_tol = 0.0 if exact_zero_gap else DEFAULT_MIP_REL_GAP
    eff_nl = max(int(node_limit), 50000) if exact_zero_gap else int(node_limit)
    use_pure_det_nl = bool(deterministic_work_budget) and (n_dem <= 320) and (not bool(enforce_time_limit))

    def _milp_opts(nl: Optional[int] = None, tl: Optional[float] = None, presolve: bool = True) -> dict:
        nl_use = eff_nl if nl is None else int(nl)
        tl_use = float(time_limit if tl is None else tl)
        if use_pure_det_nl:
            opts: dict = {"node_limit": nl_use, "mip_rel_gap": mip_gap_tol}
        elif deterministic_work_budget:
            opts = {"node_limit": nl_use, "time_limit": tl_use, "mip_rel_gap": mip_gap_tol}
        else:
            opts = {"time_limit": tl_use, "mip_rel_gap": mip_gap_tol}
        if not presolve:
            opts["presolve"] = False
        return opts

    def _build_pos_master_surrogate_factored(
        cols: Sequence[Tuple[int, ...]], U_act: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, csc_matrix, np.ndarray, np.ndarray, int]:
        k_col = len(cols)
        d_theta = d_base + k_col
        idx_b = d_theta
        idx_s = idx_b + U
        idx_r = idx_s + U
        idx_y = idx_r + n_dem
        tot_v = idx_y + n_dem

        S_uniq_sp = (
            csc_matrix(np.column_stack([np.all(uniq_Z_bool[:, col], axis=1).astype(np.float64) for col in cols]))
            if k_col > 0
            else csc_matrix((U, 0), dtype=np.float64)
        )
        c = np.zeros(tot_v, dtype=np.float64)
        c[:d_theta] = anchor_reg
        c[idx_r : idx_r + n_dem] = -revenue_weight * omegas
        c[idx_y : idx_y + n_dem] = -(1.0 - revenue_weight) * omegas * vals

        lb = np.zeros(tot_v, dtype=np.float64)
        ub = np.zeros(tot_v, dtype=np.float64)
        ub[:d_base] = theta_ub
        if k_col > 0:
            ub[d_base:d_theta] = eff_eps
        ub[idx_b : idx_b + U] = b_var_ub
        ub[idx_s : idx_s + U] = uniq_eps if k_col > 0 else np.zeros(U, dtype=np.float64)
        ub[idx_r : idx_r + n_dem] = vals
        ub[idx_y : idx_y + n_dem] = 1.0

        I_U = diags(np.ones(U, dtype=np.float64), format="csc")
        I_n = diags(np.ones(n_dem, dtype=np.float64), format="csc")
        D_M = diags(per_q_M, format="csc")
        D_neg_v = diags(-vals, format="csc")
        Z_U_B = csc_matrix((U, d_base), dtype=np.float64)
        Z_U_K = csc_matrix((U, k_col), dtype=np.float64)
        Z_U_U = csc_matrix((U, U), dtype=np.float64)
        Z_U_n = csc_matrix((U, n_dem), dtype=np.float64)
        Z_n_B = csc_matrix((n_dem, d_base), dtype=np.float64)
        Z_n_K = csc_matrix((n_dem, k_col), dtype=np.float64)
        Z_n_U = csc_matrix((n_dem, U), dtype=np.float64)
        Z_n_n = csc_matrix((n_dem, n_dem), dtype=np.float64)

        grid: List[List[csc_matrix]] = [
            [B_uniq_sp, Z_U_K, -I_U, Z_U_U, Z_U_n, Z_U_n],
            [Z_U_B, S_uniq_sp, Z_U_U, -I_U, Z_U_n, Z_U_n],
            [Z_n_B, Z_n_K, E_syn_sp, E_syn_sp, Z_n_n, D_M],
            [Z_n_B, Z_n_K, -E_syn_sp, -(1.0 - rho_split) * E_syn_sp, I_n, Z_n_n],
            [Z_n_B, Z_n_K, Z_n_U, Z_n_U, I_n, D_neg_v],
        ]
        lb_parts: List[np.ndarray] = [
            np.zeros(U),
            np.zeros(U),
            np.full(n_dem, -np.inf),
            np.full(n_dem, -np.inf),
            np.full(n_dem, -np.inf),
        ]
        ub_parts: List[np.ndarray] = [
            np.zeros(U),
            np.zeros(U),
            vals + per_q_M,
            np.zeros(n_dem),
            np.zeros(n_dem),
        ]
        if Y_mono_sp is not None:
            ny = Y_mono_sp.shape[0]
            grid.append([csc_matrix((ny, d_base)), csc_matrix((ny, k_col)), csc_matrix((ny, U)), csc_matrix((ny, U)), csc_matrix((ny, n_dem)), Y_mono_sp])
            lb_parts.append(np.full(ny, -np.inf))
            ub_parts.append(np.zeros(ny))
        n_sing = U_act.shape[0] if k_col > 0 else 0
        if n_sing > 0 and k_col > 0:
            S_sing = csc_matrix(np.column_stack([np.all(U_act[:, col], axis=1).astype(np.float64) for col in cols]))
            grid.append([csc_matrix((n_sing, d_base)), S_sing, csc_matrix((n_sing, U)), csc_matrix((n_sing, U)), csc_matrix((n_sing, n_dem)), csc_matrix((n_sing, n_dem))])
            lb_parts.append(np.full(n_sing, -np.inf))
            ub_parts.append(np.full(n_sing, eff_eps, dtype=np.float64))
        if B_edb_sp is not None and B_edb_sp.shape[0] > 0:
            n_edb = B_edb_sp.shape[0]
            grid.append([B_edb_sp, csc_matrix((n_edb, k_col)), csc_matrix((n_edb, U)), csc_matrix((n_edb, U)), csc_matrix((n_edb, n_dem)), csc_matrix((n_edb, n_dem))])
            lb_parts.append(np.full(n_edb, -np.inf))
            ub_parts.append(np.full(n_edb, edb_cap, dtype=np.float64))

        if k_col == 0:
            grid = [[r[0], r[2], r[3], r[4], r[5]] for r in grid]
        A_con = bmat(grid, format="csc")
        lb_con = np.concatenate(lb_parts)
        ub_con = np.concatenate(ub_parts)
        integ = np.zeros(tot_v, dtype=np.int8)
        integ[idx_y : idx_y + n_dem] = 1
        return c, lb, ub, integ, A_con, lb_con, ub_con, idx_y

    def _build_pos_master_surrogate_lp(
        cols: Sequence[Tuple[int, ...]], U_act: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, csc_matrix, np.ndarray]:
        k_col = len(cols)
        d_theta = d_base + k_col
        tot_v = d_theta + 2 * n_dem
        idx_r = d_theta
        idx_y = d_theta + n_dem

        S_sp = (
            csc_matrix(np.column_stack([np.all(Z_dem_bool[:, col], axis=1).astype(np.float64) for col in cols]))
            if k_col > 0
            else None
        )
        c = np.zeros(tot_v, dtype=np.float64)
        c[:d_theta] = anchor_reg
        c[idx_r : idx_r + n_dem] = -revenue_weight * omegas
        c[idx_y : idx_y + n_dem] = -(1.0 - revenue_weight) * omegas * vals

        lb = np.zeros(tot_v, dtype=np.float64)
        ub = np.zeros(tot_v, dtype=np.float64)
        ub[:d_base] = theta_ub
        if k_col > 0:
            ub[d_base:d_theta] = eff_eps
        ub[idx_r : idx_r + n_dem] = vals
        ub[idx_y : idx_y + n_dem] = 1.0

        I_n = diags(np.ones(n_dem, dtype=np.float64), format="csc")
        D_M = diags(per_q_M, format="csc")
        D_neg_v = diags(-vals, format="csc")
        Z_n_n = csc_matrix((n_dem, n_dem), dtype=np.float64)
        Z_n_B = csc_matrix((n_dem, d_base), dtype=np.float64)
        Z_n_K = csc_matrix((n_dem, k_col), dtype=np.float64) if k_col > 0 else None

        grid: List[List[Optional[csc_matrix]]] = [
            [B_dem_sp, S_sp, Z_n_n, D_M],
            [-B_dem_sp, (-(1.0 - rho_split) * S_sp) if k_col > 0 else None, I_n, Z_n_n],
            [Z_n_B, Z_n_K, I_n, D_neg_v],
            [Z_n_B, S_sp, Z_n_n, Z_n_n],
        ]
        b_parts: List[np.ndarray] = [vals + per_q_M, np.zeros(n_dem), np.zeros(n_dem), per_q_eps]
        n_sing = U_act.shape[0] if k_col > 0 else 0
        if n_sing > 0 and k_col > 0:
            S_sing = csc_matrix(np.column_stack([np.all(U_act[:, col], axis=1).astype(np.float64) for col in cols]))
            grid.append([csc_matrix((n_sing, d_base)), S_sing, csc_matrix((n_sing, n_dem)), csc_matrix((n_sing, n_dem))])
            b_parts.append(np.full(n_sing, eff_eps, dtype=np.float64))
        if B_edb_sp is not None and B_edb_sp.shape[0] > 0:
            n_edb = B_edb_sp.shape[0]
            grid.append([B_edb_sp, csc_matrix((n_edb, k_col)) if k_col > 0 else None, csc_matrix((n_edb, n_dem)), csc_matrix((n_edb, n_dem))])
            b_parts.append(np.full(n_edb, edb_cap, dtype=np.float64))
        if k_col == 0:
            grid = [[r[0], r[2], r[3]] for r in grid]
        return c, lb, ub, bmat(grid, format="csc"), np.concatenate(b_parts)

    def _build_pos_master_mae(
        cols: Sequence[Tuple[int, ...]], U_act: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, csc_matrix, np.ndarray]:
        k_col = len(cols)
        d_theta = d_base + k_col
        tot_v = d_theta + n_dem
        idx_e = d_theta

        S_sp = (
            csc_matrix(np.column_stack([np.all(Z_dem_bool[:, col], axis=1).astype(np.float64) for col in cols]))
            if k_col > 0
            else None
        )
        c = np.zeros(tot_v, dtype=np.float64)
        c[:d_theta] = anchor_reg
        c[idx_e : idx_e + n_dem] = omegas

        mae_ub = max(v_max, 1.0) * 4.0
        lb = np.zeros(tot_v, dtype=np.float64)
        ub = np.full(tot_v, mae_ub, dtype=np.float64)
        if k_col > 0:
            ub[d_base:d_theta] = eff_eps
        ub[idx_e : idx_e + n_dem] = max(v_max, 1.0) * 10.0

        I_n = diags(np.ones(n_dem, dtype=np.float64), format="csc")
        Z_n_B = csc_matrix((n_dem, d_base), dtype=np.float64)
        Z_n_n = csc_matrix((n_dem, n_dem), dtype=np.float64)

        grid: List[List[Optional[csc_matrix]]] = [
            [B_dem_sp, S_sp, -I_n],
            [-B_dem_sp, (-S_sp) if k_col > 0 else None, -I_n],
            [Z_n_B, S_sp, Z_n_n],
        ]
        b_parts: List[np.ndarray] = [vals, -vals, per_q_eps]
        n_sing = U_act.shape[0] if k_col > 0 else 0
        if n_sing > 0 and k_col > 0:
            S_sing = csc_matrix(np.column_stack([np.all(U_act[:, col], axis=1).astype(np.float64) for col in cols]))
            grid.append([csc_matrix((n_sing, d_base)), S_sing, csc_matrix((n_sing, n_dem))])
            b_parts.append(np.full(n_sing, eff_eps, dtype=np.float64))
        if k_col == 0:
            grid = [[r[0], r[2]] for r in grid]
        return c, lb, ub, bmat(grid, format="csc"), np.concatenate(b_parts)

    # Fast path: eps == 0 or zero synergy-eligible queries
    if eff_eps <= 1e-12 or m < 2 or not np.any(uniq_pos_mask):
        if objective_mode == "mae":
            c, lb, ub, A_ub, b_ub = _build_pos_master_mae([], np.zeros((0, m), dtype=bool))
            res = milp(
                c=c,
                integrality=np.zeros(len(c), dtype=np.int8),
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"time_limit": float(time_limit), "presolve": True},
            )
            x = res.x if res.x is not None else np.zeros(len(c))
            obj_val = float(res.fun) if res.x is not None else float("inf")
            mip_gap = 0.0
            stop_status = "optimal" if (res.x is not None and int(getattr(res, "status", 0)) == 0) else "lp_limit"
        else:
            c, lb, ub, integ, A_con, lb_con, ub_con, _ = _build_pos_master_surrogate_factored([], np.zeros((0, m), dtype=bool))
            res = milp(
                c=c, integrality=integ, bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_con, lb_con, ub_con), options=_milp_opts(presolve=True),
            )
            if res.x is None:
                res = milp(
                    c=c, integrality=integ, bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_con, lb_con, ub_con), options=_milp_opts(presolve=False),
                )
            if res.x is None:
                x = np.zeros(len(c))
                obj_val = 0.0
                mip_gap = 1.0
                stop_status = "infeasible_or_failed"
            else:
                x = res.x
                obj_val = -float(res.fun)
                mip_gap, stop_status = _extract_milp_gap_and_status(res, obj_val)

        w_sol = np.maximum(x[:m], 0.0)
        beta_sol = np.maximum(x[m:d_base], 0.0) if R > 0 else np.empty(0, dtype=np.float64)
        pricer = PRISMBitsetPricer(
            work_pricer.fact_to_id,
            work_pricer.masks,
            w_sol,
            conjunctions=[],
            gamma=None,
            syn_cap=eff_eps,
            cone_cut_records=work_pricer.cone_cut_records,
            sub_features=sub_features if R > 0 else None,
            sub_betas=beta_sol if R > 0 else None,
            synergy_mode="sum",
        )
        if stats_out is not None:
            stats_out.update(
                {
                    "mode": "sbms_posiform_oc" if enable_ordercut else "sbms_posiform",
                    "regime_used": "base_only_eps0",
                    "m_final": int(m),
                    "m_cuts": int(m),
                    "added_sepcuts": int(added_sepcuts),
                    "added_ordercuts": int(added_ordercuts),
                    "num_unique_sigs": int(U),
                    "num_sub_features_cand": int(R),
                    "num_sub_features_act": int(np.sum(beta_sol > 1e-11)) if R > 0 else 0,
                    "total_columns": 0,
                    "active_columns": 0,
                    "max_active_order": 1,
                    "objective": float(obj_val),
                    "mip_gap": float(mip_gap),
                    "certified_gap": float(mip_gap),
                    **order_info,
                    "stop_status": stop_status,
                    "total_sec": float(time.perf_counter() - t0),
                }
            )
        return pricer

    pos_closed = lcm_enumerate_closed_cutsets(uniq_Z_bool[uniq_pos_mask], max_closed_sets=lcm_max_closed)
    Z_zero_u = uniq_Z_bool[~uniq_pos_mask]
    cg_calls = 0

    if pos_closed is not None:
        cols = (
            [col for col in pos_closed if not np.any(np.all(Z_zero_u[:, col], axis=1))]
            if (Z_zero_u.shape[0] > 0 and len(pos_closed) > 0)
            else list(pos_closed)
        )
        regime_used = "lcm_direct"
        if len(cols) > 0 and U_sing_all.shape[0] > 0 and len(cols) <= 4096:
            S_u_all = np.column_stack([np.all(U_sing_all[:, col], axis=1) for col in cols])
            has_hit = np.any(S_u_all, axis=1)
            if np.any(has_hit):
                _, uniq_idx = np.unique(np.packbits(S_u_all[has_hit], axis=1), axis=0, return_index=True)
                dedup_all_u = list(np.flatnonzero(has_hit)[np.sort(uniq_idx)])
                act_u_indices = dedup_all_u[:128]
            else:
                dedup_all_u, act_u_indices = [], []
        else:
            dedup_all_u, act_u_indices = list(range(U_sing_all.shape[0])), []
        act_u_set = set(act_u_indices)

        x_sol = np.zeros(d_base + len(cols), dtype=np.float64)
        obj_val = 0.0
        mip_gap = 0.0
        stop_status = "optimal"

        while True:
            U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
            rem_t = max(0.5, float(time_limit) - (time.perf_counter() - t_solve0))
            if objective_mode == "mae":
                c, lb, ub, A_ub, b_ub = _build_pos_master_mae(cols, U_act)
                res = milp(
                    c=c,
                    integrality=np.zeros(len(c), dtype=np.int8),
                    bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                    options={"time_limit": rem_t, "presolve": True},
                )
                if res.x is None:
                    x_sol = np.zeros(len(c))
                    stop_status = "lp_failed"
                    break
                x_sol = res.x
                obj_val = float(res.fun)
                mip_gap = 0.0
                stop_status = "optimal" if int(getattr(res, "status", 0)) == 0 else "lp_limit"
            else:
                c, lb, ub, integ, A_con, lb_con, ub_con, _ = _build_pos_master_surrogate_factored(cols, U_act)
                res = milp(
                    c=c, integrality=integ, bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_con, lb_con, ub_con), options=_milp_opts(tl=rem_t, presolve=True),
                )
                if res.x is None:
                    res = milp(
                        c=c, integrality=integ, bounds=Bounds(lb, ub),
                        constraints=LinearConstraint(A_con, lb_con, ub_con), options=_milp_opts(tl=max(2.0, rem_t), presolve=False),
                    )
                if res.x is None:
                    x_sol = np.zeros(len(c))
                    mip_gap = 1.0
                    stop_status = "milp_failed"
                    break
                x_sol = res.x
                obj_val = -float(res.fun)
                mip_gap, stop_status = _extract_milp_gap_and_status(res, obj_val)

            if len(cols) > 0 and len(dedup_all_u) > len(act_u_indices):
                gam = x_sol[d_base : d_base + len(cols)]
                g_pos = np.flatnonzero(gam > 1e-10)
                if len(g_pos) > 0:
                    cand_rem = [u_i for u_i in dedup_all_u if u_i not in act_u_set]
                    if cand_rem:
                        u_syn = np.column_stack([np.all(U_sing_all[cand_rem][:, cols[j]], axis=1) for j in g_pos]) @ gam[g_pos]
                        viol_order = np.argsort(-u_syn)
                        viol = [cand_rem[int(kv)] for kv in viol_order if u_syn[int(kv)] > eff_eps + 1e-8]
                        if viol:
                            batch = viol[:256]
                            act_u_indices.extend(batch)
                            act_u_set.update(batch)
                            continue
            break

        final_cols = cols
        w_sol = np.maximum(x_sol[:m], 0.0)
        beta_sol = np.maximum(x_sol[m:d_base], 0.0) if R > 0 else np.empty(0, dtype=np.float64)
        gamma_sol = np.maximum(x_sol[d_base : d_base + len(cols)], 0.0) if len(cols) > 0 else np.empty(0, dtype=np.float64)
    else:
        regime_used = "polarcg"
        col_pool: List[Tuple[int, ...]] = []
        col_set: Set[Tuple[int, ...]] = set()
        act_u_indices = []
        act_u_set = set()

        def _add_cols(new_cols: Sequence[Tuple[int, ...]]) -> int:
            added = 0
            for col in new_cols:
                if len(col) >= 2 and col not in col_set:
                    col_set.add(col)
                    col_pool.append(col)
                    added += 1
            return added

        def _lazy_sing_check(gam_vec: np.ndarray, cols_ref: Sequence[Tuple[int, ...]]) -> bool:
            if len(cols_ref) == 0 or U_sing_all.shape[0] == 0:
                return False
            g_pos = np.flatnonzero(gam_vec > 1e-10)
            if len(g_pos) == 0:
                return False
            u_syn = np.column_stack([np.all(U_sing_all[:, cols_ref[j]], axis=1) for j in g_pos]) @ gam_vec[g_pos]
            viol_order = np.argsort(-u_syn)
            new_u = [int(ui) for ui in viol_order if u_syn[int(ui)] > eff_eps + 1e-8 and int(ui) not in act_u_set]
            if new_u:
                for ui in new_u[:256]:
                    act_u_set.add(ui)
                    act_u_indices.append(ui)
                return True
            return False

        if objective_mode == "mae":
            x_sol = np.zeros(d_base, dtype=np.float64)
            obj_val = 0.0
            cg_converged = False
            final_cols = []
            stop_status = "max_iters_limit"
            for _it in range(60):
                U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
                c, lb, ub, A_ub, b_ub = _build_pos_master_mae(col_pool, U_act)
                res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb, ub)), method="highs")
                if not res_lp.success or res_lp.x is None:
                    stop_status = "lp_failed"
                    break
                k_col = len(col_pool)
                if k_col > 0 and _lazy_sing_check(res_lp.x[d_base : d_base + k_col], col_pool):
                    continue
                # The next pricing call can append columns before a limit.
                # Keep this incumbent aligned with the matrix it solved.
                x_sol = res_lp.x
                obj_val = float(res_lp.fun)
                final_cols = list(col_pool)
                marg = np.asarray(res_lp.ineqlin.marginals, dtype=np.float64)
                mu_pos = np.maximum(-marg[0:n_dem], 0.0)
                mu_neg = np.maximum(-marg[n_dem : 2 * n_dem], 0.0)
                eta_cal = np.maximum(-marg[2 * n_dem : 3 * n_dem], 0.0)
                n_u_lp = len(act_u_indices) if k_col > 0 else 0
                eta_sing = np.maximum(-marg[3 * n_dem : 3 * n_dem + n_u_lp], 0.0) if n_u_lp > 0 else np.empty(0)
                pi_uniq = np.bincount(sample_to_u, weights=(mu_neg - mu_pos - eta_cal), minlength=U)
                cg_calls += 1
                rem_psp = max(0.25, min(2.0, float(time_limit) - (time.perf_counter() - t_solve0)))
                best_col, pi_ub, extra_cols = solve_galois_pricing_ip(
                    uniq_Z_bool, pi_uniq, U_act, eta_sing, anchor_reg=anchor_reg, time_limit=rem_psp, uniq_eps_mask=uniq_pos_mask
                )
                if pi_ub <= 1e-8:
                    cg_converged = True
                    stop_status = "optimal"
                    break
                if best_col is None:
                    stop_status = "pricing_unresolved"
                    break
                if _add_cols([best_col] + extra_cols) == 0:
                    stop_status = "polarcg_heuristic_converged"
                    break
                if time.perf_counter() - t_solve0 > time_limit:
                    stop_status = "node_or_time_limit"
                    break
            w_sol = np.maximum(x_sol[:m], 0.0)
            beta_sol = np.maximum(x_sol[m:d_base], 0.0) if R > 0 else np.empty(0, dtype=np.float64)
            gamma_sol = np.maximum(x_sol[d_base : d_base + len(final_cols)], 0.0) if final_cols else np.empty(0, dtype=np.float64)
            mip_gap = 0.0 if cg_converged else 1.0
        else:
            def _cg_lp(fixed_zero: Tuple[int, ...], fixed_one: Tuple[int, ...], max_iters: int) -> Tuple[bool, float, bool]:
                nonlocal cg_calls
                rmlp_val = -np.inf
                for _it in range(max_iters):
                    U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
                    c, lb, ub, A_ub, b_ub = _build_pos_master_surrogate_lp(col_pool, U_act)
                    k_col = len(col_pool)
                    idx_y = d_base + k_col + n_dem
                    if fixed_zero:
                        ub[idx_y + np.asarray(fixed_zero, dtype=np.int64)] = 0.0
                    if fixed_one:
                        lb[idx_y + np.asarray(fixed_one, dtype=np.int64)] = 1.0
                    res_lp = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb, ub)), method="highs")
                    if not res_lp.success or res_lp.x is None:
                        return False, -np.inf, False
                    rmlp_val = float(-res_lp.fun)
                    if k_col > 0 and _lazy_sing_check(res_lp.x[d_base : d_base + k_col], col_pool):
                        continue
                    marg = np.asarray(res_lp.ineqlin.marginals, dtype=np.float64)
                    mu_ir = np.maximum(-marg[0:n_dem], 0.0)
                    nu_rev = np.maximum(-marg[n_dem : 2 * n_dem], 0.0)
                    eta_cal = np.maximum(-marg[3 * n_dem : 4 * n_dem], 0.0)
                    n_u_lp = len(act_u_indices) if k_col > 0 else 0
                    eta_sing = np.maximum(-marg[4 * n_dem : 4 * n_dem + n_u_lp], 0.0) if n_u_lp > 0 else np.empty(0)
                    pi_uniq = np.bincount(sample_to_u, weights=((1.0 - rho_split) * nu_rev - mu_ir - eta_cal), minlength=U)
                    cg_calls += 1
                    rem_psp = max(0.25, min(2.0, float(time_limit) - (time.perf_counter() - t_solve0)))
                    best_col, pi_ub, extra_cols = solve_galois_pricing_ip(
                        uniq_Z_bool, pi_uniq, U_act, eta_sing, anchor_reg=anchor_reg, time_limit=rem_psp, uniq_eps_mask=uniq_pos_mask
                    )
                    if pi_ub <= 1e-8:
                        return True, rmlp_val, True
                    if best_col is None:
                        # Absence of an incumbent cannot certify the restricted LP.
                        return True, rmlp_val, False
                    if _add_cols([best_col] + extra_cols) == 0 or ((not use_pure_det_nl) and (time.perf_counter() - t_solve0 > time_limit)):
                        return True, rmlp_val, False
                return True, rmlp_val, False

            root_feas, root_ub_raw, root_converged = _cg_lp((), (), max_iters=40)
            root_ub = float(root_ub_raw) if (root_feas and root_converged and np.isfinite(root_ub_raw)) else float("inf")
            best_lb = -np.inf
            best_x = np.zeros(d_base, dtype=np.float64)
            best_cols: List[Tuple[int, ...]] = []
            milp_failed = False
            hit_limit = False
            local_converged = False

            for _outer in range(max_bcg_outer_iters):
                cur_cols = list(col_pool)
                U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
                c, lb, ub, integ, A_con, lb_con, ub_con, idx_y = _build_pos_master_surrogate_factored(cur_cols, U_act)
                rem_t = max(0.5, min(4.0, float(time_limit) - (time.perf_counter() - t_solve0)))
                res_m = milp(
                    c=c, integrality=integ, bounds=Bounds(lb, ub),
                    constraints=LinearConstraint(A_con, lb_con, ub_con),
                    options=_milp_opts(nl=min(eff_nl, 400), tl=rem_t, presolve=True),
                )
                if res_m.x is None:
                    res_m = milp(
                        c=c, integrality=integ, bounds=Bounds(lb, ub),
                        constraints=LinearConstraint(A_con, lb_con, ub_con),
                        options=_milp_opts(nl=min(eff_nl, 400), tl=max(1.5, rem_t), presolve=False),
                    )
                if res_m.x is None:
                    milp_failed = True
                    break
                if int(getattr(res_m, "status", -1)) != 0:
                    hit_limit = True
                k_col = len(cur_cols)
                if k_col > 0 and _lazy_sing_check(res_m.x[d_base : d_base + k_col], cur_cols):
                    continue
                cur_obj = float(-res_m.fun)
                if cur_obj > best_lb:
                    best_lb = cur_obj
                    best_x = res_m.x.copy()
                    best_cols = cur_cols
                if (not use_pure_det_nl) and (time.perf_counter() - t_solve0 >= time_limit):
                    hit_limit = True
                    break
                y_int = np.rint(res_m.x[idx_y : idx_y + n_dem]).astype(np.int64)
                f0 = tuple(int(i) for i in np.flatnonzero(y_int == 0))
                f1 = tuple(int(i) for i in np.flatnonzero(y_int == 1))
                c_before = len(col_pool)
                _, _, loc_conv = _cg_lp(f0, f1, max_iters=10)
                if len(col_pool) == c_before:
                    local_converged = bool(loc_conv)
                    break

            final_cols = best_cols
            obj_val = float(best_lb) if np.isfinite(best_lb) else 0.0
            w_sol = np.maximum(best_x[:m], 0.0)
            beta_sol = np.maximum(best_x[m:d_base], 0.0) if R > 0 else np.empty(0, dtype=np.float64)
            gamma_sol = (
                np.maximum(best_x[d_base : d_base + len(final_cols)], 0.0)
                if final_cols and len(best_x) >= d_base + len(final_cols)
                else np.empty(0, dtype=np.float64)
            )
            if root_converged and np.isfinite(root_ub) and np.isfinite(best_lb):
                mip_gap = max(0.0, (root_ub - best_lb) / max(abs(best_lb), 1e-9))
            else:
                mip_gap = 1.0
            if milp_failed or not np.isfinite(best_lb):
                stop_status = "milp_failed"
            elif root_converged and np.isfinite(root_ub) and mip_gap <= max(mip_gap_tol, 1e-6):
                stop_status = "optimal"
            elif hit_limit:
                stop_status = "node_or_time_limit"
            elif not root_converged:
                stop_status = "pricing_unresolved"
            elif local_converged:
                stop_status = "polarcg_heuristic_converged"
            else:
                stop_status = "max_iters_limit"

    pricer = PRISMBitsetPricer(
        work_pricer.fact_to_id,
        work_pricer.masks,
        w_sol,
        conjunctions=final_cols,
        gamma=gamma_sol if len(final_cols) > 0 else None,
        syn_cap=eff_eps,
        cone_cut_records=work_pricer.cone_cut_records,
        sub_features=sub_features if R > 0 else None,
        sub_betas=beta_sol if R > 0 else None,
        synergy_mode="sum",
    )
    act_cols = int(len(pricer.conjunctions)) if pricer._has_conjunctions else 0
    max_ord = max((len(c_t) for c_t in pricer.conjunctions), default=1) if act_cols > 0 else 1
    if stats_out is not None:
        stats_out.update(
            {
                "mode": "sbms_posiform_oc" if enable_ordercut else "sbms_posiform",
                "regime_used": regime_used,
                "m_final": int(m),
                "m_cuts": int(m),
                "added_sepcuts": int(added_sepcuts),
                "added_ordercuts": int(added_ordercuts),
                "num_unique_sigs": int(U),
                "num_sub_features_cand": int(R),
                "num_sub_features_act": int(np.sum(beta_sol > 1e-11)) if R > 0 else 0,
                "total_columns": int(len(final_cols)),
                "active_columns": act_cols,
                "max_active_order": int(max_ord),
                "cg_calls": int(cg_calls),
                "objective": float(obj_val),
                "mip_gap": float(mip_gap),
                "certified_gap": float(mip_gap),
                **order_info,
                "stop_status": stop_status,
                "total_sec": float(time.perf_counter() - t0),
            }
        )
    return pricer


def _find_violated_workload_split(
    kg: HornKG,
    target_u: int,
    closures: Sequence[FrozenSet[int]],
    p_vals: np.ndarray,
    eps: float,
    use_exact_milp: bool = True,
) -> Tuple[Optional[Tuple[int, ...]], bool]:
    """Theorem 4.3(2) Separation Oracle over workload closures X_0..X_{U-1} (Theorem 6.2(4)):
    Find subset I subseteq [U]\\{target_u} (|I| >= 2) with X_{target_u} subseteq Cl(U_{j in I} X_j)
    and sum_{j in I} p_j + eps < p_{target_u} - 1e-5.
    Returns `(violated_I_or_None, resolved_within_tolerance)`. A dual bound can resolve a limited solve.
    """
    U = len(closures)
    X_t = closures[target_u]
    p_t = float(p_vals[target_u])
    if p_t <= eps + 1e-5:
        return None, True
    budget = p_t - eps - 1e-5

    cands = [
        j for j in range(U)
        if j != target_u and closures[j] and p_vals[j] <= budget and not (X_t <= closures[j])
    ]
    if len(cands) < 2:
        return None, True

    cone_facts: Set[int] = set(X_t)
    for f in X_t:
        if kg.head_to_derivs[f]:
            gids, _, _ = kg.extract_backward_cone(f, max_depth=None, max_cone_size=None)
            cone_facts.update(gids)
    rel_cands = [j for j in cands if (closures[j] & cone_facts)]
    if len(rel_cands) < 2:
        return None, True

    all_u_facts = set().union(*(closures[j] for j in rel_cands))
    if not (X_t <= set(kg.forward_closure_ids(list(all_u_facts)))):
        return None, True

    # 1. Fast greedy forward-cover heuristic
    chosen: List[int] = []
    cur_cl: Set[int] = set()
    cost = 0.0
    rem = list(rel_cands)
    while not (X_t <= cur_cl) and rem:
        best_j = None
        best_score = float("inf")
        for j in rem:
            gain = len((closures[j] & cone_facts) - cur_cl)
            if gain == 0:
                continue
            sc = (float(p_vals[j]) + 1e-6) / gain
            if sc < best_score:
                best_score = sc
                best_j = j
        if best_j is None:
            break
        chosen.append(best_j)
        rem.remove(best_j)
        cost += float(p_vals[best_j])
        if cost >= budget:
            break
        cur_cl = set(kg.forward_closure_ids(list(cur_cl | closures[best_j])))

    if len(chosen) >= 2 and (X_t <= cur_cl) and cost < budget:
        pruned = list(chosen)
        for j in list(pruned):
            if len(pruned) <= 2:
                break
            trial = [x for x in pruned if x != j]
            if X_t <= set(kg.forward_closure_ids(list(set().union(*(closures[x] for x in trial))))):
                pruned = trial
        return tuple(sorted(pruned)), True

    # 2. Exact acyclic proof-order MILP separation over relevant cone facts (even on cyclic Horn KGs!)
    if not use_exact_milp:
        return None, False
    active_facts = sorted(cone_facts & (set(kg.forward_closure_ids(list(all_u_facts))) | all_u_facts))
    if len(active_facts) > 400 or len(rel_cands) > 150:
        return None, False

    f_to_idx = {f: idx for idx, f in enumerate(active_facts)}
    n_f = len(active_facts)
    n_c = len(rel_cands)
    rel_derivs: List[Tuple[List[int], int]] = []
    for f in active_facts:
        for d in kg.head_to_derivs[f]:
            body = kg.deriv_bodies[d]
            if f in body:
                continue
            if all(b in f_to_idx for b in body):
                rel_derivs.append(([f_to_idx[b] for b in body], f_to_idx[f]))
    n_d = len(rel_derivs)

    idx_f = n_c
    idx_d = idx_f + n_f
    idx_o = idx_d + n_d
    tot = idx_o + n_f
    c_obj = np.zeros(tot, dtype=np.float64)
    for ci, j in enumerate(rel_cands):
        c_obj[ci] = float(p_vals[j])

    lb = np.zeros(tot, dtype=np.float64)
    ub = np.ones(tot, dtype=np.float64)
    for f in X_t:
        lb[idx_f + f_to_idx[f]] = 1.0

    rows_i: List[int] = []
    cols_j: List[int] = []
    vals_a: List[float] = []
    rhs: List[float] = []
    rcnt = 0

    f_to_cands: List[List[int]] = [[] for _ in range(n_f)]
    for ci, j in enumerate(rel_cands):
        for f in closures[j]:
            if f in f_to_idx:
                f_to_cands[f_to_idx[f]].append(ci)
    f_to_din: List[List[int]] = [[] for _ in range(n_f)]
    for di, (_, hf) in enumerate(rel_derivs):
        f_to_din[hf].append(di)

    for fi in range(n_f):
        rows_i.append(rcnt); cols_j.append(idx_f + fi); vals_a.append(1.0)
        for ci in f_to_cands[fi]:
            rows_i.append(rcnt); cols_j.append(ci); vals_a.append(-1.0)
        for di in f_to_din[fi]:
            rows_i.append(rcnt); cols_j.append(idx_d + di); vals_a.append(-1.0)
        rhs.append(0.0); rcnt += 1

    step = 1.0 / (n_f + 2.0)
    for di, (body_fi, hf) in enumerate(rel_derivs):
        for bf in body_fi:
            rows_i.append(rcnt); cols_j.append(idx_d + di); vals_a.append(1.0)
            rows_i.append(rcnt); cols_j.append(idx_f + bf); vals_a.append(-1.0)
            rhs.append(0.0); rcnt += 1
            rows_i.append(rcnt); cols_j.append(idx_o + bf); vals_a.append(1.0)
            rows_i.append(rcnt); cols_j.append(idx_o + hf); vals_a.append(-1.0)
            rows_i.append(rcnt); cols_j.append(idx_d + di); vals_a.append(1.0 + step)
            rhs.append(1.0); rcnt += 1

    for ci in range(n_c):
        rows_i.append(rcnt); cols_j.append(ci); vals_a.append(-1.0)
    rhs.append(-2.0); rcnt += 1

    A = csc_matrix((vals_a, (rows_i, cols_j)), shape=(rcnt, tot))
    integ = np.zeros(tot, dtype=np.int8)
    integ[:idx_o] = 1
    res = milp(
        c=c_obj,
        integrality=integ,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, -np.inf, np.asarray(rhs)),
        options={"time_limit": 0.5, "mip_rel_gap": 0.0, "presolve": True},
    )
    if res.x is not None and float(res.fun) < budget:
        I_set = tuple(sorted(rel_cands[ci] for ci in range(n_c) if res.x[ci] > 0.5))
        if len(I_set) >= 2 and X_t <= set(kg.forward_closure_ids(list(set().union(*(closures[j] for j in I_set))))):
            return I_set, True
    status = int(getattr(res, "status", -1))
    dual_b = getattr(res, "mip_dual_bound", None)
    # An optimality tolerance can straddle the violation threshold.
    # A costly incumbent alone cannot exclude a cheaper split.
    proven_no_viol = (
        (status == 2)
        or (status in (0, 1) and dual_b is not None
            and np.isfinite(float(dual_b)) and float(dual_b) >= budget)
    )
    return None, bool(proven_no_viol)


def compute_full_lattice_certificate(
    kg: HornKG,
    demand_samples: Sequence[BuyerDemandSample],
    eps_arb: float,
    revenue_weight: float = 0.58,
    objective_mode: str = "surrogate",  # "surrogate" (UB_Lat >= OPT_Lat) or "mae" (LB_Lat <= OPT_MAE)
    max_sep_rounds: int = 12,
    time_limit_per_round: float = 5.0,
    node_limit: int = 2000,
    use_exact_sep_milp: bool = True,
) -> Dict[str, object]:
    """Numerical projection bound for the unbinned profile (Theorem 6.2).

    The historical key `certified_exact` records a tolerance test, not a proof
    of equality over real numbers. With positive budgets it requires resolved
    separation (1e-5 margin) and agreement of primal and bound within
    1e-4 * max(1, abs(bound)). A finite dual can pass at a solver limit.
    Only a finite dual from a successful or limited master can tighten the
    maximization bound. In its absence return the weighted ceiling as an
    unresolved upper bound. For MAE the bound is lower.
    """
    t0 = time.perf_counter()
    eff_eps = float(eps_arb)
    if not np.isfinite(eff_eps) or eff_eps < 0. or not 0. <= revenue_weight <= 1.:
        raise ValueError("Require a finite nonnegative cap and a revenue weight in [0,1]")
    if objective_mode not in ("surrogate", "mae"):
        raise ValueError("Expected the surrogate or mae objective")

    cl_to_u: Dict[FrozenSet[int], int] = {}
    closures: List[FrozenSet[int]] = []
    uv_weights: Dict[Tuple[int, float], float] = {}
    tot_w_raw = 0.0

    for s in demand_samples:
        cl = frozenset(kg.forward_closure_ids(s.query_ids))
        u = cl_to_u.get(cl)
        if u is None:
            u = len(closures)
            cl_to_u[cl] = u
            closures.append(cl)
        vf = float(s.valuation)
        wf = float(s.weight)
        if not np.isfinite(vf) or not np.isfinite(wf) or min(vf,wf)<0.:
            raise ValueError("Ceilings and weights must be finite and nonnegative")
        tot_w_raw += wf
        uv_weights[(u, vf)] = uv_weights.get((u, vf), 0.0) + wf

    U = len(closures)
    uv_items = sorted(uv_weights.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    n_dem = len(uv_items)
    if U == 0 or n_dem == 0:
        return {
            "ub_lat": 0.0,
            "primal_lat": 0.0,
            "certified_exact": True,
            "num_unique_closures": 0,
            "num_mono_edges": 0,
            "num_split_cuts": 0,
            "sep_rounds": 0,
            "elapsed_sec": time.perf_counter() - t0,
        }

    sample_to_u = np.asarray([kv[0][0] for kv in uv_items], dtype=np.int32)
    vals = np.asarray([kv[0][1] for kv in uv_items], dtype=np.float64)
    w_arr = np.asarray([kv[1] for kv in uv_items], dtype=np.float64)
    if not np.isfinite(tot_w_raw) or tot_w_raw <= 0.:
        raise ValueError("The training profile needs finite positive total mass")
    omegas = w_arr / tot_w_raw
    v_max = float(np.max(vals))

    Y_mono_sp = _build_y_mono_matrix(sample_to_u, vals)

    # 1. Exact Hasse inclusion edges X_a subset X_b
    strict_incl = np.zeros((U, U), dtype=bool)
    for a in range(U):
        Xa = closures[a]
        for b in range(U):
            if a != b and Xa < closures[b]:
                strict_incl[a, b] = True
    si_int = strict_incl.astype(np.int32)
    hasse_mat = strict_incl & ((si_int @ si_int) == 0)
    h_src, h_dst = np.nonzero(hasse_mat)
    mono_edges = [(int(a), int(b)) for a, b in zip(h_src.tolist(), h_dst.tolist())]

    # 2. Initial valid 2-way split constraints (fast for U <= 120)
    split_cuts: Set[Tuple[int, Tuple[int, ...]]] = set()
    if U <= 120:
        for a in range(U):
            if not closures[a]:
                continue
            for b in range(a + 1, U):
                if not closures[b]:
                    continue
                if strict_incl[a, b] or strict_incl[b, a]:
                    continue
                cl_ab = frozenset(kg.forward_closure_ids(list(closures[a] | closures[b])))
                for u in range(U):
                    if u != a and u != b and closures[u] and (closures[u] <= cl_ab):
                        if not (closures[u] <= closures[a]) and not (closures[u] <= closures[b]):
                            split_cuts.add((u, (a, b)))

    # 3. Direct multi-premise rule splits covered by singleton workload closures
    fact_to_cheapest_u: Dict[int, List[int]] = {}
    for u, X in enumerate(closures):
        if len(X) == 1:
            f = next(iter(X))
            fact_to_cheapest_u.setdefault(f, []).append(u)
    for u, X in enumerate(closures):
        for f in X:
            for d in kg.head_to_derivs[f][:4]:
                body = kg.expand_visible_body(kg.deriv_bodies[d])
                if len(body) >= 2 and all(b in fact_to_cheapest_u for b in body):
                    I_set = tuple(sorted({fact_to_cheapest_u[b][0] for b in body if fact_to_cheapest_u[b][0] != u}))
                    if len(I_set) >= 2:
                        cl_I = frozenset(kg.forward_closure_ids(list(set().union(*(closures[j] for j in I_set)))))
                        if X <= cl_I:
                            split_cuts.add((u, I_set))

    E_sp = csc_matrix((np.ones(n_dem), (np.arange(n_dem), sample_to_u)), shape=(n_dem, U))

    certified_exact = False
    best_ub = float("inf") if objective_mode == "surrogate" else 0.0
    best_lb_if_exact = 0.0
    p_last = np.zeros(U, dtype=np.float64)
    rounds_used = 0

    for rd in range(max_sep_rounds):
        rounds_used = rd + 1
        cut_list = sorted(split_cuts)
        p_rows_i: List[int] = []
        p_cols_j: List[int] = []
        p_vals_a: List[float] = []
        p_rhs: List[float] = []
        rc = 0
        for a, b in mono_edges:
            p_rows_i.extend([rc, rc])
            p_cols_j.extend([a, b])
            p_vals_a.extend([1.0, -1.0])
            p_rhs.append(0.0)
            rc += 1
        for u, I_set in cut_list:
            p_rows_i.append(rc); p_cols_j.append(u); p_vals_a.append(1.0)
            for j in I_set:
                p_rows_i.append(rc); p_cols_j.append(j); p_vals_a.append(-1.0)
            p_rhs.append(eff_eps)
            rc += 1
        A_p = csc_matrix((p_vals_a, (p_rows_i, p_cols_j)), shape=(rc, U))
        b_p = np.asarray(p_rhs, dtype=np.float64)

        if objective_mode == "mae":
            I_n = diags(np.ones(n_dem), format="csc")
            c = np.concatenate([np.zeros(U), omegas])
            lb = np.zeros(U + n_dem)
            ub = np.concatenate([np.full(U, v_max), np.full(n_dem, max(v_max, 1.0) * 2.0)])
            for u, X in enumerate(closures):
                if not X:
                    ub[u] = 0.0
            A_ub = bmat([[E_sp, -I_n], [-E_sp, -I_n], [A_p, csc_matrix((rc, n_dem))]], format="csc")
            b_ub = np.concatenate([vals, -vals, b_p])
            res = milp(
                c=c,
                integrality=np.zeros(U + n_dem, dtype=np.int8),
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"time_limit": float(time_limit_per_round), "presolve": True},
            )
            if res.x is None or int(getattr(res, "status", -1)) != 0:
                # Non-optimal primal LP iterate is an upper bound (NOT a valid lower bound LB_Lat <= OPT_MAE);
                # break without updating `best_ub` or `certified_exact`.
                break
            p_last = np.maximum(res.x[:U], 0.0)
            best_ub = max(best_ub, float(res.fun))
            best_lb_if_exact = float(res.fun)
            round_bound_valid = True
        else:
            c = np.concatenate([np.zeros(U), -revenue_weight * omegas, -(1.0 - revenue_weight) * omegas * vals])
            lb = np.zeros(U + 2 * n_dem)
            ub = np.concatenate([np.full(U, v_max), vals, np.ones(n_dem)])
            for u, X in enumerate(closures):
                if not X:
                    ub[u] = 0.0
            I_n = diags(np.ones(n_dem), format="csc")
            tight_M = np.maximum(0.0, v_max - vals)
            D_M = diags(tight_M, format="csc")
            D_neg_v = diags(-vals, format="csc")
            blk_rows = [
                [E_sp, csc_matrix((n_dem, n_dem)), D_M],
                [-E_sp, I_n, csc_matrix((n_dem, n_dem))],
                [csc_matrix((n_dem, U)), I_n, D_neg_v],
                [A_p, csc_matrix((rc, n_dem)), csc_matrix((rc, n_dem))],
            ]
            rhs_parts = [vals + tight_M, np.zeros(n_dem), np.zeros(n_dem), b_p]
            if Y_mono_sp is not None:
                ny = Y_mono_sp.shape[0]
                blk_rows.append([csc_matrix((ny, U)), csc_matrix((ny, n_dem)), Y_mono_sp])
                rhs_parts.append(np.zeros(ny))
            A_ub = bmat(blk_rows, format="csc")
            b_ub = np.concatenate(rhs_parts)
            integ = np.zeros(U + 2 * n_dem, dtype=np.int8)
            integ[U + n_dem :] = 1
            res = milp(
                c=c,
                integrality=integ,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"time_limit": float(time_limit_per_round), "mip_rel_gap": DEFAULT_MIP_REL_GAP, "presolve": True, "node_limit": int(node_limit)},
            )
            res_status = int(getattr(res, "status", -1))
            dual_raw = getattr(res, "mip_dual_bound", None)
            if res_status not in (0, 1):
                break
            has_finite_dual = dual_raw is not None and np.isfinite(float(dual_raw))
            if has_finite_dual:
                best_ub = min(best_ub, -float(dual_raw))
            if res.x is None:
                break
            p_last = np.maximum(res.x[:U], 0.0)
            best_lb_if_exact = -float(res.fun)
            # A primal value plus a nominal gap is not a dual upper bound.
            round_bound_valid = bool(has_finite_dual)

        new_cuts = 0
        all_sep_exact = True
        for u in range(U):
            viol, sep_exact = _find_violated_workload_split(
                kg, u, closures, p_last, eff_eps, use_exact_milp=use_exact_sep_milp
            )
            if not sep_exact:
                all_sep_exact = False
            if viol is not None:
                if (u, viol) in split_cuts:
                    # A previously imposed split still fails the numerical
                    # check. No new row is available, and separation is open.
                    all_sep_exact = False
                else:
                    split_cuts.add((u, viol))
                    new_cuts += 1
        if new_cuts == 0:
            certified_exact = bool(all_sep_exact and round_bound_valid)
            break

    is_exact = bool(
        certified_exact
        and np.isfinite(best_ub)
        and (abs(best_ub - best_lb_if_exact) <= 1e-4 * max(1.0, abs(best_ub)))
    )
    if objective_mode == "surrogate" and not np.isfinite(best_ub):
        best_ub = float(omegas @ vals)
        is_exact = False
    return {
        "ub_lat": float(best_ub),
        "primal_lat": float(best_lb_if_exact),
        "certified_exact": is_exact,
        "num_unique_closures": U,
        "num_mono_edges": len(mono_edges),
        "num_split_cuts": len(split_cuts),
        "sep_rounds": rounds_used,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


# =============================================================================
# 4. Component-Decomposed Full-Catalog Calibration & Market Evaluator
# =============================================================================


def calibrate_sparse_by_component(
    sparse_pricer: SparseCutListPricer,
    demand_samples: Sequence[BuyerDemandSample],
    eps_arb: float = 0.0,
    mode: str = "prism_full",
    revenue_weight: float = 0.58,
    anchor_reg: float = 1e-4,
    splitter_rate: float = 0.0,
    edb_quantile: float = 0.85,
    base_unit_floor: Optional[float] = None,
    deterministic_work_budget: bool = True,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    time_limit: float = 10.0,
) -> Tuple[SparseCutListPricer, dict]:
    """Connected-component block-approximation calibration for full-catalog
    `SparseCutListPricer` (`m >> 10^4`).

    Union-Find partitions the cuts hit by active calibration queries into connected
    components and calibrates each component independently over its queried facts
    with a local cap `eps_c = eps_arb` (`enable_edb_prior=False`). Because unqueried
    catalog singletons and cross-component constraints are omitted from per-block
    subproblems, this block approximation can yield different prices from global
    `Master-infty` calibration. At query time, `SparseCutListPricer` caps the total
    synergy across all components at `eps_arb` via a single global outer `min(eps_arb, ·)`,
    preserving universal A1--A4_eps split security (`Leak(Q) <= eps_arb`). Unqueried
    singleton coverage cuts receive an Empirical-Bayes base weight floor so 100% of
    catalog facts carry positive price.
    """
    t0 = time.perf_counter()
    m_tot = sparse_pricer.num_samples
    n_s = len(demand_samples)
    if n_s == 0 or m_tot == 0:
        return sparse_pricer, {"num_components": 0, "solve_sec": 0.0}

    unit_vals = [float(s.valuation) / max(len(s.query_ids), 1) for s in demand_samples if len(s.query_ids) >= 1]
    eb_floor = float(np.quantile(unit_vals, 0.25)) if base_unit_floor is None and unit_vals else float(base_unit_floor or 0.5)

    sample_cuts = [sparse_pricer.hit_cuts_ids(s.query_ids) for s in demand_samples]
    active_sample_idx = [i for i, c in enumerate(sample_cuts) if len(c) > 0]
    if not active_sample_idx:
        w_init = np.full(m_tot, eb_floor, dtype=np.float64)
        return SparseCutListPricer(sparse_pricer.fact_to_id, sparse_pricer.indptr, sparse_pricer.indices, w_init), {
            "num_components": 0,
            "solve_sec": float(time.perf_counter() - t0),
        }

    parent: Dict[int, int] = {}

    def find(x: int) -> int:
        r = x
        while parent[r] != r:
            r = parent[r]
        while x != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    for idx_i in active_sample_idx:
        cuts = sample_cuts[idx_i]
        for c in cuts:
            ci = int(c)
            if ci not in parent:
                parent[ci] = ci
        c0 = find(int(cuts[0]))
        for c in cuts[1:]:
            rc = find(int(c))
            if rc != c0:
                parent[rc] = c0

    comp_samples: Dict[int, List[int]] = {}
    comp_cuts_set: Dict[int, Set[int]] = {}
    for c_id in parent:
        rc = find(c_id)
        comp_cuts_set.setdefault(rc, set()).add(c_id)
    for idx_i in active_sample_idx:
        rc = find(int(sample_cuts[idx_i][0]))
        comp_samples.setdefault(rc, []).append(idx_i)

    # Initialize unqueried cuts with minimal Empirical-Bayes unit anchor scaled by inverse per-fact cut multiplicity
    cut_hit_deg = np.bincount(sparse_pricer.indices, minlength=m_tot).astype(np.float64)
    w_global = np.where(cut_hit_deg > 0, eb_floor / np.maximum(cut_hit_deg, 1.0), 0.0)
    conj_by_anchor: Dict[int, List[Tuple[Tuple[int, ...], float]]] = {}
    max_comp_cuts = 0

    for rc, s_indices in comp_samples.items():
        c_sorted = sorted(comp_cuts_set[rc])
        m_loc = len(c_sorted)
        if m_loc > max_comp_cuts:
            max_comp_cuts = m_loc
        cut_loc_map = {g_c: l_c for l_c, g_c in enumerate(c_sorted)}

        fact_list = sorted({int(fid) for si in s_indices for fid in demand_samples[si].query_ids})
        f_loc_map = {gf: lf for lf, gf in enumerate(fact_list)}
        n_words_loc = (m_loc + 63) // 64
        masks_loc = np.zeros((len(fact_list), n_words_loc), dtype=np.uint64)
        for lf, gf in enumerate(fact_list):
            for g_c in sparse_pricer.indices[sparse_pricer.indptr[gf] : sparse_pricer.indptr[gf + 1]]:
                l_c = cut_loc_map.get(int(g_c))
                if l_c is not None:
                    masks_loc[lf, l_c >> 6] |= np.uint64(1) << np.uint64(l_c & 63)

        dummy_f2id = {("f", "r", str(lf)): lf for lf in range(len(fact_list))}
        loc_base = PRISMBitsetPricer(dummy_f2id, masks_loc, np.ones(m_loc, dtype=np.float64))
        loc_dem = [
            BuyerDemandSample(
                tuple(f_loc_map[int(fid)] for fid in demand_samples[si].query_ids),
                demand_samples[si].valuation,
                weight=demand_samples[si].weight,
            )
            for si in s_indices
        ]
        # Independent components do not share cuts; each component safely uses the full per-query budget eps_arb
        eps_c = float(eps_arb)

        learned_loc = learn_prism(
            loc_base,
            loc_dem,
            kg=None,
            eps_arb=eps_c,
            mode=mode if eps_c > 1e-9 else "prism_1_eps0",
            revenue_weight=revenue_weight,
            anchor_reg=anchor_reg,
            enable_sepcut=False,
            enable_edb_prior=False,
            edb_quantile=edb_quantile,
            splitter_rate=splitter_rate,
            deterministic_work_budget=deterministic_work_budget,
            node_limit=node_limit,
            time_limit=time_limit,
        )
        for l_c, g_c in enumerate(c_sorted):
            w_global[g_c] = learned_loc.weights[l_c]
        if learned_loc._has_conjunctions:
            for loc_conj, g_val in zip(learned_loc.conjunctions, learned_loc.gamma):
                if g_val > 1e-12:
                    glob_conj = tuple(sorted(c_sorted[int(lc)] for lc in loc_conj))
                    conj_by_anchor.setdefault(glob_conj[0], []).append((glob_conj[1:], float(g_val)))

    # Guarantee every covered fact retains a tiny positive price if all its cuts were zeroed out
    fact_prices = np.array(
        [
            float(w_global[sparse_pricer.indices[sparse_pricer.indptr[f] : sparse_pricer.indptr[f + 1]]].sum())
            if sparse_pricer.indptr[f + 1] > sparse_pricer.indptr[f]
            else 0.0
            for f in range(sparse_pricer.num_facts)
        ],
        dtype=np.float64,
    )
    zero_priced_covered = [
        f for f in range(sparse_pricer.num_facts)
        if sparse_pricer.indptr[f + 1] > sparse_pricer.indptr[f] and fact_prices[f] <= 1e-12
    ]
    for f in zero_priced_covered:
        c_first = int(sparse_pricer.indices[sparse_pricer.indptr[f]])
        w_global[c_first] = max(w_global[c_first], 1e-2 * eb_floor)

    calibrated = SparseCutListPricer(
        sparse_pricer.fact_to_id,
        sparse_pricer.indptr,
        sparse_pricer.indices,
        w_global,
        conjunctions_by_anchor=conj_by_anchor if conj_by_anchor else None,
        syn_cap=max(0.0, float(eps_arb)),
    )
    nonzero_facts = sum(1 for f in range(calibrated.num_facts) if calibrated.price_ids([f]) > 1e-12)
    return calibrated, {
        "num_components": len(comp_samples),
        "max_component_cuts": max_comp_cuts,
        "active_cuts_calibrated": len(parent),
        "positive_priced_facts_pct": float(nonzero_facts / max(calibrated.num_facts, 1) * 100.0),
        "solve_sec": float(time.perf_counter() - t0),
    }


def evaluate_market_metrics(
    price_fn: Callable[[Sequence[int]], float],
    eval_samples: Sequence[BuyerDemandSample],
    eval_tiers: Optional[Sequence[str]] = None,
    split_cost_fn: Optional[Callable[[Tuple[int, ...], float], float]] = None,
    strategic_mix: float = 0.5,
    sybil_friction_eps: float = 0.0,
) -> dict:
    """Evaluate:
      - `posted_revenue`: 100% honest posted-price buyer revenue;
      - `mixed_50_revenue`: `(1 - strategic_mix)` honest + `strategic_mix` rational strategic buyers facing
        multi-account Sybil coordination friction `tau ~ Uniform[0, 2 * sybil_friction_eps]`;
      - `zero_friction_strat_revenue`: worst-case `tau = 0` strategic splitting revenue;
      - `dwl_rate_pct`: posted-price deadweight loss (`1 - posted_welfare / total_val`);
      - `effective_dwl_rate_pct`: mixed-cohort net social deadweight loss accounting for strategic buyers who
        purchase via split (`p_split + tau <= v`) AND subtracting dissipated Sybil friction `E[tau]` as social waste!
    """
    tot_w = sum(float(s.weight) for s in eval_samples)
    if tot_w <= 0.0:
        return {}

    posted_rev = 0.0
    mixed_rev = 0.0
    full_strat_rev = 0.0
    zero_fric_strat_rev = 0.0
    posted_welfare = 0.0
    effective_net_welfare = 0.0
    total_val = 0.0
    tau_max = 2.0 * max(0.0, float(sybil_friction_eps))

    tier_tot_v: Dict[str, float] = {}
    tier_lost_v: Dict[str, float] = {}
    tier_rev: Dict[str, float] = {}

    for idx, s in enumerate(eval_samples):
        w = float(s.weight) / tot_w
        v = float(s.valuation)
        q = tuple(s.query_ids)
        p_direct = max(0.0, float(price_fn(q)))
        p_split = min(p_direct, max(0.0, float(split_cost_fn(q, p_direct)))) if split_cost_fn is not None else p_direct

        total_val += w * v
        tier = eval_tiers[idx] if eval_tiers is not None else "all"
        tier_tot_v[tier] = tier_tot_v.get(tier, 0.0) + w * v

        honest_buys = p_direct <= v + 1e-9
        if honest_buys:
            posted_rev += w * p_direct
            posted_welfare += w * v
            tier_rev[tier] = tier_rev.get(tier, 0.0) + w * p_direct
        else:
            tier_lost_v[tier] = tier_lost_v.get(tier, 0.0) + w * v

        h_pay = p_direct if honest_buys else 0.0
        h_welf = v if honest_buys else 0.0
        zf_buys = p_split <= v + 1e-9
        zf_pay = p_split if zf_buys else 0.0
        zero_fric_strat_rev += w * zf_pay

        leak = max(0.0, p_direct - p_split)
        if tau_max <= 1e-12:
            s_pay = zf_pay
            s_net_welf = v if zf_buys else 0.0
        elif leak <= 1e-12:
            s_pay = h_pay
            s_net_welf = h_welf
        else:
            prob_deterred = max(0.0, 1.0 - min(1.0, leak / tau_max))
            upper_split_tau = max(0.0, min(tau_max, leak, max(0.0, v - p_split)))
            prob_split_buy = upper_split_tau / tau_max
            # Expected net social welfare of strategic cohort = E[(v - tau) * I[split_buy]] + prob_deterred * h_welf
            # Since tau | (tau in [0, upper_split_tau]) has mean upper_split_tau / 2:
            mean_dissipated_tau = 0.5 * upper_split_tau
            s_pay = prob_deterred * h_pay + prob_split_buy * p_split
            s_net_welf = prob_deterred * h_welf + prob_split_buy * (v - mean_dissipated_tau)

        full_strat_rev += w * s_pay
        mixed_rev += w * ((1.0 - strategic_mix) * h_pay + strategic_mix * s_pay)
        effective_net_welfare += w * ((1.0 - strategic_mix) * h_welf + strategic_mix * s_net_welf)

    dwl_total = max(0.0, total_val - posted_welfare)
    dwl_rate = dwl_total / max(total_val, 1e-12)
    eff_dwl_total = max(0.0, total_val - effective_net_welfare)
    eff_dwl_rate = eff_dwl_total / max(total_val, 1e-12)
    partial_loss_rate = (
        tier_lost_v.get("partial", 0.0) / max(tier_tot_v.get("partial", 0.0), 1e-12) if "partial" in tier_tot_v else 0.0
    )
    local_loss_rate = (
        tier_lost_v.get("local", 0.0) / max(tier_tot_v.get("local", 0.0), 1e-12) if "local" in tier_tot_v else 0.0
    )

    return {
        "posted_revenue": float(posted_rev),
        "mixed_50_revenue": float(mixed_rev),
        "strategic_100_revenue": float(full_strat_rev),
        "zero_friction_strat_revenue": float(zero_fric_strat_rev),
        "total_valuation": float(total_val),
        "dwl_value": float(dwl_total),
        "dwl_rate_pct": float(dwl_rate * 100.0),
        "effective_dwl_rate_pct": float(eff_dwl_rate * 100.0),
        "local_loss_pct": float(local_loss_rate * 100.0),
        "partial_loss_pct": float(partial_loss_rate * 100.0),
    }
