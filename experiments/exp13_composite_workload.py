#!/usr/bin/env python3
"""Formal 10-seed Composite Multi-Rule Workload Experiment + Exact Clipped-Posiform Control.

Fixes all three probe control issues:
  1. Frozen neutral-valuation SepCut+OrderCut index shared identically across all arms
     within each (dataset, seed); capped-group base dictionary and policy cap eps shared
     identically between saturating and additive arms within each (w, cap_mult) pair
     (both shift across w=1 vs. w=3 due to signature-weight ranking and cohort draws).
  2. Strictly paired RNG draws: 100% of non-composite (local & pair) train and test rows
     have bit-identical (query_ids, valuation, weight) across saturating and additive arms;
     policy cap eps is bit-identical across saturating and additive arms.
  3. Explicit Exact Clipped-Posiform MILP control (`Psi(z) = min(eps, sum_{S<=z} gamma_S)`)
     separating linearization loss from true clipped-Posiform expressiveness loss under both
     cap_mult=0.8 (cap-binding regime) and cap_mult=1.6 (interior-premium regime, s < eps).

Uses 10 fresh seeds disjoint from SEEDS_10 ([101..218]) and probe seeds:
  FRESH_SEEDS_10 = [201 + 13*i for i in range(10)] = [201, 214, ..., 318].
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp as scipy_milp
from scipy.sparse import csc_matrix

from code import prism_index as pi
from code import prism_solver as solver
from experiments import exp5_audit_protocol as pr
from experiments import exp5_deployment as dep

FRESH_SEEDS_10 = tuple(201 + 13 * i for i in range(10))

# Read-only worker globals (populated before Linux fork)
_G_KG = None
_G_VSUP = None
_G_DS = None
_G_TRIPLES = 12
_G_NODES = 1180
_G_CKPT_DIR = None
_G_RUN_CLIPPED = False


def find_overlapping_supports(kg) -> dict[int, set[int]]:
    """Return center -> set of partner base facts forming real binary derivations."""
    v: dict[int, set[int]] = defaultdict(set)
    for head in sorted(kg.derivable_ids):
        if kg.is_internal_proj(head):
            continue
        for d in kg.head_to_derivs[head]:
            body = kg.deriv_bodies[d]
            if len(body) != 2 or any(kg.is_internal_proj(i) for i in body):
                continue
            a, b = int(body[0]), int(body[1])
            if a != b and a in kg.base_ids and b in kg.base_ids:
                v[a].add(b)
                v[b].add(a)
    return v


def sample_disjoint_center_triples(v: dict[int, set[int]], n_triples: int, rng: np.random.Generator):
    """Sample n_triples overlapping rule triples (a, b, c) with distinct centers."""
    centers = sorted(a for a in v if len(v[a]) >= 2)
    assert len(centers) >= n_triples, f"Only {len(centers)} centers for {n_triples} triples"
    chosen_centers = rng.choice(centers, size=n_triples, replace=False)
    triples = []
    for a in sorted(int(x) for x in chosen_centers):
        nbrs = sorted(v[a])
        b, c = sorted(int(x) for x in rng.choice(nbrs, size=2, replace=False))
        triples.append((a, b, c))
    return triples


def generate_paired_cohorts(
    triples: list[tuple[int, int, int]],
    singleton_reps: int,
    seed: int,
    n_test_mult: int = 2,
):
    """Generate STRICTLY PAIRED saturating & additive train/test cohorts.

    Guarantees:
      - Every non-dossier (local singleton and derived pair) row in BOTH train and test
        is BIT-FOR-BIT IDENTICAL between saturating and additive arms.
      - Train and test RNG streams are strictly separated.
      - mean_delta (and hence policy cap eps) is BIT-FOR-BIT IDENTICAL across both arms.
    """
    rng_base = np.random.default_rng(seed + 100)
    rng_tr = np.random.default_rng(seed + 1000)
    rng_te = np.random.default_rng(seed + 2000)

    params = []
    for a, b, c in triples:
        va = float(rng_base.uniform(1.3, 1.7))
        vb = float(rng_base.uniform(1.3, 1.7))
        vc = float(rng_base.uniform(1.3, 1.7))
        prem = float(rng_base.uniform(5.5, 6.2))
        params.append((a, b, c, va, vb, vc, prem))

    def draw_paired(rng: np.random.Generator, reps_scale: int):
        rows_sat, rows_add = [], []
        tiers = []
        deltas = []
        for a, b, c, va, vb, vc, prem in params:
            for _ in range(singleton_reps * reps_scale):
                for fid, v0 in ((a, va), (b, vb), (c, vc)):
                    val = float(np.clip(v0 + rng.normal(0.0, 0.08), 1.0, 2.2))
                    s = pi.BuyerDemandSample((fid,), val, 1.0)
                    rows_sat.append(s)
                    rows_add.append(s)
                    tiers.append("local")
            for _ in range(reps_scale):
                v_ab = float(va + vb + prem + rng.normal(0.0, 0.15))
                v_ac = float(va + vc + prem + rng.normal(0.0, 0.15))
                s_ab = pi.BuyerDemandSample(tuple(sorted((a, b))), v_ab, 1.0)
                s_ac = pi.BuyerDemandSample(tuple(sorted((a, c))), v_ac, 1.0)
                rows_sat.extend((s_ab, s_ac))
                rows_add.extend((s_ab, s_ac))
                tiers.extend(("pair", "pair"))
                deltas.extend((v_ab - (va + vb), v_ac - (va + vc)))
                # Draw BOTH dossier noises in fixed order so RNG state never diverges!
                noise_sat = float(rng.uniform(0.0, 0.35))
                noise_add = float(rng.normal(0.0, 0.15))
                v_abc_sat = float(max(v_ab, v_ac) + noise_sat)
                v_abc_add = float(v_ab + v_ac - va + noise_add)
                q_abc = tuple(sorted((a, b, c)))
                rows_sat.append(pi.BuyerDemandSample(q_abc, v_abc_sat, 1.0))
                rows_add.append(pi.BuyerDemandSample(q_abc, v_abc_add, 1.0))
                tiers.append("dossier")
        return rows_sat, rows_add, tiers, float(np.mean(deltas))

    tr_sat, tr_add, tr_tiers, mean_delta = draw_paired(rng_tr, 1)
    te_sat, te_add, te_tiers, _ = draw_paired(rng_te, n_test_mult)

    # Hard pairing invariant check
    for rs, ra, t in zip(tr_sat + te_sat, tr_add + te_add, tr_tiers + te_tiers):
        assert rs.query_ids == ra.query_ids and rs.weight == ra.weight
        if t != "dossier":
            assert rs.valuation == ra.valuation
    return dict(
        saturating=(tr_sat, tr_tiers, te_sat, te_tiers),
        additive=(tr_add, tr_tiers, te_add, te_tiers),
        mean_delta=mean_delta,
    )


def build_frozen_neutral_index(kg, triples: list[tuple[int, int, int]], seed: int):
    """Build ONE neutral-valuation SepCut+OrderCut index per (dataset, seed).

    Depends ONLY on the query bundles (identical across saturating/additive and w=1/w=3),
    guaranteeing a 100% identical cut matrix and identical base dictionary across all arms.
    """
    unique_qs = []
    seen = set()
    for a, b, c in triples:
        for q in ((a,), (b,), (c,), tuple(sorted((a, b))), tuple(sorted((a, c))), tuple(sorted((a, b, c)))):
            if q not in seen:
                seen.add(q)
                unique_qs.append(q)
    neutral = [pi.BuyerDemandSample(q, 1.0, 1.0) for q in unique_qs]
    raw = pr.a.build_prism_index(kg, demand_samples=neutral, num_samples=256, seed=seed)[0]
    sep, oc = pr.freeze(kg, raw, neutral)
    return sep, oc


def fast_menu(kg, targets, test):
    """Bit-identical equivalent of exp5_matched_controls.menu with memoized closure checks."""
    @lru_cache(maxsize=None)
    def closure_cached(b_tuple: tuple[int, ...]) -> frozenset[int]:
        return frozenset(kg.forward_closure_ids(b_tuple))

    queries = sorted({tuple(sorted(set(s.query_ids))) for s in test} | {(int(t),) for t in targets})
    out = {}
    for q in queries:
        supports = set()
        if len(q) >= 2:
            supports.add(q)
        if len(q) == 1 and kg.head_to_derivs[q[0]]:
            for d in kg.head_to_derivs[q[0]]:
                supports.add(tuple(sorted(set(kg.expand_visible_body(kg.deriv_bodies[d])))))
            cone = set(kg.extract_backward_cone(q[0])[0])
            supports.add(tuple(sorted(i for i in cone & kg.base_ids
                                      if i != q[0] and not kg.is_internal_proj(i))))
        splits = set()
        q_set = set(q)
        for b in sorted(supports):
            if len(b) < 2 or (len(q) == 1 and q[0] in b):
                continue
            if not q_set.issubset(closure_cached(b)):
                continue
            assert not any(kg.is_internal_proj(i) for i in b)
            splits.add(tuple((i,) for i in b))
            splits.add(tuple(sorted((b[:len(b) // 2], b[len(b) // 2:]))))
            for j in range(len(b)):
                splits.add(tuple(sorted(((b[j],), b[:j] + b[j + 1:]))))
        for split in splits:
            union = tuple(sorted({x for part in split for x in part}))
            assert len(split) >= 2 and all(split) and q_set <= closure_cached(union)
        out[q] = sorted(splits)
    return out


def word_int(x) -> int:
    return sum(int(w) << (64 * i) for i, w in enumerate(x))


def screen_triples(idx, triples) -> dict:
    incomp = 0
    no_shared = 0
    for a, b, c in triples:
        A = word_int(idx.hit_words_ids((a,)))
        B = word_int(idx.hit_words_ids((b,)))
        C = word_int(idx.hit_words_ids((c,)))
        AB = word_int(idx.hit_words_ids((a, b)))
        AC = word_int(idx.hit_words_ids((a, c)))
        assert AB == (A | B) and AC == (A | C)
        incomp += int(((AB & AC) != AB) and ((AB & AC) != AC))
        no_shared += int((AB & AC) == A)
    return dict(n_triples=len(triples), incomparable=incomp, no_shared_bit=no_shared)


def fit_exact_clipped_posiform(
    kg,
    idx,
    raw_samples,
    eps: float,
    alpha: float = 0.58,
    rho_split: float = 0.15,
    anchor_reg: float = 1e-4,
    edb_quantile: float = 0.85,
    node_limit: int = 10000,
    mip_rel_gap: float = 1e-4,
    allow_clipping: bool = True,
):
    """Exact Nonlinear Clipped SBMS-Posiform MILP over the COMPLETE Galois closure L_{>=2}:
        P(Q) = B_{w,beta}(z(Q)) + min(eps, sum_{S subseteq z(Q)} gamma_S)

    Matches `learn_sbms_posiform` bit-for-bit on:
      - canonical binning (`bin_width=0.05`) and row ordering,
      - capped-group base dictionary (`build_submodular_base_dictionary`),
      - base upper bounds (`w_ub = v_max`, `beta_ub = w_ub / min(b_d, 1.0)`),
      - EDB base anchors (`compute_edb_anchor_constraints` on unbinned `raw_samples`),
      - complete Galois-closed conjunction basis (`lcm_enumerate_closed_cutsets`, verified untruncated).
    Replaces only the linear cap `sum gamma_S <= eps` with exact piecewise-linear clipping
    `Psi_u = min(eps, S_u)` via binary indicators `c_u` (or reproduces linearized posiform
    exactly when `allow_clipping=False`).
    """
    canon = solver._canonicalize_samples_for_sbms(
        kg, raw_samples, aggregate_bins=True, bin_width=0.05, objective_mode="surrogate"
    )
    N = len(canon)
    m = idx.num_samples
    Z_raw = np.vstack([idx.hit_vector_ids(s.query_ids) for s in canon])
    W_raw = np.vstack([idx.hit_words_ids(s.query_ids) for s in canon])
    vals_raw = np.array([s.valuation for s in canon], dtype=np.float64)
    wts_raw = np.array([s.weight for s in canon], dtype=np.float64)
    wts_raw = wts_raw / np.sum(wts_raw)
    row_caps_raw = np.asarray(solver.compute_deductive_synergy_caps(kg, canon, eps), dtype=np.float64)
    row_order = sorted(
        range(N),
        key=lambda i: (tuple(int(x) for x in W_raw[i].tolist()), round(float(vals_raw[i]), 12), round(float(wts_raw[i]), 12), float(row_caps_raw[i])),
    )
    canon = [canon[i] for i in row_order]
    Z = Z_raw[row_order]
    Z_bool = Z > 0.5
    W_dem = W_raw[row_order]
    vals = vals_raw[row_order]
    wts = wts_raw[row_order]
    row_caps = row_caps_raw[row_order]
    v_max = float(np.max(vals))

    uniq_words, uniq_Z, uniq_w, uniq_eps, sig_of_row = solver._dedup_canonical_signatures(
        W_dem, Z, wts, row_caps
    )
    U = uniq_words.shape[0]
    U_bool = uniq_Z > 0.5
    uniq_pos_mask = uniq_eps > 1e-12
    sig_cap = np.where(np.any(U_bool, axis=1), uniq_eps, 0.0)

    # Exact same submodular base dictionary and upper bounds as learn_sbms_posiform / learn_sbms_me
    sub_feats = solver.build_submodular_base_dictionary(idx, uniq_Z, uniq_w, kg=kg)
    D_sub = len(sub_feats)
    if D_sub > 0:
        Phi = solver.eval_submodular_features(Z, sub_feats)
        B_mat = np.hstack([Z, Phi])
        beta_ub = np.array([v_max / min(float(k), 1.0) for _, k in sub_feats], dtype=np.float64)
    else:
        B_mat = Z.copy()
        beta_ub = np.zeros(0, dtype=np.float64)
    n_base = m + D_sub

    # Exact same EDB anchors as learn_sbms_posiform (computed on unbinned `raw_samples`!)
    Z_edb_anchor, u_edb = solver.compute_edb_anchor_constraints(
        kg, idx, raw_samples, Z_bool, edb_quantile=edb_quantile, strict_edb_only=True
    )
    anchor_sig = dict(
        q=float(u_edb),
        rows=0 if Z_edb_anchor is None else len(Z_edb_anchor),
        masks=None if Z_edb_anchor is None else pr.digest(Z_edb_anchor.tobytes()),
    )

    # COMPLETE Galois-closed conjunction basis L_{>=2}(K_cal) via exact LCM enumerator
    pos_closed = solver.lcm_enumerate_closed_cutsets(U_bool[uniq_pos_mask], max_closed_sets=50000)
    assert pos_closed is not None, "LCM Galois closure exceeded 50,000 sets; cannot certify completeness!"
    Z_zero_u = U_bool[~uniq_pos_mask]
    if Z_zero_u.shape[0] > 0 and len(pos_closed) > 0:
        cols_closed = [col for col in pos_closed if not np.any(np.all(Z_zero_u[:, col], axis=1))]
    else:
        cols_closed = list(pos_closed)

    cand_masks = []
    for col in cols_closed:
        mask = np.zeros(m, dtype=bool)
        mask[list(col)] = True
        cand_masks.append(mask)

    # Independently verify closure completeness: every eligible signature of weight >=2
    # is covered, and every pairwise intersection of weight >=2 that avoids forbidden rows
    # has the exact same firing set on U_bool as some member of cand_masks!
    cand_firing_sets = {tuple(np.all(U_bool[:, mk], axis=1).tolist()) for mk in cand_masks}
    for u in range(U):
        if sig_cap[u] > 0.0 and int(np.sum(U_bool[u])) >= 2:
            if not (Z_zero_u.shape[0] > 0 and np.any(np.all(Z_zero_u[:, U_bool[u]], axis=1))):
                assert tuple(np.all(U_bool[:, U_bool[u]], axis=1).tolist()) in cand_firing_sets
    for i1 in range(len(cand_masks)):
        for i2 in range(i1 + 1, len(cand_masks)):
            inter = cand_masks[i1] & cand_masks[i2]
            if int(np.sum(inter)) >= 2:
                if not (Z_zero_u.shape[0] > 0 and np.any(np.all(Z_zero_u[:, inter], axis=1))):
                    assert tuple(np.all(U_bool[:, inter], axis=1).tolist()) in cand_firing_sets
    K_conj = len(cand_masks)
    # Incidence matrix H_uS: 1 iff conjunction S fires on unique signature u
    H_uS = np.zeros((U, K_conj), dtype=np.float64)
    for s_i, mask in enumerate(cand_masks):
        H_uS[:, s_i] = np.all(U_bool[:, mask], axis=1).astype(np.float64)

    # Variables:
    #   [0 : n_base)                     -> theta = (w, beta) >= 0
    #   [n_base : n_base + K_conj)       -> gamma_S in [0, eps]
    #   [off_psi : off_psi + U)          -> Psi_u in [0, sig_cap[u]]
    #   [off_c : off_c + U)              -> c_u in {0, 1} (exact clipping indicator)
    #   [off_y : off_y + N)              -> y_i in {0, 1}
    #   [off_r : off_r + N)              -> r_i in [0, vals[i]]
    off_gam = n_base
    off_psi = off_gam + K_conj
    off_c = off_psi + U
    off_y = off_c + U
    off_r = off_y + N
    n_vars = off_r + N

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:n_base] = anchor_reg
    c_obj[off_gam:off_psi] = anchor_reg
    for i in range(N):
        c_obj[off_r + i] = -wts[i] * alpha
        c_obj[off_y + i] = -wts[i] * (1.0 - alpha) * vals[i]

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.zeros(n_vars, dtype=np.float64)
    ub[:m] = v_max
    if D_sub > 0:
        ub[m:n_base] = beta_ub
    ub[off_gam:off_psi] = eps
    ub[off_psi:off_c] = sig_cap
    ub[off_c:off_y] = (sig_cap > 0.0).astype(np.float64) if allow_clipping else 0.0
    ub[off_y:off_r] = 1.0
    ub[off_r:n_vars] = vals

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[off_c:off_y] = 1
    integrality[off_y:off_r] = 1

    # Build sparse constraint rows
    rows_i, cols_j, data_v, rhs_ub = [], [], [], []
    row_idx = 0

    def add_le(terms: list[tuple[int, float]], rhs: float):
        nonlocal row_idx
        for col, coef in terms:
            if abs(coef) > 1e-15:
                rows_i.append(row_idx)
                cols_j.append(col)
                data_v.append(float(coef))
        rhs_ub.append(float(rhs))
        row_idx += 1

    # 1. Exact clipping constraints for each active signature u:
    #    Psi_u <= S_u           <=>  Psi_u - sum_S H_uS gamma_S <= 0
    #    Psi_u >= S_u - M_u c_u <=>  sum_S H_uS gamma_S - Psi_u - M_u c_u <= 0
    #    Psi_u >= eps * c_u     <=>  eps * c_u - Psi_u <= 0
    for u in range(U):
        if sig_cap[u] <= 0.0:
            continue
        active_s = np.flatnonzero(H_uS[u] > 0.5)
        if len(active_s) == 0:
            ub[off_psi + u] = 0.0
            ub[off_c + u] = 0.0
            continue
        M_u = float(len(active_s)) * eps
        add_le([(off_psi + u, 1.0)] + [(off_gam + int(s), -1.0) for s in active_s], 0.0)
        add_le([(off_gam + int(s), 1.0) for s in active_s] + [(off_psi + u, -1.0), (off_c + u, -M_u)], 0.0)
        add_le([(off_c + u, eps), (off_psi + u, -1.0)], 0.0)

    # 2. Row IR and revenue constraints (exact same M_i formula as learn_sbms_posiform)
    theta_ub_vec = ub[:n_base]
    for i in range(N):
        u = int(sig_of_row[i])
        base_terms = [(int(j), float(B_mat[i, j])) for j in np.flatnonzero(B_mat[i] > 1e-15)]
        L_i = float(B_mat[i] @ theta_ub_vec) + float(sig_cap[u])
        M_i = max(0.0, L_i - vals[i])
        add_le(base_terms + [(off_psi + u, 1.0), (off_y + i, M_i)], vals[i] + M_i)
        add_le([(off_r + i, 1.0)] + [(j, -c) for j, c in base_terms] + [(off_psi + u, -(1.0 - rho_split))], 0.0)
        add_le([(off_r + i, 1.0), (off_y + i, -vals[i])], 0.0)

    # 3. EDB base anchor constraints (identical to learn_sbms_posiform)
    if Z_edb_anchor is not None and len(Z_edb_anchor) > 0:
        Z_ea = np.asarray(Z_edb_anchor, dtype=np.float64)
        Phi_ea = solver.eval_submodular_features(Z_ea, sub_feats) if D_sub > 0 else np.zeros((len(Z_ea), 0))
        B_ea = np.hstack([Z_ea, Phi_ea]) if D_sub > 0 else Z_ea
        for r_a in range(len(B_ea)):
            terms = [(int(j), float(B_ea[r_a, j])) for j in np.flatnonzero(B_ea[r_a] > 1e-15)]
            add_le(terms, float(u_edb))

    A_sp = csc_matrix((data_v, (rows_i, cols_j)), shape=(row_idx, n_vars))
    con = LinearConstraint(A_sp, -np.inf * np.ones(row_idx), np.array(rhs_ub, dtype=np.float64))
    opts = dict(disp=False, mip_rel_gap=mip_rel_gap, node_limit=node_limit, threads=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Unrecognized options detected.*threads.*")
        res = scipy_milp(c=c_obj, integrality=integrality, bounds=Bounds(lb, ub), constraints=con, options=opts)
    assert res.x is not None and res.status in (0, 1), f"Clipped Posiform MILP failed: {res.message}"

    x = np.maximum(0.0, res.x)
    w_sol = x[:m]
    beta_sol = x[m:n_base]
    gamma_sol = x[off_gam:off_psi]
    psi_sol = x[off_psi:off_c]

    for u in range(U):
        s_val = float(H_uS[u] @ gamma_sol) if K_conj > 0 else 0.0
        expected_psi = min(float(sig_cap[u]), s_val)
        assert abs(psi_sol[u] - expected_psi) <= 1e-5, (u, psi_sol[u], expected_psi, s_val)

    keep_s = np.flatnonzero(gamma_sol > 1e-9)
    kept_conj = [tuple(int(c) for c in np.flatnonzero(cand_masks[int(s_i)])) for s_i in keep_s]
    gamma_kept = gamma_sol[keep_s]

    keep_sub = np.flatnonzero(beta_sol > 1e-9)
    kept_sub_feats = [sub_feats[int(d_in)] for d_in in keep_sub]
    kept_sub_betas = beta_sol[keep_sub]

    pricer = pi.PRISMBitsetPricer(
        idx.fact_to_id,
        idx.masks.copy(),
        w_sol,
        conjunctions=kept_conj if len(keep_s) > 0 else None,
        gamma=gamma_kept if len(keep_s) > 0 else None,
        syn_cap=eps,
        sub_features=kept_sub_feats if len(keep_sub) > 0 else None,
        sub_betas=kept_sub_betas if len(keep_sub) > 0 else None,
        synergy_mode="sum",
    )
    for i in range(N):
        u = int(sig_of_row[i])
        b_i = float(B_mat[i] @ x[:n_base])
        p_exp = b_i + float(psi_sol[u])
        p_act = float(pricer.price_ids(canon[i].query_ids))
        assert abs(p_exp - p_act) <= 1e-5, (i, p_exp, p_act)

    clipped_sigs = int(np.sum((H_uS @ gamma_sol > eps + 1e-6) if K_conj > 0 else 0))
    info = dict(
        status=int(res.status),
        nodes=int(res.mip_node_count),
        mip_gap=float(res.mip_gap),
        objective=float(-res.fun),
        k_conj_cand=K_conj,
        k_conj_act=len(keep_s),
        clipped_sigs=clipped_sigs,
        closed_complete=True,
        dictionary=pr.digest([(tuple(map(int, g)), int(k)) for g, k in sub_feats]),
        anchor=anchor_sig,
    )
    return pricer, info


def eval_scores_fast(kg, fit, train, test, tiers, pool, eps0, eps, alpha):
    """Exact same metrics as exp5_deployment.price_scores, checking closure padding on
    all unique train+test queries while scoring the FULL unmodified split menu `pool`."""
    tt_queries = list(dict.fromkeys(tuple(map(int, s.query_ids)) for s in train + test))
    p = {q: float(fit.price_ids(q)) for q in tt_queries}
    padding = max(abs(v - fit.price_ids(tuple(sorted(kg.forward_closure_ids(q))))) for q, v in p.items())
    assert padding <= 1e-10 and min(p.values()) >= 0.0
    score = solver.eval_functional_surrogate(fit.price_ids, train, alpha)
    weights = np.asarray([s.weight for s in train], float)
    weights /= weights.sum()
    v = np.asarray([s.valuation for s in train])
    posted = np.asarray([p[tuple(s.query_ids)] for s in train])
    scale = float(v.min() / (v.min() + 1.0e-6))

    def objective(tol, factor=1.0):
        price = factor * posted
        return float(weights @ ((price <= v + tol) * (alpha * np.minimum(price, v) + (1.0 - alpha) * v)))

    assert abs(score - objective(1e-6)) < 1e-9
    assert objective(0.0, scale) >= scale * score - 1e-8
    hold = dep.mc.score(fit, test, tiers, pool, eps0, eps)
    hold["test_score_alpha58"] = hold.pop("test_score")
    test_w = np.array([s.weight for s in test], float)
    hold["excluded_pct"] = float(100.0 * np.average(
        [p[tuple(s.query_ids)] > s.valuation + 1e-9 for s in test], weights=test_w))
    return dict(j=score, strict=objective(0.0), scaled=objective(0.0, scale),
                j_1em9=objective(1e-9), scale=scale, padding=padding, test=hold)


def run_seed(ds_name: str, kg, v_sup, seed: int, n_triples: int, req_nodes: int, cap_mults=(0.8,), weights=(3, 1), run_clipped=False):
    """Run all strictly paired arms for one (dataset, seed) on ONE frozen index."""
    pr.check_memory()
    t0 = time.monotonic()
    rng_sel = np.random.default_rng(seed)
    triples = sample_disjoint_center_triples(v_sup, n_triples, rng_sel)

    # 1. Build ONE neutral frozen SepCut+OrderCut index per (dataset, seed)
    t_idx0 = time.monotonic()
    _, idx = build_frozen_neutral_index(kg, triples, seed)
    idx_sec = time.monotonic() - t_idx0
    idx_hash = pr.digest(pr.columns(idx))
    t_screen = screen_triples(idx, triples)

    # Pre-build common split menu once per (dataset, seed) (queries are identical across w and regimes!)
    paired_w1 = generate_paired_cohorts(triples, singleton_reps=1, seed=seed)
    test_qs_ref = paired_w1["saturating"][2]
    targets = sorted({f for t in triples for f in t} | {q for s in test_qs_ref for q in s.query_ids})
    pool = fast_menu(kg, targets, test_qs_ref)

    arms_out = []
    for w_rep in weights:
        paired = paired_w1 if w_rep == 1 else generate_paired_cohorts(triples, singleton_reps=w_rep, seed=seed)
        mean_delta = paired["mean_delta"]
        for cap_mult in cap_mults:
            eps = round(cap_mult * mean_delta, 4)
            dict_hashes = {}
            for regime in ("saturating", "additive"):
                train, tr_tiers, test, te_tiers = paired[regime]
                canonical_train = pr.canonical(kg, train, False)
                uniq_cl = len({frozenset(kg.forward_closure_ids(s.query_ids)) for s in train})
                uniq_sig = len({word_int(idx.hit_words_ids(s.query_ids)) for s in train})

                cert = dep.certificate(kg, train, 0.58, eps)
                ub_val = float(cert["ub"])

                fits_out = {}
                for name in ("Legacy", "Pos", "ME"):
                    t_f0 = time.monotonic()
                    # Use one clean single-thread observer for all three methods (allows
                    # learn_prism / learn_sbms_posiform lazy singleton-violation passes while
                    # strictly recording milp_calls, total nodes, status, gap, and dictionary hash).
                    stats_m = {}
                    log_m = []
                    dict_m = []
                    orig_milp = solver.milp
                    orig_dict = solver.build_submodular_base_dictionary

                    def _obs_milp(*a_args, **a_kw):
                        a_kw = dict(a_kw)
                        a_kw["options"] = dict(a_kw.get("options") or {}, threads=1)
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", message=r"Unrecognized options detected.*threads.*")
                            r_m = orig_milp(*a_args, **a_kw)
                        log_m.append(dict(nodes=int(r_m.mip_node_count), status=int(r_m.status), gap=float(r_m.mip_gap)))
                        return r_m

                    def _obs_dict(*a_args, **a_kw):
                        d_m = orig_dict(*a_args, **a_kw)
                        dict_m.append(pr.digest([(tuple(map(int, g)), int(k)) for g, k in d_m]))
                        return d_m

                    kw_common = dict(
                        kg=kg, revenue_weight=0.58, splitter_rate=0.15, eps_arb=eps,
                        enable_sepcut=False, enable_ordercut=False,
                        enable_deductive_guard=True, enable_edb_prior=True,
                        strict_edb_only=True, edb_quantile=0.85,
                        anchor_reg=1e-4, deterministic_work_budget=True,
                        enforce_time_limit=False, node_limit=req_nodes, stats_out=stats_m,
                    )
                    with pr.patch.object(solver, "milp", _obs_milp), pr.patch.object(solver, "build_submodular_base_dictionary", _obs_dict):
                        if name == "Legacy":
                            fit = pr.a.learn_prism(idx, canonical_train, mode="prism_full", **kw_common)
                        elif name == "Pos":
                            fit = pr.a.learn_sbms_posiform(idx, canonical_train, **kw_common)
                        else:
                            fit = pr.a.learn_sbms_me(idx, canonical_train, tv_reg=1e-4, **kw_common)
                    assert np.array_equal(fit.masks, idx.masks)
                    if name in ("Pos", "ME"):
                        assert len(dict_m) == 1
                        dict_hashes[(regime, name)] = dict_m[0]
                    last_m = log_m[-1]
                    info = dict(solver=dict(
                        nodes=sum(x["nodes"] for x in log_m),
                        status=last_m["status"],
                        gap=last_m["gap"],
                        milp_calls=len(log_m),
                    ))
                    dt_fit = time.monotonic() - t_f0
                    metrics = eval_scores_fast(kg, fit, train, test, te_tiers, pool, eps, eps, 0.58)
                    j_num = float(metrics["j"])
                    gap_pct = max(0.0, 100.0 * (1.0 - j_num / ub_val)) if ub_val > 0 else 0.0
                    fits_out[name] = dict(
                        train_j_num=round(j_num, 5),
                        train_j_scaled=round(float(metrics["scaled"]), 5),
                        gap_ub_pct=round(gap_pct, 3),
                        test_menu_rev=round(float(metrics["test"]["menu_revenue"]), 5),
                        test_posted=round(float(metrics["test"]["posted"]), 5),
                        test_dwl=round(float(metrics["test"]["dwl"]), 3),
                        test_excl_pct=round(float(metrics["test"]["excluded_pct"]), 3),
                        max_split_lb=round(float(metrics["test"]["lb"]), 4),
                        nodes=info["solver"]["nodes"],
                        status=info["solver"]["status"],
                        mip_gap=round(float(info["solver"]["gap"]), 5),
                        fit_sec=round(dt_fit, 3),
                        n_terms=int(np.sum(fit.gamma > 1e-6)),
                    )

                if run_clipped:
                    t_c0 = time.monotonic()
                    fit_c, info_c = fit_exact_clipped_posiform(
                        kg, idx, canonical_train, eps=eps, node_limit=max(req_nodes, 5000)
                    )
                    assert info_c["dictionary"] == dict_hashes[(regime, "ME")], "PosClip dictionary mismatch!"
                    assert info_c["closed_complete"] is True
                    # Verify anchor parity against compute_edb_anchor_constraints on identical canonical_train
                    _z_chk = np.vstack([idx.hit_vector_ids(s.query_ids) for s in solver._canonicalize_samples_for_sbms(kg, canonical_train, aggregate_bins=True, bin_width=0.05, objective_mode="surrogate")]) > 0.5
                    _za, _uq = solver.compute_edb_anchor_constraints(kg, idx, canonical_train, _z_chk, edb_quantile=0.85, strict_edb_only=True)
                    assert info_c["anchor"] == dict(q=float(_uq), rows=0 if _za is None else len(_za), masks=None if _za is None else pr.digest(_za.tobytes())), "PosClip anchor mismatch!"
                    dt_c = time.monotonic() - t_c0
                    metrics_c = eval_scores_fast(kg, fit_c, train, test, te_tiers, pool, eps, eps, 0.58)
                    j_c = float(metrics_c["j"])
                    gap_c = max(0.0, 100.0 * (1.0 - j_c / ub_val)) if ub_val > 0 else 0.0
                    fits_out["PosClip"] = dict(
                        train_j_num=round(j_c, 5),
                        train_j_scaled=round(float(metrics_c["scaled"]), 5),
                        gap_ub_pct=round(gap_c, 3),
                        test_menu_rev=round(float(metrics_c["test"]["menu_revenue"]), 5),
                        test_posted=round(float(metrics_c["test"]["posted"]), 5),
                        test_dwl=round(float(metrics_c["test"]["dwl"]), 3),
                        test_excl_pct=round(float(metrics_c["test"]["excluded_pct"]), 3),
                        max_split_lb=round(float(metrics_c["test"]["lb"]), 4),
                        nodes=info_c["nodes"],
                        status=info_c["status"],
                        mip_gap=round(float(info_c["mip_gap"]), 5),
                        fit_sec=round(dt_c, 3),
                        n_terms=info_c["k_conj_act"],
                        clipped_sigs=info_c["clipped_sigs"],
                    )

                arms_out.append(dict(
                    dataset=ds_name,
                    seed=seed,
                    regime=regime,
                    singleton_reps=w_rep,
                    cap_mult=cap_mult,
                    n_triples=n_triples,
                    n_train=len(train),
                    n_test=len(test),
                    uniq_closures=uniq_cl,
                    uniq_signatures=uniq_sig,
                    m_final=int(idx.num_samples),
                    index_hash=idx_hash,
                    dict_hash=dict_hashes[(regime, "ME")],
                    eps=eps,
                    ub_lat=round(ub_val, 5),
                    ub_sec=round(float(cert["seconds"]), 3),
                    ub_tight=bool(cert["tight"]),
                    triple_screen=t_screen,
                    fits=fits_out,
                ))
            # Verify base dictionary is IDENTICAL between Pos & ME and between saturating & additive!
            assert len(set(dict_hashes.values())) == 1, f"Dictionary mismatch: {dict_hashes}"

    return dict(
        dataset=ds_name,
        seed=seed,
        index_hash=idx_hash,
        m_final=int(idx.num_samples),
        idx_sec=round(idx_sec, 3),
        total_sec=round(time.monotonic() - t0, 3),
        peak_rss_gib=round(pr.a.get_peak_rss_mb() / 1024.0, 3),
        arms=arms_out,
    )


def run_unit_test() -> None:
    """Fast (<3s) assertions: strict pairing, frozen neutral index, and exact clipped-Posiform MILP."""
    kg, _, _, _ = pr.a.build_multihop_blindspot_kg(4)
    triples = [(0, 1, 2), (3, 4, 5)]
    paired = generate_paired_cohorts(triples, singleton_reps=3, seed=201)
    tr_s, _, te_s, _ = paired["saturating"]
    tr_a, _, te_a, _ = paired["additive"]
    assert len(tr_s) == len(tr_a) == 24 and len(te_s) == len(te_a) == 48
    # Exact non-dossier identity on both train and test
    assert sum(1 for a, b in zip(te_s, te_a) if a.valuation == b.valuation) == 44  # 48 - 4 dossiers
    assert sum(1 for a, b in zip(tr_s, tr_a) if a.valuation == b.valuation) == 22  # 24 - 2 dossiers
    # Exact fast_menu parity
    targets = sorted(set(range(min(12, kg.num_facts))))
    assert fast_menu(kg, targets, te_s) == dep.mc.menu(kg, targets, te_s)
    # Exact Clipped-Posiform MILP parity test:
    #   (a) With allow_clipping=False, must match learn_sbms_posiform objective to <1e-3!
    #   (b) With allow_clipping=True, objective must be >= linearized objective!
    _, idx_u = build_frozen_neutral_index(kg, triples, seed=201)
    can_s = pr.canonical(kg, tr_s, False)
    st_ref = {}
    pr.a.learn_sbms_posiform(
        idx_u, can_s, kg=kg, revenue_weight=0.58, splitter_rate=0.15, eps_arb=8.0,
        enable_sepcut=False, enable_ordercut=False, enable_deductive_guard=True,
        enable_edb_prior=True, strict_edb_only=True, edb_quantile=0.85,
        anchor_reg=1e-4, deterministic_work_budget=True, enforce_time_limit=False,
        node_limit=2000, stats_out=st_ref,
    )
    _, info_lin = fit_exact_clipped_posiform(kg, idx_u, can_s, eps=8.0, node_limit=2000, allow_clipping=False)
    _, info_c = fit_exact_clipped_posiform(kg, idx_u, can_s, eps=8.0, node_limit=2000, allow_clipping=True)
    assert info_lin["status"] == 0 and info_c["status"] == 0 and info_c["closed_complete"]
    assert abs(info_lin["objective"] - st_ref["objective"]) <= 1e-3, (info_lin["objective"], st_ref["objective"])
    assert info_c["objective"] >= info_lin["objective"] - 1e-4, (info_c["objective"], info_lin["objective"])
    print(f"[PASS] exp13 unit test passed (pairing, fast_menu, Galois-complete PosClip parity diff={abs(info_lin['objective']-st_ref['objective']):.2e}).", flush=True)


def _worker_seed(task):
    seed, cap_mults, weights = task
    ckpt = Path(_G_CKPT_DIR) / f"{_G_DS}_s{seed}.json"
    if ckpt.exists():
        return json.loads(ckpt.read_text(encoding="utf-8")), True
    res = run_seed(_G_DS, _G_KG, _G_VSUP, seed, _G_TRIPLES, _G_NODES, cap_mults, weights, _G_RUN_CLIPPED)
    tmp = ckpt.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(ckpt)
    return res, False


def main() -> None:
    global _G_KG, _G_VSUP, _G_DS, _G_TRIPLES, _G_NODES, _G_CKPT_DIR, _G_RUN_CLIPPED
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--datasets", default="UMLS,FB15k-237")
    ap.add_argument("--seeds", default=",".join(map(str, FRESH_SEEDS_10)))
    ap.add_argument("--weights", default="3,1")
    ap.add_argument("--cap-mults", default="0.8")
    ap.add_argument("--triples", type=int, default=12)
    ap.add_argument("--nodes", type=int, default=1180)
    ap.add_argument("--with-clipped", action="store_true")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--ckpt-dir", default="ckpt_exp13")
    ap.add_argument("--out", default="exp13_composite_workload.json")
    args = ap.parse_args()

    if args.unit_test:
        run_unit_test()
        return

    run_unit_test()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    weights = tuple(int(x) for x in args.weights.split(",") if x.strip())
    cap_mults = tuple(float(x) for x in args.cap_mults.split(",") if x.strip())

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _G_TRIPLES = args.triples
    _G_NODES = args.nodes
    _G_CKPT_DIR = str(ckpt_dir)
    _G_RUN_CLIPPED = bool(args.with_clipped)

    all_seeds = []
    for ds_name in datasets:
        _G_DS = ds_name
        _G_KG = pr.a.load_canonical_dataset(ds_name)[0]
        _G_VSUP = find_overlapping_supports(_G_KG)
        print(f"Loaded {ds_name}: |C|={_G_KG.num_facts}, centers(deg>=2)={sum(1 for a in _G_VSUP if len(_G_VSUP[a])>=2)}", flush=True)
        tasks = [(s, cap_mults, weights) for s in seeds]
        pending = [t for t in tasks if not (ckpt_dir / f"{ds_name}_s{t[0]}.json").exists()]
        ds_map = {}
        for t in tasks:
            p = ckpt_dir / f"{ds_name}_s{t[0]}.json"
            if p.exists():
                ds_map[t[0]] = json.loads(p.read_text(encoding="utf-8"))
        if pending:
            ctx = mp.get_context("fork") if sys.platform.startswith("linux") else mp.get_context("spawn")
            # 1-seed probe for RSS budgeting
            with ctx.Pool(1, initializer=pr.worker_init) as pool:
                r0, _ = pool.apply(_worker_seed, (pending[0],))
                ds_map[pending[0][0]] = r0
                print(f"  [{ds_name} s={pending[0][0]}] done in {r0['total_sec']}s (RSS={r0['peak_rss_gib']}GiB, m={r0['m_final']})", flush=True)
            rest = pending[1:]
            if rest:
                peak_gib = max(0.5, float(r0["peak_rss_gib"]))
                n_w = min(len(rest), args.workers) if args.workers > 0 else min(len(rest), pr.capacity(peak_gib), 20)
                print(f"  Running {len(rest)} remaining {ds_name} seeds with {n_w} workers...", flush=True)
                with ctx.Pool(n_w, initializer=pr.worker_init, maxtasksperchild=2) as pool:
                    for t, (r, _) in zip(rest, pool.map(_worker_seed, rest, chunksize=1)):
                        ds_map[t[0]] = r
                        print(f"  [{ds_name} s={t[0]}] done in {r['total_sec']}s (RSS={r['peak_rss_gib']}GiB, m={r['m_final']})", flush=True)
        for s in seeds:
            all_seeds.append(ds_map[s])

    out_obj = dict(
        protocol=dict(
            datasets=datasets,
            seeds=seeds,
            weights=list(weights),
            cap_mults=list(cap_mults),
            triples=args.triples,
            nodes=args.nodes,
            with_clipped=bool(args.with_clipped),
        ),
        seeds=all_seeds,
    )
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(all_seeds)} seed bundles ({sum(len(x['arms']) for x in all_seeds)} arm runs) to {out_path}", flush=True)


if __name__ == "__main__":
    main()
