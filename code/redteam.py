"""
Unified Bidirectional Red-Team Suite for Deductive Data Markets:
  1. Seller Inflation Attacker (`create_shortcut_materialized_kg`):
       Tests fixed-schema shortcut materialization G -> G' = G U Delta_mat (preserving Cl_R(G') = Cl_R(G))
       and query closure padding Q -> Q' = Cl_R(Q).
  2. Buyer Multi-Account Split-Order Attacker (`audit_target_split_attack` & `audit_cq_split_attack`):
       - `milp_arbitrary_order_split_attack`: Exact step-unrolled Fortet-linearized multi-bundle + singleton MILP
         attacker over `PRISMBitsetPricer` (handles ANY conjunction order |C| in {2, ..., m} with exact `min(eps, .)` cap);
       - `milp_min_split_attack`: Exact step-unrolled singleton premise MILP attacker for arbitrary blackbox pricers;
       - `beam_split_attack`: Fast proof-DAG multi-bundle & (k-1)+1 split attacker for blackbox / large KGs;
       - `audit_cq_split_attack`: Multi-account SPARQL BGP subquery decomposition (h-way atom splits, 2-way (h-1)+1
         partitions preserving join variables, and adaptive witness + Horn-premise splitting), verifying 100% lossless
         answer reconstruction under `Cl_R`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .horn_engine import CQProvenanceResult, ConjunctiveQuery, FirstOrderHornRule, HornKG, Triple
from .prism_index import PRISMBitsetPricer


@dataclass
class SplitAttackResult:
    target_id: int
    direct_price: float
    best_split_cost: float
    arbitrage_leak: float
    apr: float
    split_bundles: List[Tuple[int, ...]]
    verified_entailment: bool
    milp_optimal: Optional[bool] = None


def create_shortcut_materialized_kg(
    kg: HornKG,
    fo_rules: Optional[Sequence[FirstOrderHornRule]] = None,
    materialize_fraction: float = 0.5,
    seed: int = 42,
) -> Tuple[HornKG, Set[int]]:
    """Construct shortcut-materialized instance G' = G U Delta_mat under fixed rules R
    satisfying Cl_R(G') == Cl_R(G) identically.
    Returns `(kg_mat, materialized_stored_ids)`.
    """
    rng = np.random.default_rng(seed)
    derived_cands = kg.visible_derived_only_ids()
    if not derived_cands:
        # If all derivable facts are already in base_ids (closed real KGs), compare minimal base core G_core vs G!
        derivable_in_base = [i for i in sorted(kg.derivable_ids & kg.base_ids) if not kg.is_internal_proj(i)]
        # Keep base facts that have non-derivable premises or strip a safe subset whose premises remain in base
        removable: List[int] = []
        cur_stored = set(kg.base_ids)
        rng_order = list(derivable_in_base)
        rng.shuffle(rng_order)
        target_rem = max(1, int(len(derivable_in_base) * materialize_fraction))
        for fid in rng_order:
            if len(removable) >= target_rem:
                break
            # Quick check: does fid have a derivation whose visible premises are all still in cur_stored \ {fid}?
            trial_minus = cur_stored - {fid}
            if any(
                all(p in trial_minus for p in kg.expand_visible_body(kg.deriv_bodies[d]))
                for d in kg.head_to_derivs[fid]
            ):
                if fid in kg.forward_closure_ids(trial_minus):
                    cur_stored = trial_minus
                    removable.append(fid)
        base_core_triples = [kg.facts[i] for i in sorted(cur_stored)]
        raw_derivs = [
            (tuple(kg.facts[p] for p in b), kg.facts[h]) for b, h in zip(kg.deriv_bodies, kg.deriv_heads)
        ]
        kg_core = HornKG(base_core_triples, raw_derivs)
        return kg_core, set(kg.base_ids)

    n_add = max(1, int(round(len(derived_cands) * materialize_fraction)))
    chosen_add = rng.choice(derived_cands, size=min(n_add, len(derived_cands)), replace=False)
    mat_ids = set(kg.base_ids) | {int(x) for x in chosen_add}
    mat_triples = [kg.facts[i] for i in sorted(mat_ids)]
    if fo_rules is not None:
        kg_mat = HornKG.from_first_order_rules(mat_triples, fo_rules)
    else:
        raw_derivs = [
            (tuple(kg.facts[p] for p in b), kg.facts[h]) for b, h in zip(kg.deriv_bodies, kg.deriv_heads)
        ]
        kg_mat = HornKG(mat_triples, raw_derivs)
    return kg_mat, mat_ids


def _extract_capped_attack_cone(
    kg: HornKG,
    target_id: int,
    max_steps: int = 3,
    max_cone_size: int = 65,
    max_local_derivs: int = 320,
) -> Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int]:
    """Extract backward cone for MILP red-team search with bounded cyclic derivation count
    so dense 3-hop cyclic hubs (e.g., Kinship / UMLS) solve in milliseconds while every
    discovered split is strictly verified on full `kg.forward_closure_ids`.
    """
    global_ids, local_derivs, target_loc = kg.extract_backward_cone(
        target_id, max_depth=max_steps, max_cone_size=max_cone_size
    )
    if len(local_derivs) <= max_local_derivs:
        return global_ids, local_derivs, target_loc

    # Prioritize shortest direct derivations into `target_loc`, then upstream derivations into their premises
    direct = [d for d in local_derivs if d[1] == target_loc]
    direct.sort(key=lambda d: (len(d[0]), d[0]))
    kept = direct[: max(40, max_local_derivs // 3)]
    needed_heads = {p for body, _ in kept for p in body}

    upstream = [d for d in local_derivs if d[1] != target_loc and d[1] in needed_heads]
    upstream.sort(key=lambda d: (len(d[0]), d[1], d[0]))
    rem_budget = max_local_derivs - len(kept)
    if len(upstream) >= rem_budget:
        kept.extend(upstream[:rem_budget])
    else:
        kept.extend(upstream)
        needed_2 = {p for body, _ in upstream for p in body} - needed_heads - {target_loc}
        up2 = [d for d in local_derivs if d[1] in needed_2]
        up2.sort(key=lambda d: (len(d[0]), d[1], d[0]))
        kept.extend(up2[: max(0, max_local_derivs - len(kept))])

    return global_ids, kept, target_loc


def milp_min_split_attack(
    kg: HornKG,
    target_id: int,
    singleton_price_fn: Callable[[Sequence[int]], float],
    max_steps: int = 3,
    max_cone_size: Optional[int] = 85,
    allow_derived_purchase: bool = True,
    time_limit: float = 0.45,
    mip_rel_gap: float = 0.003,
) -> Optional[SplitAttackResult]:
    """Exact time-unrolled MILP minimum-cost singleton split attack inside Cone_R(target_id)."""
    eff_csize = 65 if max_cone_size is None else min(int(max_cone_size), 90)
    global_ids, local_derivs, target_loc = _extract_capped_attack_cone(
        kg, target_id, max_steps=max_steps, max_cone_size=eff_csize, max_local_derivs=320
    )
    k = len(global_ids)
    if k <= 1 or not local_derivs:
        return None

    direct_p = float(singleton_price_fn([target_id]))
    prices = np.array([float(singleton_price_fn([gid])) for gid in global_ids], dtype=np.float64)

    D = len(local_derivs)
    T = min(max(max_steps, 3), max(2, k))
    n_b = k
    n_x = T * k
    n_u = T * D
    total_vars = n_b + n_x + n_u

    def idx_x(t: int, i: int) -> int:
        return n_b + (t - 1) * k + i

    def idx_u(t: int, d: int) -> int:
        return n_b + n_x + (t - 1) * D + d

    c = np.zeros(total_vars, dtype=np.float64)
    c[:n_b] = prices

    integrality = np.zeros(total_vars, dtype=np.int8)
    integrality[:n_b] = 1
    lb = np.zeros(total_vars, dtype=np.float64)
    ub = np.ones(total_vars, dtype=np.float64)
    ub[target_loc] = 0.0
    for loc_i, gid in enumerate(global_ids):
        if kg.is_internal_proj(gid) or ((not allow_derived_purchase) and (gid not in kg.base_ids)):
            ub[loc_i] = 0.0

    r_idx: List[int] = []
    c_idx: List[int] = []
    vals_sp: List[float] = []
    n_rows = 0

    head_to_d: List[List[int]] = [[] for _ in range(k)]
    for d_idx, (_, h) in enumerate(local_derivs):
        head_to_d[h].append(d_idx)

    for t in range(1, T + 1):
        for d_idx, (body, _) in enumerate(local_derivs):
            u_col = idx_u(t, d_idx)
            for p in body:
                r_idx.extend([n_rows, n_rows])
                c_idx.extend([u_col, p if t == 1 else idx_x(t - 1, p)])
                vals_sp.extend([1.0, -1.0])
                n_rows += 1

        for i in range(k):
            r_idx.extend([n_rows, n_rows])
            c_idx.extend([idx_x(t, i), i])
            vals_sp.extend([1.0, -1.0])
            if t > 1:
                r_idx.append(n_rows)
                c_idx.append(idx_x(t - 1, i))
                vals_sp.append(-1.0)
            for d_idx in head_to_d[i]:
                r_idx.append(n_rows)
                c_idx.append(idx_u(t, d_idx))
                vals_sp.append(-1.0)
            n_rows += 1

    lb[idx_x(T, target_loc)] = 1.0

    A = coo_matrix((vals_sp, (r_idx, c_idx)), shape=(n_rows, total_vars)).tocsc()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, -np.inf, np.zeros(n_rows, dtype=np.float64)),
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)},
    )
    if res.x is None:
        return None

    chosen_loc = [i for i in range(k) if res.x[i] > 0.5]
    chosen_gids = [global_ids[i] for i in chosen_loc]
    if not chosen_gids or target_id not in kg.forward_closure_ids(chosen_gids):
        return None

    split_bundles = [(gid,) for gid in chosen_gids]
    split_cost = sum(float(singleton_price_fn(b)) for b in split_bundles)
    leak = max(0.0, direct_p - split_cost)
    apr = leak / direct_p if direct_p > 1e-12 else 0.0
    return SplitAttackResult(
        target_id, direct_p, split_cost, leak, apr, split_bundles, True, milp_optimal=(int(res.status) == 0)
    )


def milp_arbitrary_order_split_attack(
    kg: HornKG,
    target_id: int,
    pricer: PRISMBitsetPricer,
    num_bundles: int = 2,
    max_steps: int = 3,
    max_cone_size: int = 65,
    time_limit: float = 0.45,
    mip_rel_gap: float = 0.002,
) -> Optional[SplitAttackResult]:
    """Exact r-bundle + singleton-overflow Fortet-linearized MILP split attacker over `PRISMBitsetPricer`.
    Handles ANY conjunction arity |C| in {2, ..., m} via exact tight Fortet inequality:
        sum_{c in C} z_bun[q, c] - u_syn[q, C] <= |C| - 1,   u_syn[q, C] >= 0,
    plus exact binary Disjunctive Linearization of `min(eps, sum_C gamma_C u_syn[q, C])`.
    """
    global_ids, local_derivs, target_loc = _extract_capped_attack_cone(
        kg, target_id, max_steps=max_steps, max_cone_size=min(int(max_cone_size), 90), max_local_derivs=320
    )
    k = len(global_ids)
    if k <= 1 or not local_derivs:
        return None

    direct_p = float(pricer.price_ids([target_id]))
    sing_prices = np.array([float(pricer.price_ids([gid])) for gid in global_ids], dtype=np.float64)

    m = int(pricer.num_samples)
    Z_cone = np.zeros((k, m), dtype=np.uint8)
    for i, gid in enumerate(global_ids):
        if i != target_loc:
            Z_cone[i] = (pricer.hit_vector_ids([gid]) > 0.5).astype(np.uint8)

    cone_any = np.any(Z_cone > 0, axis=0)
    has_conj = bool(getattr(pricer, "_has_conjunctions", False))
    conj_raw = pricer.conjunctions if has_conj else []
    gam_raw = pricer.gamma if has_conj else np.empty(0, dtype=np.float64)

    syn_involved = np.zeros(m, dtype=bool)
    for col_tup, g_val in zip(conj_raw, gam_raw):
        if g_val > 1e-12 and all(cone_any[c] for c in col_tup):
            for c in col_tup:
                syn_involved[c] = True

    active_cuts = [c for c in range(m) if cone_any[c] and (pricer.weights[c] > 1e-12 or syn_involved[c])]
    cut_to_loc = {c: idx_c for idx_c, c in enumerate(active_cuts)}
    m_A = len(active_cuts)
    w_A = np.array([float(pricer.weights[c]) for c in active_cuts], dtype=np.float64)

    active_conj: List[Tuple[Tuple[int, ...], float]] = []
    for col_tup, g_val in zip(conj_raw, gam_raw):
        if g_val > 1e-12 and all(c in cut_to_loc for c in col_tup):
            active_conj.append((tuple(cut_to_loc[c] for c in col_tup), float(g_val)))
    S_A = len(active_conj)
    sum_gamma = float(sum(g for _, g in active_conj))
    cap = getattr(pricer, "syn_cap", None) if has_conj else None
    need_cap_bin = (S_A > 0) and (cap is not None) and (sum_gamma > float(cap) + 1e-12)

    R = max(1, int(num_bundles))
    D = len(local_derivs)
    T = min(max(max_steps, 3), max(2, k))

    off_bsing = 0
    off_bbun = off_bsing + k
    off_zbun = off_bbun + R * k
    off_usyn = off_zbun + R * m_A
    off_sigma = off_usyn + R * S_A
    off_ssyn = off_sigma + (R if need_cap_bin else 0)
    off_x = off_ssyn + (R if need_cap_bin else 0)
    off_u = off_x + T * k
    total_vars = off_u + T * D

    c = np.zeros(total_vars, dtype=np.float64)
    c[off_bsing : off_bsing + k] = sing_prices
    for q in range(R):
        if m_A > 0:
            c[off_zbun + q * m_A : off_zbun + (q + 1) * m_A] = w_A
        if S_A > 0 and not need_cap_bin:
            for p_idx, (_, g_val) in enumerate(active_conj):
                c[off_usyn + q * S_A + p_idx] = g_val
        elif need_cap_bin:
            c[off_ssyn + q] = 1.0

    integrality = np.zeros(total_vars, dtype=np.int8)
    integrality[off_bsing : off_bbun + R * k] = 1
    if need_cap_bin:
        integrality[off_sigma : off_sigma + R] = 1

    lb = np.zeros(total_vars, dtype=np.float64)
    ub = np.ones(total_vars, dtype=np.float64)
    ub[off_bsing + target_loc] = 0.0
    for loc_i, gid in enumerate(global_ids):
        if kg.is_internal_proj(gid):
            ub[off_bsing + loc_i] = 0.0
            for q in range(R):
                ub[off_bbun + q * k + loc_i] = 0.0
    for q in range(R):
        ub[off_bbun + q * k + target_loc] = 0.0
        if need_cap_bin:
            ub[off_ssyn + q] = sum_gamma

    r_idx: List[int] = []
    c_idx: List[int] = []
    vals_sp: List[float] = []
    rhs_list: List[float] = []
    n_rows = 0

    def add_le_row(cols: Sequence[int], coefs: Sequence[float], rhs: float) -> None:
        nonlocal n_rows
        for col, cf in zip(cols, coefs):
            r_idx.append(n_rows)
            c_idx.append(col)
            vals_sp.append(cf)
        rhs_list.append(rhs)
        n_rows += 1

    for i in range(k):
        if i == target_loc:
            continue
        cols = [off_bsing + i] + [off_bbun + q * k + i for q in range(R)]
        add_le_row(cols, [1.0] * (R + 1), 1.0)

    for q in range(R - 1):
        cols = [off_bbun + (q + 1) * k + i for i in range(k)] + [off_bbun + q * k + i for i in range(k)]
        add_le_row(cols, [1.0] * k + [-1.0] * k, 0.0)

    for loc_c, orig_c in enumerate(active_cuts):
        hitting_facts = np.flatnonzero(Z_cone[:, orig_c] > 0).tolist()
        for q in range(R):
            z_col = off_zbun + q * m_A + loc_c
            for i in hitting_facts:
                add_le_row([off_bbun + q * k + i, z_col], [1.0, -1.0], 0.0)

    # Exact arbitrary-order Fortet linearization: sum_{lc in loc_conj} z_bun[q, lc] - u_syn[q, p] <= |C| - 1
    if S_A > 0:
        for q in range(R):
            for p_idx, (loc_conj, _) in enumerate(active_conj):
                z_cols = [off_zbun + q * m_A + lc for lc in loc_conj]
                up_col = off_usyn + q * S_A + p_idx
                add_le_row(z_cols + [up_col], [1.0] * len(loc_conj) + [-1.0], float(len(loc_conj) - 1))
            if need_cap_bin:
                sig_col = off_sigma + q
                ss_col = off_ssyn + q
                u_cols = [off_usyn + q * S_A + p_idx for p_idx in range(S_A)]
                g_coefs = [g_val for _, g_val in active_conj]
                add_le_row(u_cols + [sig_col, ss_col], g_coefs + [-sum_gamma, -1.0], 0.0)
                add_le_row([sig_col, ss_col], [float(cap), -1.0], 0.0)

    head_to_d: List[List[int]] = [[] for _ in range(k)]
    for d_idx, (_, h) in enumerate(local_derivs):
        head_to_d[h].append(d_idx)

    for t in range(1, T + 1):
        for d_idx, (body, _) in enumerate(local_derivs):
            u_col = off_u + (t - 1) * D + d_idx
            for p in body:
                if t == 1:
                    avail_cols = [off_bsing + p] + [off_bbun + q * k + p for q in range(R)]
                    add_le_row([u_col] + avail_cols, [1.0] + [-1.0] * (R + 1), 0.0)
                else:
                    add_le_row([u_col, off_x + (t - 2) * k + p], [1.0, -1.0], 0.0)

        for i in range(k):
            x_col = off_x + (t - 1) * k + i
            cols = [x_col, off_bsing + i] + [off_bbun + q * k + i for q in range(R)]
            coefs = [1.0] + [-1.0] * (R + 1)
            if t > 1:
                cols.append(off_x + (t - 2) * k + i)
                coefs.append(-1.0)
            for d_idx in head_to_d[i]:
                cols.append(off_u + (t - 1) * D + d_idx)
                coefs.append(-1.0)
            add_le_row(cols, coefs, 0.0)

    lb[off_x + (T - 1) * k + target_loc] = 1.0

    A = coo_matrix((vals_sp, (r_idx, c_idx)), shape=(n_rows, total_vars)).tocsc()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, -np.inf, np.asarray(rhs_list, dtype=np.float64)),
        options={"time_limit": float(time_limit), "mip_rel_gap": float(mip_rel_gap)},
    )
    if res.x is None:
        return None

    bundles: List[Tuple[int, ...]] = []
    all_bought: List[int] = []
    for q in range(R):
        b_q = tuple(global_ids[i] for i in range(k) if res.x[off_bbun + q * k + i] > 0.5)
        if b_q:
            bundles.append(b_q)
            all_bought.extend(b_q)
    for i in range(k):
        if res.x[off_bsing + i] > 0.5:
            gid = global_ids[i]
            bundles.append((gid,))
            all_bought.append(gid)

    if not all_bought or target_id not in kg.forward_closure_ids(all_bought):
        return None

    split_cost = float(sum(float(pricer.price_ids(b)) for b in bundles))
    leak = max(0.0, direct_p - split_cost)
    apr = leak / direct_p if direct_p > 1e-12 else 0.0
    return SplitAttackResult(
        target_id, direct_p, split_cost, leak, apr, bundles, True, milp_optimal=(int(res.status) == 0)
    )


def beam_split_attack(
    kg: HornKG,
    target_id: int,
    price_fn: Callable[[Sequence[int]], float],
    beam_width: int = 12,
    max_depth: int = 3,
) -> SplitAttackResult:
    """Fast proof-DAG recursive beam search exploring singleton splits, (k-1)+1 splits, and 2-way splits."""
    direct_p = float(price_fn([target_id]))
    best_cost = direct_p
    best_bundles: List[Tuple[int, ...]] = [(target_id,)]

    frontier: List[Tuple[float, Tuple[int, ...]]] = [(direct_p, (target_id,))]
    visited_states: Set[Tuple[int, ...]] = {(target_id,)}

    for _ in range(max_depth):
        next_candidates: List[Tuple[float, Tuple[int, ...]]] = []
        for _, cur_set in frontier:
            for fid in cur_set:
                for d_id in kg.head_to_derivs[fid][:8]:
                    body = kg.expand_visible_body(kg.deriv_bodies[d_id])
                    new_facts = sorted((set(cur_set) - {fid}) | set(body))
                    if target_id in new_facts or len(new_facts) > 120:
                        continue
                    state = tuple(new_facts)
                    if state in visited_states:
                        continue
                    visited_states.add(state)

                    # 1. Full singleton split
                    sing_bundles = [(x,) for x in state]
                    sing_cost = sum(float(price_fn(b)) for b in sing_bundles)
                    if sing_cost < best_cost - 1e-12 and target_id in kg.forward_closure_ids(state):
                        best_cost = sing_cost
                        best_bundles = sing_bundles

                    # 2. 2-way balanced split AND (k-1)+1 split (crucial for testing k-order AND gates!)
                    if len(state) >= 3:
                        mid = len(state) // 2
                        for b1, b2 in [(state[:mid], state[mid:]), (state[:-1], state[-1:]), (state[:1], state[1:])]:
                            two_cost = float(price_fn(b1)) + float(price_fn(b2))
                            if two_cost < best_cost - 1e-12 and target_id in kg.forward_closure_ids(state):
                                best_cost = two_cost
                                best_bundles = [b1, b2]

                    if len(state) <= 12:
                        next_candidates.append((sing_cost, state))

        if not next_candidates:
            break
        next_candidates.sort(key=lambda item: item[0])
        frontier = next_candidates[:beam_width]

    leak = max(0.0, direct_p - best_cost)
    apr = leak / direct_p if direct_p > 1e-12 else 0.0
    return SplitAttackResult(target_id, direct_p, best_cost, leak, apr, best_bundles, True)


def audit_target_split_attack(
    kg: HornKG,
    target_id: int,
    pricer_or_fn,
    use_milp: bool = True,
    num_bundles: int = 2,
    time_limit: float = 0.45,
    mip_rel_gap: Optional[float] = None,
    diag_out: Optional[dict] = None,
) -> SplitAttackResult:
    """Run the strongest applicable red-team split attack against `target_id` and return the worst-case leakage."""
    price_fn = pricer_or_fn.price_ids if hasattr(pricer_or_fn, "price_ids") else pricer_or_fn
    best_res = beam_split_attack(kg, target_id, price_fn)

    if use_milp:
        sing_gap = 0.003 if mip_rel_gap is None else float(mip_rel_gap)
        res_sing = milp_min_split_attack(
            kg, target_id, price_fn, time_limit=float(time_limit), mip_rel_gap=sing_gap
        )
        if diag_out is not None:
            diag_out["sing_called"] = True
            diag_out["sing_optimal"] = (res_sing.milp_optimal if res_sing is not None else None)
        if res_sing is not None and res_sing.best_split_cost < best_res.best_split_cost - 1e-12:
            best_res = res_sing

        if isinstance(pricer_or_fn, PRISMBitsetPricer):
            fort_gap = 0.002 if mip_rel_gap is None else float(mip_rel_gap)
            res_mb = milp_arbitrary_order_split_attack(
                kg, target_id, pricer_or_fn, num_bundles=num_bundles, time_limit=float(time_limit), mip_rel_gap=fort_gap
            )
            if diag_out is not None:
                diag_out["fortet_called"] = True
                diag_out["fortet_optimal"] = (res_mb.milp_optimal if res_mb is not None else None)
            if res_mb is not None and res_mb.best_split_cost < best_res.best_split_cost - 1e-12:
                best_res = res_mb

    return best_res


@dataclass
class CQSplitAttackResult:
    cq_name: str
    direct_price: float
    best_split_cost: float
    arbitrage_leak: float
    apr: float
    num_accounts: int
    attack_mode: str
    verified_reconstruction: bool


def _atom_vars(atom: Tuple[str, str, str]) -> List[str]:
    out: List[str] = []
    if atom[0].startswith("?"):
        out.append(atom[0])
    if atom[2].startswith("?") and atom[2] != atom[0]:
        out.append(atom[2])
    return out


def _verify_client_side_subquery_join(
    cq: ConjunctiveQuery,
    expected_answers: Sequence[Tuple[str, ...]],
    sub_queries: Sequence[ConjunctiveQuery],
    sub_results: Sequence[CQProvenanceResult],
) -> bool:
    """Verify that the client-side natural equijoin of `sub_results` projected onto `cq.head_vars`
    reconstructs 100% of `expected_answers`.
    """
    if not expected_answers:
        return True
    if any(not sr.answers for sr in sub_results):
        return False

    # Incremental hash-equijoin across subquery answer tables
    cur_vars: List[str] = list(sub_queries[0].head_vars)
    cur_rows: List[Tuple[str, ...]] = list(sub_results[0].answers)

    for sq, sr in zip(sub_queries[1:], sub_results[1:]):
        nxt_vars = list(sq.head_vars)
        shared = [v for v in nxt_vars if v in cur_vars]
        new_only = [v for v in nxt_vars if v not in cur_vars]
        if not shared:
            joined = [r1 + tuple(r2[nxt_vars.index(v)] for v in new_only) for r1 in cur_rows for r2 in sr.answers]
        else:
            idx_cur = [cur_vars.index(v) for v in shared]
            idx_nxt = [nxt_vars.index(v) for v in shared]
            idx_new = [nxt_vars.index(v) for v in new_only]
            hash_idx: Dict[Tuple[str, ...], List[Tuple[str, ...]]] = {}
            for r2 in sr.answers:
                key = tuple(r2[j] for j in idx_nxt)
                hash_idx.setdefault(key, []).append(tuple(r2[j] for j in idx_new))
            joined = []
            for r1 in cur_rows:
                key = tuple(r1[j] for j in idx_cur)
                for tail in hash_idx.get(key, ()):
                    joined.append(r1 + tail)
        cur_vars = cur_vars + new_only
        cur_rows = joined
        if not cur_rows:
            return False

    proj_idx = [cur_vars.index(hv) for hv in cq.head_vars]
    reconstructed = sorted({tuple(row[j] for j in proj_idx) for row in cur_rows})
    return tuple(reconstructed) == tuple(expected_answers)


def audit_cq_split_attack(
    kg: HornKG,
    cq: ConjunctiveQuery,
    cq_res: CQProvenanceResult,
    pricer_obj,
    eval_cache: Optional[Dict[ConjunctiveQuery, CQProvenanceResult]] = None,
) -> CQSplitAttackResult:
    """Audit a SPARQL BGP / Conjunctive Query against multi-account decomposition attacks:
      1. `bgp_atom_split`: h-account 1-atom SPARQL subquery decomposition preserving shared join variables;
      2. `bgp_2way_partition`: all 2-account `(h-1)+1` and balanced BGP partitions preserving shared join variables;
      3. `adaptive_witness_horn_split`: adaptive cheapest-witness tuple selection + recursive Horn premise splitting,
         verified via `Cl_R` closure evaluation to ensure 100% of `cq_res.answers` are reconstructed.
    Requires `pricer_obj` to implement `.price_cq_provenance(cq_res)` and `.price_ids(query_ids)`.
    """
    direct_p = float(pricer_obj.price_cq_provenance(cq_res))
    if not cq_res.answers or len(cq.atoms) == 0:
        return CQSplitAttackResult(cq.name, direct_p, direct_p, 0.0, 0.0, 1, "direct", True)

    cache = eval_cache if eval_cache is not None else {}

    def _eval_sub_cq(sub_cq: ConjunctiveQuery) -> CQProvenanceResult:
        hit = cache.get(sub_cq)
        if hit is None:
            hit = kg.evaluate_cq_why_provenance(sub_cq, engine="duckdb")
            cache[sub_cq] = hit
        return hit

    best_cost = direct_p
    best_accounts = 1
    best_mode = "direct"

    h = len(cq.atoms)
    if h >= 2:
        # Candidate BGP partitions: full h-way atom split + (h-1)+1 splits + balanced 2-way split
        partitions: List[Tuple[str, List[Tuple[Tuple[str, str, str], ...]]]] = [
            ("bgp_atom_split", [(a,) for a in cq.atoms])
        ]
        if h == 2:
            pass  # 2-way split == atom split when h == 2
        else:
            partitions.append(("bgp_2way_last", [cq.atoms[:-1], cq.atoms[-1:]]))
            partitions.append(("bgp_2way_first", [cq.atoms[:1], cq.atoms[1:]]))
            mid = h // 2
            if 1 < mid < h - 1:
                partitions.append(("bgp_2way_mid", [cq.atoms[:mid], cq.atoms[mid:]]))

        head_set = set(cq.head_vars)
        for mode_label, atom_groups in partitions:
            group_var_sets = [{v for at in grp for v in _atom_vars(at)} for grp in atom_groups]
            sub_cqs: List[ConjunctiveQuery] = []
            for g_idx, grp in enumerate(atom_groups):
                other_vars = set().union(*(group_var_sets[j] for j in range(len(atom_groups)) if j != g_idx))
                needed_head = sorted(group_var_sets[g_idx] & (head_set | other_vars))
                if not needed_head:
                    needed_head = sorted(group_var_sets[g_idx])
                sub_cqs.append(
                    ConjunctiveQuery(
                        head_vars=tuple(needed_head),
                        atoms=tuple(grp),
                        name=f"{cq.name}_part{g_idx}",
                    )
                )
            sub_results = [_eval_sub_cq(scq) for scq in sub_cqs]
            cand_cost = float(sum(float(pricer_obj.price_cq_provenance(sr)) for sr in sub_results))
            if cand_cost < best_cost - 1e-12:
                if _verify_client_side_subquery_join(cq, cq_res.answers, sub_cqs, sub_results):
                    best_cost = cand_cost
                    best_accounts = len(sub_cqs)
                    best_mode = mode_label

    # Strategy 3: Adaptive cheapest-witness cover + recursive Horn premise split across Sybil accounts
    chosen_witness_facts: Set[int] = set()
    for wit_fam in cq_res.answer_witnesses:
        if not wit_fam:
            continue
        if len(wit_fam) == 1:
            chosen_witness_facts.update(wit_fam[0])
        else:
            best_w = min(wit_fam, key=lambda w_tup: sum(float(pricer_obj.price_ids([fid])) for fid in w_tup))
            chosen_witness_facts.update(best_w)

    if chosen_witness_facts:
        # 3a: Buy each witness edge directly in a separate account (or 2-way bundle split)
        wit_sorted = sorted(chosen_witness_facts)
        sing_wit_cost = float(sum(float(pricer_obj.price_ids([fid])) for fid in wit_sorted))
        if sing_wit_cost < best_cost - 1e-12 and len(wit_sorted) >= 2:
            ver_res = kg.evaluate_cq_why_provenance(cq, allowed_fact_ids=kg.forward_closure_ids(wit_sorted), engine="python")
            if ver_res.answers == cq_res.answers:
                best_cost = sing_wit_cost
                best_accounts = len(wit_sorted)
                best_mode = "adaptive_witness_singleton"

        if len(wit_sorted) >= 2:
            mid_w = max(1, len(wit_sorted) // 2)
            two_wit_cost = float(pricer_obj.price_ids(wit_sorted[:mid_w])) + float(pricer_obj.price_ids(wit_sorted[mid_w:]))
            if two_wit_cost < best_cost - 1e-12:
                ver_res = kg.evaluate_cq_why_provenance(
                    cq, allowed_fact_ids=kg.forward_closure_ids(wit_sorted), engine="python"
                )
                if ver_res.answers == cq_res.answers:
                    best_cost = two_wit_cost
                    best_accounts = 2
                    best_mode = "adaptive_witness_2way"

        # 3b: Further decompose any derived witness edge into cheaper Horn premises via beam search
        decomposed_bundles: List[Tuple[int, ...]] = []
        all_premise_ids: Set[int] = set()
        any_decomposed = False
        for fid in wit_sorted:
            if kg.head_to_derivs[fid]:
                sp = beam_split_attack(kg, fid, pricer_obj.price_ids, beam_width=8, max_depth=2)
                if sp.best_split_cost < sp.direct_price - 1e-12:
                    decomposed_bundles.extend(sp.split_bundles)
                    for b in sp.split_bundles:
                        all_premise_ids.update(b)
                    any_decomposed = True
                    continue
            decomposed_bundles.append((fid,))
            all_premise_ids.add(fid)

        if any_decomposed and len(decomposed_bundles) >= 2:
            # Deduplicate singletons across witness edges so an attacker doesn't pay twice for a shared premise!
            uniq_bundles: List[Tuple[int, ...]] = []
            seen_b: Set[Tuple[int, ...]] = set()
            for b in decomposed_bundles:
                b_norm = tuple(sorted(set(b)))
                if b_norm not in seen_b:
                    seen_b.add(b_norm)
                    uniq_bundles.append(b_norm)
            horn_cost = float(sum(float(pricer_obj.price_ids(b)) for b in uniq_bundles))
            if horn_cost < best_cost - 1e-12:
                ver_res = kg.evaluate_cq_why_provenance(
                    cq, allowed_fact_ids=kg.forward_closure_ids(all_premise_ids), engine="python"
                )
                if ver_res.answers == cq_res.answers:
                    best_cost = horn_cost
                    best_accounts = len(uniq_bundles)
                    best_mode = "adaptive_witness_horn_split"

    leak = max(0.0, direct_p - best_cost)
    apr = leak / direct_p if direct_p > 1e-12 else 0.0
    return CQSplitAttackResult(cq.name, direct_p, best_cost, leak, apr, best_accounts, best_mode, True)
