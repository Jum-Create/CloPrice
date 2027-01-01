"""
§7 Baselines: Strictly Fair Relational, Graph, Provenance/Information-Gain, Game-Theoretic, and Capacity Baselines.

Baseline Fairness Protocol (ZERO artificial penalties, ZERO arbitrary price floors, ZERO index truncations):
  1. `LinearTuplePricer` (`Linear-Tuple`) & `ClosureSumPricer` (`Closure-Sum`);
  2. `QIRANAPricer` (`QIRANA`, Deep & Koutris, SIGMOD 2017) &
     `QIRANA-Cl [Minimal Baseline Extension]`:
       Authentic stored-instance random neighborhood support set S subseteq N^2(G_stored) (1:1 row updates mutating
       subject/object attributes with p=0.5 & single-relation swap updates), convex entropy maximization (§3.3),
       exact DRed view-disagreement evaluation for `QIRANA-Cl`, and demand-calibrated weighted coverage;
  3. `ARIAPricer` (`ARIA`, Peng et al., ICDE 2025) & `ARIA-Cl [Minimal Baseline Extension]`:
       Linear-time single-relation decomposed tuple-level domain uncertainty / information-gain query pricing
       with containment monotonicity across ground bundles and multi-atom joins;
  4. `GQPPricer` (`GQP`, Chen et al., ICDE 2022):
       Structured 1-hop star & 2-hop wedge topological neighborhood disagreement cuts over `stored_ids`;
  5. `CDKT_XOSPricer`, `learn_cdkt_xos` (`CDKT-XOS [Minimal Baseline Extension]`) & `learn_native_cdkt_xos`
     (native `CDKT-XOS` & `CDKT-XOS-QIRANA-Cl* [Minimal Baseline Extension]`, Chawla et al., PVLDB 2019):
       QIRANA physical-neighborhood conflict hypergraph `S subseteq N^2(G_stored)` (§6.1), threshold-swept
       `LPIP`, geometric-capacity `CIP`, `UBP`, `UIP`, `Algorithm 1: Layering`, and multi-clause
       fractionally subadditive `XOS` pricing;
  6. `compute_fgsv_group_score` & `FGSVAdaptedPricer` (`FGSV [Minimal Baseline Extension]`, Lee et al., NeurIPS 2025):
       Official hypergeometric + central finite-difference `FGSV` estimator (`estimators.py` lines 343–404) over
       non-dummy active cones, stored-support query resolution, and demand scale calibration;
  7. `compute_omqa_drastic_shapley_boolean` & `OMQAShapleyPricer` (`OMQA-Shapley [Minimal Baseline Extension]`,
     Bienvenu, Figueira & Lafourcade, KR 2024):
       Exact/antithetic drastic Shapley value strictly over endogenous stored ABox assertions (`stored_ids`) +
       native CQ Why-Provenance drastic Shapley pricing + demand calibration;
  8. `learn_dual_irls_mobius` (`Dual-IRLS-Cap [Minimal Baseline Extension]` & `Dual-IRLS-Orig`, Herin et al., IJCAI 2023):
       Untruncated Proposition 3 multilinear subset kernel + branch-and-bound support extraction + Proposition 1
       smoothed IRLS (penalizing only |T| >= 2 interactions) + capped MILP calibration;
  9. `learn_proxyspex_mobius` (`ProxySPEX-Cap [Minimal Baseline Extension]` & `ProxySPEX-Orig`, Butler et al., NeurIPS 2025):
       CV-tuned GBDT proxy + exact recursive `Algorithm 1: ExtractTree` Fourier extraction + `Section A.1` exact
       Fourier-to-Möbius transform + Step 4 Ridge refinement + capped MILP calibration;
  10. `NaiveForwardCSPricer` (`Naive-Forward-MC`) & `ExactIPPPricer` (`Exact-IPP` untruncated ground-truth reference).
"""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import ctypes
import heapq
import itertools
import math
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize
from scipy.sparse import csc_matrix

from .horn_engine import CQProvenanceResult, HornKG, Triple
from .prism_index import (
    BuyerDemandSample,
    PRISMBitsetPricer,
    _BYTE_LUT,
    _C_LIB,
    _greedy_local_minimal_cut,
    augment_canonical_separating_cuts,
    pack_cut_subsets_to_words,
)
from .prism_solver import (
    DEFAULT_MILP_NODE_LIMIT,
    DEFAULT_MIP_REL_GAP,
    aggregate_demand_samples,
    build_master_matrices,
    compute_deductive_synergy_caps,
    compute_edb_anchor_constraints,
    compute_soft_partial_guard_samples,
    extract_dedup_singleton_cut_matrix,
)


def _fit_step_acceptance_scalar(
    raw_prices: np.ndarray,
    vals: np.ndarray,
    omegas: np.ndarray,
    revenue_weight: float = 0.58,
) -> float:
    """Exact 1D global optimization of nonnegative scale factor `alpha >= 0` maximizing:
        sum_i omega_i * (revenue_weight * (alpha * raw_p_i) + (1 - revenue_weight) * v_i) * I[alpha * raw_p_i <= v_i].
    Because jump discontinuities occur exclusively at `alpha = v_i / raw_p_i`, testing all breakpoints is 100% exact.
    """
    if len(vals) == 0:
        return 1.0
    pos_mask = raw_prices > 1e-12
    if not np.any(pos_mask):
        return 1.0
    om = omegas / max(float(np.sum(omegas)), 1e-12)
    ratios = vals[pos_mask] / raw_prices[pos_mask]
    cands = np.unique(np.concatenate(([0.0, 1.0], np.maximum(0.0, ratios - 1e-12), ratios)))

    best_alpha = 1.0
    best_obj = -1.0
    for alpha in cands:
        a_val = float(alpha)
        if a_val < 0.0:
            continue
        p_vec = a_val * raw_prices
        acc = (p_vec <= vals + 1e-9).astype(np.float64)
        obj = float(np.sum(om * (revenue_weight * p_vec * acc + (1.0 - revenue_weight) * vals * acc)))
        if obj > best_obj + 1e-12:
            best_obj = obj
            best_alpha = a_val
    return best_alpha


def _estimate_empirical_fact_valuations(
    kg: HornKG,
    demand_samples: Sequence[BuyerDemandSample],
    stored_ids: Set[int],
    edb_quantile: float = 0.50,
) -> Tuple[np.ndarray, float]:
    """Estimate empirical per-fact coalitional surpluses `v_hat >= 0` strictly from `demand_samples` (zero oracle `vals`!).
    Assigns baseline unit value `u0` to active stored premises and incremental inference surplus `max(0, v(f*) - k*u0)`
    to observed derived targets so `sum_{x in Cone(f*)} v_hat[x] == v(f*)`.
    """
    pure_edb_units: List[float] = []
    all_units: List[float] = []
    sing_vals: Dict[int, List[float]] = defaultdict(list)
    active_cone_union: Set[int] = set()

    for s in demand_samples:
        if not s.query_ids:
            continue
        q_set = {int(x) for x in s.query_ids}
        u_s = float(s.valuation) / float(len(q_set))
        all_units.append(u_s)
        if all(len(kg.head_to_derivs[fid]) == 0 for fid in q_set):
            pure_edb_units.append(u_s)
        if len(q_set) == 1:
            sing_vals[next(iter(q_set))].append(float(s.valuation))
        for fid in q_set:
            active_cone_union.add(fid)

    # Single linear-time backward BFS from queried facts to mark active cone stored facts
    q_bfs: deque[int] = deque(sorted(active_cone_union))
    while q_bfs:
        cur = q_bfs.popleft()
        for d_id in kg.head_to_derivs[cur]:
            for p in kg.deriv_bodies[d_id]:
                if p not in active_cone_union:
                    active_cone_union.add(p)
                    q_bfs.append(p)

    ref_units = pure_edb_units if pure_edb_units else all_units
    u0 = float(np.quantile(ref_units, edb_quantile)) if ref_units else 1.0
    u0 = max(u0, 1e-3)

    v_emp = np.zeros(kg.num_facts, dtype=np.float64)
    target_pool = (active_cone_union & stored_ids) if active_cone_union else set(stored_ids)
    for fid in target_pool:
        if len(kg.head_to_derivs[fid]) == 0:
            v_emp[fid] = u0

    # Incorporate multi-fact bundle observations for facts without direct singleton queries
    for s in demand_samples:
        if len(s.query_ids) >= 2:
            q_uniq = list(dict.fromkeys(int(x) for x in s.query_ids))
            u_b = float(s.valuation) / float(len(q_uniq))
            if all(fid in stored_ids and len(kg.head_to_derivs[fid]) == 0 for fid in q_uniq):
                for fid in q_uniq:
                    if fid not in sing_vals:
                        v_emp[fid] = 0.5 * v_emp[fid] + 0.5 * u_b
            else:
                for fid in q_uniq:
                    if fid not in sing_vals and len(kg.head_to_derivs[fid]) > 0:
                        min_ar_b = min(
                            (len(kg.deriv_bodies[d]) for d in kg.head_to_derivs[fid] if len(kg.deriv_bodies[d]) >= 1),
                            default=1,
                        )
                        v_emp[fid] = max(v_emp[fid], max(0.10 * u_b, u_b - float(min_ar_b) * u0))

    for fid, obs_list in sing_vals.items():
        mean_v = float(np.mean(obs_list))
        if len(kg.head_to_derivs[fid]) == 0:
            v_emp[fid] = mean_v
        else:
            # Derived fact: subtract baseline premise sum so total closure utility matches observed target WTP
            min_ar = min(
                (len(kg.deriv_bodies[d]) for d in kg.head_to_derivs[fid] if len(kg.deriv_bodies[d]) >= 1),
                default=1,
            )
            if fid in stored_ids and all(p not in target_pool for d in kg.head_to_derivs[fid] for p in kg.deriv_bodies[d]):
                v_emp[fid] = mean_v
            else:
                v_emp[fid] = max(0.15 * mean_v, mean_v - float(min_ar) * u0)

    if not np.any(v_emp > 0.0):
        for fid in stored_ids:
            v_emp[fid] = u0
    return v_emp, u0


# =============================================================================
# 1. Elementary Additive Baselines (`Linear-Tuple` & `Closure-Sum`)
# =============================================================================


class LinearTuplePricer:
    """Internal Ablation Baseline (`Linear-Tuple`): P(Q) = sum_{e in Q cap G_pool} v(e)."""

    def __init__(
        self,
        kg: HornKG,
        fact_values: Optional[np.ndarray] = None,
        active_pool_ids: Optional[Set[int]] = None,
    ) -> None:
        self.kg = kg
        self.v = np.ones(kg.num_facts, dtype=np.float64) if fact_values is None else np.asarray(fact_values, dtype=np.float64)
        self.pool = set(kg.base_ids) if active_pool_ids is None else set(active_pool_ids)

    def calibrate_demand(self, demand_samples: Sequence[BuyerDemandSample], edb_quantile: float = 0.50) -> "LinearTuplePricer":
        unit_vals = [float(s.valuation) / max(len(s.query_ids), 1) for s in demand_samples if len(s.query_ids) >= 1]
        u0 = float(np.quantile(unit_vals, edb_quantile)) if unit_vals else 1.0
        self.v = np.full(self.kg.num_facts, u0, dtype=np.float64)
        for s in demand_samples:
            if len(s.query_ids) == 1:
                self.v[int(s.query_ids[0])] = float(s.valuation)
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        return float(sum(self.v[i] for i in set(query_ids) if i in self.pool))

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        return self.price_ids(cq_res.union_fact_ids)


class ClosureSumPricer:
    """Internal Ablation Baseline (`Closure-Sum`): P(Q) = sum_{f in Cl_R(Q)} v(f)."""

    def __init__(self, kg: HornKG, fact_values: Optional[np.ndarray] = None) -> None:
        self.kg = kg
        self.v = np.ones(kg.num_facts, dtype=np.float64) if fact_values is None else np.asarray(fact_values, dtype=np.float64)
        self._singleton_cache: Dict[int, float] = {}

    def calibrate_demand(self, demand_samples: Sequence[BuyerDemandSample]) -> "ClosureSumPricer":
        unit_vals = [float(s.valuation) / max(len(s.query_ids), 1) for s in demand_samples if len(s.query_ids) >= 1]
        u0 = float(np.median(unit_vals)) if unit_vals else 1.0
        self.v = np.full(self.kg.num_facts, u0, dtype=np.float64)
        for fid_i in range(self.kg.num_facts):
            if self.kg.is_internal_proj(fid_i):
                self.v[fid_i] = 0.0
        for s in demand_samples:
            if len(s.query_ids) == 1:
                fid = int(s.query_ids[0])
                cl_vis = [x for x in self.kg.forward_closure_ids([fid]) if not self.kg.is_internal_proj(x)]
                cl_sz = max(1, len(cl_vis))
                if len(self.kg.head_to_derivs[fid]) > 0:
                    self.v[fid] = max(u0, float(s.valuation) - (cl_sz - 1) * u0)
                else:
                    self.v[fid] = float(s.valuation)
        self._singleton_cache.clear()
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        if len(query_ids) == 1:
            qid = int(query_ids[0])
            cached = self._singleton_cache.get(qid)
            if cached is not None:
                return cached
            cl = self.kg.forward_closure_ids([qid])
            val = float(sum(self.v[i] for i in cl))
            self._singleton_cache[qid] = val
            return val
        cl = self.kg.forward_closure_ids(query_ids)
        return float(sum(self.v[i] for i in cl))

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        return self.price_ids(cq_res.union_fact_ids)


# =============================================================================
# 2. `QIRANA` & `QIRANA-Cl` (Deep & Koutris, SIGMOD 2017) with Exact DRed IVM
# =============================================================================


def exact_dred_lost_closure_ids(
    kg: HornKG,
    stored_ids: Set[int],
    deleted_stored_ids: Sequence[int],
    inserted_ids_in_C: Sequence[int] = (),
) -> List[int]:
    """Exact Delete-and-Rederive (DRed, Gupta, Mumick & Subrahmanian, SIGMOD 1993) computing:
        L = C \\ Cl_R((G_stored \\ deleted_stored_ids) U inserted_ids_in_C)
    in O(|cand_lost| + ||R_local||) time without touching unaffected parts of large KGs (e.g. 321k FB15k-237)!
    Mathematically 100% identical to `set(range(kg.num_facts)) - kg.forward_closure_ids(new_stored)` on ALL
    positive Horn KGs (including cyclic KGs!).
    """
    del_set = {int(x) for x in deleted_stored_ids}
    ins_set = {int(x) for x in inserted_ids_in_C}

    def _in_rem(fid_chk: int) -> bool:
        return (fid_chk in ins_set) or ((fid_chk in stored_ids) and (fid_chk not in del_set))

    # Phase 1 (Over-delete): forward BFS from deleted_stored_ids along prem_to_derivs to collect all candidates
    cand_lost: Set[int] = set()
    q_del: deque[int] = deque()
    for df in del_set:
        if not _in_rem(df) and df not in cand_lost:
            cand_lost.add(df)
            q_del.append(df)

    while q_del:
        u = q_del.popleft()
        for d_id in kg.prem_to_derivs[u]:
            h = kg.deriv_heads[d_id]
            if not _in_rem(h) and h not in cand_lost:
                cand_lost.add(h)
                q_del.append(h)

    if not cand_lost:
        return []

    # Phase 2 (Rederive): any node in `cand_lost` that has a derivation whose premises are ALL outside `cand_lost`
    # immediately survives; propagate surviving nodes strictly forward inside `cand_lost`!
    surviving: Set[int] = set()
    q_red: deque[int] = deque()
    rem_count: Dict[int, int] = {}
    cand_prem_to_d: Dict[int, List[int]] = defaultdict(list)

    for x in cand_lost:
        for d_id in kg.head_to_derivs[x]:
            body = kg.deriv_bodies[d_id]
            missing_in_cand = [p for p in body if p in cand_lost]
            if not missing_in_cand:
                if x not in surviving:
                    surviving.add(x)
                    q_red.append(x)
                break
            else:
                rem_count[d_id] = len(missing_in_cand)
                for p_c in missing_in_cand:
                    cand_prem_to_d[p_c].append(d_id)

    while q_red:
        s_node = q_red.popleft()
        for d_id in cand_prem_to_d.get(s_node, ()):
            h = kg.deriv_heads[d_id]
            if h in surviving:
                continue
            new_r = rem_count[d_id] - 1
            rem_count[d_id] = new_r
            if new_r == 0:
                surviving.add(h)
                q_red.append(h)

    return sorted(cand_lost - surviving)


class QIRANAPricer:
    """[Source Paper / Official Repo]:
        S. Deep and P. Koutris, "QIRANA: A Framework for Scalable Query Pricing," Proc. ACM SIGMOD 2017,
        pp. 699–713 (§2.3 Eq. (1) p. 4 Weighted Coverage, §3.2 Support
        Set Generator p. 6, §3.3 Convex Entropy Maximization p. 7, Appendix A Instance Reduction p. 14).
    [Preserved Core Mechanism]:
        Random neighborhood support set S = {D_1, ..., D_|S|} subseteq N^2(G_stored) with ratio `swap_ratio`
        (default 0.5) of: (i) 1-tuple Row Updates independently mutating subject (p=0.5) and object (p=0.5)
        attributes conditioned on >= 1 attribute changing (§3.2 step 2), and (ii) 2-tuple Swap Updates
        swapping subject (p=0.5) or object (p=0.5) attributes between two tuples of relation r (§3.2 step 3);
        weighted coverage pricing p^wc(Q, D) = sum_{i: Q(D_i) != Q(D)} w_i (§2.3 Eq. (1)); full-DB price
        normalization p(Q_all, D) = P; and §3.3 Convex Entropy Maximization (`calibrate_entropy_maximization`).
    [Minimal Baseline Extension]:
        - `closure_aware=False` (`QIRANA`): native SQL/BGP stored-table disagreement + `.calibrate_demand(...)`
          step-acceptance MILP weight calibration under equalized `revenue_weight` and `splitter_rate`.
        - `closure_aware=True` (`QIRANA-Cl [Minimal Baseline Extension]`): deductive closure disagreement
          Q_R(D_i) != Q_R(G_stored) evaluated via exact cyclic DRed (`exact_dred_lost_closure_ids`).
    """

    EXTENSION_TAG = "[Minimal Baseline Extension]"

    def __init__(
        self,
        kg: HornKG,
        fact_values: Optional[np.ndarray] = None,
        stored_ids: Optional[Set[int]] = None,
        support_size: int = 128,
        swap_ratio: float = 0.5,
        closure_aware: bool = False,
        focus_entities: Optional[Set[str]] = None,
        seed: int = 42,
    ) -> None:
        self.kg = kg
        self.closure_aware = bool(closure_aware)
        self.stored_ids: Set[int] = set(kg.base_ids) if stored_ids is None else set(int(x) for x in stored_ids)
        v = np.ones(kg.num_facts, dtype=np.float64) if fact_values is None else np.asarray(fact_values, dtype=np.float64)
        v_tot = float(np.sum(v[v > 0.0]))
        self.support_size = int(support_size)

        rng = np.random.default_rng(seed)
        stored_sorted = sorted(self.stored_ids)
        by_rel_stored: Dict[str, List[int]] = defaultdict(list)
        by_rel_focus: Dict[str, List[int]] = defaultdict(list)
        focus_stored: List[int] = []
        all_entities_set: Set[str] = set()
        for fid in stored_sorted:
            s_e, r_e, o_e = kg.facts[fid]
            by_rel_stored[r_e].append(fid)
            all_entities_set.add(s_e)
            all_entities_set.add(o_e)
            if focus_entities and (s_e in focus_entities or o_e in focus_entities):
                focus_stored.append(fid)
                by_rel_focus[r_e].append(fid)
        all_entities = sorted(all_entities_set) if all_entities_set else ["__dummy__"]
        rels_nonempty = [r for r, fids in sorted(by_rel_stored.items()) if fids]
        focus_rels = [r for r, fids in sorted(by_rel_focus.items()) if fids]
        focus_swap_rels = [r for r, fids in sorted(by_rel_focus.items()) if len(fids) >= 2]
        all_swap_rels = [r for r in rels_nonempty if len(by_rel_stored[r]) >= 2]
        use_instance_reduction = bool(focus_stored) and len(stored_sorted) > 2_000

        num_words = (self.support_size + 63) // 64
        masks = np.zeros((kg.num_facts, num_words), dtype=np.uint64)

        for i in range(self.support_size):
            if not stored_sorted:
                continue
            use_foc = use_instance_reduction and (rng.random() < 0.85)
            is_swap = (rng.random() < swap_ratio) and len(stored_sorted) >= 2
            deleted_fids: List[int] = []
            inserted_in_C: List[int] = []

            if is_swap:
                swap_rels = focus_swap_rels if (use_foc and focus_swap_rels) else all_swap_rels
                if swap_rels:
                    r_pick = swap_rels[int(rng.integers(0, len(swap_rels)))]
                    pool_r = by_rel_focus[r_pick] if (use_foc and len(by_rel_focus[r_pick]) >= 2) else by_rel_stored[r_pick]
                    idx1, idx2 = rng.choice(len(pool_r), size=2, replace=False)
                    f1, f2 = pool_r[int(idx1)], pool_r[int(idx2)]
                    s1, _, o1 = kg.facts[f1]
                    s2, _, o2 = kg.facts[f2]
                    # SIGMOD 2017 §3.2: swap either subjects (p=0.5) or objects (p=0.5) between 2 tuples of relation r
                    swap_subj = bool(rng.random() < 0.5)
                    if swap_subj and s1 == s2 and o1 != o2:
                        swap_subj = False
                    elif (not swap_subj) and o1 == o2 and s1 != s2:
                        swap_subj = True

                    if swap_subj and s1 != s2:
                        t_new1 = (s2, r_pick, o1)
                        t_new2 = (s1, r_pick, o2)
                        deleted_fids = [f1, f2]
                        for t_new in (t_new1, t_new2):
                            fid_n = kg.fact_to_id.get(t_new)
                            if fid_n is not None:
                                inserted_in_C.append(fid_n)
                    elif (not swap_subj) and o1 != o2:
                        t_new1 = (s1, r_pick, o2)
                        t_new2 = (s2, r_pick, o1)
                        deleted_fids = [f1, f2]
                        for t_new in (t_new1, t_new2):
                            fid_n = kg.fact_to_id.get(t_new)
                            if fid_n is not None:
                                inserted_in_C.append(fid_n)
                    else:
                        deleted_fids = [f1, f2]
                else:
                    row_pool = focus_stored if (use_foc and len(focus_stored) >= 2) else stored_sorted
                    idx1, idx2 = rng.choice(len(row_pool), size=2, replace=False)
                    deleted_fids = [row_pool[int(idx1)], row_pool[int(idx2)]]
            else:
                # SIGMOD 2017 §3.2 steps 1–2: pick relation uniformly, pick 1 tuple, mutate subject (p=0.5)
                # and object (p=0.5) independently conditioned on >= 1 attribute mutating.
                rel_pool = focus_rels if (use_foc and focus_rels) else rels_nonempty
                r_u = rel_pool[int(rng.integers(0, len(rel_pool)))]
                tup_pool = by_rel_focus[r_u] if (use_foc and by_rel_focus[r_u]) else by_rel_stored[r_u]
                u_minus = tup_pool[int(rng.integers(0, len(tup_pool)))]
                s_u, _, o_u = kg.facts[u_minus]
                deleted_fids = [u_minus]

                mut_s = bool(rng.random() < 0.5)
                mut_o = bool(rng.random() < 0.5)
                if not (mut_s or mut_o):
                    if rng.random() < 0.5:
                        mut_s = True
                    else:
                        mut_o = True

                if len(all_entities) >= 2:
                    for _try in range(6):
                        cand_s = all_entities[int(rng.integers(0, len(all_entities)))] if mut_s else s_u
                        cand_o = all_entities[int(rng.integers(0, len(all_entities)))] if mut_o else o_u
                        if mut_s and cand_s == s_u:
                            continue
                        if mut_o and cand_o == o_u:
                            continue
                        t_cand = (cand_s, r_u, cand_o)
                        fid_new = kg.fact_to_id.get(t_cand)
                        if fid_new is None:
                            break
                        if fid_new not in self.stored_ids:
                            inserted_in_C.append(fid_new)
                            break

            if not self.closure_aware:
                # Raw SQL/BGP disagreement on stored table: tuples whose presence in D_i differs from G_stored
                ins_set_loc = set(inserted_in_C)
                disagree_fids = [f for f in deleted_fids if f not in ins_set_loc] + [
                    f for f in inserted_in_C if f not in self.stored_ids
                ]
            else:
                # Closure-aware disagreement via exact DRed: facts in C lost when moving from G_stored to D_i
                disagree_fids = exact_dred_lost_closure_ids(kg, self.stored_ids, deleted_fids, inserted_in_C)

            w_idx = i >> 6
            bit = np.uint64(1) << np.uint64(i & 63)
            for fid in disagree_fids:
                masks[fid, w_idx] |= bit

        w_unif = np.full(self.support_size, v_tot / max(self.support_size, 1), dtype=np.float64)
        self.pricer = PRISMBitsetPricer(kg.fact_to_id, masks, w_unif)
        # Rescale if full catalog hits a subset of support instances (QIRANA §2.3 p.4: p(Q_all, D) = P)
        full_hit = float(np.sum(self.pricer.hit_vector_ids(list(range(kg.num_facts)))))
        if full_hit > 0:
            self.pricer = PRISMBitsetPricer(
                kg.fact_to_id,
                masks,
                np.full(self.support_size, v_tot / full_hit, dtype=np.float64),
            )

    def calibrate_entropy_maximization(
        self,
        demand_samples: Sequence[BuyerDemandSample],
        total_price: Optional[float] = None,
        reg_dual: float = 1e-4,
    ) -> "QIRANAPricer":
        """SIGMOD 2017 §3.3 (p. 7) Convex Entropy Maximization:
            minimize  sum_{i=1}^{|S|} w_i log(w_i)
            s.t.      sum_{i: Q_j(D_i) != Q_j(D)} w_i = p_j,   w_i >= 0,
        solved via smooth strictly-convex Fenchel dual L-BFGS-B:
            w_i(lambda) = exp(-1 - sum_j lambda_j Z_{ji}).
        """
        agg = aggregate_demand_samples(demand_samples)
        m = self.pricer.num_samples
        if m == 0 or not agg:
            return self

        rows_z: List[np.ndarray] = []
        rows_p: List[float] = []
        rows_om: List[float] = []
        for s in agg:
            hv = (self.pricer.hit_vector_ids(s.query_ids) > 0.5).astype(np.float64)
            if np.any(hv > 0.5):
                rows_z.append(hv)
                rows_p.append(max(0.0, float(s.valuation)))
                rows_om.append(max(1e-6, float(s.weight)))

        if total_price is not None and float(total_price) > 0.0:
            full_hv = (self.pricer.hit_vector_ids(list(range(self.kg.num_facts))) > 0.5).astype(np.float64)
            if np.any(full_hv > 0.5):
                rows_z.append(full_hv)
                rows_p.append(float(total_price))
                rows_om.append(max(sum(rows_om), 1.0))

        if not rows_z:
            return self

        Z_em = np.vstack(rows_z)
        p_em = np.asarray(rows_p, dtype=np.float64)
        om_em = np.asarray(rows_om, dtype=np.float64)
        om_em = om_em / np.sum(om_em)
        p_scale = max(float(np.max(p_em)), 1.0)
        p_norm = p_em / p_scale

        # Initialize dual lambda_0 so uniform weights match average target scale
        mean_hits = max(float(np.mean(np.sum(Z_em, axis=1))), 1.0)
        w0_target = max(float(np.mean(p_norm)) / mean_hits, 1e-6)
        lam_init = np.zeros(len(rows_z), dtype=np.float64)
        # g(lam) = sum_i exp(-1 - (Z^T lam)_i) + p_norm . lam + 0.5 * reg_dual * sum_j lam_j^2 / om_j
        # Shifting exponent by log(w0_target) + 1 corresponds to entropy relative to uniform prior w0_target:
        log_shift = math.log(w0_target)

        def _dual_obj_and_grad(lam: np.ndarray) -> Tuple[float, np.ndarray]:
            exponent = np.clip(log_shift - (Z_em.T @ lam), -60.0, 40.0)
            w_lam = np.exp(exponent)
            reg_term = 0.5 * float(reg_dual) * float(np.sum((lam * lam) / om_em))
            val = float(np.sum(w_lam) + np.dot(p_norm, lam) + reg_term)
            grad = p_norm - (Z_em @ w_lam) + float(reg_dual) * (lam / om_em)
            return val, grad

        res = minimize(_dual_obj_and_grad, lam_init, method="L-BFGS-B", jac=True, options={"maxiter": 250, "ftol": 1e-10})
        lam_star = res.x if res.x is not None else lam_init
        w_star = p_scale * np.exp(np.clip(log_shift - (Z_em.T @ lam_star), -60.0, 40.0))
        self.pricer = PRISMBitsetPricer(self.kg.fact_to_id, self.pricer.masks, np.maximum(w_star, 0.0))
        return self

    def calibrate_demand(
        self,
        demand_samples: Sequence[BuyerDemandSample],
        revenue_weight: float = 0.58,
        anchor_reg: float = 1e-4,
        splitter_rate: float = 0.0,
        node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    ) -> "QIRANAPricer":
        """Fit nonnegative instance weights w_i >= 0 on `QIRANA`'s conflict matrix to buyer demand samples
        using the exact same deterministic step-acceptance MILP (`node_limit`, `mip_rel_gap`) as `PRISM-1`.
        """
        agg = aggregate_demand_samples(demand_samples)
        m = self.pricer.num_samples
        if not agg or m == 0:
            return self
        Z_dem = np.vstack([(self.pricer.hit_vector_ids(s.query_ids) > 0.5).astype(np.float64) for s in agg])
        vals = np.array([s.valuation for s in agg], dtype=np.float64)
        omegas = np.array([s.weight for s in agg], dtype=np.float64)
        omegas = omegas / np.sum(omegas)
        max_val = float(np.max(vals))
        per_M = np.sum(Z_dem, axis=1) * max_val
        c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
            Z_dem,
            vals,
            omegas,
            per_M,
            max_val,
            0.0,
            revenue_weight,
            anchor_reg,
            float(splitter_rate),
            [],
            np.zeros((0, m), dtype=bool),
        )
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_ub, -np.inf, b_ub),
            options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP},
        )
        if res.x is None:
            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP, "presolve": False},
            )
        if res.x is not None:
            self.pricer = PRISMBitsetPricer(self.kg.fact_to_id, self.pricer.masks, np.maximum(res.x[:m], 0.0))
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        return self.pricer.price_ids(query_ids)

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        return self.pricer.price_cq_provenance(cq_res)


# =============================================================================
# 3. `ARIA` (Peng et al., ICDE 2025), `GQP` (ICDE 2022) & `CDKT-XOS` (PVLDB 2019)
# =============================================================================


class ARIAPricer:
    """[Source Paper / Official Repo]:
        H. Peng, X. Miao, Y. Fu, J. Zhang, S. Deng, and J. Yin, "On Scalable Query Pricing in Data
        Marketplaces" (`ARIA`), Proc. IEEE ICDE 2025, pp. 3140–3152, DOI: `10.1109/ICDE65448.2025.00235`
        (tuple-level domain support space S_j and O(|Q|) information-gain pricing formula
        sum_{t in R_j(D)} beta_j * (|S_j| - |E_t(Q)|) / |S_j|).
    [Preserved Core Mechanism]:
        Active-domain Cartesian relation support |S_r| = max(2, |Dom_s(r)| * |Dom_o(r)|), linear-time tuple
        information gain (|S_r| - |E_t(Q_r)|) / |S_r|, and single-relation sub-query provenance decomposition
        on multi-atom joins (`price_cq_provenance`) so cross-relation join fanout never inflates |E_t(Q_r)| and
        containment monotonicity holds across both ground bundles and expanding sub-queries.
    [Minimal Baseline Extension]:
        - `closure_aware=False` (`ARIA`): prices over physically stored tuples `stored_ids` + `.calibrate_demand`
          step-acceptance MILP calibration of nonnegative relation weights `beta_r >= 0`.
        - `closure_aware=True` (`ARIA-Cl [Minimal Baseline Extension]`): evaluates over canonical deductive
          closure C = Cl_R(G).
    """

    EXTENSION_TAG = "[Minimal Baseline Extension]"

    def __init__(
        self,
        kg: HornKG,
        fact_values: Optional[np.ndarray] = None,
        stored_ids: Optional[Set[int]] = None,
        closure_aware: bool = False,
    ) -> None:
        self.kg = kg
        self.closure_aware = bool(closure_aware)
        self.pool: Set[int] = (
            set(range(kg.num_facts))
            if self.closure_aware
            else (set(kg.base_ids) if stored_ids is None else set(int(x) for x in stored_ids))
        )
        rels = sorted({kg.facts[fid][1] for fid in range(kg.num_facts)})
        self.rel_to_idx: Dict[str, int] = {r: idx for idx, r in enumerate(rels)}
        self.num_rels = max(1, len(rels))

        dom_s: Dict[str, Set[str]] = defaultdict(set)
        dom_o: Dict[str, Set[str]] = defaultdict(set)
        for fid in self.pool:
            s_e, r_e, o_e = kg.facts[fid]
            dom_s[r_e].add(s_e)
            dom_o[r_e].add(o_e)

        self.rel_support_size = np.ones(self.num_rels, dtype=np.float64) * 2.0
        for r_e, r_idx in self.rel_to_idx.items():
            self.rel_support_size[r_idx] = float(max(2, len(dom_s.get(r_e, ())) * len(dom_o.get(r_e, ()))))

        self.fact_rel_idx = np.array([self.rel_to_idx[kg.facts[fid][1]] for fid in range(kg.num_facts)], dtype=np.int32)
        self.fact_base_ig = np.zeros(kg.num_facts, dtype=np.float64)
        for fid in self.pool:
            s_sz = self.rel_support_size[self.fact_rel_idx[fid]]
            self.fact_base_ig[fid] = (s_sz - 1.0) / s_sz

        if fact_values is not None:
            v = np.asarray(fact_values, dtype=np.float64)
            rel_sum = np.ones(self.num_rels, dtype=np.float64)
            rel_cnt = np.zeros(self.num_rels, dtype=np.float64)
            for fid in self.pool:
                ri = self.fact_rel_idx[fid]
                rel_sum[ri] += float(v[fid])
                rel_cnt[ri] += max(self.fact_base_ig[fid], 1e-6)
            self.beta = np.where(rel_cnt > 0, rel_sum / np.maximum(rel_cnt, 1.0), 1.0)
        else:
            self.beta = np.ones(self.num_rels, dtype=np.float64)
        self._tuple_price = self.fact_base_ig * self.beta[self.fact_rel_idx]

    def calibrate_demand(
        self,
        demand_samples: Sequence[BuyerDemandSample],
        revenue_weight: float = 0.58,
        anchor_reg: float = 1e-4,
        splitter_rate: float = 0.0,
        node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    ) -> "ARIAPricer":
        agg = aggregate_demand_samples(demand_samples)
        n = len(agg)
        if n == 0:
            return self
        X = np.zeros((n, self.num_rels), dtype=np.float64)
        for i, s in enumerate(agg):
            q_ids = self.kg.forward_closure_ids(s.query_ids) if self.closure_aware else set(int(x) for x in s.query_ids)
            for fid in q_ids:
                if fid in self.pool:
                    X[i, self.fact_rel_idx[fid]] += self.fact_base_ig[fid]
        vals = np.array([s.valuation for s in agg], dtype=np.float64)
        omegas = np.array([s.weight for s in agg], dtype=np.float64)
        omegas = omegas / np.sum(omegas)
        unit_vals = [float(s.valuation) / max(len(s.query_ids), 1) for s in agg if len(s.query_ids) >= 1]
        beta_floor = max(0.05, float(np.median(unit_vals))) if unit_vals else 1.0
        obs_rel_mask = np.any(X > 1e-12, axis=0)
        max_val = float(np.max(vals))
        per_M = np.maximum(np.sum(X, axis=1), 1.0) * max_val
        c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
            X,
            vals,
            omegas,
            per_M,
            max_val,
            0.0,
            revenue_weight,
            anchor_reg,
            float(splitter_rate),
            [],
            np.zeros((0, self.num_rels), dtype=bool),
        )
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_ub, -np.inf, b_ub),
            options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP},
        )
        if res.x is None:
            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP, "presolve": False},
            )
        if res.x is not None:
            fitted = np.maximum(res.x[: self.num_rels], 0.0)
            self.beta = np.where(obs_rel_mask, fitted, beta_floor)
            self._tuple_price = self.fact_base_ig * self.beta[self.fact_rel_idx]
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        if not query_ids:
            return 0.0
        if self.closure_aware:
            q_eval = self.kg.forward_closure_ids(query_ids)
            return float(sum(self._tuple_price[fid] for fid in q_eval if fid in self.pool))
        return float(sum(self._tuple_price[int(fid)] for fid in set(query_ids) if int(fid) in self.pool))

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        """Peng et al. (ICDE 2025) single-relation sub-query decomposition:
        Decomposes each answer's witness family per single relation `r` so residual uncertainty `|E_t(Q_r)|`
        depends strictly on alternative projections within `R_r` (and equals 1 whenever tuple `t` is certain
        for an answer), guaranteeing containment monotonicity across multi-atom joins and expanding sub-queries.
        """
        if not cq_res.answer_witnesses:
            return 0.0
        fid_min_alt: Dict[int, int] = {}
        for wit_fam in cq_res.answer_witnesses:
            n_w = len(wit_fam)
            if n_w == 0:
                continue
            if n_w == 1:
                for fid in wit_fam[0]:
                    if fid in self.pool:
                        fid_min_alt[fid] = 1
                continue

            # Decompose `wit_fam` onto each single relation `ri` and track per-tuple certainty count
            fid_cnt: Dict[int, int] = defaultdict(int)
            by_rel_projs: Dict[int, Set[Tuple[int, ...]]] = defaultdict(set)
            for w_tup in wit_fam:
                rel_buckets: Dict[int, List[int]] = defaultdict(list)
                seen_in_w: Set[int] = set()
                for fid in w_tup:
                    if fid in self.pool and fid not in seen_in_w:
                        seen_in_w.add(fid)
                        fid_cnt[fid] += 1
                        rel_buckets[int(self.fact_rel_idx[fid])].append(fid)
                for ri, flist in rel_buckets.items():
                    by_rel_projs[ri].add(tuple(sorted(flist)))

            for fid, cnt in fid_cnt.items():
                if cnt == n_w:
                    # Tuple `fid` appears in 100% of witnesses for this answer -> uniquely necessary (|E_t| = 1)
                    fid_min_alt[fid] = 1
                else:
                    ri = int(self.fact_rel_idx[fid])
                    alt_r = max(1, len(by_rel_projs[ri]))
                    prev = fid_min_alt.get(fid)
                    if prev is None or alt_r < prev:
                        fid_min_alt[fid] = alt_r

        if not fid_min_alt:
            return 0.0
        total = 0.0
        for fid, e_sz in fid_min_alt.items():
            ri = self.fact_rel_idx[fid]
            s_sz = self.rel_support_size[ri]
            rem_e = min(s_sz - 1.0, float(e_sz))
            total += float(self.beta[ri]) * ((s_sz - rem_e) / s_sz)
        return total


class GQPPricer:
    """[Source Paper / Official Repo]:
        C. Chen, Y. Yuan, Z. Wen, G. Wang, and A. Li, "GQP: A Framework for Scalable and Effective
        Graph Query-Based Pricing," Proc. IEEE ICDE 2022, pp. 1573–1585, DOI: `10.1109/ICDE53745.2022.00163`.
    [Preserved Core Mechanism]:
        Topological support-set graph pricing strictly over stored graph edges `stored_ids` (ignoring Horn
        deduction rules R), constructing structured 1-hop relation-star, 1-hop ego-star, and 2-hop wedge
        topological disagreement cuts over `stored_ids` (supporting `fact_values=None` via uniform + degree
        importance sampling without ad-hoc coin flips).
    [Minimal Baseline Extension]:
        Demand-calibrated nonnegative support weights `w_j >= 0` fitted on `D_cal` via `.calibrate_demand(...)`
        step-acceptance MILP under equalized `revenue_weight` and `splitter_rate`.
    """

    def __init__(
        self,
        kg: HornKG,
        fact_values: Optional[np.ndarray] = None,
        stored_ids: Optional[Set[int]] = None,
        num_cuts: int = 128,
        seed: int = 42,
    ) -> None:
        self.kg = kg
        self.stored_ids: Set[int] = set(kg.base_ids) if stored_ids is None else {int(x) for x in stored_ids}
        stored_sorted = sorted(self.stored_ids)
        v = np.ones(kg.num_facts, dtype=np.float64) if fact_values is None else np.asarray(fact_values, dtype=np.float64)
        rng = np.random.default_rng(seed)

        ent_to_stored: Dict[str, List[int]] = defaultdict(list)
        ent_rel_to_stored: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for fid in stored_sorted:
            s_ent, r_ent, o_ent = kg.facts[fid]
            ent_to_stored[s_ent].append(fid)
            if o_ent != s_ent:
                ent_to_stored[o_ent].append(fid)
            ent_rel_to_stored[(s_ent, r_ent)].append(fid)
            if o_ent != s_ent:
                ent_rel_to_stored[(o_ent, r_ent)].append(fid)

        num_words = (num_cuts + 63) // 64
        masks = np.zeros((kg.num_facts, num_words), dtype=np.uint64)
        v_tot = float(sum(max(0.0, float(v[fid])) for fid in stored_sorted)) if stored_sorted else 0.0

        if stored_sorted:
            if fact_values is not None and v_tot > 0.0:
                raw_w = np.array([max(0.0, float(v[fid])) for fid in stored_sorted], dtype=np.float64)
                probs = raw_w / np.sum(raw_w)
            else:
                # Structured 50% uniform + 50% topological-degree importance distribution over stored_ids
                degs = np.array(
                    [len(ent_to_stored[kg.facts[fid][0]]) + len(ent_to_stored[kg.facts[fid][2]]) for fid in stored_sorted],
                    dtype=np.float64,
                )
                unif_p = np.full(len(stored_sorted), 1.0 / len(stored_sorted), dtype=np.float64)
                deg_p = degs / max(float(np.sum(degs)), 1.0)
                probs = 0.5 * unif_p + 0.5 * deg_p
                v_tot = float(len(stored_sorted))

            # Deterministic stratified anchor selection + structured 1-hop star & 2-hop wedge topological cuts
            if num_cuts <= len(stored_sorted):
                anchor_indices = rng.choice(len(stored_sorted), size=num_cuts, replace=False, p=probs)
            else:
                anchor_indices = np.concatenate(
                    [
                        np.arange(len(stored_sorted), dtype=np.int64),
                        rng.choice(len(stored_sorted), size=num_cuts - len(stored_sorted), replace=True, p=probs),
                    ]
                )
                rng.shuffle(anchor_indices)

            max_star_cap = 16
            for j in range(num_cuts):
                tid = stored_sorted[int(anchor_indices[j])]
                s_ent, r_ent, o_ent = kg.facts[tid]
                chosen_ent = s_ent if (j & 1) == 0 else o_ent
                opp_ent = o_ent if (j & 1) == 0 else s_ent
                word_idx = j >> 6
                bit = np.uint64(1) << np.uint64(j & 63)

                mode = j % 3
                if mode == 0:
                    # Mode 0: Relation-typed 1-hop topological star around `chosen_ent` in `G_stored`
                    star_r = ent_rel_to_stored[(chosen_ent, r_ent)]
                    cut_fids = [tid] + [f for f in star_r if f != tid][: max_star_cap - 1]
                elif mode == 1:
                    # Mode 1: Full 1-hop ego-star around `chosen_ent` in `G_stored` (bounded deterministically)
                    ego = ent_to_stored[chosen_ent]
                    step = max(1, len(ego) // max_star_cap)
                    cut_fids = [tid] + [f for f in ego[::step] if f != tid][: max_star_cap - 1]
                else:
                    # Mode 2: 2-hop topological wedge `(chosen_ent, r_ent, opp_ent) - (opp_ent, r2, w)` in `G_stored`
                    opp_inc = [f for f in ent_to_stored[opp_ent] if f != tid]
                    if opp_inc:
                        w_fid = opp_inc[(j // 3) % len(opp_inc)]
                        cut_fids = [tid, w_fid]
                    else:
                        cut_fids = [tid]

                for c_fid in cut_fids:
                    masks[c_fid, word_idx] |= bit

        weights = np.full(num_cuts, max(v_tot, 1.0) / max(num_cuts, 1), dtype=np.float64)
        self.pricer = PRISMBitsetPricer(kg.fact_to_id, masks, weights)

    def calibrate_demand(
        self,
        demand_samples: Sequence[BuyerDemandSample],
        revenue_weight: float = 0.58,
        anchor_reg: float = 1e-4,
        splitter_rate: float = 0.0,
        node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    ) -> "GQPPricer":
        agg = aggregate_demand_samples(demand_samples)
        m = self.pricer.num_samples
        if not agg or m == 0:
            return self
        Z_dem = np.vstack([(self.pricer.hit_vector_ids(s.query_ids) > 0.5).astype(np.float64) for s in agg])
        vals = np.array([s.valuation for s in agg], dtype=np.float64)
        omegas = np.array([s.weight for s in agg], dtype=np.float64)
        omegas = omegas / np.sum(omegas)
        max_val = float(np.max(vals))
        per_M = np.sum(Z_dem, axis=1) * max_val
        c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
            Z_dem,
            vals,
            omegas,
            per_M,
            max_val,
            0.0,
            revenue_weight,
            anchor_reg,
            float(splitter_rate),
            [],
            np.zeros((0, m), dtype=bool),
        )
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_ub, -np.inf, b_ub),
            options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP},
        )
        if res.x is None:
            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP, "presolve": False},
            )
        if res.x is not None:
            self.pricer = PRISMBitsetPricer(self.kg.fact_to_id, self.pricer.masks, np.maximum(res.x[:m], 0.0))
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        return self.pricer.price_ids(query_ids)

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        return self.pricer.price_cq_provenance(cq_res)


class CDKT_XOSPricer:
    """[Source Paper / Official Repo]:
        S. Chawla, S. Deep, P. Koutris, and Y. Teng, "Revenue Maximization for Query Pricing," PVLDB 13(1):1–14,
        2019 (§3.4 Simple Pricing Functions p. 5 &
        §5.1–5.2 Approximation Algorithms pp. 6–7).
    [Preserved Core Mechanism]:
        Fractionally subadditive `XOS` + uniform bundle max-of-linear pricing over hypergraph conflict sets:
            P_XOS(Q) = max(p_ubp * I[||z(Q)||_1 >= 1],  max_{l=1..K} w^(l) . z(Q)),   w^(l) >= 0, p_ubp >= 0,
        deterministically guaranteeing monotonicity and strict subadditivity (`MaxLk == 0.00`).
    [Minimal Baseline Extension]:
        Used natively over QIRANA physical support (`learn_native_cdkt_xos(..., closure_aware=False)`) or over
        closure-aware DRed QIRANA support (`closure_aware=True`) or canonical deductive BCBS conflict indicators
        `z(Q)` (`learn_cdkt_xos`, giving `PID == 0.00%` with equalized Empirical-Bayes EDB linear anchor bounds).
    """

    EXTENSION_TAG = "[Minimal Baseline Extension]"

    def __init__(
        self,
        fact_to_id: Dict[Triple, int],
        masks: np.ndarray,
        weight_matrix: np.ndarray,
        grand_bundle_price: float = 0.0,
    ) -> None:
        self.fact_to_id = fact_to_id
        self.masks = np.ascontiguousarray(masks, dtype=np.uint64)
        self.num_facts, self.num_words = self.masks.shape
        if weight_matrix.ndim == 1:
            weight_matrix = weight_matrix[None, :]
        self.num_clauses, self.num_samples = weight_matrix.shape
        self._padded_W = np.zeros((self.num_clauses, self.num_words * 64), dtype=np.float64)
        if self.num_clauses > 0 and self.num_samples > 0:
            self._padded_W[:, : self.num_samples] = np.maximum(weight_matrix, 0.0)
        self.grand_bundle_price = max(0.0, float(grand_bundle_price))
        self._cq_helper: Optional[PRISMBitsetPricer] = None

    def _price_from_hw(self, hw: np.ndarray) -> float:
        if not np.any(hw):
            return 0.0
        bits_full = _BYTE_LUT[hw.view(np.uint8)].ravel().astype(np.float64)
        clause_vals = self._padded_W @ bits_full
        best_lin = float(np.max(clause_vals)) if self.num_clauses > 0 else 0.0
        return max(self.grand_bundle_price, best_lin)

    def price_ids(self, query_ids: Sequence[int]) -> float:
        if not query_ids:
            return 0.0
        if len(query_ids) == 1:
            hw = self.masks[int(query_ids[0])]
        elif len(query_ids) == 2:
            hw = np.bitwise_or(self.masks[int(query_ids[0])], self.masks[int(query_ids[1])])
        else:
            hw = np.bitwise_or.reduce(self.masks[np.asarray(query_ids, dtype=np.int64)], axis=0)
        return self._price_from_hw(hw)

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        if not cq_res.answer_witnesses:
            return 0.0
        if self._cq_helper is None:
            self._cq_helper = PRISMBitsetPricer(self.fact_to_id, self.masks, np.zeros(self.num_samples))
        return self._price_from_hw(self._cq_helper.cq_hit_words(cq_res))


def learn_cdkt_xos(
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    kg: Optional[HornKG] = None,
    revenue_weight: float = 0.58,
    enable_sepcut: bool = True,
    enable_edb_prior: bool = True,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    num_clauses: int = 4,
    splitter_rate: float = 0.0,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
) -> CDKT_XOSPricer:
    """[Source Paper / Official Repo]:
        S. Chawla, S. Deep, P. Koutris, and Y. Teng, "Revenue Maximization for Query Pricing," PVLDB 13(1):1–14,
        2019 (§5.1 `UBP` p. 6, §5.2 `UIP`,
        threshold-swept `LPIP`, geometric-capacity `CIP`, `Algorithm 1: The Layering Algorithm`, and `XOS` pp. 6–7).
    [Preserved Core Mechanism]:
        1. Threshold-swept `LPIP` solving `LP(e)` on `F_e = {i : v_i >= v_e}` across distinct valuations / quantiles;
        2. Geometric-capacity `CIP` (`k = floor(1.5^t)`) welfare-LP dual item pricing (Cheung & Swamy 2008);
        3. `UBP` optimal uniform bundle pricing + `UIP` uniform item pricing + 1-clause MILP;
        4. `Algorithm 1: Layering` minimal-set-cover unique-item layer pricing + multi-clause `XOS` selection.
    [Minimal Baseline Extension]:
        Canonical BCBS cut augmentation (`augment_canonical_separating_cuts`), Empirical-Bayes EDB linear anchor
        constraints (`compute_edb_anchor_constraints`), and step-acceptance `(revenue_weight, 1 - revenue_weight)`
        objective alignment.
    """
    t0 = time.perf_counter()
    if cq_results is not None:
        if len(cq_results) != len(demand_samples):
            raise ValueError(f"cq_results length ({len(cq_results)}) != demand_samples length ({len(demand_samples)})")
        agg_samples = [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in demand_samples
        ]
    else:
        agg_samples = aggregate_demand_samples(demand_samples)
    work_pricer = base_pricer
    if enable_sepcut and kg is not None and agg_samples:
        work_pricer = augment_canonical_separating_cuts(kg, work_pricer, agg_samples)

    n = len(agg_samples)
    m = work_pricer.num_samples
    if n == 0 or m == 0:
        if stats_out is not None:
            stats_out.update(
                {
                    "num_clauses": 1 if m > 0 else 0,
                    "num_candidates": 0,
                    "grand_bundle_price": 0.0,
                    "total_sec": float(time.perf_counter() - t0),
                }
            )
        return CDKT_XOSPricer(
            work_pricer.fact_to_id,
            work_pricer.masks,
            np.zeros((1 if m > 0 else 0, m), dtype=np.float64),
            0.0,
        )

    if cq_results is not None:
        Z_bool = np.vstack([work_pricer.cq_hit_vector(cq_r) > 0.5 for cq_r in cq_results])
    else:
        Z_bool = np.vstack([work_pricer.hit_vector_ids(s.query_ids) > 0.5 for s in agg_samples])
    Z = Z_bool.astype(np.float64)
    v = np.array([s.valuation for s in agg_samples], dtype=np.float64)
    omegas = np.array([s.weight for s in agg_samples], dtype=np.float64)
    omegas = omegas / np.sum(omegas)
    max_val = float(np.max(v))

    Z_edb_anchor: Optional[np.ndarray] = None
    edb_cap_val = 0.0
    if enable_edb_prior and kg is not None:
        Z_edb_anchor, edb_cap_val = compute_edb_anchor_constraints(
            kg, work_pricer, demand_samples, Z_bool, edb_quantile=edb_quantile, strict_edb_only=strict_edb_only
        )
    has_edb_rows = Z_edb_anchor is not None and Z_edb_anchor.shape[0] > 0 and edb_cap_val > 0.0
    Z_edb_f64 = Z_edb_anchor.astype(np.float64) if has_edb_rows else np.zeros((0, m), dtype=np.float64)

    # Per-item upper bound induced by EDB anchor rows (for Layering / UIP feasibility)
    item_ub = np.full(m, max_val, dtype=np.float64)
    if has_edb_rows:
        edb_hit_any = np.any(Z_edb_anchor, axis=0)
        item_ub[edb_hit_any] = min(max_val, edb_cap_val)

    def _eval_obj(p_vec: np.ndarray) -> float:
        acc = (p_vec <= v + 1e-9).astype(np.float64)
        return float(np.sum(omegas * (revenue_weight * p_vec * acc + (1.0 - revenue_weight) * v * acc)))

    cand_clauses: List[np.ndarray] = []

    def _add_cand(w_vec: np.ndarray) -> None:
        w_clean = np.maximum(np.asarray(w_vec, dtype=np.float64), 0.0)
        for prev in cand_clauses:
            if np.max(np.abs(w_clean - prev)) < 1e-6:
                return
        cand_clauses.append(w_clean)

    nonempty_mask = np.any(Z_bool, axis=1)
    has_any_hit = nonempty_mask.astype(np.float64)

    # 1. Threshold-swept `LPIP` (PVLDB 2019 §5.2 p. 6 + §6.3 p. 10 UBP-threshold refinement):
    # Sweep all distinct v_i if n <= 36, else 28 quantiles of v plus optimal UBP threshold;
    # solve LP(e) on F_e = {i : v_i >= v_e}
    distinct_v = np.unique(np.round(v, 8))
    if n <= 36 or len(distinct_v) <= 28:
        lpip_thresholds = distinct_v
    else:
        ubp_opt_v = 0.0
        ubp_opt_sc = -1.0
        for vc in distinct_v:
            sc_u = _eval_obj(float(vc) * has_any_hit)
            if sc_u > ubp_opt_sc:
                ubp_opt_sc = sc_u
                ubp_opt_v = float(vc)
        lpip_thresholds = np.unique(np.append(np.quantile(v, np.linspace(0.0, 0.96, 28)), ubp_opt_v))

    best_lpip_w = np.zeros(m, dtype=np.float64)
    best_lpip_sc = -1.0
    bnds_w = [(0.0, float(item_ub[j])) for j in range(m)]
    for v_e in lpip_thresholds:
        fe_mask = v >= float(v_e) - 1e-9
        if not np.any(fe_mask):
            continue
        Z_fe = Z[fe_mask]
        v_fe = v[fe_mask]
        om_fe = omegas[fe_mask]
        c_lp = -(Z_fe.T @ om_fe) + 1e-7
        if has_edb_rows:
            A_lp = np.vstack([Z_fe, Z_edb_f64])
            b_lp = np.concatenate([v_fe, np.full(Z_edb_f64.shape[0], edb_cap_val, dtype=np.float64)])
        else:
            A_lp = Z_fe
            b_lp = v_fe
        res_lp = linprog(c_lp, A_ub=A_lp, b_ub=b_lp, bounds=bnds_w, method="highs")
        if res_lp.success and res_lp.x is not None:
            w_e = np.maximum(res_lp.x, 0.0)
            _add_cand(w_e)
            sc_e = _eval_obj(Z @ w_e)
            if sc_e > best_lpip_sc:
                best_lpip_sc = sc_e
                best_lpip_w = w_e

    # Also sweep unit-valuation quantiles v_i / |z_i| over non-empty hyperedges for heterogeneous bundle sizes
    edge_sizes = np.maximum(np.sum(Z, axis=1), 1.0)
    unit_v = v / edge_sizes
    if np.any(nonempty_mask):
        ne_unit_v = unit_v[nonempty_mask]
        for q_pct in np.linspace(0.15, 0.85, max(3, num_clauses)):
            keep = nonempty_mask & (unit_v >= float(np.quantile(ne_unit_v, q_pct)) - 1e-9)
            if int(np.sum(keep)) < 2:
                continue
            Z_sub, v_sub, om_sub = Z[keep], v[keep], omegas[keep]
            c_s = -(Z_sub.T @ om_sub) + 1e-7
            A_s = np.vstack([Z_sub, Z_edb_f64]) if has_edb_rows else Z_sub
            b_s = np.concatenate([v_sub, np.full(Z_edb_f64.shape[0], edb_cap_val)]) if has_edb_rows else v_sub
            r_s = linprog(c_s, A_ub=A_s, b_ub=b_s, bounds=bnds_w, method="highs")
            if r_s.success and r_s.x is not None:
                _add_cand(r_s.x)

    # 2. Geometric-capacity `CIP` (Cheung & Swamy FOCS 2008 / PVLDB 2019 §5.2 p. 6):
    # Dual of k-supply welfare LP: min_{w>=0, s>=0} k * sum_j w_j + sum_i N_i s_i  s.t.  Z w + s >= v
    N_i = n * omegas
    item_deg = Z.T @ N_i
    B_max = max(1.0, float(np.max(item_deg)))
    k_caps = sorted({max(1, int(math.floor(1.5 ** t))) for t in range(24) if math.floor(1.5 ** t) <= math.ceil(B_max)})
    # Build `-Z w - s <= -v` once in sparse CSC
    eye_n = csc_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n))
    A_cip_base = csc_matrix(np.hstack([-Z, -np.eye(n, dtype=np.float64)]))
    b_cip_base = -v
    if has_edb_rows:
        A_edb_pad = np.hstack([Z_edb_f64, np.zeros((Z_edb_f64.shape[0], n), dtype=np.float64)])
        A_cip = csc_matrix(np.vstack([A_cip_base.toarray(), A_edb_pad]))
        b_cip = np.concatenate([b_cip_base, np.full(Z_edb_f64.shape[0], edb_cap_val, dtype=np.float64)])
    else:
        A_cip = A_cip_base
        b_cip = b_cip_base
    bnds_cip = bnds_w + [(0.0, max_val)] * n
    for k_cap in k_caps:
        c_cip = np.concatenate([np.full(m, float(k_cap) + 1e-7, dtype=np.float64), N_i])
        r_cip = linprog(c_cip, A_ub=A_cip, b_ub=b_cip, bounds=bnds_cip, method="highs")
        if r_cip.success and r_cip.x is not None:
            _add_cand(r_cip.x[:m])

    # 3. `UIP` (Guruswami et al. Uniform Item Pricing, §5.2 p. 6) + Exact 1-Clause MILP
    edb_max_row_hits = float(np.max(np.sum(Z_edb_anchor, axis=1))) if has_edb_rows else 1.0
    uip_cap = (edb_cap_val / max(edb_max_row_hits, 1.0)) if has_edb_rows else max_val
    best_uip_q = 0.0
    best_uip_sc = -1.0
    if np.any(nonempty_mask):
        for q_cand in np.unique(np.minimum(unit_v[nonempty_mask], uip_cap)):
            sc_q = _eval_obj(edge_sizes * float(q_cand) * has_any_hit)
            if sc_q > best_uip_sc:
                best_uip_sc = sc_q
                best_uip_q = float(q_cand)
    if best_uip_q > 0.0:
        _add_cand(np.full(m, best_uip_q, dtype=np.float64))

    per_M = np.sum(Z, axis=1) * max_val
    c_m, lb_m, ub_m, int_m, A_m, b_m = build_master_matrices(
        Z,
        v,
        omegas,
        per_M,
        max_val,
        0.0,
        revenue_weight,
        1e-5,
        float(splitter_rate),
        [],
        np.zeros((0, m), dtype=bool),
        Z_edb_anchor=Z_edb_anchor,
        edb_cap=edb_cap_val,
    )
    res_m = milp(
        c=c_m,
        integrality=int_m,
        bounds=Bounds(lb_m, ub_m),
        constraints=LinearConstraint(A_m, -np.inf, b_m),
        options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP},
    )
    if res_m.x is None:
        res_m = milp(
            c=c_m,
            integrality=int_m,
            bounds=Bounds(lb_m, ub_m),
            constraints=LinearConstraint(A_m, -np.inf, b_m),
            options={"node_limit": int(node_limit), "mip_rel_gap": DEFAULT_MIP_REL_GAP, "presolve": False},
        )
    w_milp1 = np.maximum(res_m.x[:m], 0.0) if res_m.x is not None else best_lpip_w.copy()
    _add_cand(w_milp1)

    # 4. `Algorithm 1: The Layering Algorithm` (PVLDB 2019 §5.2 p. 7):
    # Iteratively peel minimal set covers E' of remaining hyperedges; price each unique item j_e at v_e
    rem_edges = [i for i in np.argsort(-(omegas * v)) if np.any(Z_bool[i])]
    max_layers = 12
    for _lay in range(max_layers):
        if not rem_edges:
            break
        union_items = np.any(Z_bool[rem_edges], axis=0)
        covered = np.zeros(m, dtype=bool)
        cover_list: List[int] = []
        for e_idx in rem_edges:
            new_bits = Z_bool[e_idx] & (~covered)
            if np.any(new_bits):
                cover_list.append(e_idx)
                covered |= Z_bool[e_idx]
                if np.array_equal(covered, union_items):
                    break
        # Prune in reverse order to guarantee `cover_list` is a strict minimal set cover (Theorem 2!)
        if len(cover_list) >= 2:
            item_cnts = np.sum(Z_bool[cover_list], axis=0)
            pruned_cover: List[int] = []
            for e_idx in reversed(cover_list):
                if np.all(item_cnts[Z_bool[e_idx]] >= 2):
                    item_cnts -= Z_bool[e_idx].astype(np.int64)
                else:
                    pruned_cover.append(e_idx)
            cover_list = list(reversed(pruned_cover))
        item_cnts = np.sum(Z_bool[cover_list], axis=0)
        w_layer = np.zeros(m, dtype=np.float64)
        for e_idx in cover_list:
            uniq_items = np.flatnonzero(Z_bool[e_idx] & (item_cnts == 1))
            if len(uniq_items) > 0:
                # Prefer unique item with highest EDB-safe ceiling
                j_pick = int(uniq_items[int(np.argmax(item_ub[uniq_items]))])
                w_layer[j_pick] = min(float(v[e_idx]), float(item_ub[j_pick]))
        if has_edb_rows:
            edb_prices = Z_edb_f64 @ w_layer
            max_ep = float(np.max(edb_prices)) if len(edb_prices) > 0 else 0.0
            if max_ep > edb_cap_val + 1e-9:
                w_layer *= edb_cap_val / max_ep
        if np.any(w_layer > 0.0):
            _add_cand(w_layer)
        cover_set = set(cover_list)
        rem_edges = [e_idx for e_idx in rem_edges if e_idx not in cover_set]

    if not cand_clauses:
        cand_clauses.append(np.zeros(m, dtype=np.float64))

    # 5. Multi-clause `XOS` + `UBP` (`grand_bundle_price`) greedy maximization of `_eval_obj`
    clause_scores = [_eval_obj(Z @ w_c) for w_c in cand_clauses]
    best_idx = int(np.argmax(clause_scores))
    best_W = cand_clauses[best_idx][None, :]
    cur_prices = Z @ cand_clauses[best_idx]
    best_score = clause_scores[best_idx]

    for _ in range(max(0, num_clauses - 1)):
        best_next_w = None
        for w_cand in cand_clauses:
            trial_p = np.maximum(cur_prices, Z @ w_cand)
            sc = _eval_obj(trial_p)
            if sc > best_score + 1e-9:
                best_score = sc
                best_next_w = w_cand
        if best_next_w is None:
            break
        cur_prices = np.maximum(cur_prices, Z @ best_next_w)
        best_W = np.vstack([best_W, best_next_w[None, :]])

    # `UBP` (§5.1 p. 6): Uniform Bundle Price `p_ubp >= 0` (capped directly by 85th-pct EDB anchor `edb_cap_val`
    # when `enable_edb_prior=True`, matching CloPrice's EDB anchor without extra 0th-percentile clipping).
    # Test both `max(cur_prices, p_ubp)` and pure `UBP` (`W = 0, p_ubp`) so CDKT-XOS deterministically
    # dominates `max{item pricing, uniform bundle pricing}` (PVLDB 2019 Fig. 3 p. 5).
    ubp_ceiling = edb_cap_val if (enable_edb_prior and edb_cap_val > 0.0) else max_val
    ubp_cands = np.unique(np.concatenate(([0.0], np.minimum(v, ubp_ceiling))))
    best_grand = 0.0
    best_use_pure_ubp = False
    for p_ubp in ubp_cands:
        p_g = float(p_ubp)
        if p_g <= 0.0:
            continue
        trial_p = np.maximum(cur_prices, p_g * has_any_hit)
        sc = _eval_obj(trial_p)
        if sc > best_score + 1e-9:
            best_score = sc
            best_grand = p_g
            best_use_pure_ubp = False
        sc_pure = _eval_obj(p_g * has_any_hit)
        if sc_pure > best_score + 1e-9:
            best_score = sc_pure
            best_grand = p_g
            best_use_pure_ubp = True

    if best_use_pure_ubp:
        base_ubp_p = best_grand * has_any_hit
        best_lift_w = None
        for w_cand in cand_clauses:
            sc_lift = _eval_obj(np.maximum(base_ubp_p, Z @ w_cand))
            if sc_lift > best_score + 1e-9:
                best_score = sc_lift
                best_lift_w = w_cand
        best_W = best_lift_w[None, :] if best_lift_w is not None else np.zeros((1, m), dtype=np.float64)

    if stats_out is not None:
        stats_out.update(
            {
                "num_clauses": int(best_W.shape[0]),
                "num_candidates": len(cand_clauses),
                "grand_bundle_price": float(best_grand),
                "total_sec": float(time.perf_counter() - t0),
            }
        )
    return CDKT_XOSPricer(work_pricer.fact_to_id, work_pricer.masks, best_W, best_grand)


def learn_native_cdkt_xos(
    kg: HornKG,
    demand_samples: Sequence[BuyerDemandSample],
    stored_ids: Optional[Set[int]] = None,
    support_size: int = 192,
    swap_ratio: float = 0.5,
    closure_aware: bool = False,
    focus_entities: Optional[Set[str]] = None,
    revenue_weight: float = 0.58,
    enable_edb_prior: bool = False,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    num_clauses: int = 4,
    splitter_rate: float = 0.0,
    seed: int = 42,
    stats_out: Optional[dict] = None,
) -> CDKT_XOSPricer:
    """[Source Paper / Official Repo]:
        S. Chawla, S. Deep, P. Koutris, and Y. Teng, "Revenue Maximization for Query Pricing," PVLDB 13(1):1–14,
        2019 (§3.2 Conflict Sets & Theorem 1 p. 4,
        §3.4 Simple Pricing Functions (`UBP`, additive item pricing, `XOS`) p. 5, §5.1–5.2 Approximation
        Algorithms (`UBP`, `UIP`, threshold-swept `LPIP`, geometric-capacity `CIP`, `Algorithm 1: The Layering
        Algorithm`, and `XOS`) pp. 6–7, and §6.1 Experimental Setup over QIRANA physical support p. 7).
    [Preserved Core Mechanism]:
        Constructs the physical-neighborhood conflict hypergraph `H = (S, E)` using QIRANA's random neighborhood
        support generator `S subseteq N^2(G_stored)` (`QIRANAPricer`, SIGMOD 2017 §3.2 & Appendix A instance
        reduction derived strictly from training `demand_samples` with zero test leakage), using ZERO CloPrice
        Stage-1 `ConeCut` or `SepCut` (`enable_sepcut=False`), then runs `learn_cdkt_xos` (`LPIP`, `CIP`, `UBP`,
        `UIP`, `Algorithm 1: Layering`, 1-clause MILP, and multi-clause `XOS`), deterministically guaranteeing
        monotonicity and strict subadditivity (`MaxLk == 0.00`) on fixed `G_stored`.
    [Minimal Baseline Extension]:
        - `closure_aware=False` (`CDKT-XOS`): native PVLDB 2019 `CDKT-XOS` over QIRANA physical stored-table
          support `S subseteq N^2(G_stored)` (`enable_edb_prior=False`, `enable_sepcut=False`).
        - `closure_aware=True` (`CDKT-XOS-QIRANA-Cl* [Minimal Baseline Extension]`): upgrades QIRANA's physical
          support `S subseteq N^2(G_stored)` with exact cyclic DRed deductive closure disagreement
          `Q_R(D_i) != Q_R(G_stored)` while still using ZERO Stage-1 `ConeCut`/`SepCut`.
    """
    t0 = time.perf_counter()
    eff_focus_entities = focus_entities
    if eff_focus_entities is None and demand_samples:
        # QIRANA Appendix A instance reduction strictly from training demand samples (zero test leakage)
        eff_focus_entities = {
            ent
            for s in demand_samples
            for fid in s.query_ids
            if 0 <= int(fid) < kg.num_facts
            for ent in (kg.facts[int(fid)][0], kg.facts[int(fid)][2])
        }

    q_base = QIRANAPricer(
        kg,
        fact_values=None,
        stored_ids=stored_ids,
        support_size=support_size,
        swap_ratio=swap_ratio,
        closure_aware=closure_aware,
        focus_entities=eff_focus_entities,
        seed=seed,
    )
    t_support = time.perf_counter() - t0

    opt_stats: Optional[dict] = {} if stats_out is not None else None
    pricer = learn_cdkt_xos(
        q_base.pricer,
        demand_samples,
        kg=kg,
        revenue_weight=revenue_weight,
        enable_sepcut=False,
        enable_edb_prior=enable_edb_prior,
        strict_edb_only=strict_edb_only,
        edb_quantile=edb_quantile,
        num_clauses=num_clauses,
        splitter_rate=splitter_rate,
        stats_out=opt_stats,
    )
    t_total = float(time.perf_counter() - t0)

    if stats_out is not None:
        if demand_samples:
            edge_sizes = np.array(
                [int(np.sum(q_base.pricer.hit_vector_ids(s.query_ids) > 0.5)) for s in demand_samples],
                dtype=np.float64,
            )
            nonempty_pct = float(np.mean(edge_sizes > 0.0) * 100.0)
            mean_edge_sz = float(np.mean(edge_sizes))
        else:
            nonempty_pct = 0.0
            mean_edge_sz = 0.0
        if opt_stats is not None:
            stats_out.update(opt_stats)
        stats_out.update(
            {
                "support_size": int(q_base.support_size),
                "closure_aware": bool(closure_aware),
                "nonempty_hyperedges_pct": nonempty_pct,
                "mean_hyperedge_size": mean_edge_sz,
                "support_build_sec": float(t_support),
                "opt_sec": float(opt_stats.get("total_sec", 0.0)) if opt_stats is not None else 0.0,
                "total_sec": t_total,
            }
        )
    return pricer


# =============================================================================
# 4. Game-Theoretic Attribution Baselines (`FGSV` & `OMQA-Shapley`)
# =============================================================================


def _hypergeom_pmf_exact(s1: int, n: int, s0: int, s: int) -> float:
    """Fast exact hypergeometric PMF C(s0, s1) * C(n - s0, s - s1) / C(n, s) via stdlib `math.lgamma`."""
    rem = s - s1
    if s1 < 0 or s1 > s0 or rem < 0 or rem > (n - s0):
        return 0.0
    log_num = (
        math.lgamma(s0 + 1)
        - math.lgamma(s1 + 1)
        - math.lgamma(s0 - s1 + 1)
        + math.lgamma(n - s0 + 1)
        - math.lgamma(rem + 1)
        - math.lgamma(n - s0 - rem + 1)
    )
    log_den = math.lgamma(n + 1) - math.lgamma(s + 1) - math.lgamma(n - s + 1)
    return math.exp(log_num - log_den)


def compute_fgsv_group_score(
    coalition_ids: Sequence[int],
    player_pool: Sequence[int],
    utility_fn: Callable[[np.ndarray], float],
    budget: int = 256,
    thres: int = 5,
    seed: int = 42,
    pair_diff_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray, float], float]] = None,
) -> float:
    """[Source Paper / Official Repo]:
        K. Lee, Z. Liu, W. Tang, and Y. Zhang, "Faithful Group Shapley Value," NeurIPS 2025
        (Lemma 1 Eq. (7)–(8) p. 4, Theorem 2 Eq. (9) p. 4, Algorithm 1 p. 5;
        upstream reference `Faithful_GSV/exp1_benchmark/estimators.py`
        lines 343–404 `def FGSV`).
    [Preserved Core Mechanism]:
        Direct group Shapley decomposition FGSV(S_0) = (s_0/n)(U([n]) - U(empty)) + sum_{s=1}^{n-1} T(s),
        evaluating exact hypergeometric stratum expectations for `s < thres` (`estimators.py` lines 361–371 +
        Lemma 1 Eq. (8) factor `n / (s * (n - s))`) and coupled central/one-sided finite-difference pairs
        `S_upper, S_lower` around `Es1 = int(round(s0 * s / n))` for `s >= thres` (`estimators.py` lines 374–398 +
        Algorithm 1 line 9 finite-n factor `n / (n - 1)`).
    [Minimal Baseline Extension]:
        None (Native cooperative-game FGSV group estimator).
    """
    pool_arr = np.asarray(list(dict.fromkeys(int(x) for x in player_pool)), dtype=np.int64)
    n = int(pool_arr.shape[0])
    if n == 0:
        return 0.0
    pool_set = set(pool_arr.tolist())
    S0_arr = np.asarray([int(x) for x in dict.fromkeys(int(x) for x in coalition_ids) if int(x) in pool_set], dtype=np.int64)
    s0 = int(S0_arr.shape[0])
    if s0 == 0:
        return 0.0

    empty_i64 = np.empty(0, dtype=np.int64)
    u_empty = float(utility_fn(empty_i64))
    u_full = float(utility_fn(pool_arr))
    if s0 >= n:
        return float(u_full - u_empty)

    S0_set = set(S0_arr.tolist())
    S0_comp = np.asarray([int(x) for x in pool_arr.tolist() if int(x) not in S0_set], dtype=np.int64)
    alpha0 = s0 / float(n)
    linear_term = alpha0 * (u_full - u_empty)
    num_eval = 2

    Ts = np.zeros(n - 1, dtype=np.float64)
    counts = np.zeros(n - 1, dtype=np.int64)
    rng = np.random.default_rng(seed)

    # First pass sweeps shuffled strata 1..n-1 without replacement (variance-reduced stratification),
    # then continues iid `rng.integers(1, n)` matching `estimators.py` line 356 until `budget` is exhausted.
    strata_order = np.arange(1, n, dtype=np.int64)
    rng.shuffle(strata_order)
    pass_idx = 0
    eff_budget = max(int(budget), 4)

    while num_eval < eff_budget:
        if pass_idx < n - 1:
            s = int(strata_order[pass_idx])
            pass_idx += 1
        else:
            s = int(rng.integers(1, n))

        s1_min = max(0, s0 + s - n)
        s1_max = min(s0, s)
        Es1 = int(round(s0 * s / float(n)))

        if s < thres:
            Ts_temp = 0.0
            for s1 in range(s1_min, s1_max + 1):
                S1 = rng.choice(S0_arr, size=s1, replace=False) if s1 > 0 else empty_i64
                rem_s = s - s1
                S_minus_S1 = rng.choice(S0_comp, size=rem_s, replace=False) if rem_s > 0 else empty_i64
                S = np.concatenate((S1, S_minus_S1))
                pmf_val = _hypergeom_pmf_exact(s1, n, s0, s)
                coeff = (n / float(s * (n - s))) * (s1 - s * alpha0)
                Ts_temp += pmf_val * coeff * float(utility_fn(S))
                num_eval += 1

            c_prev = counts[s - 1]
            Ts[s - 1] = (c_prev * Ts[s - 1] + Ts_temp) / float(c_prev + 1)
            counts[s - 1] = c_prev + 1
        else:
            if Es1 + 1 <= s1_max and Es1 - 1 >= s1_min:
                central_ind = 1
                S1_temp = rng.choice(S0_arr, size=Es1 + 1, replace=False)
                S_minus_S1_temp = rng.choice(S0_comp, size=s - Es1 + 1, replace=False)
                c1, c2 = Es1 - 1, s - Es1 - 1
            elif Es1 + 1 <= s1_max:
                central_ind = 0
                S1_temp = rng.choice(S0_arr, size=Es1 + 1, replace=False)
                S_minus_S1_temp = rng.choice(S0_comp, size=s - Es1, replace=False)
                c1, c2 = Es1, s - Es1 - 1
            else:
                central_ind = 0
                S1_temp = rng.choice(S0_arr, size=Es1, replace=False)
                S_minus_S1_temp = rng.choice(S0_comp, size=s - Es1 + 1, replace=False)
                c1, c2 = Es1 - 1, s - Es1

            if pair_diff_fn is not None:
                S_common = np.concatenate((S1_temp[:c1], S_minus_S1_temp[:c2]))
                raw_diff = float(pair_diff_fn(S_common, S1_temp[c1:], S_minus_S1_temp[c2:], u_full))
            else:
                S_upper = np.concatenate((S1_temp, S_minus_S1_temp[:c2]))
                S_lower = np.concatenate((S1_temp[:c1], S_minus_S1_temp))
                raw_diff = float(utility_fn(S_upper)) - float(utility_fn(S_lower))

            diff_u = raw_diff / float(central_ind + 1)
            est_val = (n / float(n - 1)) * alpha0 * (1.0 - alpha0) * diff_u
            c_prev = counts[s - 1]
            Ts[s - 1] = (c_prev * Ts[s - 1] + est_val) / float(c_prev + 1)
            counts[s - 1] = c_prev + 1
            num_eval += 2

    # Horvitz-Thompson adjustment if budget < 2*(n-1) left a subset of random strata unvisited
    visited = counts > 0
    if np.all(visited):
        t_sum = float(np.sum(Ts))
    elif np.any(visited):
        t_sum = float(np.mean(Ts[visited]) * (n - 1))
    else:
        t_sum = 0.0
    return float(linear_term + t_sum)


class FGSVAdaptedPricer:
    """[Source Paper / Official Repo]:
        K. Lee, Z. Liu, W. Tang, and Y. Zhang, "Faithful Group Shapley Value," NeurIPS 2025
        (§3.1 Theorem 1 Eq. (5) p. 3 & §3.2 Algorithm 1 p. 5;
        upstream reference `Faithful_GSV/exp1_benchmark/estimators.py` lines 343–404).
    [Preserved Core Mechanism]:
        Evaluates group valuation `FGSV(S_0)` directly via `compute_fgsv_group_score` (`estimators.FGSV`:
        hypergeometric small-s strata + central finite-difference pairs `S_upper, S_lower`), leveraging
        FGSV Theorem 1's Null-Player & Linearity axioms to localize `player_pool` to non-dummy active cone
        players `bigcup_{f in Reach_R(S_0): v(f)>0} (Cone_R(f) cap pool)` with 100% mathematical equivalence,
        plus paired antithetic singleton Shapley caching for repeated online evaluation.
    [Minimal Baseline Extension]:
        Deductive closure coalitional utility `U(S) = sum_{f in Cl_R(S)} v(f)`, stored-pool query resolution
        `S_0 = {q in Q : q in pool} U bigcup_{q in Q \\ pool} (Cone_R(q) cap pool)` (zero artificial IDB
        penalty), `.calibrate_demand(...)` empirical valuation + 1D step-acceptance scalar `alpha >= 0`
        calibration, and bounded per-query MC budget (`min(fgsv_budget, 96)`) when active cone size > 180.
    """

    EXTENSION_TAG = "[Minimal Baseline Extension]"

    def __init__(
        self,
        kg: HornKG,
        fact_values: Optional[np.ndarray] = None,
        active_pool_ids: Optional[Sequence[int]] = None,
        num_antithetic_pairs: int = 64,
        fgsv_budget: Optional[int] = None,
        thres: int = 5,
        seed: int = 42,
    ) -> None:
        self.kg = kg
        self._explicit_fact_values = fact_values is not None
        self.v = (
            np.ones(kg.num_facts, dtype=np.float64)
            if fact_values is None
            else np.asarray(fact_values, dtype=np.float64).copy()
        )
        self.raw_pool_set: Set[int] = (
            set(kg.base_ids) if active_pool_ids is None else {int(x) for x in active_pool_ids}
        )
        self.num_antithetic_pairs = max(8, int(num_antithetic_pairs))
        self.fgsv_budget = int(fgsv_budget) if fgsv_budget is not None else max(96, 3 * self.num_antithetic_pairs)
        self.thres = int(thres)
        self.seed = int(seed)
        self.scale: float = 1.0
        self.pool: List[int] = []
        self.pool_set: Set[int] = set()
        self.phi = np.zeros(kg.num_facts, dtype=np.float64)
        self._phi_ready: bool = False
        self._cone_pool_cache: Dict[int, Tuple[int, ...]] = {}
        self._group_cache: Dict[Tuple[int, ...], float] = {}
        # Prebuild global CSR Dowling-Gallier arrays & deduplicated 1-step reachability ONCE per KG
        n_f = kg.num_facts
        num_d = len(kg.deriv_heads)
        fwd_sets: List[Set[int]] = [set() for _ in range(n_f)]
        bwd_sets: List[Set[int]] = [set() for _ in range(n_f)]
        prem_lists: List[List[int]] = [[] for _ in range(n_f)]
        init_rem_list: List[int] = [0] * num_d
        for d_id, (body, h) in enumerate(zip(kg.deriv_bodies, kg.deriv_heads)):
            init_rem_list[d_id] = len(body)
            for p in body:
                prem_lists[p].append(d_id)
                if p != h:
                    fwd_sets[p].add(h)
                    bwd_sets[h].add(p)
        self._fwd_adj: List[Tuple[int, ...]] = [tuple(sorted(s)) for s in fwd_sets]
        self._bwd_adj: List[Tuple[int, ...]] = [tuple(sorted(s)) for s in bwd_sets]
        self._g_k = n_f
        self._g_num_d = num_d
        self._g_prem_lists = prem_lists
        self._g_heads_list = list(kg.deriv_heads)
        self._g_init_rem_list = init_rem_list
        indptr = np.zeros(n_f + 1, dtype=np.int32)
        flat_d: List[int] = []
        for u_i, dl in enumerate(prem_lists):
            indptr[u_i] = len(flat_d)
            flat_d.extend(dl)
        indptr[n_f] = len(flat_d)
        self._g_indptr = indptr
        self._g_derivs = np.ascontiguousarray(flat_d, dtype=np.int32) if flat_d else np.zeros(1, dtype=np.int32)
        self._g_heads = np.ascontiguousarray(kg.deriv_heads, dtype=np.int32) if num_d > 0 else np.zeros(1, dtype=np.int32)
        self._g_init_rem = np.ascontiguousarray(init_rem_list, dtype=np.uint16) if num_d > 0 else np.zeros(1, dtype=np.uint16)
        self._g_v_masked = np.zeros(max(1, n_f), dtype=np.float64)
        self._g_in_cl = np.zeros(max(1, n_f), dtype=np.uint8)
        self._g_rem_buf = self._g_init_rem.copy()
        self._g_stack_buf = np.zeros(max(1, n_f), dtype=np.int32)
        self._g_delta_dec_buf = np.zeros(max(1, int(self._g_derivs.shape[0])), dtype=np.int32)
        self._rebuild_active_pool()

    def _rebuild_active_pool(self) -> None:
        """Restrict `self.pool` to `raw_pool_set cap bigcup_{f: v[f]>0} Cone_R(f)`.
        Players outside this union are exact Dummy Players with 0 marginal utility in U(S) = sum_{f in Cl_R(S)} v[f].
        """
        self._cone_pool_cache.clear()
        self._group_cache.clear()
        self._phi_ready = False
        self.phi = np.zeros(self.kg.num_facts, dtype=np.float64)

        pos_fids = np.flatnonzero(self.v > 0.0)
        if len(pos_fids) == 0 or not self.raw_pool_set:
            self.pool = []
            self.pool_set = set()
            return

        in_cone = np.zeros(self.kg.num_facts, dtype=bool)
        in_cone[pos_fids] = True
        q_back: deque[int] = deque(int(x) for x in pos_fids.tolist())
        while q_back:
            u = q_back.popleft()
            for d_id in self.kg.head_to_derivs[u]:
                for p in self.kg.deriv_bodies[d_id]:
                    if not in_cone[p]:
                        in_cone[p] = True
                        q_back.append(p)

        self.pool = sorted(fid for fid in self.raw_pool_set if in_cone[fid])
        self.pool_set = set(self.pool)
        # Precompute exact/antithetic singleton Shapley only when pool is tiny; otherwise keep lazy on demand
        if 0 < len(self.pool) <= 64:
            self._ensure_paired_shapley()

    def _eval_perm(self, perm: List[int], accum: np.ndarray) -> None:
        closed: Set[int] = set()
        rem: Dict[int, int] = {}
        for elem in perm:
            if elem in closed:
                continue
            q = [elem]
            closed.add(elem)
            gain = float(self.v[elem])
            idx = 0
            while idx < len(q):
                f = q[idx]
                idx += 1
                for d_id in self.kg.prem_to_derivs[f]:
                    c = rem.get(d_id)
                    c = (len(self.kg.deriv_bodies[d_id]) - 1) if c is None else (c - 1)
                    rem[d_id] = c
                    if c == 0:
                        h = self.kg.deriv_heads[d_id]
                        if h not in closed:
                            closed.add(h)
                            gain += float(self.v[h])
                            q.append(h)
            accum[elem] += gain

    def _ensure_paired_shapley(self) -> None:
        if self._phi_ready:
            return
        n = len(self.pool)
        if n == 0:
            self._phi_ready = True
            return
        accum = np.zeros(self.kg.num_facts, dtype=np.float64)
        if n <= 7:
            perms = list(itertools.permutations(self.pool))
            for p in perms:
                self._eval_perm(list(p), accum)
            self.phi = accum / float(len(perms))
            self._phi_ready = True
            return

        rng = np.random.default_rng(self.seed)
        arr = list(self.pool)
        for _ in range(self.num_antithetic_pairs):
            rng.shuffle(arr)
            self._eval_perm(arr, accum)
            self._eval_perm(arr[::-1], accum)
        self.phi = accum / float(2 * self.num_antithetic_pairs)
        self._phi_ready = True

    def _resolve_to_pool_support(self, query_ids: Iterable[int]) -> Tuple[int, ...]:
        """Resolve any query `Q` to stored pool players `S_0`: `{q}` if `q in raw_pool_set` else `Cone_R(q) & pool`."""
        s0_set: Set[int] = set()
        for raw_q in set(query_ids):
            q = int(raw_q)
            if q in self.raw_pool_set:
                if q in self.pool_set:
                    s0_set.add(q)
            else:
                sup = self._cone_pool_cache.get(q)
                if sup is None:
                    gids, _, _ = self.kg.extract_backward_cone(q, max_depth=None, max_cone_size=None)
                    sup = tuple(sorted(gid for gid in gids if gid in self.pool_set))
                    self._cone_pool_cache[q] = sup
                s0_set.update(sup)
        return tuple(sorted(s0_set))

    def _eval_unscaled_group_fgsv(self, s0_tup: Tuple[int, ...]) -> float:
        if not s0_tup:
            return 0.0
        cached = self._group_cache.get(s0_tup)
        if cached is not None:
            return cached

        # Forward reachability from S_0 to find all valued facts potentially affected by S_0
        reach: Set[int] = set(s0_tup)
        q_fwd: deque[int] = deque(s0_tup)
        fwd_adj = self._fwd_adj
        while q_fwd:
            u = q_fwd.popleft()
            for h in fwd_adj[u]:
                if h not in reach:
                    reach.add(h)
                    q_fwd.append(h)

        val_reach = [f for f in reach if self.v[f] > 0.0]
        if not val_reach:
            self._group_cache[s0_tup] = 0.0
            return 0.0

        # Exact Theorem 1 Linearity decomposition (Lee et al., NeurIPS 2025):
        # Pure EDB facts (no incoming Horn rules) have linear utility I[e in S], so their exact
        # FGSV contribution is sum_{e in S_0 cap val_edb} v[e] (zero MC variance!), leaving only
        # derivable IDB facts `val_idb` for coalitional FGSV estimation + exact u_full early exit.
        val_idb = [f for f in val_reach if len(self.kg.head_to_derivs[f]) > 0]
        s0_set = set(s0_tup)
        exact_edb_lin = float(sum(self.v[f] for f in val_reach if len(self.kg.head_to_derivs[f]) == 0 and f in s0_set))
        if not val_idb:
            self._group_cache[s0_tup] = exact_edb_lin
            return exact_edb_lin

        # Backward cone from `val_idb` yields the exact non-dummy local subgraph `cone_nodes` & `loc_pool`
        cone_nodes_set: Set[int] = set(val_idb)
        q_bwd: deque[int] = deque(val_idb)
        bwd_adj = self._bwd_adj
        while q_bwd:
            u = q_bwd.popleft()
            for p in bwd_adj[u]:
                if p not in cone_nodes_set:
                    cone_nodes_set.add(p)
                    q_bwd.append(p)

        loc_pool = sorted(fid for fid in cone_nodes_set if fid in self.pool_set)
        s0_idb = tuple(g for g in s0_tup if g in cone_nodes_set)
        if not loc_pool or not s0_idb:
            self._group_cache[s0_tup] = exact_edb_lin
            return exact_edb_lin

        # If the localized cone is a giant dense SCC (>180 pool nodes) and |S_0| == 1, use precomputed paired SV(i)
        if len(loc_pool) > 180 and len(s0_tup) == 1:
            self._ensure_paired_shapley()
            val_s = max(0.0, float(self.phi[s0_tup[0]]))
            self._group_cache[s0_tup] = val_s
            return val_s

        # Evaluate exact U_{val_idb}(S) = sum_{f in Cl_R(S) cap val_idb} v[f] directly over prebuilt CSR
        v_masked = self._g_v_masked
        val_idx = np.asarray(val_idb, dtype=np.int64)
        v_masked[val_idx] = self.v[val_idx]
        try:
            pair_diff_fn = None
            if _C_LIB is not None:
                k_g = self._g_k
                nd_g = self._g_num_d
                v_ptr = v_masked.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                ind_ptr = self._g_indptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                drv_ptr = self._g_derivs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                hd_ptr = self._g_heads.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                ir_ptr = self._g_init_rem.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                cl_ptr = self._g_in_cl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                rm_ptr = self._g_rem_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
                st_ptr = self._g_stack_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                dd_ptr = self._g_delta_dec_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
                u_cap_all = float(np.sum(self.v[val_idx]))
                c_util_fn = _C_LIB.prism_dg_closure_utility
                c_diff_fn = _C_LIB.prism_dg_pair_diff
                i64_p = ctypes.POINTER(ctypes.c_int64)

                def _loc_utility(S_arr: np.ndarray) -> float:
                    n_s = int(S_arr.shape[0])
                    if n_s == 0:
                        return 0.0
                    s_c = np.ascontiguousarray(S_arr, dtype=np.int64)
                    return float(
                        c_util_fn(
                            k_g,
                            nd_g,
                            v_ptr,
                            ind_ptr,
                            drv_ptr,
                            hd_ptr,
                            ir_ptr,
                            s_c.ctypes.data_as(i64_p),
                            n_s,
                            u_cap_all,
                            cl_ptr,
                            rm_ptr,
                            st_ptr,
                        )
                    )

                def pair_diff_fn(S_com: np.ndarray, d_up: np.ndarray, d_lo: np.ndarray, u_full_v: float) -> float:
                    sc = np.ascontiguousarray(S_com, dtype=np.int64)
                    su = np.ascontiguousarray(d_up, dtype=np.int64)
                    sl = np.ascontiguousarray(d_lo, dtype=np.int64)
                    return float(
                        c_diff_fn(
                            k_g,
                            nd_g,
                            v_ptr,
                            ind_ptr,
                            drv_ptr,
                            hd_ptr,
                            ir_ptr,
                            sc.ctypes.data_as(i64_p),
                            int(sc.shape[0]),
                            su.ctypes.data_as(i64_p),
                            int(su.shape[0]),
                            sl.ctypes.data_as(i64_p),
                            int(sl.shape[0]),
                            float(u_full_v),
                            cl_ptr,
                            rm_ptr,
                            st_ptr,
                            dd_ptr,
                        )
                    )
            else:
                k_g = self._g_k
                prem_lists = self._g_prem_lists
                heads_list = self._g_heads_list
                init_rem_list = self._g_init_rem_list

                def _loc_utility(S_arr: np.ndarray) -> float:
                    if S_arr.shape[0] == 0:
                        return 0.0
                    in_cl = [False] * k_g
                    rem = list(init_rem_list)
                    stack: List[int] = []
                    tot_u = 0.0
                    for raw_x in S_arr.tolist():
                        x = int(raw_x)
                        if not in_cl[x]:
                            in_cl[x] = True
                            tot_u += float(v_masked[x])
                            stack.append(x)
                    idx = 0
                    while idx < len(stack):
                        u_node = stack[idx]
                        idx += 1
                        for d_i in prem_lists[u_node]:
                            new_r = rem[d_i] - 1
                            rem[d_i] = new_r
                            if new_r == 0:
                                h_node = heads_list[d_i]
                                if not in_cl[h_node]:
                                    in_cl[h_node] = True
                                    tot_u += float(v_masked[h_node])
                                    stack.append(h_node)
                    return tot_u

            eff_b = self.fgsv_budget if len(loc_pool) <= 180 else min(self.fgsv_budget, 96)
            grp_seed = (self.seed * 1_000_003 + hash(s0_tup)) & 0x7FFFFFFF
            raw_fgsv = compute_fgsv_group_score(
                s0_idb,
                loc_pool,
                _loc_utility,
                budget=eff_b,
                thres=self.thres,
                seed=grp_seed,
                pair_diff_fn=pair_diff_fn,
            )
        finally:
            v_masked[val_idx] = 0.0

        score = max(0.0, exact_edb_lin + float(raw_fgsv))
        self._group_cache[s0_tup] = score
        return score

    def calibrate_demand(
        self,
        demand_samples: Sequence[BuyerDemandSample],
        revenue_weight: float = 0.58,
        edb_quantile: float = 0.50,
        splitter_rate: float = 0.0,
    ) -> "FGSVAdaptedPricer":
        """Estimate empirical valuations strictly from `demand_samples` (never needing oracle `vals`!) and fit
        the optimal nonnegative scale factor `alpha >= 0` maximizing the step-acceptance objective on `demand_samples`.
        """
        agg = aggregate_demand_samples(demand_samples)
        if not agg:
            return self
        v_emp, _ = _estimate_empirical_fact_valuations(
            self.kg, demand_samples, self.raw_pool_set, edb_quantile=edb_quantile
        )
        self.v = v_emp
        self._rebuild_active_pool()

        self.scale = 1.0
        raw_p = np.array([self._eval_unscaled_group_fgsv(self._resolve_to_pool_support(s.query_ids)) for s in agg], dtype=np.float64)
        vals = np.array([float(s.valuation) for s in agg], dtype=np.float64)
        omegas = np.array([float(s.weight) for s in agg], dtype=np.float64)
        self.scale = _fit_step_acceptance_scalar(raw_p, vals, omegas, revenue_weight=revenue_weight)
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        if not query_ids:
            return 0.0
        s0_tup = self._resolve_to_pool_support(query_ids)
        return float(self.scale * self._eval_unscaled_group_fgsv(s0_tup))

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        if not cq_res.union_fact_ids:
            return 0.0
        s0_tup = self._resolve_to_pool_support(cq_res.union_fact_ids)
        return float(self.scale * self._eval_unscaled_group_fgsv(s0_tup))


def compute_omqa_drastic_shapley_boolean(
    endogenous_players: Sequence[int],
    minimal_witnesses: Sequence[Sequence[int]],
    num_perms: int = 256,
    seed: int = 42,
) -> Dict[int, float]:
    """[Source Paper / Official Repo]:
        M. Bienvenu, D. Figueira, and P. Lafourcade, "Shapley Value Computation in Ontology-Mediated Query
        Answering," Proc. KR 2024 (§3.1 Eq. (1)–(2) p. 14,
        §3.2 Drastic Wealth Function `xi^dr_{q, D}` p. 15, §4.2 Query Entailment & Example 10 p. 22).
    [Preserved Core Mechanism]:
        Computes the drastic Shapley value `Sh_{xi^dr}(alpha)` for each endogenous assertion `alpha in A_n`
        under `xi^dr(S) = v_S - v_x` (`v_S = 1` iff `S U A_x |= q`). Uses exact subset bitmask enumeration
        (Eq. (2) of KR 2024, mathematically identical to all `k!` permutations) whenever the relevant endogenous
        support has size `<= 12` (covering `len(endogenous_players) <= 8` and beyond in microseconds), and
        paired antithetic permutations over Python bitmasks when `> 12`.
    [Minimal Baseline Extension]:
        None (Native KR 2024 Boolean OMQ drastic Shapley computation).
    """
    players = list(dict.fromkeys(int(p) for p in endogenous_players))
    out: Dict[int, float] = {p: 0.0 for p in players}
    if not players or not minimal_witnesses:
        return out

    player_set = set(players)
    raw_wits: List[Set[int]] = []
    for w in minimal_witnesses:
        w_endo = {int(x) for x in w if int(x) in player_set}
        if len(w_endo) == 0:
            # Exogenous KB alone already entails q (`v_x == 1`), so xi^dr(S) == 0 for all S (§3.2 p. 15)
            return out
        raw_wits.append(w_endo)

    # Prune non-minimal supersets so only inclusion-minimal endogenous supports remain
    raw_wits.sort(key=len)
    min_wits: List[Set[int]] = []
    for w_set in raw_wits:
        if not any(prev.issubset(w_set) for prev in min_wits):
            min_wits.append(w_set)

    # By KR 2024 (Null-db) axiom (p. 15), assertions outside all minimal supports have exact Shapley value 0
    rel_set = set().union(*min_wits)
    rel_players = [p for p in players if p in rel_set]
    m_rel = len(rel_players)
    if m_rel == 0:
        return out
    if m_rel == 1:
        out[rel_players[0]] = 1.0
        return out

    rel_to_idx = {p: i for i, p in enumerate(rel_players)}
    wit_masks = [sum(1 << rel_to_idx[x] for x in w_set) for w_set in min_wits]

    if m_rel <= 12:
        n_states = 1 << m_rel
        states = np.arange(n_states, dtype=np.uint32)
        sat = np.zeros(n_states, dtype=bool)
        for wm in wit_masks:
            wm_u32 = np.uint32(wm)
            sat |= (states & wm_u32) == wm_u32

        popcnt = np.zeros(n_states, dtype=np.int32)
        for bit_i in range(m_rel):
            popcnt += ((states >> np.uint32(bit_i)) & np.uint32(1)).astype(np.int32)

        denom = float(math.factorial(m_rel))
        w_by_sz = np.array(
            [math.factorial(s) * math.factorial(m_rel - s - 1) / denom for s in range(m_rel)],
            dtype=np.float64,
        )
        for j, p_id in enumerate(rel_players):
            b_u32 = np.uint32(1 << j)
            without_j = states[(states & b_u32) == 0]
            pivotal = (~sat[without_j]) & sat[without_j | b_u32]
            out[p_id] = float(np.sum(w_by_sz[popcnt[without_j[pivotal]]]))
        return out

    # Paired antithetic permutations with per-element witness index & Python arbitrary-width int bitmasks
    elem_wits: List[List[int]] = [[] for _ in range(m_rel)]
    for wm in wit_masks:
        for j in range(m_rel):
            if (wm >> j) & 1:
                elem_wits[j].append(wm)

    rng = np.random.default_rng(seed)
    n_pairs = max(1, (int(num_perms) + 1) // 2)
    counts = np.zeros(m_rel, dtype=np.float64)
    order = list(range(m_rel))

    def _run_perm(seq: List[int]) -> None:
        cur_mask = 0
        for x in seq:
            cur_mask |= 1 << x
            for wm in elem_wits[x]:
                if (cur_mask & wm) == wm:
                    counts[x] += 1.0
                    return

    for _ in range(n_pairs):
        rng.shuffle(order)
        _run_perm(order)
        _run_perm(order[::-1])

    counts /= float(2 * n_pairs)
    for j, p_id in enumerate(rel_players):
        out[p_id] = float(counts[j])
    return out


class OMQAShapleyPricer:
    """[Source Paper / Official Repo]:
        M. Bienvenu, D. Figueira, and P. Lafourcade, "Shapley Value Computation in Ontology-Mediated Query
        Answering," Proc. KR 2024 (§3.2 p. 15, §4.2 p. 22,
        Example 10 p. 22).
    [Preserved Core Mechanism]:
        Endogenous players are restricted strictly to stored ABox assertions `stored_ids` (`A_n`, default
        `set(kg.base_ids)`); unmaterialized IDB derived facts (`fid not in stored_ids`) are NEVER included in
        the permutation player pool, while TBox Horn rules `R` act as exogenous background knowledge (`T_x`).
        Uses exact subset/permutation drastic Shapley when `|endo_cone| <= 8` (and paired antithetic permutations
        above 8), plus native CQ Why-Provenance drastic Shapley evaluation in `price_cq_provenance`.
    [Minimal Baseline Extension]:
        Aggregates ABox attributions across valued queries/targets, resolves unmaterialized ground queries to
        `Cone_R(q) & stored_ids`, calibrates empirical valuations + nonnegative 1D step-acceptance scale factor
        `alpha >= 0` on `demand_samples` via `.calibrate_demand(...)`, and bounds exponential DNF witness
        unfolding in `price_cq_provenance` (`max_cone_size=80`, `wit_fam[:12]`, `max_supports=3`, `<= 16`
        combined ABox witnesses) for polynomial runtime on multi-hop joins.
    """

    EXTENSION_TAG = "[Minimal Baseline Extension]"

    def __init__(
        self,
        kg: HornKG,
        fact_values: Optional[np.ndarray] = None,
        stored_ids: Optional[Set[int]] = None,
        num_perms_per_target: int = 64,
        max_targets: int = 400,
        seed: int = 42,
    ) -> None:
        self.kg = kg
        self.stored_ids: Set[int] = set(kg.base_ids) if stored_ids is None else {int(x) for x in stored_ids}
        self._explicit_fact_values = fact_values is not None
        self.v = (
            np.ones(kg.num_facts, dtype=np.float64)
            if fact_values is None
            else np.asarray(fact_values, dtype=np.float64).copy()
        )
        self.num_perms_per_target = max(16, int(num_perms_per_target))
        self.max_targets = max(1, int(max_targets))
        self.seed = int(seed)
        self.scale: float = 1.0
        self.attr = np.zeros(kg.num_facts, dtype=np.float64)
        self._unit_abox_val: float = 1.0
        self._cone_stored_cache: Dict[int, Tuple[int, ...]] = {}
        self._min_supports_cache: Dict[int, Tuple[Tuple[int, ...], ...]] = {}
        self._cq_cache: Dict[Tuple[Tuple[Tuple[int, ...], ...], ...], float] = {}
        self._compute_local_omqa_shapley(self.num_perms_per_target, self.max_targets, self.seed)

    def _compute_local_omqa_shapley(self, num_perms: int, max_targets: int, seed: int) -> None:
        self.attr = np.zeros(self.kg.num_facts, dtype=np.float64)
        self._cq_cache.clear()
        rng = np.random.default_rng(seed)
        active = np.flatnonzero(self.v > 0.0)
        if len(active) == 0 or not self.stored_ids:
            return
        pos_stored_vals = [float(self.v[fid]) for fid in self.stored_ids if self.v[fid] > 0.0]
        self._unit_abox_val = float(np.median(pos_stored_vals)) if pos_stored_vals else 1.0

        if len(active) > max_targets:
            probs = self.v[active] / np.sum(self.v[active])
            chosen = rng.choice(active, size=max_targets, replace=False, p=probs)
            scale = float(np.sum(self.v[active]) / np.sum(self.v[chosen]))
        else:
            chosen = active
            scale = 1.0

        for tid in chosen:
            tid_int = int(tid)
            vf = float(self.v[tid_int]) * scale
            gids, loc_derivs, t_loc = self.kg.extract_backward_cone(tid_int, max_cone_size=96)
            endo_locs = [i for i, gid in enumerate(gids) if gid in self.stored_ids]
            # Fallback to untruncated cone if `max_cone_size=96` missed stored ABox premises
            if not endo_locs or (
                tid_int not in self.stored_ids
                and tid_int not in self.kg.forward_closure_ids([gids[i] for i in endo_locs])
            ):
                gids, loc_derivs, t_loc = self.kg.extract_backward_cone(tid_int, max_depth=None, max_cone_size=None)
                endo_locs = [i for i, gid in enumerate(gids) if gid in self.stored_ids]

            if not endo_locs:
                continue
            if len(endo_locs) == 1:
                self.attr[gids[endo_locs[0]]] += vf
                continue
            if not loc_derivs:
                if tid_int in self.stored_ids:
                    self.attr[tid_int] += vf
                continue

            k = len(gids)
            prem_to_d: List[List[int]] = [[] for _ in range(k)]
            heads = [h for _, h in loc_derivs]
            init_rem = [len(b) for b, _ in loc_derivs]
            for d_i, (body, _) in enumerate(loc_derivs):
                for p in body:
                    prem_to_d[p].append(d_i)

            m_endo = len(endo_locs)
            if m_endo <= 8:
                # Exact subset-enumeration drastic Shapley (KR 2024 Eq. (2)) strictly over `endo_locs`
                n_states = 1 << m_endo
                sat = np.zeros(n_states, dtype=bool)
                popcnt = np.zeros(n_states, dtype=np.int32)
                for mask in range(1, n_states):
                    popcnt[mask] = popcnt[mask >> 1] + (mask & 1)
                    in_S = [False] * k
                    rem = list(init_rem)
                    q_cl: List[int] = []
                    hit = False
                    for bit_j in range(m_endo):
                        if (mask >> bit_j) & 1:
                            loc_x = endo_locs[bit_j]
                            if loc_x == t_loc:
                                hit = True
                                break
                            in_S[loc_x] = True
                            q_cl.append(loc_x)
                    idx_q = 0
                    while (not hit) and idx_q < len(q_cl):
                        u_node = q_cl[idx_q]
                        idx_q += 1
                        for d_i in prem_to_d[u_node]:
                            rem[d_i] -= 1
                            if rem[d_i] == 0:
                                h_node = heads[d_i]
                                if h_node == t_loc:
                                    hit = True
                                    break
                                if not in_S[h_node]:
                                    in_S[h_node] = True
                                    q_cl.append(h_node)
                    sat[mask] = hit

                if not sat[n_states - 1]:
                    continue
                denom = float(math.factorial(m_endo))
                w_sz = np.array(
                    [math.factorial(s) * math.factorial(m_endo - s - 1) / denom for s in range(m_endo)],
                    dtype=np.float64,
                )
                states = np.arange(n_states, dtype=np.int32)
                for bit_j, loc_x in enumerate(endo_locs):
                    b_val = 1 << bit_j
                    without_j = states[(states & b_val) == 0]
                    piv = (~sat[without_j]) & sat[without_j | b_val]
                    sh_val = float(np.sum(w_sz[popcnt[without_j[piv]]]))
                    self.attr[gids[loc_x]] += vf * sh_val
            else:
                # Paired antithetic permutations strictly over `endo_locs` (stored ABox assertions only!)
                n_pairs = max(1, (num_perms + 1) // 2)
                counts = np.zeros(m_endo, dtype=np.float64)
                order_idx = list(range(m_endo))

                def _eval_endo_perm(seq_idx: List[int]) -> None:
                    in_S = [False] * k
                    rem = list(init_rem)
                    for pos_j in seq_idx:
                        x = endo_locs[pos_j]
                        if x == t_loc:
                            counts[pos_j] += 1.0
                            return
                        if in_S[x]:
                            continue
                        q_cl = [x]
                        in_S[x] = True
                        idx_q = 0
                        while idx_q < len(q_cl):
                            u_node = q_cl[idx_q]
                            idx_q += 1
                            for d_i in prem_to_d[u_node]:
                                rem[d_i] -= 1
                                if rem[d_i] == 0:
                                    h_node = heads[d_i]
                                    if h_node == t_loc:
                                        counts[pos_j] += 1.0
                                        return
                                    if not in_S[h_node]:
                                        in_S[h_node] = True
                                        q_cl.append(h_node)

                for _ in range(n_pairs):
                    rng.shuffle(order_idx)
                    _eval_endo_perm(order_idx)
                    _eval_endo_perm(order_idx[::-1])

                counts /= float(2 * n_pairs)
                for bit_j, loc_x in enumerate(endo_locs):
                    self.attr[gids[loc_x]] += vf * float(counts[bit_j])

    def _resolve_cone_stored(self, fid: int) -> Tuple[int, ...]:
        if fid in self.stored_ids:
            return (fid,)
        hit = self._cone_stored_cache.get(fid)
        if hit is None:
            gids, _, _ = self.kg.extract_backward_cone(fid, max_depth=None, max_cone_size=None)
            hit = tuple(sorted(g for g in gids if g in self.stored_ids))
            self._cone_stored_cache[fid] = hit
        return hit

    def _minimal_stored_supports_for_fact(self, fid: int, max_supports: int = 6) -> Tuple[Tuple[int, ...], ...]:
        """Extract minimal `stored_ids` ABox supports entailing `fid` under Horn TBox `R`."""
        cached = self._min_supports_cache.get(fid)
        if cached is not None:
            return cached

        supports: List[Set[int]] = []
        if fid in self.stored_ids:
            supports.append({fid})

        gids, loc_derivs, t_loc = self.kg.extract_backward_cone(fid, max_cone_size=80)
        endo_locs = [i for i, g in enumerate(gids) if g in self.stored_ids and g != fid]
        if loc_derivs and endo_locs:
            # Sample diverse greedy minimal cuts/supports over `endo_locs` via backward unfolding / pruning
            rng_loc = np.random.default_rng((self.seed * 1315423911 + fid) & 0x7FFFFFFF)
            endo_gids = [gids[i] for i in endo_locs]
            for trial in range(max_supports):
                cand = list(endo_gids)
                if trial > 0:
                    rng_loc.shuffle(cand)
                if fid not in self.kg.forward_closure_ids(cand):
                    continue
                cur_sup = set(cand)
                for g_chk in list(cand):
                    trial_minus = cur_sup - {g_chk}
                    if fid in self.kg.forward_closure_ids(trial_minus):
                        cur_sup = trial_minus
                if cur_sup and not any(prev.issubset(cur_sup) for prev in supports):
                    supports = [prev for prev in supports if not cur_sup.issubset(prev)]
                    supports.append(cur_sup)
                if len(supports) >= max_supports:
                    break

        if not supports:
            fallback = set(self._resolve_cone_stored(fid))
            if fallback:
                supports.append(fallback)

        res_tups = tuple(sorted(tuple(sorted(s)) for s in supports))
        self._min_supports_cache[fid] = res_tups
        return res_tups

    def calibrate_demand(
        self,
        demand_samples: Sequence[BuyerDemandSample],
        revenue_weight: float = 0.58,
        edb_quantile: float = 0.50,
        splitter_rate: float = 0.0,
    ) -> "OMQAShapleyPricer":
        """Estimate target valuations purely from `demand_samples` and fit the optimal nonnegative scale `alpha >= 0`
        maximizing the exact step-acceptance `(revenue_weight * rev + (1 - revenue_weight) * welfare)` objective.
        """
        agg = aggregate_demand_samples(demand_samples)
        if not agg:
            return self
        v_emp, u0 = _estimate_empirical_fact_valuations(
            self.kg, demand_samples, self.stored_ids, edb_quantile=edb_quantile
        )
        self.v = v_emp
        self._unit_abox_val = u0
        self.scale = 1.0
        self._compute_local_omqa_shapley(self.num_perms_per_target, self.max_targets, self.seed)

        raw_p = np.array([self.price_ids(s.query_ids) for s in agg], dtype=np.float64)
        vals = np.array([float(s.valuation) for s in agg], dtype=np.float64)
        omegas = np.array([float(s.weight) for s in agg], dtype=np.float64)
        alpha_star = _fit_step_acceptance_scalar(raw_p, vals, omegas, revenue_weight=revenue_weight)
        self.attr *= alpha_star
        self._unit_abox_val *= alpha_star
        self.scale = 1.0
        self._cq_cache.clear()
        return self

    def price_ids(self, query_ids: Sequence[int]) -> float:
        if not query_ids:
            return 0.0
        sup: Set[int] = set()
        for raw_q in set(query_ids):
            q = int(raw_q)
            if q in self.stored_ids:
                sup.add(q)
            else:
                sup.update(self._resolve_cone_stored(q))
        return float(self.scale * sum(self.attr[a] for a in sup))

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        """Native OMQA drastic Shapley pricing over `cq_res.answer_witnesses` (Bienvenu et al., KR 2024 §3.2 & §4.2):
        Resolves each witness tuple to minimal `stored_ids` ABox supports, computes `compute_omqa_drastic_shapley_boolean`
        per answer over active endogenous ABox facts, and aggregates calibrated ABox responsibilities with witness caching.
        """
        if not cq_res.answer_witnesses:
            return 0.0
        sig = cq_res.answer_witnesses
        cached = self._cq_cache.get(sig)
        if cached is not None:
            return float(self.scale * cached)

        resp_accum: Dict[int, float] = defaultdict(float)
        for ans_idx, wit_fam in enumerate(cq_res.answer_witnesses):
            if not wit_fam:
                continue
            abox_witnesses: List[Tuple[int, ...]] = []
            for w_tup in wit_fam[:12]:
                per_fact_sups = [self._minimal_stored_supports_for_fact(int(fid), max_supports=3) for fid in w_tup]
                if any(len(s_list) == 0 for s_list in per_fact_sups):
                    continue
                # Combine minimal ABox supports across atoms of `w_tup` (bounded at 12 combinations)
                combos: List[Set[int]] = [set()]
                for s_list in per_fact_sups:
                    nxt_c: List[Set[int]] = []
                    for prev_s in combos:
                        for sup_tup in s_list:
                            nxt_c.append(prev_s | set(sup_tup))
                            if len(nxt_c) >= 12:
                                break
                        if len(nxt_c) >= 12:
                            break
                    combos = nxt_c
                for c_set in combos:
                    if c_set:
                        abox_witnesses.append(tuple(sorted(c_set)))
                    if len(abox_witnesses) >= 16:
                        break
                if len(abox_witnesses) >= 16:
                    break

            if not abox_witnesses:
                continue
            endo_ans = sorted({a for w in abox_witnesses for a in w})
            min_arity = float(min(len(w) for w in abox_witnesses))
            sh_map = compute_omqa_drastic_shapley_boolean(
                endo_ans,
                abox_witnesses,
                num_perms=self.num_perms_per_target,
                seed=(self.seed + 7919 * (ans_idx + 1)) & 0x7FFFFFFF,
            )
            for a_fid, sh_v in sh_map.items():
                if sh_v > 0.0:
                    resp_accum[a_fid] = min(1.0, resp_accum[a_fid] + min_arity * sh_v)

        total_unscaled = 0.0
        for a_fid, r_weight in resp_accum.items():
            w_a = float(self.attr[a_fid]) if self.attr[a_fid] > 1e-9 else self._unit_abox_val
            total_unscaled += r_weight * w_a

        self._cq_cache[sig] = total_unscaled
        return float(self.scale * total_unscaled)


# =============================================================================
# 5. Unbounded-Order Capacity / Interaction Baselines (`Dual-IRLS` & `ProxySPEX`)
# =============================================================================


class SignedMobiusBitsetPricer:
    """Evaluates general signed uncapped Möbius polynomial (for `Dual-IRLS-Orig` / `ProxySPEX-Orig`)."""

    def __init__(
        self,
        fact_to_id: Dict[Triple, int],
        masks: np.ndarray,
        weights: np.ndarray,
        conjunctions: Sequence[Tuple[int, ...]],
        mobius_weights: np.ndarray,
        intercept: float = 0.0,
    ) -> None:
        self.fact_to_id = fact_to_id
        self.masks = np.ascontiguousarray(masks, dtype=np.uint64)
        self.num_facts, self.num_words = self.masks.shape
        self.num_samples = int(weights.shape[0])
        self._padded_weights = np.zeros(self.num_words * 64, dtype=np.float64)
        self._padded_weights[: self.num_samples] = np.asarray(weights, dtype=np.float64)
        self.intercept = float(intercept)
        keep = [i for i, g in enumerate(mobius_weights) if abs(float(g)) > 1e-11 and len(conjunctions[i]) >= 2]
        self.conjunctions = [tuple(sorted(set(int(c) for c in conjunctions[i]))) for i in keep]
        self.mobius_weights = np.asarray([mobius_weights[i] for i in keep], dtype=np.float64)
        self.virt_masks = pack_cut_subsets_to_words(self.conjunctions, self.num_words)

    def _price_from_hw(self, hw: np.ndarray) -> float:
        if not np.any(hw):
            return 0.0
        bits_full = _BYTE_LUT[hw.view(np.uint8)].ravel()
        val = self.intercept + float(np.dot(bits_full, self._padded_weights))
        if len(self.conjunctions) > 0:
            fired = np.all((self.virt_masks & hw) == self.virt_masks, axis=1)
            val += float(np.dot(self.mobius_weights, fired))
        return max(0.0, val)

    def price_ids(self, query_ids: Sequence[int]) -> float:
        if not query_ids:
            return 0.0
        if len(query_ids) == 1:
            hw = self.masks[query_ids[0]]
        elif len(query_ids) == 2:
            hw = np.bitwise_or(self.masks[query_ids[0]], self.masks[query_ids[1]])
        else:
            hw = np.bitwise_or.reduce(self.masks[np.asarray(query_ids, dtype=np.int64)], axis=0)
        return self._price_from_hw(hw)

    def price_cq_provenance(self, cq_res: CQProvenanceResult) -> float:
        if not cq_res.answer_witnesses:
            return 0.0
        dummy = PRISMBitsetPricer(self.fact_to_id, self.masks, np.zeros(self.num_samples))
        return self._price_from_hw(dummy.cq_hit_words(cq_res))


def _calibrate_capped_milp_on_candidate_pool(
    work_pricer: PRISMBitsetPricer,
    agg_samples: Sequence[BuyerDemandSample],
    cand_conjunctions: Sequence[Tuple[int, ...]],
    eps_arb: float,
    kg: Optional[HornKG] = None,
    raw_demand_samples: Optional[Sequence[BuyerDemandSample]] = None,
    enable_edb_prior: bool = True,
    enable_deductive_guard: bool = True,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    revenue_weight: float = 0.58,
    anchor_reg: float = 1e-4,
    splitter_rate: float = 0.0,
    node_limit: Optional[int] = DEFAULT_MILP_NODE_LIMIT,
    time_limit: Optional[float] = None,
    Z_bool_override: Optional[np.ndarray] = None,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
) -> PRISMBitsetPricer:
    """Fair `[Minimal Baseline Extension]` calibration on identical step-acceptance MILP, eps-cap,
    closure-invariant deductive synergy guard (`compute_deductive_synergy_caps`),
    Empirical-Bayes EDB linear anchor (`compute_edb_anchor_constraints`), and convergent lazy singleton separation.
    """
    m = work_pricer.num_samples
    if not agg_samples or m == 0:
        return PRISMBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], np.empty(0), max(0.0, float(eps_arb)))

    if Z_bool_override is not None:
        Z_dem_bool = np.asarray(Z_bool_override, dtype=bool)
    else:
        Z_dem_bool = np.vstack([work_pricer.hit_vector_ids(s.query_ids) > 0.5 for s in agg_samples])
    Z_dem = Z_dem_bool.astype(np.float64)
    vals = np.array([s.valuation for s in agg_samples], dtype=np.float64)
    omegas = np.array([s.weight for s in agg_samples], dtype=np.float64)
    omegas = omegas / np.sum(omegas)
    max_val = float(np.max(vals))
    eps_pos = max(0.0, float(eps_arb))
    per_query_eps = (
        compute_deductive_synergy_caps(kg, agg_samples, eps_pos, cq_results=cq_results)
        if (enable_deductive_guard and eps_pos > 1e-12)
        else np.full(len(agg_samples), eps_pos, dtype=np.float64)
    )
    Z_forbid = Z_dem_bool[per_query_eps <= 1e-12]
    per_query_M = np.sum(Z_dem, axis=1) * max_val + per_query_eps

    Z_edb_anchor: Optional[np.ndarray] = None
    edb_cap_val = 0.0
    if enable_edb_prior and kg is not None:
        ref_samples = raw_demand_samples if raw_demand_samples is not None else agg_samples
        Z_edb_anchor, edb_cap_val = compute_edb_anchor_constraints(
            kg, work_pricer, ref_samples, Z_dem_bool, edb_quantile=edb_quantile, strict_edb_only=strict_edb_only
        )

    raw_cols = list(dict.fromkeys(tuple(sorted(set(int(c) for c in col))) for col in cand_conjunctions if len(col) >= 2))
    # Remove columns hitting pure-linear (`eps_i == 0`) queries and deduplicate collinear columns on Z_dem
    sig_to_best: Dict[bytes, Tuple[int, ...]] = {}
    for col in raw_cols:
        if Z_forbid.shape[0] > 0 and np.any(np.all(Z_forbid[:, col], axis=1)):
            continue
        col_cov = np.all(Z_dem_bool[:, col], axis=1)
        if not np.any(col_cov):
            continue
        sig = np.packbits(col_cov).tobytes()
        prev = sig_to_best.get(sig)
        if prev is None or len(col) > len(prev):
            sig_to_best[sig] = col
    cols = list(sig_to_best.values())
    U_sing_all = (
        extract_dedup_singleton_cut_matrix(work_pricer) if (eps_pos > 1e-12 and cols) else np.zeros((0, m), dtype=bool)
    )
    act_u_indices: List[int] = []
    if len(cols) > 0 and U_sing_all.shape[0] > 0:
        S_u = np.column_stack([np.all(U_sing_all[:, col], axis=1) for col in cols])
        has_hit = np.any(S_u, axis=1)
        if np.any(has_hit):
            _, uniq_idx = np.unique(np.packbits(S_u[has_hit], axis=1), axis=0, return_index=True)
            dedup_u = list(np.flatnonzero(has_hit)[np.sort(uniq_idx)])
            act_u_indices = dedup_u[:128]

    act_u_set = set(act_u_indices)
    sol = None
    cert_gap = 0.0
    stop_status = "optimal"
    t_cal0 = time.perf_counter()
    while True:
        U_act = U_sing_all[act_u_indices] if act_u_indices else np.zeros((0, m), dtype=bool)
        c, lb, ub, integrality, A_ub, b_ub = build_master_matrices(
            Z_dem,
            vals,
            omegas,
            per_query_M,
            max_val,
            eps_pos,
            revenue_weight,
            anchor_reg,
            float(splitter_rate),
            cols,
            U_act,
            Z_edb_anchor=Z_edb_anchor,
            edb_cap=edb_cap_val,
            per_query_eps=per_query_eps,
        )
        milp_opts: dict = {"mip_rel_gap": DEFAULT_MIP_REL_GAP}
        if node_limit is not None:
            milp_opts["node_limit"] = int(node_limit)
        if time_limit is not None:
            milp_opts["time_limit"] = max(0.5, float(time_limit) - (time.perf_counter() - t_cal0))
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_ub, -np.inf, b_ub),
            options=milp_opts,
        )
        if res.x is None:
            milp_opts_np = dict(milp_opts)
            milp_opts_np["presolve"] = False
            if time_limit is not None:
                milp_opts_np["time_limit"] = max(0.5, float(time_limit) - (time.perf_counter() - t_cal0))
            res = milp(
                c=c,
                integrality=integrality,
                bounds=Bounds(lb, ub),
                constraints=LinearConstraint(A_ub, -np.inf, b_ub),
                options=milp_opts_np,
            )
        sol = res.x if res.x is not None else np.zeros_like(c)
        cert_gap = float(getattr(res, "mip_gap", 0.0) or 0.0) if res.x is not None else 1.0
        stop_status = "optimal" if (res.x is not None and int(getattr(res, "status", 0)) == 0) else "node_or_time_limit"
        if res.x is None or not cols or U_sing_all.shape[0] <= len(act_u_indices):
            break
        if time_limit is not None and (time.perf_counter() - t_cal0) >= float(time_limit):
            break
        g_pos = np.flatnonzero(sol[m : m + len(cols)] > 1e-10)
        if len(g_pos) == 0:
            break
        u_syn = np.column_stack([np.all(U_sing_all[:, cols[j]], axis=1) for j in g_pos]) @ sol[m + g_pos]
        viol_order = np.argsort(-u_syn)
        viol = [int(u_i) for u_i in viol_order if u_syn[int(u_i)] > eps_pos + 1e-8 and int(u_i) not in act_u_set]
        if not viol:
            break
        batch_u = viol[:256]
        act_u_indices.extend(batch_u)
        act_u_set.update(batch_u)

    assert sol is not None
    w_star = np.maximum(sol[:m], 0.0)
    g_star = np.maximum(sol[m : m + len(cols)], 0.0) if cols else np.empty(0, dtype=np.float64)
    if stats_out is not None:
        stats_out.update(
            {
                "total_columns": int(len(cols)),
                "active_columns": int(np.sum(g_star > 1e-9)) if len(g_star) > 0 else 0,
                "certified_gap": float(cert_gap),
                "stop_status": stop_status,
                "milp_sec": float(time.perf_counter() - t_cal0),
            }
        )
    return PRISMBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, w_star, cols, g_star, eps_pos)


def learn_dual_irls_mobius(
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    kg: Optional[HornKG] = None,
    eps_arb: float = 0.0,
    revenue_weight: float = 0.58,
    enable_sepcut: bool = True,
    enable_edb_prior: bool = True,
    enable_deductive_guard: bool = True,
    enable_partial_guard: bool = False,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    max_extracted_coalitions: int = 48,
    irls_iters: int = 5,
    reg_lambda: float = 1e-2,
    eta_smooth: float = 1e-4,
    capped_extension: bool = True,
    splitter_rate: float = 0.0,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    time_limit: Optional[float] = None,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
):
    """[Source Paper / Official Repo]:
        M. Herin, P. Perny, and N. Sokolovska, "Learning Preference Models with Sparse Interactions of Criteria,"
        Proc. IJCAI 2023, pp. 3786–3794 (§3 Eq. (8)–(14),
        Proposition 1 Smoothed IRLS p. 3789, Proposition 2 Dualization p. 3790, Proposition 3 Multilinear Kernel
        p. 3790).
    [Preserved Core Mechanism]:
        1. Overflow-safe Proposition 3 multilinear kernel `K_0(x, x') = exp(co_hits * log(1 + gamma_0)) - 1`
           over ALL `2^m - 1` subsets (retaining 100% of active cuts in `active_c_order`, ZERO truncation);
        2. Branch-and-bound extraction (`max_bnb_nodes = 8_000`) of top Möbius interaction coalitions;
        3. Proposition 1 smoothed IRLS (`z_j^(k+1) = sqrt((m_j^(k))^2 + eta^2)`) penalizing ONLY `|T| >= 2`
           interaction terms while leaving singleton linear terms unpenalized by L_1 (Eq. (8)–(12)).
    [Minimal Baseline Extension]:
        - Adapts Herin et al.'s ordinal preference hinge-loss dual QP (`D_k`, `<m, 1> = 1`) to cardinal dollar-valued
          `BuyerDemandSample` targets via kernelized L_2 dual regression (`K_0 + diag(reg)`).
        - `capped_extension=False` (`Dual-IRLS-Orig`): returns native `SignedMobiusBitsetPricer`.
        - `capped_extension=True` (`Dual-IRLS-Cap [Minimal Baseline Extension]`): calibrates extracted coalitions
          via `_calibrate_capped_milp_on_candidate_pool` with equalized SepCut, EDB prior, and `eps_arb` cap.
    """
    t0 = time.perf_counter()
    raw_samples = list(demand_samples)
    if cq_results is not None:
        if len(cq_results) != len(raw_samples):
            raise ValueError(f"cq_results length ({len(cq_results)}) != demand_samples length ({len(raw_samples)})")
        agg_samples = [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in raw_samples
        ]
    else:
        if enable_partial_guard and kg is not None and eps_arb > 1e-12:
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
        agg_samples = aggregate_demand_samples(raw_samples)
    work_pricer = base_pricer
    if enable_sepcut and kg is not None and eps_arb > 1e-12 and agg_samples:
        work_pricer = augment_canonical_separating_cuts(kg, work_pricer, agg_samples)

    n = len(agg_samples)
    m = work_pricer.num_samples
    if n == 0 or m == 0:
        if stats_out is not None:
            stats_out.update({"extracted_coalitions": 0, "extract_sec": 0.0, "total_sec": float(time.perf_counter() - t0)})
        if not capped_extension:
            return SignedMobiusBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], np.empty(0))
        return PRISMBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], np.empty(0), max(0.0, float(eps_arb)))

    if cq_results is not None:
        Z_bool = np.vstack([work_pricer.cq_hit_vector(cq_r) > 0.5 for cq_r in cq_results])
    else:
        Z_bool = np.vstack([work_pricer.hit_vector_ids(s.query_ids) > 0.5 for s in agg_samples])
    Z = Z_bool.astype(np.float64)
    v = np.array([s.valuation for s in agg_samples], dtype=np.float64)
    w_samp = np.array([s.weight for s in agg_samples], dtype=np.float64)
    w_samp = w_samp / np.sum(w_samp)

    # Overflow-safe Proposition 3 multilinear kernel: K0(x, x') = exp(co_hits * log(1 + gamma_0)) - 1
    max_hits = max(1, int(np.max(np.sum(Z_bool, axis=1))))
    gamma_0 = min(0.65, float(math.expm1(min(14.0 / float(max(max_hits, 16)), 0.60))))
    co_hits = Z @ Z.T
    K0 = np.expm1(np.clip(co_hits * math.log1p(gamma_0), 0.0, 30.0))
    reg_diag = (reg_lambda / 2.0) / np.maximum(w_samp, 1e-9) + 1e-8
    alpha0 = np.linalg.solve(K0 + np.diag(reg_diag), v)

    pos_mask_init = alpha0 > 0.0
    neg_mask_init = alpha0 < 0.0
    sing_scores = gamma_0 * np.abs(Z.T @ alpha0)
    # Retain ALL active cuts with zero artificial truncation!
    active_c_order = [int(c) for c in np.argsort(-sing_scores) if np.any(Z_bool[:, c])]

    extracted_heap: List[Tuple[float, Tuple[int, ...]]] = []
    nodes_visited = 0
    max_bnb_nodes = 8_000

    def _push_heap(score_val: float, col_tup: Tuple[int, ...]) -> None:
        if len(extracted_heap) < max_extracted_coalitions:
            heapq.heappush(extracted_heap, (score_val, col_tup))
        elif score_val > extracted_heap[0][0]:
            heapq.heapreplace(extracted_heap, (score_val, col_tup))

    def _bnb_extract(prefix: Tuple[int, ...], cov_bool: np.ndarray, start_idx: int) -> None:
        nonlocal nodes_visited
        if nodes_visited >= max_bnb_nodes:
            return
        nodes_visited += 1
        d = len(prefix)
        if d >= 2:
            raw_dot = float(np.dot(alpha0, cov_bool))
            abs_ms = (gamma_0 ** d) * abs(raw_dot)
            if abs_ms > 1e-13:
                _push_heap(abs_ms, prefix)

        next_d = max(2, d + 1)
        pos_ub = float(np.sum(alpha0[cov_bool & pos_mask_init]))
        neg_ub = float(np.sum(-alpha0[cov_bool & neg_mask_init]))
        ub_val = (gamma_0 ** next_d) * max(pos_ub, neg_ub)
        cur_thresh = extracted_heap[0][0] if len(extracted_heap) >= max_extracted_coalitions else 1e-13
        if ub_val <= cur_thresh:
            return

        for idx in range(start_idx, len(active_c_order)):
            c_id = active_c_order[idx]
            new_cov = cov_bool & Z_bool[:, c_id]
            if not np.any(new_cov):
                continue
            _bnb_extract(prefix + (c_id,), new_cov, idx + 1)
            if nodes_visited >= max_bnb_nodes:
                return

    _bnb_extract((), np.ones(n, dtype=bool), 0)

    merged_cands: List[Tuple[int, ...]] = []
    seen_cols: Set[Tuple[int, ...]] = set()
    for _, col in sorted(extracted_heap, reverse=True):
        c_norm = tuple(sorted(set(col)))
        if len(c_norm) >= 2 and c_norm not in seen_cols:
            seen_cols.add(c_norm)
            merged_cands.append(c_norm)
            if len(merged_cands) >= max_extracted_coalitions:
                break
    cand_cols = merged_cands

    # Proposition 1 Smoothed IRLS (Herin et al., IJCAI 2023 Eq. (8)–(14), p. 3789–3790):
    # Penalizes ONLY |T| >= 2 interaction terms with z_j^(k+1) = sqrt((m_j^(k))^2 + eta_smooth^2);
    # singleton linear terms (j < m) have 0 L_1 penalty (only 1e-8 numerical jitter for rank deficiency).
    k_cand = len(cand_cols)
    S_cand = (
        np.column_stack([np.all(Z_bool[:, col], axis=1).astype(np.float64) for col in cand_cols])
        if k_cand > 0
        else np.zeros((n, 0), dtype=np.float64)
    )
    Phi = np.hstack([Z, S_cand])
    d_tot = Phi.shape[1]
    theta = np.zeros(d_tot, dtype=np.float64)
    if k_cand > 0:
        theta[m:] = 1.0  # Proposition 1 initialization: m^(0) = 1
    eta_sq = float(eta_smooth) ** 2
    pen_base = np.empty(d_tot, dtype=np.float64)
    pen_base[:m] = 1e-8
    pen_base[m:] = float(reg_lambda)

    for _it in range(max(1, int(irls_iters))):
        scale_vec = np.ones(d_tot, dtype=np.float64)
        if k_cand > 0:
            z_inter = np.sqrt(theta[m:] * theta[m:] + eta_sq)
            scale_vec[m:] = np.sqrt(z_inter)
        Phi_s = Phi * scale_vec[None, :]
        G_mat = (Phi_s.T * w_samp[None, :]) @ Phi_s + np.diag(pen_base)
        rhs = Phi_s.T @ (w_samp * v)
        u_sol = np.linalg.solve(G_mat, rhs)
        theta = scale_vec * u_sol

    extract_sec = float(time.perf_counter() - t0)
    if not capped_extension:
        if stats_out is not None:
            stats_out.update(
                {
                    "extracted_coalitions": k_cand,
                    "max_extracted_order": max((len(c) for c in cand_cols), default=1),
                    "bnb_nodes_visited": nodes_visited,
                    "active_cuts": len(active_c_order),
                    "extract_sec": extract_sec,
                    "total_sec": extract_sec,
                }
            )
        return SignedMobiusBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, theta[:m], cand_cols, theta[m:])

    pos_ranked = sorted(
        [(float(theta[m + j]), abs(float(theta[m + j])), cand_cols[j]) for j in range(k_cand) if theta[m + j] > -1e-6],
        key=lambda x: (x[0] > 1e-8, x[1]),
        reverse=True,
    )
    sel_cols = [c for _, _, c in pos_ranked[:max_extracted_coalitions]]
    pricer_out = _calibrate_capped_milp_on_candidate_pool(
        work_pricer,
        agg_samples,
        sel_cols,
        eps_arb,
        kg=kg,
        raw_demand_samples=demand_samples,
        enable_edb_prior=enable_edb_prior,
        enable_deductive_guard=enable_deductive_guard,
        strict_edb_only=strict_edb_only,
        edb_quantile=edb_quantile,
        revenue_weight=revenue_weight,
        splitter_rate=splitter_rate,
        node_limit=node_limit,
        time_limit=time_limit,
        Z_bool_override=Z_bool if cq_results is not None else None,
        cq_results=cq_results,
        stats_out=stats_out,
    )
    if stats_out is not None:
        stats_out.update(
            {
                "extracted_coalitions": k_cand,
                "max_extracted_order": max((len(c) for c in cand_cols), default=1),
                "bnb_nodes_visited": nodes_visited,
                "active_cuts": len(active_c_order),
                "extract_sec": extract_sec,
                "total_sec": float(time.perf_counter() - t0),
            }
        )
    return pricer_out


class _CartTreeStruct:
    """Exact scikit-learn-compatible binary regression tree structure (`feature`, `threshold`, `children_left`,
    `children_right`, `value`) for self-contained Friedman (2001) GBRT when `sklearn` is not installed.
    """

    def __init__(
        self,
        feature: List[int],
        threshold: List[float],
        children_left: List[int],
        children_right: List[int],
        value: List[float],
    ) -> None:
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.children_left = np.asarray(children_left, dtype=np.int64)
        self.children_right = np.asarray(children_right, dtype=np.int64)
        self.value = np.asarray(value, dtype=np.float64).reshape(-1, 1, 1)


class _CartEstimatorWrap:
    def __init__(self, tree_struct: _CartTreeStruct) -> None:
        self.tree_ = tree_struct


class _ConstInitPredictor:
    def __init__(self, const_val: float) -> None:
        self.const_val = float(const_val)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.const_val, dtype=np.float64)


class _FastBinaryGBRT:
    """Exact Friedman (2001) squared-loss Gradient Boosted Regression Trees on `{0, 1}` coalition matrices.
    Exposes the identical `.init_`, `.learning_rate`, `.estimators_`, and `.predict(...)` interface as
    `sklearn.ensemble.GradientBoostingRegressor` so `ExtractTree` works identically with or without `sklearn`.
    """

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 5,
        learning_rate: float = 0.08,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.random_state = int(random_state)
        self.init_ = _ConstInitPredictor(0.0)
        self.estimators_: List[List[_CartEstimatorWrap]] = []

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "_FastBinaryGBRT":
        X_bool = np.asarray(X > 0.5, dtype=bool)
        X_f64 = X_bool.astype(np.float64)
        y_f64 = np.asarray(y, dtype=np.float64)
        n, m_feat = X_bool.shape
        w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w = np.maximum(w, 1e-12)

        init_c = float(np.sum(w * y_f64) / np.sum(w))
        self.init_ = _ConstInitPredictor(init_c)
        residual = y_f64 - init_c
        self.estimators_ = []
        rng = np.random.default_rng(self.random_state)

        for _t in range(self.n_estimators):
            if float(np.sum(w * residual * residual)) <= 1e-16 or m_feat == 0:
                break
            feat_l: List[int] = []
            thresh_l: List[float] = []
            left_l: List[int] = []
            right_l: List[int] = []
            val_l: List[float] = []
            tree_pred = np.empty(n, dtype=np.float64)

            def _build_node(idx_arr: np.ndarray, depth: int) -> int:
                node_id = len(feat_l)
                feat_l.append(-2)
                thresh_l.append(-2.0)
                left_l.append(-1)
                right_l.append(-1)

                w_sub = w[idx_arr]
                r_sub = residual[idx_arr]
                W_tot = float(np.sum(w_sub))
                G_tot = float(np.sum(w_sub * r_sub))
                leaf_val = G_tot / max(W_tot, 1e-15)
                val_l.append(leaf_val)

                if depth >= self.max_depth or len(idx_arr) < 2:
                    tree_pred[idx_arr] = leaf_val
                    return node_id

                X_sub = X_f64[idx_arr]
                W_R = X_sub.T @ w_sub
                W_L = W_tot - W_R
                valid = (W_L > 1e-11) & (W_R > 1e-11)
                if not np.any(valid):
                    tree_pred[idx_arr] = leaf_val
                    return node_id

                G_R = X_sub.T @ (w_sub * r_sub)
                G_L = G_tot - G_R
                gains = np.full(m_feat, -1.0, dtype=np.float64)
                gains[valid] = (G_L[valid] * G_L[valid]) / W_L[valid] + (G_R[valid] * G_R[valid]) / W_R[valid] - (G_tot * G_tot) / W_tot
                max_g = float(np.max(gains))
                if max_g <= 1e-14:
                    tree_pred[idx_arr] = leaf_val
                    return node_id

                tied = np.flatnonzero(gains >= max_g - 1e-14)
                best_f = int(tied[0]) if len(tied) == 1 else int(tied[int(rng.integers(0, len(tied)))])
                go_right = X_bool[idx_arr, best_f]
                idx_left = idx_arr[~go_right]
                idx_right = idx_arr[go_right]
                if len(idx_left) == 0 or len(idx_right) == 0:
                    tree_pred[idx_arr] = leaf_val
                    return node_id

                l_id = _build_node(idx_left, depth + 1)
                r_id = _build_node(idx_right, depth + 1)
                feat_l[node_id] = best_f
                thresh_l[node_id] = 0.5
                left_l[node_id] = l_id
                right_l[node_id] = r_id
                return node_id

            _build_node(np.arange(n, dtype=np.int64), 0)
            self.estimators_.append([_CartEstimatorWrap(_CartTreeStruct(feat_l, thresh_l, left_l, right_l, val_l))])
            residual = residual - self.learning_rate * tree_pred

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        n_q = X_arr.shape[0]
        out = self.init_.predict(X_arr)
        for est_row in self.estimators_:
            tr = est_row[0].tree_
            preds = np.empty(n_q, dtype=np.float64)
            for i in range(n_q):
                nd = 0
                while tr.feature[nd] >= 0 and tr.children_left[nd] != tr.children_right[nd]:
                    if X_arr[i, tr.feature[nd]] <= tr.threshold[nd]:
                        nd = int(tr.children_left[nd])
                    else:
                        nd = int(tr.children_right[nd])
                preds[i] = float(tr.value[nd, 0, 0])
            out += self.learning_rate * preds
        return out


def _fit_gbr_model(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
    max_depth: int,
    n_estimators: int = 80,
    learning_rate: float = 0.08,
    seed: int = 42,
):
    try:
        from sklearn.ensemble import GradientBoostingRegressor

        gbr = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=1.0,
            random_state=seed,
        )
        gbr.fit(X, y, sample_weight=sample_weight)
        return gbr
    except ImportError:
        return _FastBinaryGBRT(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=seed,
        ).fit(X, y, sample_weight=sample_weight)


def _extract_gbr_fourier_spectrum(
    gbr,
    feat_map: np.ndarray,
    max_node_subsets: int = 2_048,
) -> Dict[Tuple[int, ...], float]:
    """Algorithm 1 (`ExtractTree`, Butler et al., NeurIPS 2025 `2025-NeurIPS-ProxySPEX.pdf` p. 18 & Gorji et al. 2025):
    Exact single-pass recursive Walsh-Fourier extraction from a Gradient Boosted Tree ensemble:
        N[S]              <- (v_L + v_R) / 2
        N[S U {feat}]     <- (v_L - v_R) / 2,
    scaled by `gbr.learning_rate`, plus `gbr.init_` constant added to `F[()]`.
    If an internal merge in a deep tree exceeds `max_node_subsets`, retains top `max_node_subsets` by `|F(S)|`.
    """
    n_feat = int(len(feat_map))
    init_val = float(np.asarray(gbr.init_.predict(np.zeros((1, max(n_feat, 1))))).ravel()[0])
    fourier_F: Dict[Tuple[int, ...], float] = {(): init_val}
    lr = float(gbr.learning_rate)

    for est_row in gbr.estimators_:
        tree = est_row[0].tree_

        def _extract_node(node_id: int) -> Dict[Tuple[int, ...], float]:
            left_id = int(tree.children_left[node_id])
            right_id = int(tree.children_right[node_id])
            raw_feat = int(tree.feature[node_id])
            if left_id == right_id or raw_feat < 0:
                return {(): float(tree.value[node_id, 0, 0])}

            thresh = float(tree.threshold[node_id])
            if thresh < 0.0:
                return _extract_node(right_id)
            if thresh >= 1.0:
                return _extract_node(left_id)

            g_feat = int(feat_map[raw_feat])
            N_L = _extract_node(left_id)
            N_R = _extract_node(right_id)
            N_out: Dict[Tuple[int, ...], float] = {}

            for S in N_L.keys() | N_R.keys():
                v_L = N_L.get(S, 0.0)
                v_R = N_R.get(S, 0.0)
                avg_v = 0.5 * (v_L + v_R)
                diff_v = 0.5 * (v_L - v_R)
                if abs(avg_v) > 1e-15:
                    N_out[S] = N_out.get(S, 0.0) + avg_v
                if abs(diff_v) > 1e-15:
                    S_aug = tuple(sorted(set(S) ^ {g_feat}))
                    N_out[S_aug] = N_out.get(S_aug, 0.0) + diff_v

            if len(N_out) > max_node_subsets:
                const_v = N_out.get(())
                ranked = sorted(((abs(val), k, val) for k, val in N_out.items() if k != ()), reverse=True)
                N_pruned: Dict[Tuple[int, ...], float] = {}
                if const_v is not None:
                    N_pruned[()] = const_v
                for _, k, val in ranked[: max_node_subsets - len(N_pruned)]:
                    N_pruned[k] = val
                return N_pruned
            return N_out

        tree_F = _extract_node(0)
        for S_key, f_val in tree_F.items():
            if abs(f_val) > 1e-15:
                fourier_F[S_key] = fourier_F.get(S_key, 0.0) + lr * f_val

    return fourier_F


def fourier_to_mobius_spectrum(fourier_dict: Dict[Tuple[int, ...], float]) -> Dict[Tuple[int, ...], float]:
    """Section A.1 (`Fourier Conversions`, `2025-NeurIPS-ProxySPEX.pdf` p. 17 & `shapiq/.../proxyspex.py` lines 188–196):
    Exact closed-form conversion from Walsh-Fourier spectrum `F(S)` to Möbius transform `I^M(T)`:
        I^M(T) = (-2)^|T| * sum_{S supseteq T} F(S).
    """
    mobius: Dict[Tuple[int, ...], float] = defaultdict(float)
    for S_raw, coef in fourier_dict.items():
        if abs(coef) <= 1e-15:
            continue
        S = tuple(sorted(set(int(x) for x in S_raw)))
        d = len(S)
        if d <= 12:
            for r in range(d + 1):
                contrib = float((-2) ** r) * float(coef)
                for sub in itertools.combinations(S, r):
                    mobius[sub] += contrib
        else:
            # Safeguard if a caller ever passes an ultra-deep >12 subset
            mobius[S] += float((-2) ** d) * float(coef)
            for r in (0, 1, 2):
                contrib = float((-2) ** r) * float(coef)
                for sub in itertools.combinations(S, r):
                    mobius[sub] += contrib
    return dict(mobius)


def learn_proxyspex_mobius(
    base_pricer: PRISMBitsetPricer,
    demand_samples: Sequence[BuyerDemandSample],
    kg: Optional[HornKG] = None,
    eps_arb: float = 0.0,
    revenue_weight: float = 0.58,
    enable_sepcut: bool = True,
    enable_edb_prior: bool = True,
    enable_deductive_guard: bool = True,
    enable_partial_guard: bool = False,
    strict_edb_only: bool = True,
    edb_quantile: float = 0.85,
    max_interactions: int = 120,
    capped_extension: bool = True,
    splitter_rate: float = 0.0,
    node_limit: int = DEFAULT_MILP_NODE_LIMIT,
    time_limit: Optional[float] = None,
    seed: int = 42,
    cq_results: Optional[Sequence[CQProvenanceResult]] = None,
    stats_out: Optional[dict] = None,
):
    """[Source Paper / Official Repo]:
        L. Butler, A. Agarwal, J. S. Kang, Y. E. Erginbas, B. Yu, and K. Ramchandran, "ProxySPEX:
        Inference-Efficient Interpretability via Sparse Feature Interactions in LLMs," NeurIPS 2025
        (§3.3 Steps 1–4 pp. 5–6, Section A.1 `Fourier Conversions`
        p. 17, Section A.2 `Algorithm 1: Fourier Extraction from Gradient Boosted Trees` p. 18; upstream
        reference `shapiq/approximator/proxy/proxyspex.py`).
    [Preserved Core Mechanism]:
        1. Fits Gradient Boosted Regression Trees on `(Z, v)` with sample weights (`n_estimators=80`,
           `learning_rate=0.08`, selecting `max_depth` from `(3, 5, 8)` via 3-fold CV when `n >= 12`, else `5`);
        2. Runs exact recursive `Algorithm 1: ExtractTree` (`_extract_gbr_fourier_spectrum`) across all trees;
        3. Sparsifies to top `max_interactions` Fourier coefficients, applies optional Step 4 parity-basis
           Ridge refinement (`proxyspex.py` `_refine`), and converts to exact Möbius interactions
           `I^M(T) = (-2)^|T| sum_{S supseteq T} F(S)` (`Section A.1`) + Step 4 Möbius Ridge refinement.
    [Minimal Baseline Extension]:
        - `capped_extension=False` (`ProxySPEX-Orig`): returns native `SignedMobiusBitsetPricer`.
        - `capped_extension=True` (`ProxySPEX-Cap [Minimal Baseline Extension]`): calibrates extracted
          coalitions (`|T| >= 2`) via `_calibrate_capped_milp_on_candidate_pool` with equalized SepCut, EDB
          prior, and `eps_arb` cap.
    """
    t0 = time.perf_counter()
    raw_samples = list(demand_samples)
    if cq_results is not None:
        if len(cq_results) != len(raw_samples):
            raise ValueError(f"cq_results length ({len(cq_results)}) != demand_samples length ({len(raw_samples)})")
        agg_samples = [
            BuyerDemandSample(tuple(sorted(set(int(x) for x in s.query_ids))), float(s.valuation), float(s.weight))
            for s in raw_samples
        ]
    else:
        if enable_partial_guard and kg is not None and eps_arb > 1e-12:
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
        agg_samples = aggregate_demand_samples(raw_samples)
    work_pricer = base_pricer
    if enable_sepcut and kg is not None and eps_arb > 1e-12 and agg_samples:
        work_pricer = augment_canonical_separating_cuts(kg, work_pricer, agg_samples)

    n = len(agg_samples)
    m = work_pricer.num_samples
    if n == 0 or m == 0:
        if stats_out is not None:
            stats_out.update({"extracted_coalitions": 0, "extract_sec": 0.0, "total_sec": float(time.perf_counter() - t0)})
        if not capped_extension:
            return SignedMobiusBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], np.empty(0))
        return PRISMBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], np.empty(0), max(0.0, float(eps_arb)))

    if cq_results is not None:
        Z_bool = np.vstack([work_pricer.cq_hit_vector(cq_r) > 0.5 for cq_r in cq_results])
    else:
        Z_bool = np.vstack([work_pricer.hit_vector_ids(s.query_ids) > 0.5 for s in agg_samples])
    Z = Z_bool.astype(np.float64)
    v = np.array([s.valuation for s in agg_samples], dtype=np.float64)
    w_samp = np.array([s.weight for s in agg_samples], dtype=np.float64)
    w_samp = w_samp / np.sum(w_samp)

    active_cuts = np.flatnonzero(np.any(Z_bool, axis=0))
    if len(active_cuts) == 0:
        if not capped_extension:
            if stats_out is not None:
                stats_out.update({"extracted_coalitions": 0, "extract_sec": 0.0, "total_sec": float(time.perf_counter() - t0)})
            return SignedMobiusBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, np.zeros(m), [], np.empty(0))
        p_empty = _calibrate_capped_milp_on_candidate_pool(
            work_pricer, agg_samples, [], eps_arb, kg=kg, raw_demand_samples=demand_samples,
            enable_edb_prior=enable_edb_prior, enable_deductive_guard=enable_deductive_guard,
            strict_edb_only=strict_edb_only,
            edb_quantile=edb_quantile, revenue_weight=revenue_weight, splitter_rate=splitter_rate,
            node_limit=node_limit, time_limit=time_limit,
            Z_bool_override=Z_bool if cq_results is not None else None,
            cq_results=cq_results,
        )
        if stats_out is not None:
            stats_out.update({"extracted_coalitions": 0, "extract_sec": 0.0, "total_sec": float(time.perf_counter() - t0)})
        return p_empty

    X_act = Z[:, active_cuts]
    rng = np.random.default_rng(seed)

    # Step 2: Fit GBRT proxy selecting `max_depth` from `(3, 5, 8)` via 3-fold CV (or held-out split if n > 600)
    cand_depths = (3, 5, 8)
    best_depth = 5
    if n >= 12:
        perm_cv = rng.permutation(n)
        if n <= 600:
            folds = [perm_cv[f_i::3] for f_i in range(3)]
            splits = [
                (np.concatenate([folds[j] for j in range(3) if j != f_i]), folds[f_i])
                for f_i in range(3)
            ]
        else:
            n_val = max(4, n // 5)
            splits = [(perm_cv[n_val:], perm_cv[:n_val])]

        best_cv_mse = float("inf")
        for d_try in cand_depths:
            cv_mse = 0.0
            for tr_idx, va_idx in splits:
                m_cv = _fit_gbr_model(
                    X_act[tr_idx], v[tr_idx], w_samp[tr_idx], max_depth=d_try, n_estimators=80, learning_rate=0.08, seed=seed
                )
                pred_va = m_cv.predict(X_act[va_idx])
                cv_mse += float(np.sum(w_samp[va_idx] * (pred_va - v[va_idx]) ** 2))
            if cv_mse < best_cv_mse - 1e-12:
                best_cv_mse = cv_mse
                best_depth = d_try

    gbr = _fit_gbr_model(X_act, v, w_samp, max_depth=best_depth, n_estimators=80, learning_rate=0.08, seed=seed)

    # Step 3: Exact recursive Fourier extraction (`Algorithm 1: ExtractTree`) + top-`max_interactions` sparsification
    raw_fourier = _extract_gbr_fourier_spectrum(gbr, active_cuts, max_node_subsets=2_048)
    nonempty_f = sorted(((abs(val), k, val) for k, val in raw_fourier.items() if k != () and abs(val) > 1e-13), reverse=True)
    fourier_top: Dict[Tuple[int, ...], float] = {(): raw_fourier.get((), 0.0)}
    for _, k, val in nonempty_f[: max(int(max_interactions), 1)]:
        fourier_top[k] = val

    # Step 4a (Optional, per §3.3 Step 4 & `proxyspex.py` `_refine`): Parity-basis Fourier Ridge refinement if CV error improves
    f_keys = list(fourier_top.keys())
    if n >= 12 and 2 <= len(f_keys) <= max(n - 2, 2):
        B_par = np.empty((n, len(f_keys)), dtype=np.float64)
        for col_j, s_tup in enumerate(f_keys):
            if not s_tup:
                B_par[:, col_j] = 1.0
            else:
                parity_odd = np.bitwise_xor.reduce(Z_bool[:, s_tup], axis=1)
                B_par[:, col_j] = np.where(parity_odd, -1.0, 1.0)
        f_vec_init = np.array([fourier_top[k] for k in f_keys], dtype=np.float64)
        perm_r = rng.permutation(n)
        va_sz = max(3, n // 5)
        tr_i, va_i = perm_r[va_sz:], perm_r[:va_sz]
        base_va_err = float(np.sum(w_samp[va_i] * (B_par[va_i] @ f_vec_init - v[va_i]) ** 2))
        BtW_tr = B_par[tr_i].T * w_samp[tr_i][None, :]
        G_tr = BtW_tr @ B_par[tr_i]
        rhs_tr = BtW_tr @ v[tr_i]
        best_alpha_r = None
        best_r_err = base_va_err
        for alpha_r in (1e-3, 1e-2, 1e-1, 1.0):
            cand_f = np.linalg.solve(G_tr + alpha_r * np.eye(len(f_keys)), rhs_tr)
            err_r = float(np.sum(w_samp[va_i] * (B_par[va_i] @ cand_f - v[va_i]) ** 2))
            if err_r < best_r_err - 1e-10:
                best_r_err = err_r
                best_alpha_r = alpha_r
        if best_alpha_r is not None:
            BtW_all = B_par.T * w_samp[None, :]
            refined_f = np.linalg.solve(BtW_all @ B_par + best_alpha_r * np.eye(len(f_keys)), BtW_all @ v)
            fourier_top = {k: float(refined_f[idx_k]) for idx_k, k in enumerate(f_keys)}

    # Step 4b: Exact Section A.1 Fourier-to-Möbius conversion `I^M(T) = (-2)^|T| sum_{S supseteq T} F(S)`
    mobius_dict = fourier_to_mobius_spectrum(fourier_top)
    higher_mobius = [
        (float(val), abs(float(val)), tup)
        for tup, val in mobius_dict.items()
        if len(tup) >= 2 and abs(float(val)) > 1e-11 and np.any(np.all(Z_bool[:, tup], axis=1))
    ]
    # Prioritize synergistic interactions (`I^M(T) > 0`, Eq. (12) p. 24) and largest `|I^M(T)|`
    higher_mobius.sort(key=lambda item: (item[0] > 1e-9, item[1]), reverse=True)
    cand_cols = [tup for _, _, tup in higher_mobius[: int(max_interactions)]]

    # Step 4c: Weighted Möbius Ridge refinement over `(Z, v)`
    S_mat = (
        np.column_stack([np.all(Z_bool[:, col], axis=1).astype(np.float64) for col in cand_cols])
        if cand_cols
        else np.zeros((n, 0), dtype=np.float64)
    )
    Phi = np.hstack([Z, S_mat])
    G_mob = (Phi.T * w_samp[None, :]) @ Phi + 1e-3 * np.eye(Phi.shape[1])
    theta = np.linalg.solve(G_mob, Phi.T @ (w_samp * v))

    extract_sec = float(time.perf_counter() - t0)
    if not capped_extension:
        if stats_out is not None:
            stats_out.update(
                {
                    "extracted_coalitions": len(cand_cols),
                    "max_extracted_order": max((len(c) for c in cand_cols), default=1),
                    "selected_max_depth": int(best_depth),
                    "fourier_support_size": len(fourier_top),
                    "extract_sec": extract_sec,
                    "total_sec": extract_sec,
                }
            )
        return SignedMobiusBitsetPricer(work_pricer.fact_to_id, work_pricer.masks, theta[:m], cand_cols, theta[m:])

    # Pass positive / top candidate coalitions (`|T| >= 2`) into `_calibrate_capped_milp_on_candidate_pool`
    ranked_for_cap = sorted(
        [
            (
                (theta[m + j] > 1e-8) or (mobius_dict.get(cand_cols[j], 0.0) > 1e-8),
                max(abs(float(theta[m + j])), abs(float(mobius_dict.get(cand_cols[j], 0.0)))),
                cand_cols[j],
            )
            for j in range(len(cand_cols))
        ],
        reverse=True,
    )
    sel_cols = [col for _, _, col in ranked_for_cap[: int(max_interactions)]]
    pricer_out = _calibrate_capped_milp_on_candidate_pool(
        work_pricer,
        agg_samples,
        sel_cols,
        eps_arb,
        kg=kg,
        raw_demand_samples=demand_samples,
        enable_edb_prior=enable_edb_prior,
        enable_deductive_guard=enable_deductive_guard,
        strict_edb_only=strict_edb_only,
        edb_quantile=edb_quantile,
        revenue_weight=revenue_weight,
        splitter_rate=splitter_rate,
        node_limit=node_limit,
        time_limit=time_limit,
        Z_bool_override=Z_bool if cq_results is not None else None,
        cq_results=cq_results,
        stats_out=stats_out,
    )
    if stats_out is not None:
        stats_out.update(
            {
                "extracted_coalitions": len(cand_cols),
                "max_extracted_order": max((len(c) for c in cand_cols), default=1),
                "selected_max_depth": int(best_depth),
                "fourier_support_size": len(fourier_top),
                "extract_sec": extract_sec,
                "total_sec": float(time.perf_counter() - t0),
            }
        )
    return pricer_out


# =============================================================================
# 6. `Naive-Forward-MC` & `Exact-IPP` Reference Pricers (for Systems & AUC Audit)
# =============================================================================


class NaiveForwardCSPricer:
    """Internal Ablation Baseline (`Naive-Forward-MC`): forward closed-world Bernoulli sampling without backward-cone localization."""

    def __init__(
        self,
        kg: HornKG,
        fact_values: np.ndarray,
        num_samples: int = 256,
        keep_prob: float = 0.5,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        v = np.asarray(fact_values, dtype=np.float64)
        active = np.flatnonzero(v > 0.0)
        v_tot = float(np.sum(v[active]))

        num_words = (num_samples + 63) // 64
        masks = np.zeros((kg.num_facts, num_words), dtype=np.uint64)
        valid_cuts = 0

        probs = v[active] / v_tot
        targets = rng.choice(active, size=num_samples, p=probs)
        weights = np.zeros(num_samples, dtype=np.float64)

        for j, tid in enumerate(targets):
            tid_int = int(tid)
            rand_mask = rng.random(kg.num_facts) < keep_prob
            rand_mask[tid_int] = False
            seed_ids = np.flatnonzero(rand_mask).tolist()
            M = kg.forward_closure_ids(seed_ids)
            if tid_int not in M:
                valid_cuts += 1
                word_idx = j >> 6
                bit = np.uint64(1) << np.uint64(j & 63)
                for fid in range(kg.num_facts):
                    if fid not in M:
                        masks[fid, word_idx] |= bit
                weights[j] = v_tot / num_samples

        self.non_collapse_rate = valid_cuts / max(num_samples, 1)
        if valid_cuts > 0:
            weights *= num_samples / valid_cuts
        self.pricer = PRISMBitsetPricer(kg.fact_to_id, masks, weights)

    def price_ids(self, query_ids: Sequence[int]) -> float:
        return self.pricer.price_ids(query_ids)


def _exact_ipp_chunk_worker(chunk_tasks):
    out_cuts: List[Tuple[float, Tuple[int, ...]]] = []
    for tid_int, vf, gids, loc_derivs, t_loc, n_draws, seed in chunk_tasks:
        c_size = len(gids)
        if c_size == 1 or not loc_derivs:
            out_cuts.append((vf, (tid_int,)))
            continue
        cands = [i for i in range(c_size) if i != t_loc]
        cut_counts: Dict[Tuple[int, ...], int] = {}
        if len(cands) <= 8:
            n_tot = 0
            for pi in itertools.permutations(cands):
                n_tot += 1
                loc_cut = _greedy_local_minimal_cut(c_size, loc_derivs, t_loc, candidates_order=pi)
                key = tuple(gids[i] for i in loc_cut)
                cut_counts[key] = cut_counts.get(key, 0) + 1
        else:
            rng = np.random.default_rng(seed)
            n_tot = n_draws
            for _ in range(n_draws):
                loc_cut = _greedy_local_minimal_cut(c_size, loc_derivs, t_loc, rng=rng)
                key = tuple(gids[i] for i in loc_cut)
                cut_counts[key] = cut_counts.get(key, 0) + 1
        inv_n = vf / float(n_tot)
        for cut_t, cnt in cut_counts.items():
            out_cuts.append((cnt * inv_n, cut_t))
    return out_cuts


class ExactIPPPricer:
    """Untruncated ground-truth permutation-symmetric BCBS reference pricer (`Exact-IPP`)."""

    def __init__(
        self,
        kg: HornKG,
        fact_values: np.ndarray,
        ref_samples_fallback: int = 8192,
        total_ref_budget: int = 262144,
        num_workers: int = 1,
        seed: int = 0,
    ) -> None:
        self.kg = kg
        self.v = np.asarray(fact_values, dtype=np.float64)

        active_tids = [int(t) for t in np.flatnonzero(self.v > 0.0)]
        extracted = []
        large_v_sum = 0.0
        n_large = 0
        for tid_int in active_tids:
            vf = float(self.v[tid_int])
            gids, loc_derivs, t_loc = kg.extract_backward_cone(tid_int, max_depth=None, max_cone_size=None)
            is_large = len(gids) > 9 and bool(loc_derivs)
            if is_large:
                large_v_sum += vf
                n_large += 1
            extracted.append((tid_int, vf, gids, loc_derivs, t_loc, is_large))

        eff_budget = max(ref_samples_fallback, total_ref_budget)
        tasks = []
        for idx, (tid_int, vf, gids, loc_derivs, t_loc, is_large) in enumerate(extracted):
            if not is_large:
                n_draws = 0
            elif n_large <= 16:
                n_draws = max(ref_samples_fallback, eff_budget // max(n_large, 1))
            else:
                n_draws = max(16, int(round(eff_budget * (vf / max(large_v_sum, 1e-12)))))
            tasks.append((tid_int, vf, gids, loc_derivs, t_loc, n_draws, int(seed) + 10007 * (idx + 1)))

        eff_workers = max(1, min(int(num_workers), 4, len(tasks)))
        raw_cuts: List[Tuple[float, Tuple[int, ...]]] = []
        if eff_workers == 1 or n_large == 0:
            raw_cuts = _exact_ipp_chunk_worker(tasks)
        else:
            chunks = [tasks[w::eff_workers] for w in range(eff_workers)]
            with ProcessPoolExecutor(max_workers=eff_workers) as ex:
                for part in ex.map(_exact_ipp_chunk_worker, chunks):
                    raw_cuts.extend(part)

        merged: Dict[Tuple[int, ...], float] = {}
        for w, cut_t in raw_cuts:
            merged[cut_t] = merged.get(cut_t, 0.0) + w

        n_unique = len(merged)
        self._cut_weights = np.empty(n_unique, dtype=np.float64)
        self._singleton_prices = np.zeros(kg.num_facts, dtype=np.float64)
        inv_lists: List[List[int]] = [[] for _ in range(kg.num_facts)]
        for c_id, (cut_t, w_val) in enumerate(merged.items()):
            self._cut_weights[c_id] = w_val
            for fid in cut_t:
                self._singleton_prices[fid] += w_val
                inv_lists[fid].append(c_id)
        self._inv_cuts = [np.asarray(lst, dtype=np.int32) for lst in inv_lists]

    def price_ids(self, query_ids: Sequence[int]) -> float:
        n_q = len(query_ids)
        if n_q == 0:
            return 0.0
        if n_q == 1:
            return float(self._singleton_prices[int(query_ids[0])])
        hit_set: Set[int] = set()
        for fid in query_ids:
            arr = self._inv_cuts[int(fid)]
            if len(arr) > 0:
                hit_set.update(arr.tolist())
        if not hit_set:
            return 0.0
        idx = np.fromiter(hit_set, dtype=np.int32, count=len(hit_set))
        return float(self._cut_weights[idx].sum())
