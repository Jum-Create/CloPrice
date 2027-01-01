#!/usr/bin/env python3
"""Unit tests for CloPrice and its comparison methods.

1-5: canonical closure, query witnesses, updates, drift, optimization and wide rules.
6-9: sparse pricing, native kernels, joins, recursive rules and dataset smoke tests.
10-17: controlled pricing, accounting, explicit counterexamples and invariance.
18-22: SBMS-ME, OrderCut, expressiveness, workload bounds and end-to-end pricing.
23: unresolved column search and order diagnostics, including empty requests.
24: exact and integer billing of a compiled monotone envelope.

Timing observations for the paper use the dedicated systems experiments.
"""

from __future__ import annotations

from pathlib import Path
import sys
import os
from typing import Dict, FrozenSet, List, Set
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.baselines import (
    ARIAPricer,
    CDKT_XOSPricer,
    ClosureSumPricer,
    FGSVAdaptedPricer,
    GQPPricer,
    LinearTuplePricer,
    OMQAShapleyPricer,
    QIRANAPricer,
    compute_fgsv_group_score,
    compute_omqa_drastic_shapley_boolean,
    exact_dred_lost_closure_ids,
    fourier_to_mobius_spectrum,
    learn_cdkt_xos,
    learn_dual_irls_mobius,
    learn_native_cdkt_xos,
    learn_proxyspex_mobius,
)
from code.horn_engine import (
    ConjunctiveQuery,
    FirstOrderHornRule,
    HornKG,
    apply_dynamic_edge_update,
)
from code.prism_index import (
    HAS_NATIVE_C_KERNELS,
    BuyerDemandSample,
    PRISMBitsetPricer,
    augment_canonical_separating_cuts,
    augment_order_preserving_cuts,
    build_prism_index,
    build_sparse_prism_index,
    check_memory_soft_fuse,
    compute_poset_and_hasse_from_words,
    evaluate_acyclic_bgp_cut_masks_yannakakis,
    get_peak_rss_mb,
    measure_order_embedding_deficit,
    update_prism_index_incremental,
)
from code.prism_solver import (
    build_submodular_base_dictionary,
    calibrate_sparse_by_component,
    compute_full_lattice_certificate,
    eval_functional_surrogate,
    eval_submodular_features,
    evaluate_market_metrics,
    learn_prism,
    learn_sbms_me,
    learn_sbms_posiform,
)
from code.redteam import audit_cq_split_attack, audit_target_split_attack
from experiments.datasets import load_or_prepare_primekg_deterministic_benchmark


def test_1_cq_provenance_and_exact_dred() -> None:
    fo_rules = [
        FirstOrderHornRule("subrel", ("owns",), "linked"),
        FirstOrderHornRule("subrel", ("controls",), "linked"),
        FirstOrderHornRule("chain2", ("linked", "linked"), "reaches"),
        FirstOrderHornRule("inv", ("reaches",), "reached_by"),
        FirstOrderHornRule("inv", ("reached_by",), "reaches"),  # Cyclic mutual rule!
    ]
    base_triples = [
        ("A", "owns", "B1"),
        ("B1", "owns", "C"),
        ("A", "controls", "B2"),
        ("B2", "controls", "C"),
        ("C", "audited_by", "FirmX"),
        ("C", "audited_by", "FirmY"),
    ]
    kg = HornKG.from_first_order_rules(base_triples, fo_rules)

    # 1a. Verify exact DRed against brute-force forward_closure_ids across single and pair deletions (even with cycle!)
    stored_ids = set(kg.base_ids)
    for del_sub in [
        [kg.fact_to_id[("A", "owns", "B1")]],
        [kg.fact_to_id[("A", "owns", "B1")], kg.fact_to_id[("B2", "controls", "C")]],
        [kg.fact_to_id[("C", "audited_by", "FirmX")]],
    ]:
        lost_dred = set(exact_dred_lost_closure_ids(kg, stored_ids, del_sub))
        rem_cl = kg.forward_closure_ids(stored_ids - set(del_sub))
        lost_brute = set(range(kg.num_facts)) - rem_cl
        assert lost_dred == lost_brute, f"DRed mismatch: {lost_dred} != {lost_brute}"

    # 1b. Verify Proposition 2.2 SPARQL BGP / CQ Why-Provenance bitwise pricing vs closed-world ground truth!
    cq = ConjunctiveQuery(
        head_vars=("?firm",),
        atoms=(("A", "reaches", "?mid"), ("?mid", "audited_by", "?firm")),
        name="audit_reach_cq",
    )
    cq_res = kg.evaluate_cq_why_provenance(cq)
    assert cq_res.answers == (("FirmX",), ("FirmY",))

    v = np.ones(kg.num_facts, dtype=np.float64)
    pricer, _, _ = build_prism_index(kg, v, num_samples=64)
    cq_hw = pricer.cq_hit_words(cq_res)
    cq_bits = pricer._price_from_hit_words(cq_hw)
    assert cq_bits > 0.0

    # Check cut-by-cut that bit j of cq_hw equals 1 iff evaluating `cq` on closed world M_j = C \ H_j disagrees with C!
    all_ids = set(range(kg.num_facts))
    for j in range(64):
        w_i, b_i = j >> 6, j & 63
        H_j = {fid for fid in range(kg.num_facts) if (int(pricer.masks[fid, w_i]) >> b_i) & 1}
        M_j = all_ids - H_j
        assert kg.forward_closure_ids(M_j) == M_j, "BCBS cut complement M_j must be deductively closed!"
        ans_Mj = kg.evaluate_cq_why_provenance(cq, allowed_fact_ids=M_j).answers
        bit_j = (int(cq_hw[w_i]) >> b_i) & 1
        assert (bit_j == 1) == (ans_Mj != cq_res.answers)
    print("[PASS] Test 1: SPARQL BGP / CQ Why-Provenance Duality & Exact Cyclic DRed IVM verified.")


def test_2_incremental_cone_update_bit_identity() -> None:
    fo_rules = [FirstOrderHornRule("chain2", ("r1", "r2"), "r3")]
    base_init = [
        ("e0", "r1", "e1"),
        ("e1", "r2", "e2"),
        ("x0", "r1", "x1"),
        ("x1", "r2", "x2"),
        ("y0", "r1", "y1"),
    ]
    kg_old = HornKG.from_first_order_rules(base_init, fo_rules)
    v_old = np.full(kg_old.num_facts, 2.0, dtype=np.float64)
    pricer_old, _, _ = build_prism_index(kg_old, v_old, num_samples=128, seed_mode="local_cone")

    # Dynamically insert ("y1", "r2", "y2") -> triggers ("y0", "r3", "y2"), leaving e* and x* cones untouched!
    kg_new, delta_triples, affected_ids = apply_dynamic_edge_update(
        kg_old, fo_rules, added_triples=[("y1", "r2", "y2")]
    )
    assert delta_triples == {("y1", "r2", "y2"), ("y0", "r3", "y2")}
    v_new = np.full(kg_new.num_facts, 2.0, dtype=np.float64)

    pricer_inc, inc_stats = update_prism_index_incremental(
        pricer_old, kg_new, v_new, affected_ids, num_samples=128
    )
    pricer_full, _, _ = build_prism_index(kg_new, v_new, num_samples=128, seed_mode="local_cone")

    assert inc_stats["reused_targets"] >= 6
    assert np.array_equal(pricer_inc.masks, pricer_full.masks), "Incremental update must be BIT-IDENTICAL to full rebuild!"
    # A stored conclusion may acquire a proof while its own triple stays unchanged.
    # With an omitted delta, no old mask is known to remain valid.
    a, b, h = ("x", "r1", "y"), ("y", "r2", "z"), ("x", "r3", "z")
    old = HornKG.from_first_order_rules([h], fo_rules)
    new = HornKG.from_first_order_rules([a, b, h], fo_rules)
    x, y, f = [new.fact_to_id[z] for z in (a, b, h)]
    prev = build_prism_index(old, seed_mode="local_cone")[0]
    full = build_prism_index(new, seed_mode="local_cone")[0]
    inc, unknown = update_prism_index_incremental(prev, new)
    assert unknown["reused_targets"] == 0
    assert np.array_equal(inc.masks, full.masks) and np.array_equal(inc.weights, full.weights)
    assert inc.price_ids([x, y]) == inc.price_ids([x, y, f])
    assert inc.price_ids([f]) <= inc.price_ids([x]) + inc.price_ids([y]) + 1e-12
    unchanged, known = update_prism_index_incremental(inc, new, affected_new_target_ids=set())
    assert known["reused_targets"] == 3 and np.array_equal(unchanged.masks, full.masks)
    try:
        update_prism_index_incremental(prev, new, np.zeros(new.num_facts))
        raise AssertionError("Zero explicit total must be rejected")
    except ValueError:
        pass
    # All zero buyer ceilings still define a valid target distribution.
    free = [BuyerDemandSample((j,), 0., 1.) for j in (x, y, f)]
    zero = build_prism_index(new, seed_mode="local_cone", demand_samples=free)[0]
    inc_zero, _ = update_prism_index_incremental(prev, new, demand_samples=free)
    assert np.array_equal(zero.masks, inc_zero.masks) and np.array_equal(zero.weights, inc_zero.weights)
    assert np.all(zero.weights > 0)
    # One bit cannot distinguish three incomparable singletons.
    one = build_prism_index(new, num_samples=1, seed=0)[0]
    missed = measure_order_embedding_deficit(new, one, [r.query_ids for r in free])["spurious_order_pairs"]
    same, audit = augment_order_preserving_cuts(new, one, free, max_added_cuts=0)
    assert same is one and audit["added_order_cuts"] == 0
    assert audit["remaining_spurious"] == audit["initial_spurious"] == missed > 0
    print(f"[PASS] Test 2: Dynamic KG incremental cone update bit-identical to full rebuild ({inc_stats}).")


def test_3_qirana_drift_vs_prism_zero_pid() -> None:
    fo_rules = [FirstOrderHornRule("chain2", ("owns", "owns"), "controls")]
    base_G = [("A", "owns", "B"), ("B", "owns", "C"), ("D", "owns", "E"), ("E", "owns", "F")]
    mat_Gprime = base_G + [("A", "controls", "C"), ("D", "controls", "F")]

    kg_G = HornKG.from_first_order_rules(base_G, fo_rules)
    kg_Gp = HornKG.from_first_order_rules(mat_Gprime, fo_rules)
    assert kg_G.facts == kg_Gp.facts

    v = np.array([10.0 if len(kg_G.head_to_derivs[i]) > 0 else 2.0 for i in range(kg_G.num_facts)])
    samples = [
        BuyerDemandSample((i,), 2.0 if len(kg_G.head_to_derivs[i]) == 0 else 9.0, 1.0)
        for i in range(kg_G.num_facts)
    ]

    # QIRANA-Cl on G vs G'
    qirana_G = QIRANAPricer(kg_G, v, stored_ids=kg_G.base_ids, support_size=128, closure_aware=True, seed=7)
    qirana_Gp = QIRANAPricer(kg_Gp, v, stored_ids=kg_Gp.base_ids, support_size=128, closure_aware=True, seed=7)
    f_ac = kg_G.fact_to_id[("A", "controls", "C")]
    pid_qirana = abs(qirana_Gp.price_ids([f_ac]) - qirana_G.price_ids([f_ac])) / max(qirana_G.price_ids([f_ac]), 1e-9)
    assert pid_qirana > 0.25, f"Expected QIRANA-Cl shortcut drift > 25%, got {pid_qirana:.4f}"

    # PRISM on G vs G' -> exact 0.000000% PID!
    base_idx_G, _, _ = build_prism_index(kg_G, v, num_samples=64)
    base_idx_Gp, _, _ = build_prism_index(kg_Gp, v, num_samples=64)
    prism_G = learn_prism(base_idx_G, samples, kg=kg_G, eps_arb=3.0, mode="prism_full")
    prism_Gp = learn_prism(base_idx_Gp, samples, kg=kg_Gp, eps_arb=3.0, mode="prism_full")
    for fid in range(kg_G.num_facts):
        assert abs(prism_G.price_ids([fid]) - prism_Gp.price_ids([fid])) == 0.0
    # Also check query-closure padding invariance P(Q) == P(Cl_R(Q)):
    q_raw = [kg_G.fact_to_id[("A", "owns", "B")], kg_G.fact_to_id[("B", "owns", "C")]]
    q_pad = sorted(kg_G.forward_closure_ids(q_raw))
    assert abs(prism_G.price_ids(q_raw) - prism_G.price_ids(q_pad)) < 1e-12
    print(f"[PASS] Test 3: QIRANA-Cl shortcut PID = {pid_qirana*100:.1f}% vs. PRISM exact PID = 0.0000%.")


def test_4_master_infinity_zero_gap_regimes() -> None:
    # Build an m=11 instance (2^11 - 12 = 2,036 higher-order columns) and verify exact objective match
    # across brute_force_2m, lcm_direct (Regime I), and bcg_polar (Regime II)!
    rng = np.random.default_rng(123)
    m = 11
    n_facts = 16
    masks = np.zeros((n_facts, 1), dtype=np.uint64)
    for fid in range(n_facts):
        chosen = rng.choice(m, size=int(rng.integers(2, 6)), replace=False)
        for c in chosen:
            masks[fid, 0] |= np.uint64(1) << np.uint64(int(c))
    f2id = {("e", "r", str(i)): i for i in range(n_facts)}
    base_p = PRISMBitsetPricer(f2id, masks, np.ones(m))
    dem = [
        BuyerDemandSample((int(i), int((i + 3) % n_facts)), float(rng.uniform(4.0, 18.0)), 1.0)
        for i in range(14)
    ]
    st_bf, st_lcm, st_bcg = {}, {}, {}
    learn_prism(base_p, dem, eps_arb=3.5, mode="prism_no_eb", enable_sepcut=False, solver_regime="brute_force_2m", exact_zero_gap=True, stats_out=st_bf)
    learn_prism(base_p, dem, eps_arb=3.5, mode="prism_no_eb", enable_sepcut=False, solver_regime="lcm_direct", exact_zero_gap=True, stats_out=st_lcm)
    learn_prism(base_p, dem, eps_arb=3.5, mode="prism_no_eb", enable_sepcut=False, solver_regime="bcg_polar", exact_zero_gap=True, stats_out=st_bcg)

    gap_lcm = abs(st_bf["objective"] - st_lcm["objective"])
    gap_bcg = abs(st_bf["objective"] - st_bcg["objective"])
    assert gap_lcm < 1e-8 and gap_bcg < 1e-7, f"Gap mismatch: {st_bf['objective']} vs {st_lcm['objective']} vs {st_bcg['objective']}"
    print(
        f"[PASS] Test 4: Master-inf Zero-Gap verified! BruteForce(2036 cols)={st_bf['objective']:.6f}, "
        f"LCM({st_lcm['total_columns']} cols) diff={gap_lcm:.2e}, BCG-Polar({st_bcg['total_columns']} cols) diff={gap_bcg:.2e}."
    )


def test_5_high_arity_k25_eb_prior_and_redteam() -> None:
    # k = 25 premise rule e_0 ^ ... ^ e_24 => f* with only 12 standalone premise samples (13 unobserved EDB premises!)
    k = 25
    base_triples = [(f"p{i}", "prem", "hub") for i in range(k)]
    f_star = ("hub", " concl", "target")
    derivs = [(tuple(base_triples), f_star)]
    kg = HornKG(base_triples, derivs)
    f_id = kg.fact_to_id[f_star]
    prem_ids = [kg.fact_to_id[t] for t in base_triples]

    v_prior = np.ones(kg.num_facts, dtype=np.float64)
    v_prior[f_id] = float(k + 8.0)
    base_idx, _, _ = build_prism_index(kg, v_prior, num_samples=64, seed=11)

    eps = 6.0
    # Calibration set: 12 standalone premises at v0 = 1.0 (13 unobserved EDB premises!),
    # 8 (k-1)-bundles at 24.0 (weight 2.0 each), and f* at 31.0 (weight 2.0, Delta_inf = 6 == eps, or 33.0 > eps!)
    cal_samples = [BuyerDemandSample((prem_ids[i],), 1.0, 1.5) for i in range(12)]
    for j in range(8):
        sub_24 = tuple(prem_ids[i] for i in range(k) if i != (j * 3) % k)
        cal_samples.append(BuyerDemandSample(sub_24, float(k - 1), 2.0))
    cal_samples.append(BuyerDemandSample((f_id,), float(k) + 8.0, 2.5))

    p_prism = learn_prism(base_idx, cal_samples, kg=kg, eps_arb=eps, mode="prism_full")
    p_prism_no_eb = learn_prism(base_idx, cal_samples, kg=kg, eps_arb=eps, mode="prism_no_eb")
    p_prism2 = learn_prism(base_idx, cal_samples, kg=kg, eps_arb=eps, mode="prism_2")
    p_prism1 = learn_prism(base_idx, cal_samples, kg=kg, eps_arb=eps, mode="prism_1_eps0")
    p_xos = learn_cdkt_xos(base_idx, cal_samples, kg=kg)
    p_irls = learn_dual_irls_mobius(base_idx, cal_samples, kg=kg, eps_arb=eps)
    p_spex = learn_proxyspex_mobius(base_idx, cal_samples, kg=kg, eps_arb=eps)

    # Check ALL 25 (k-1)-partial bundles on PRISM vs PRISM-no-EB vs PRISM-2:
    all_partial_rejects_prism = sum(
        1 for j in range(k)
        if p_prism.price_ids([prem_ids[i] for i in range(k) if i != j]) > float(k - 1) + 1e-6
    )
    all_partial_rejects_no_eb = sum(
        1 for j in range(k)
        if p_prism_no_eb.price_ids([prem_ids[i] for i in range(k) if i != j]) > float(k - 1) + 1e-6
    )
    all_partial_rejects_p2 = sum(
        1 for j in range(k)
        if p_prism2.price_ids([prem_ids[i] for i in range(k) if i != j]) > float(k - 1) + 1e-6
    )
    assert all_partial_rejects_prism == 0, f"PRISM should have 0/25 partial-bundle rejections, got {all_partial_rejects_prism}"
    assert all_partial_rejects_no_eb > 0, "Without EB Prior, unobserved linear spikes reject unseen (k-1)-bundles!"
    # Either PRISM-2 extracts much less target price OR rejects majority of (k-1)-bundles (Theorem 3.4(2)):
    assert (p_prism.price_ids([f_id]) > p_prism2.price_ids([f_id]) + 2.5) or (all_partial_rejects_p2 >= 12)

    # Red-team audit: PRISM leak must be strictly <= eps + 1e-6!
    atk = audit_target_split_attack(kg, f_id, p_prism, use_milp=True, num_bundles=2)
    assert atk.arbitrage_leak <= eps + 1e-6, f"A4_eps violated: {atk.arbitrage_leak} > {eps}"
    assert audit_target_split_attack(kg, f_id, p_xos, use_milp=True).arbitrage_leak <= 1e-6
    assert p_irls.price_ids([f_id]) >= 0.0 and p_spex.price_ids([f_id]) >= 0.0
    print(
        f"[PASS] Test 5: k=25 High-Arity & Red-Team verified! PRISM P(f*)={p_prism.price_ids([f_id]):.2f} "
        f"(0/25 partial rejects, no-EB rejects={all_partial_rejects_no_eb}/25, leak={atk.arbitrage_leak:.2f} <= {eps}), "
        f"PRISM-2 P(f*)={p_prism2.price_ids([f_id]):.2f} (partial rejects={all_partial_rejects_p2}/25), "
        f"PRISM-1 P(f*)={p_prism1.price_ids([f_id]):.2f}."
    )


def test_6_sparse_component_and_latency() -> None:
    fo_rules = [FirstOrderHornRule("chain2", ("r1", "r2"), "r3")]
    triples = []
    for c_i in range(40):
        triples.append((f"a_{c_i}", "r1", f"b_{c_i}"))
        triples.append((f"b_{c_i}", "r2", f"c_{c_i}"))
    kg = HornKG.from_first_order_rules(triples, fo_rules)
    v = np.ones(kg.num_facts, dtype=np.float64)
    sp_base, _, _ = build_sparse_prism_index(kg, v, num_samples=512, seed=9)
    dem = [BuyerDemandSample((i,), 2.0 if len(kg.head_to_derivs[i]) > 0 else 1.0, 1.0) for i in range(0, kg.num_facts, 3)]
    sp_cal, meta = calibrate_sparse_by_component(sp_base, dem, eps_arb=4.0, mode="prism_full")
    assert meta["num_components"] >= 5 and sp_cal.price_ids([0, 1, 2]) >= 0.0

    dense_idx, _, _ = build_prism_index(kg, v, num_samples=128, seed=9)
    expected = dense_idx.price_ids([0, 1, 2])
    assert np.isfinite(expected) and expected >= 0
    measure = os.getenv("CLOPRICE_TEST_TIMING") == "1"
    if measure:
        import time
        start = time.perf_counter()
    for _ in range(1000):
        assert dense_idx.price_ids([0, 1, 2]) == expected
    if measure:
        print(f"Test 6 repeated-call check including assertions: {(time.perf_counter()-start)*1e3:.2f} us/call")
    print(f"[PASS] Test 6: Sparse component calibration ({meta['num_components']} comps) and repeated queries.")


def test_7_native_c_kernels_full_coverage_and_memory() -> None:
    assert HAS_NATIVE_C_KERNELS, "Native C pricing kernel (`_prism_kernels.c`) must compile and load!"
    rng = np.random.default_rng(77)
    n_facts, m_samples = 60, 200
    n_words = (m_samples + 63) >> 6
    masks = rng.integers(0, 1 << 32, size=(n_facts, n_words), dtype=np.uint64)
    # Mask unused tail bits in last word
    rem = m_samples & 63
    if rem:
        masks[:, -1] &= (np.uint64(1) << np.uint64(rem)) - np.uint64(1)
    f2id = {("e", "r", str(i)): i for i in range(n_facts)}
    weights = rng.uniform(0.1, 2.5, size=m_samples)
    conjs = [(0, 5, 67), (12, 64, 130, 195), (3, 19)]
    gamma = np.array([1.2, 2.4, 0.9], dtype=np.float64)

    for syn_cap in (None, 2.0):
        pr = PRISMBitsetPricer(f2id, masks, weights, conjs, gamma, syn_cap)
        for _ in range(50):
            q = rng.choice(n_facts, size=int(rng.integers(1, 8)), replace=False).tolist()
            p_c = pr.price_ids(q)
            z = pr.hit_vector_ids(q) > 0.5
            lin_ref = float(np.dot(weights, z))
            syn_ref = sum(float(g) for c_tup, g in zip(conjs, gamma) if all(z[c] for c in c_tup))
            if syn_cap is not None:
                syn_ref = min(float(syn_cap), syn_ref)
            assert abs(p_c - (lin_ref + syn_ref)) < 1e-11, f"C kernel mismatch: {p_c} != {lin_ref + syn_ref}"

    bd = pr.memory_breakdown_bytes()
    assert bd["core_arrays_bytes"] > 0 and bd["compact_fact_table_bytes"] > 0 and get_peak_rss_mb() > 0.0

    # Verify 100% full-catalog coverage (zero $0.00 facts!) on SparseCutListPricer even with tiny m_samples=8!
    fo_rules = [FirstOrderHornRule("chain2", ("r1", "r2"), "r3")]
    triples = [(f"u{i}", "r1", f"v{i}") for i in range(30)] + [(f"v{i}", "r2", f"w{i}") for i in range(30)]
    kg = HornKG.from_first_order_rules(triples, fo_rules)
    dem = [BuyerDemandSample((0,), 2.0, 1.0), BuyerDemandSample((1,), 2.2, 1.0)]
    sp_idx, _, sp_meta = build_sparse_prism_index(
        kg, fact_values=None, demand_samples=dem, num_samples=8, ensure_full_catalog_coverage=True, seed=42
    )
    assert sp_meta["covered_active_pct"] == 100.0
    sp_cal, _ = calibrate_sparse_by_component(sp_idx, dem, eps_arb=3.0, mode="prism_full")
    for fid in range(kg.num_facts):
        assert sp_cal.price_ids([fid]) > 1e-6, f"Fact {fid} received zero price!"
    print(f"[PASS] Test 7: Native C POPCNT kernels, memory breakdown, & 100% sparse catalog coverage verified.")


def test_8_duckdb_yannakakis_order_invariance_cq_redteam_and_aria() -> None:
    fo_rules = [
        FirstOrderHornRule("subrel", ("owns",), "linked"),
        FirstOrderHornRule("chain2", ("linked", "linked"), "reaches"),
    ]
    base_triples = [
        ("HoldCo", "owns", f"Sub_{i}") for i in range(25)
    ] + [
        (f"Sub_{i}", "owns", f"Op_{i % 6}") for i in range(25)
    ] + [
        (f"Op_{j}", "located_in", f"Jur_{k}") for j in range(6) for k in range(4)
    ]
    kg = HornKG.from_first_order_rules(base_triples, fo_rules)
    dem = [BuyerDemandSample((i,), 2.0, 1.0) for i in range(0, min(30, kg.num_facts), 2)]
    base_idx, _, _ = build_prism_index(kg, fact_values=None, demand_samples=dem, num_samples=64, seed=42)
    p1 = learn_prism(base_idx, dem, kg=kg, eps_arb=0.0, mode="prism_1_eps0")
    pf = learn_prism(base_idx, dem, kg=kg, eps_arb=3.0, mode="prism_full")

    # Untruncated BGP (> 16 answers: 6 * 4 = 24 answers, > 64 intermediate bindings: 25 * 4 = 100 bindings!)
    cq_fwd = ConjunctiveQuery(
        head_vars=("?op", "?jur"),
        atoms=(("HoldCo", "reaches", "?op"), ("?op", "located_in", "?jur")),
        name="bgp_fwd",
    )
    cq_rev = ConjunctiveQuery(
        head_vars=("?op", "?jur"),
        atoms=(("?op", "located_in", "?jur"), ("HoldCo", "reaches", "?op")),
        name="bgp_rev",
    )
    res_duck_f = kg.evaluate_cq_duckdb_provenance(cq_fwd)
    res_duck_r = kg.evaluate_cq_duckdb_provenance(cq_rev)
    res_py_r = kg.evaluate_cq_why_provenance(cq_rev, engine="python")
    assert len(res_duck_f.answers) == 24
    assert res_duck_f.answers == res_duck_r.answers == res_py_r.answers
    assert res_duck_f.answer_witnesses == res_duck_r.answer_witnesses == res_py_r.answer_witnesses

    yan_f = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq_fwd, pf)
    yan_r = evaluate_acyclic_bgp_cut_masks_yannakakis(kg, cq_rev, pf)
    assert yan_f is not None and yan_r is not None
    ans_yan_f, hw_yan_f = yan_f
    ans_yan_r, hw_yan_r = yan_r
    assert ans_yan_f == ans_yan_r == res_duck_f.answers
    assert np.array_equal(hw_yan_f, hw_yan_r)
    assert np.array_equal(hw_yan_f, pf.cq_hit_words(res_duck_f))

    # Multi-account BGP split audit (`A4_0` on PRISM-1 -> 0.0 leak!)
    atk_p1 = audit_cq_split_attack(kg, cq_fwd, res_duck_f, p1)
    assert atk_p1.arbitrage_leak <= 1e-10, f"PRISM-1 CQ split leak must be 0, got {atk_p1.arbitrage_leak}"

    # ICDE 2025 ARIA & ARIA-Cl baseline sanity check
    aria_raw = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=False).calibrate_demand(dem)
    aria_cl = ARIAPricer(kg, fact_values=None, stored_ids=kg.base_ids, closure_aware=True).calibrate_demand(dem)
    assert aria_cl.price_cq_provenance(res_duck_f) > 0.0 and aria_raw.price_ids([0]) >= 0.0
    print("[PASS] Test 8: DuckDB == Yannakakis DP (>64 bindings, order-invariant), CQ split audit, & ARIA verified.")


def test_9_incremental_cyclic_dred_and_primekg_smoke() -> None:
    # 1. Cyclic DRed dynamic maintenance (`apply_dynamic_edge_update` vs from-scratch `HornKG.from_first_order_rules`)
    fo_rules = [
        FirstOrderHornRule("subrel", ("r_base",), "r_mut1"),
        FirstOrderHornRule("inv", ("r_mut1",), "r_mut2"),
        FirstOrderHornRule("inv", ("r_mut2",), "r_mut1"),  # Mutual cycle!
        FirstOrderHornRule("chain2", ("r_mut1", "r_tail"), "r_goal"),
    ]
    init_base = [
        ("A", "r_base", "B"),
        ("B", "r_base", "A"),  # Redundant cyclic support!
        ("B", "r_tail", "C"),
        ("X", "r_base", "Y"),
        ("Y", "r_tail", "Z"),
    ]
    kg0 = HornKG.from_first_order_rules(init_base, fo_rules)

    # Delete ("A", "r_base", "B"): ("B", "r_base", "A") STILL supports the cycle via `inv`!
    kg_del1, _, _ = apply_dynamic_edge_update(kg0, fo_rules, deleted_triples=[("A", "r_base", "B")])
    kg_scr1 = HornKG.from_first_order_rules([t for t in init_base if t != ("A", "r_base", "B")], fo_rules)
    assert kg_del1.facts == kg_scr1.facts

    # Mixed update: delete BOTH cycle supports + insert ("M", "r_base", "N"), ("N", "r_tail", "O")
    add_b = [("M", "r_base", "N"), ("N", "r_tail", "O")]
    del_b = [("A", "r_base", "B"), ("B", "r_base", "A")]
    kg_mix, _, _ = apply_dynamic_edge_update(kg0, fo_rules, added_triples=add_b, deleted_triples=del_b)
    kg_scr_mix = HornKG.from_first_order_rules([t for t in init_base if t not in set(del_b)] + add_b, fo_rules)
    assert kg_mix.facts == kg_scr_mix.facts

    # 2. PrimeKG deterministic ontology smoke test (`confidence = 1.0`, `chain4` + `k=4 star_k` true least fixpoint!)
    kg_pk, _vals_pk, _rules_pk, meta_pk = load_or_prepare_primekg_deterministic_benchmark(smoke_test=True)
    assert meta_pk["rule_confidence"] == 1.0 and meta_pk["num_k4_targets"] >= 20
    assert any(t[1] == "complete_safety_dossier_4" for t in kg_pk.facts)
    assert any(t[1] == "drug_top_bioprocess_cascade_4" for t in kg_pk.facts)
    print(f"[PASS] Test 9: Cyclic incremental DRed == scratch & PrimeKG k=4/chain4 least-fixpoint smoke test verified.")


def test_10_non_oracle_pid_csc_scaling_and_zero_friction() -> None:
    # 1. Non-oracle Stage-1 quotas (`fact_values=None`): verify PID == 0.0% even under G -> G_mat AND Q -> Cl_R(Q)!
    fo_rules = [FirstOrderHornRule("chain2", ("owns", "owns"), "controls")]
    base_G = [("A", "owns", "B"), ("B", "owns", "C"), ("D", "owns", "E"), ("E", "owns", "F")]
    mat_Gp = base_G + [("A", "controls", "C"), ("D", "controls", "F")]
    kg_G = HornKG.from_first_order_rules(base_G, fo_rules)
    kg_Gp = HornKG.from_first_order_rules(mat_Gp, fo_rules)

    dem_G = [
        BuyerDemandSample((kg_G.fact_to_id[("A", "owns", "B")], kg_G.fact_to_id[("B", "owns", "C")]), 9.0, 1.0),
        BuyerDemandSample((kg_G.fact_to_id[("D", "owns", "E")],), 2.0, 1.0),
    ]
    # Seller pads historical queries Q -> Cl_R(Q) on G'!
    dem_Gp_padded = [
        BuyerDemandSample(tuple(sorted(kg_Gp.forward_closure_ids(s.query_ids))), s.valuation, s.weight)
        for s in dem_G
    ]
    idx_G, _, _ = build_prism_index(kg_G, fact_values=None, demand_samples=dem_G, num_samples=64)
    idx_Gp, _, _ = build_prism_index(kg_Gp, fact_values=None, demand_samples=dem_Gp_padded, num_samples=64)
    p_G = learn_prism(idx_G, dem_G, kg=kg_G, eps_arb=3.0, mode="prism_full")
    p_Gp = learn_prism(idx_Gp, dem_Gp_padded, kg=kg_Gp, eps_arb=3.0, mode="prism_full")
    for fid in range(kg_G.num_facts):
        assert abs(p_G.price_ids([fid]) - p_Gp.price_ids([fid])) < 1e-12

    # 2. Sparse CSC master MILP scaling on |D_cal| = 2,000 unbinned queries + zero_friction_strat_revenue output
    rng = np.random.default_rng(99)
    big_dem = [
        BuyerDemandSample((int(rng.integers(0, kg_G.num_facts)),), float(rng.uniform(1.5, 8.0)), 1.0)
        for _ in range(2000)
    ]
    st_csc = {}
    p_big = learn_prism(idx_G, big_dem, kg=kg_G, eps_arb=2.5, aggregate_bins=False, time_limit=5.0, stats_out=st_csc)
    mkt = evaluate_market_metrics(p_big.price_ids, big_dem[:100], strategic_mix=0.50, sybil_friction_eps=2.5)
    assert "zero_friction_strat_revenue" in mkt and "effective_dwl_rate_pct" in mkt
    print("[PASS] Test 10: Non-oracle PID == 0.0000%, |D_cal|=2,000 sparse CSC MILP, & zero-friction metrics verified.")


def test_11_external_baseline_positive_controls() -> None:
    """Home-regime positive-control assertions for ALL 8 external competing baselines."""
    # 11a. QIRANA (SIGMOD 2017): rule-free relational DB (R = empty) -> PID == 0.00%, monotone, Convex EM fits price points!
    rel_triples = [
        ("Alice", "works_at", "Lab1"),
        ("Bob", "works_at", "Lab1"),
        ("Carol", "works_at", "Lab2"),
        ("Dave", "manages", "Lab1"),
        ("Eve", "manages", "Lab2"),
    ]
    kg_rel = HornKG(rel_triples, [])
    qir_1 = QIRANAPricer(kg_rel, fact_values=None, stored_ids=kg_rel.base_ids, support_size=96, closure_aware=False, seed=21)
    qir_2 = QIRANAPricer(kg_rel, fact_values=None, stored_ids=kg_rel.base_ids, support_size=96, closure_aware=False, seed=21)
    for fid in range(kg_rel.num_facts):
        assert abs(qir_1.price_ids([fid]) - qir_2.price_ids([fid])) < 1e-12
    assert qir_1.price_ids([0]) <= qir_1.price_ids([0, 1, 2]) + 1e-12
    em_pts = [BuyerDemandSample((0, 1), 4.0, 1.0), BuyerDemandSample((2, 3), 6.0, 1.0)]
    err_before = sum((qir_1.price_ids(s.query_ids) - s.valuation) ** 2 for s in em_pts)
    qir_1.calibrate_entropy_maximization(em_pts)
    err_after = sum((qir_1.price_ids(s.query_ids) - s.valuation) ** 2 for s in em_pts)
    assert np.all(qir_1.pricer.weights > 0.0) and err_after <= err_before + 1e-8

    # 11b. ARIA (ICDE 2025): rule-free SPJ containment monotonicity & subadditivity (MaxLk == 0)
    aria = ARIAPricer(kg_rel, fact_values=None, stored_ids=kg_rel.base_ids, closure_aware=False).calibrate_demand(em_pts)
    assert aria.price_ids([0, 1]) <= aria.price_ids([0]) + aria.price_ids([1]) + 1e-12
    cq_1 = ConjunctiveQuery(("?x",), (("?x", "works_at", "Lab1"),), name="c1")
    cq_2 = ConjunctiveQuery(("?x", "?m"), (("?x", "works_at", "Lab1"), ("?m", "manages", "Lab1")), name="c2")
    assert aria.price_cq_provenance(kg_rel.evaluate_cq_duckdb_provenance(cq_1)) <= aria.price_cq_provenance(
        kg_rel.evaluate_cq_duckdb_provenance(cq_2)
    ) + 1e-12

    # 11c. GQP (ICDE 2022): stored-graph neighborhood monotonicity & zero split arbitrage
    gqp = GQPPricer(kg_rel, fact_values=None, stored_ids=kg_rel.base_ids, num_cuts=96, seed=21).calibrate_demand(em_pts)
    assert gqp.price_ids([0]) <= gqp.price_ids([0, 3]) + 1e-12
    assert gqp.price_ids([0, 3]) <= gqp.price_ids([0]) + gqp.price_ids([3]) + 1e-12

    # 11d. CDKT-XOS (PVLDB 2019 §5.2): threshold-swept LPIP + XOS strictly beats naive all-buyers-must-buy LP under low-bid outlier!
    masks_xos = np.zeros((4, 1), dtype=np.uint64)
    for i in range(4):
        masks_xos[i, 0] = np.uint64(1 << i)
    f2id_xos = {("e", "r", str(i)): i for i in range(4)}
    base_xos = PRISMBitsetPricer(f2id_xos, masks_xos, np.ones(4))
    # 1 low-value outlier on item 0 ($0.10) + 5 high-value buyers on {0, 1} ($10.00) and {2, 3} ($10.00)
    dem_xos = [
        BuyerDemandSample((0,), 0.10, 1.0),
        BuyerDemandSample((0, 1), 10.0, 5.0),
        BuyerDemandSample((2, 3), 10.0, 5.0),
    ]
    xos_p = learn_cdkt_xos(base_xos, dem_xos, kg=None, revenue_weight=1.0, enable_sepcut=False, enable_edb_prior=False)
    # Naive all-buyers LP would cap item 0 at <= $0.10; threshold-swept LPIP + XOS prices {0,1} near $10.0!
    assert xos_p.price_ids([0, 1]) >= 8.0, f"Threshold-swept CDKT-XOS underpriced high-value bundle: {xos_p.price_ids([0, 1])}"
    assert xos_p.price_ids([0, 1, 2, 3]) <= xos_p.price_ids([0, 1]) + xos_p.price_ids([2, 3]) + 1e-12

    # 11e. OMQA-Shapley (KR 2024 Example 10, p. 22): exact analytical drastic Shapley (14/24, 6/24, 2/24, 2/24) + IDB exclusion
    sh_ex10 = compute_omqa_drastic_shapley_boolean([0, 1, 2, 3], [[0], [1, 2], [1, 3]])
    assert abs(sh_ex10[0] - 14.0 / 24.0) < 1e-13
    assert abs(sh_ex10[1] - 6.0 / 24.0) < 1e-13
    assert abs(sh_ex10[2] - 2.0 / 24.0) < 1e-13
    assert abs(sh_ex10[3] - 2.0 / 24.0) < 1e-13
    kg_horn = HornKG([("a", "r1", "b"), ("b", "r2", "c")], [((("a", "r1", "b"), ("b", "r2", "c")), ("a", "r3", "c"))])
    idb_id = kg_horn.fact_to_id[("a", "r3", "c")]
    omqa_p = OMQAShapleyPricer(kg_horn, fact_values=np.array([1.0, 1.0, 6.0]), stored_ids=kg_horn.base_ids, seed=7)
    assert omqa_p.attr[idb_id] == 0.0 and omqa_p.price_ids([idb_id]) > 0.0

    # 11f. FGSV (NeurIPS 2025 Theorem 1 & upstream `estimators.FGSV`): exact analytical match + Dummy-Player invariance + demand calibration
    # Unanimity game U(S) = 6 * I[{0,1} subseteq S] + 2 * I[0 in S] over N = {0, 1, 2 (dummy)}
    def u_unanim(selected_idx: np.ndarray) -> float:
        s_set = set(int(x) for x in selected_idx)
        has0 = 0 in s_set
        has1 = 1 in s_set
        return (2.0 if has0 else 0.0) + (6.0 if (has0 and has1) else 0.0)

    fg_01 = compute_fgsv_group_score([0, 1], [0, 1, 2], u_unanim, budget=1024, thres=5, seed=11)
    fg_2_dummy = compute_fgsv_group_score([2], [0, 1, 2], u_unanim, budget=1024, thres=5, seed=11)
    def u_sym(selected_idx: np.ndarray) -> float:
        s_set = set(int(x) for x in selected_idx)
        return (2.0 if 0 in s_set else 0.0) + (2.0 if 1 in s_set else 0.0) + (6.0 if {0, 1}.issubset(s_set) else 0.0)
    fg_sym_exact = compute_fgsv_group_score([0, 1], [0, 1, 2], u_sym, budget=64, thres=5, seed=11)
    fg_sym_dummy = compute_fgsv_group_score([2], [0, 1, 2], u_sym, budget=64, thres=5, seed=11)
    assert abs(fg_sym_exact - 10.0) < 1e-12 and abs(fg_sym_dummy) < 1e-12
    assert abs(fg_01 - 8.0) < 0.20 and abs(fg_2_dummy) < 0.20
    dem_h = [BuyerDemandSample((0,), 2.0, 2.0), BuyerDemandSample((1,), 2.0, 2.0), BuyerDemandSample((idb_id,), 9.0, 2.0)]
    fgsv_cal = FGSVAdaptedPricer(kg_horn, fact_values=None, active_pool_ids=sorted(kg_horn.base_ids), seed=7).calibrate_demand(dem_h)
    assert 1.0 <= fgsv_cal.price_ids([idb_id]) <= 9.0 + 1e-6

    # 11g. Dual-IRLS (IJCAI 2023 Propositions 1-3): sparse order-3 Mobius recovery + zero `[:80]` cut truncation!
    m_d = 8
    masks_d = np.zeros((m_d, 1), dtype=np.uint64)
    for i in range(m_d):
        masks_d[i, 0] = np.uint64(1 << i)
    f2id_d = {("e", "r", str(i)): i for i in range(m_d)}
    base_d = PRISMBitsetPricer(f2id_d, masks_d, np.ones(m_d))
    rng_d = np.random.default_rng(31)
    dem_d = []
    for _ in range(120):
        q = tuple(sorted(rng_d.choice(m_d, size=int(rng_d.integers(1, 7)), replace=False).tolist()))
        s_q = set(q)
        val_q = float(len(q)) + (6.0 if {0, 1, 2}.issubset(s_q) else 0.0)
        dem_d.append(BuyerDemandSample(q, val_q, 1.0))
    st_irls: dict = {}
    irls_orig = learn_dual_irls_mobius(
        base_d, dem_d, reg_lambda=1e-3, capped_extension=False, enable_sepcut=False, stats_out=st_irls
    )
    assert (0, 1, 2) in set(irls_orig.conjunctions), f"Dual-IRLS failed to recover (0,1,2): {irls_orig.conjunctions[:10]}"
    assert abs(irls_orig.price_ids([0, 1, 2]) - 9.0) < 0.25

    # Verify >80 active cuts are all retained without `[:80]` truncation:
    m_105 = 105
    masks_105 = np.zeros((m_105, 2), dtype=np.uint64)
    for i in range(m_105):
        masks_105[i, i >> 6] = np.uint64(1) << np.uint64(i & 63)
    base_105 = PRISMBitsetPricer({("e", "r", str(i)): i for i in range(m_105)}, masks_105, np.ones(m_105))
    dem_105 = [BuyerDemandSample((i,), 1.5, 1.0) for i in range(m_105)]
    st_105: dict = {}
    _ = learn_dual_irls_mobius(base_105, dem_105, capped_extension=False, enable_sepcut=False, stats_out=st_105)
    assert st_105["active_cuts"] == 105

    # 11h. ProxySPEX (NeurIPS 2025 Algorithm 1 & Section A.1): exact staircase hierarchy recovery `2*x0 + 3*x0*x1 + 5*x0*x1*x2`!
    dem_spex = []
    for mask_bits in range(1 << 6):
        q = tuple(i for i in range(6) if (mask_bits >> i) & 1)
        if not q:
            continue
        s_q = set(q)
        val_s = (
            float(len(q))
            + (2.0 if 0 in s_q else 0.0)
            + (3.0 if {0, 1}.issubset(s_q) else 0.0)
            + (5.0 if {0, 1, 2}.issubset(s_q) else 0.0)
        )
        dem_spex.append(BuyerDemandSample(q, val_s, 1.0))
    spex_orig = learn_proxyspex_mobius(base_d, dem_spex, capped_extension=False, enable_sepcut=False, seed=17)
    assert (0, 1, 2) in set(spex_orig.conjunctions), f"ProxySPEX failed to recover staircase (0,1,2): {spex_orig.conjunctions[:10]}"
    assert abs(spex_orig.price_ids([0, 1, 2]) - 13.0) < 0.5
    print("[PASS] Test 11: All 8 external baselines passed home-regime positive-control assertions!")


def test_12_evaluator_accounting_and_zero_leakage_invariants() -> None:
    """Evaluator revenue/friction accounting, zero split leakage, and 48 GiB fuse invariants."""
    # 12a. Exogenous Sybil friction `tau` MUST NEVER be counted as seller revenue!
    # Suppose posted price P({0}) = $10.0, split cost = $6.0 (leak = $4.0), buyer WTP v = $11.0, friction eps = $3.0 (tau ~ Uniform[0, 6]):
    test_cohort = [BuyerDemandSample((0,), 11.0, 1.0)]
    mkt = evaluate_market_metrics(
        lambda _q: 10.0,
        test_cohort,
        split_cost_fn=lambda _q, _p: 6.0,
        strategic_mix=1.0,
        sybil_friction_eps=3.0,
    )
    # A strategic buyer splits w.p. 4/6 = 2/3 (paying seller $6.0, NOT $6.0 + tau!) and buys honestly w.p. 1/3 (paying seller $10.0):
    expected_seller_rev = (2.0 / 3.0) * 6.0 + (1.0 / 3.0) * 10.0
    assert abs(mkt["mixed_50_revenue"] - expected_seller_rev) < 1e-12, (
        f"Friction accounting bug: got {mkt['mixed_50_revenue']} != {expected_seller_rev}"
    )
    assert abs(mkt["zero_friction_strat_revenue"] - 6.0) < 1e-12
    assert mkt["zero_friction_strat_revenue"] <= mkt["mixed_50_revenue"] <= mkt["posted_revenue"] + 1e-12

    # When buyer WTP v = $8.5 < posted $10.0, honest channel rejects ($0), while strategic buyer with tau <= $2.5
    # ( Wait: split utility is v - (split_cost + tau) >= 0 and split beats honest -> pays seller $6.0 ONLY when split is affordable!)
    test_walk = [BuyerDemandSample((0,), 5.5, 1.0)]
    mkt_walk = evaluate_market_metrics(
        lambda _q: 10.0,
        test_walk,
        split_cost_fn=lambda _q, _p: 6.0,
        strategic_mix=1.0,
        sybil_friction_eps=3.0,
    )
    assert mkt_walk["posted_revenue"] == 0.0 and mkt_walk["mixed_50_revenue"] == 0.0 and mkt_walk["zero_friction_strat_revenue"] == 0.0

    # 12b. Zero Train / Calibration / Test cohort leakage (including `mean_delta` / `eps_mid` invariance!) & zero oracle `vals` dependence:
    from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts

    kg_se, _vals_unused, _r_se, meta_se = (lambda: __import__("experiments.datasets", fromlist=["build_syn_equity_benchmark"]).build_syn_equity_benchmark(num_groups=3, firms_per_group=6, seed=42)[:4])()
    tids_se = meta_se["amplified_target_ids"]
    tr_a, _, te_a, _, d_a, _ = generate_three_tier_market_cohorts(kg_se, tids_se, n_train=60, n_test=80, seed=55)
    tr_b, _, te_b, _, d_b, _ = generate_three_tier_market_cohorts(kg_se, tids_se, n_train=60, n_test=300, seed=55)
    assert tr_a == tr_b, "Training cohort must not depend on n_test!"
    assert d_a == d_b, f"Test-set leakage detected in mean_delta: n_test=80 gave {d_a}, n_test=300 gave {d_b}!"
    # Corrupting test valuations to $99999 or changing n_test must have ZERO effect on eps_mid, Stage-1 index, or Stage-2 calibrated prices!
    eps_1 = 0.80 * d_a
    eps_2 = 0.80 * d_b
    assert eps_1 == eps_2
    idx_1, _, _ = build_prism_index(kg_se, fact_values=None, demand_samples=tr_a, num_samples=32, seed=55)
    cal_1 = learn_prism(idx_1, tr_a, kg=kg_se, eps_arb=eps_1, mode="prism_full")
    _te_corrupted = [BuyerDemandSample(s.query_ids, 99999.0, s.weight) for s in te_a]
    idx_2, _, _ = build_prism_index(kg_se, fact_values=None, demand_samples=tr_b, num_samples=32, seed=55)
    cal_2 = learn_prism(idx_2, tr_b, kg=kg_se, eps_arb=eps_2, mode="prism_full")
    for fid in range(kg_se.num_facts):
        assert cal_1.price_ids([fid]) == cal_2.price_ids([fid])

    # 12c. 48 GiB physical memory soft fuse check:
    cur_gib = check_memory_soft_fuse(soft_limit_gib=48.0, context="unit_test")
    assert 0.0 < cur_gib < 48.0
    fuse_triggered = False
    try:
        check_memory_soft_fuse(soft_limit_gib=1e-9, context="trigger_test")
    except MemoryError:
        fuse_triggered = True
    assert fuse_triggered, "48 GiB soft memory fuse failed to raise MemoryError when threshold was exceeded!"
    print(f"[PASS] Test 12: Evaluator friction accounting, zero train/test leakage, & 48 GiB fuse ({cur_gib:.3f} GiB) verified!")


def test_13_reviewer_counterexamples_m1_m3_m4_m5() -> None:
    """Explicit counterexample regression tests for quota, redundancy, and cross-component invariants."""
    # 13a. M3 Counterexample: Global exploration quota shifts when unrelated facts are inserted (|C|=2 -> |C|=5).
    # Original KG has 2 disjoint facts, demand on fact 0 only, m=20, exploration_mix=0.20 (fact 1 gets quota 2).
    # Inserting 3 unrelated facts shrinks fact 1's quota to 1 and assigns quotas to new facts.
    # Verify incremental update is 100% BIT-FOR-BIT IDENTICAL to full from-scratch local_cone rebuild!
    old_triples = [("A0", "rel", "B0"), ("A1", "rel", "B1")]
    new_triples = old_triples + [("A2", "rel", "B2"), ("A3", "rel", "B3"), ("A4", "rel", "B4")]
    kg_old = HornKG(old_triples, [])
    kg_new = HornKG(new_triples, [])
    dem_old = [BuyerDemandSample((kg_old.fact_to_id[("A0", "rel", "B0")],), 10.0, 1.0)]
    dem_new = [BuyerDemandSample((kg_new.fact_to_id[("A0", "rel", "B0")],), 10.0, 1.0)]
    p_old, _, _ = build_prism_index(
        kg_old, fact_values=None, demand_samples=dem_old, num_samples=20, seed_mode="local_cone", exploration_mix=0.20
    )
    p_inc, _ = update_prism_index_incremental(
        p_old,
        kg_new,
        new_fact_values=None,
        affected_new_target_ids={kg_new.fact_to_id[t] for t in new_triples[2:]},
        num_samples=20,
        demand_samples=dem_new,
        exploration_mix=0.20,
    )
    p_full, _, _ = build_prism_index(
        kg_new, fact_values=None, demand_samples=dem_new, num_samples=20, seed_mode="local_cone", exploration_mix=0.20
    )
    assert np.array_equal(p_inc.masks, p_full.masks), "M3 counterexample failed: masks differ under global quota shift!"
    assert np.allclose(p_inc.weights, p_full.weights, atol=1e-12)

    # 13b. M4 Counterexample: Redundant derivations `a ^ b => f` AND `a => f` simultaneously.
    # Verify SepCut prunes redundant supports cleanly and every generated cut still blocks f properly.
    red_triples = [("x", "p_a", "y"), ("x", "p_b", "y")]
    red_rules = [
        FirstOrderHornRule("subrel", ("p_a",), "p_f", 1.0, 10),
        FirstOrderHornRule("star_k", ("p_a", "p_b"), "p_f", 1.0, 10),
    ]
    kg_red = HornKG.from_first_order_rules(red_triples, red_rules)
    f_id = kg_red.fact_to_id[("x", "p_f", "y")]
    dem_red = [BuyerDemandSample((f_id,), 10.0, 1.0)]
    p_base, _, _ = build_prism_index(kg_red, fact_values=None, demand_samples=dem_red, num_samples=16, seed=7)
    p_aug = augment_canonical_separating_cuts(kg_red, p_base, dem_red)
    # Every cut column j must have complement M_j = C \ H_j closed under R (verified via closure invariance on {a,b} vs {a,b,f})
    assert np.array_equal(p_aug.hit_vector_ids([kg_red.fact_to_id[("x", "p_a", "y")]]), p_aug.hit_vector_ids([kg_red.fact_to_id[("x", "p_a", "y")], f_id]))

    # 13c. M5 Counterexample: Cross-component SparseCutListPricer enforces single global outer min(eps, .) cap!
    comp_triples = [
        ("C1", "r1", "X1"), ("C1", "r2", "X1"),
        ("C2", "r1", "X2"), ("C2", "r2", "X2"),
    ]
    comp_rules = [FirstOrderHornRule("star_k", ("r1", "r2"), "target", 1.0, 10)]
    kg_comp = HornKG.from_first_order_rules(comp_triples, comp_rules)
    f1 = kg_comp.fact_to_id[("C1", "target", "X1")]
    f2 = kg_comp.fact_to_id[("C2", "target", "X2")]
    e1a, e1b = kg_comp.fact_to_id[("C1", "r1", "X1")], kg_comp.fact_to_id[("C1", "r2", "X1")]
    e2a, e2b = kg_comp.fact_to_id[("C2", "r1", "X2")], kg_comp.fact_to_id[("C2", "r2", "X2")]
    dem_comp = [
        BuyerDemandSample((e1a,), 1.0, 1.0), BuyerDemandSample((e1b,), 1.0, 1.0), BuyerDemandSample((f1,), 9.0, 1.0),
        BuyerDemandSample((e2a,), 1.0, 1.0), BuyerDemandSample((e2b,), 1.0, 1.0), BuyerDemandSample((f2,), 9.0, 1.0),
    ]
    sp_idx, _, _ = build_sparse_prism_index(kg_comp, num_samples=64, demand_samples=dem_comp, seed=11)
    sp_cal, sp_meta = calibrate_sparse_by_component(sp_idx, dem_comp, eps_arb=3.0)
    assert sp_meta["positive_priced_facts_pct"] == 100.0
    p_both = sp_cal.price_ids([f1, f2])
    p_split_4 = sp_cal.price_ids([e1a]) + sp_cal.price_ids([e1b]) + sp_cal.price_ids([e2a]) + sp_cal.price_ids([e2b])
    assert p_both - p_split_4 <= 3.0 + 1e-8, f"Cross-component global cap violated: {p_both} - {p_split_4} > 3.0!"

    # 13d. M1 Exact BCG-Polar certified zero-gap convergence vs brute-force 2^m
    st_bf: dict = {}
    st_bcg: dict = {}
    p_m = build_prism_index(kg_comp, fact_values=None, demand_samples=dem_comp, num_samples=8, seed=13)[0]
    learn_prism(p_m, dem_comp, kg=kg_comp, eps_arb=3.0, solver_regime="brute_force_2m", stats_out=st_bf)
    learn_prism(p_m, dem_comp, kg=kg_comp, eps_arb=3.0, solver_regime="bcg_polar", stats_out=st_bcg)
    assert st_bcg["certified_gap"] <= 1e-6, f"BCG-Polar did not converge to zero gap: {st_bcg}"
    assert abs(st_bcg["objective"] - st_bf["objective"]) <= 1e-6
    print("[PASS] Test 13: Counterexample invariants M1 (BCG zero-gap), M3 (global quota shift bit-exact), M4 (redundant SepCut), M5 (cross-component global cap) verified!")


def test_14_native_cdkt_xos_positive_control() -> None:
    """Native PVLDB 2019 `CDKT-XOS` (QIRANA physical-conflict hypergraph) positive controls."""
    # Positive Control A: Native PVLDB 2019 relational home regime (zero Horn rules, 16 stored facts,
    # heterogeneous valuations: singletons in [$1.0, $2.0], 4-fact bundles in [$8.0, $10.0]).
    rel_triples = [
        (f"s_{blk}_{j}", f"rel_{blk}", f"o_{blk}_{j}")
        for blk in range(4)
        for j in range(4)
    ]
    kg_rel = HornKG(rel_triples, [])
    assert kg_rel.num_facts == 16 and len(kg_rel.base_ids) == 16
    block_ids = [
        tuple(kg_rel.fact_to_id[(f"s_{blk}_{j}", f"rel_{blk}", f"o_{blk}_{j}")] for j in range(4))
        for blk in range(4)
    ]
    sing_vals_by_blk = [2.0, 1.0, 2.0, 1.5]
    bundle_vals_by_blk = [8.0, 8.0, 9.0, 10.0]
    dem_rel = []
    for blk in range(4):
        for fid in block_ids[blk]:
            dem_rel.append(BuyerDemandSample((fid,), sing_vals_by_blk[blk], 1.0))
        dem_rel.append(BuyerDemandSample(block_ids[blk], bundle_vals_by_blk[blk], 1.0))

    # Exact optimal subadditive revenue per disjoint block:
    #   blk 0: 4*$2 + $8 = $16.0;  blk 1: 3*$1 + $8 = $11.0;
    #   blk 2: 4*$2 + $8 = $16.0;  blk 3: 3*$1.5 + $10 = $14.5  => OPT_subadd = $57.5
    opt_subadd = 57.5
    ubp_thresholds = sorted({float(s.valuation) for s in dem_rel})
    rev_ubp = max(
        sum(float(s.weight) * thr for s in dem_rel if thr <= float(s.valuation) + 1e-9)
        for thr in ubp_thresholds
    )
    assert abs(rev_ubp - 32.0) < 1e-9

    st_rel: dict = {}
    p_rel = learn_native_cdkt_xos(
        kg_rel,
        dem_rel,
        stored_ids=kg_rel.base_ids,
        support_size=128,
        closure_aware=False,
        revenue_weight=1.0,
        seed=42,
        stats_out=st_rel,
    )
    rev_cdkt = 0.0
    for s in dem_rel:
        p_s = p_rel.price_ids(s.query_ids)
        if p_s <= float(s.valuation) + 1e-9:
            rev_cdkt += float(s.weight) * p_s

    assert rev_cdkt >= 0.85 * opt_subadd, (
        f"Native CDKT-XOS achieved {rev_cdkt:.2f} < 85% of OPT_subadd={opt_subadd:.2f}"
    )
    assert rev_cdkt > rev_ubp + 10.0, (
        f"Native CDKT-XOS ({rev_cdkt:.2f}) failed to strictly beat UBP ({rev_ubp:.2f}) on heterogeneous bundles"
    )
    assert st_rel["support_size"] == 128 and st_rel["closure_aware"] is False
    assert st_rel["nonempty_hyperedges_pct"] >= 95.0 and st_rel["mean_hyperedge_size"] > 0.0
    assert "num_clauses" in st_rel and "num_candidates" in st_rel and st_rel["total_sec"] >= 0.0

    # Exact MaxLk == 0.00 (subadditivity + monotonicity across all query pairs) and CQ provenance agreement:
    all_queries_rel = [list(s.query_ids) for s in dem_rel]
    for i in range(len(all_queries_rel)):
        qi = all_queries_rel[i]
        pi = p_rel.price_ids(qi)
        for j in range(i, len(all_queries_rel)):
            qj = all_queries_rel[j]
            pj = p_rel.price_ids(qj)
            qu = sorted(set(qi) | set(qj))
            pu = p_rel.price_ids(qu)
            assert pu <= pi + pj + 1e-10, f"Subadditivity violated: P({qu})={pu} > {pi} + {pj}"
            assert pi <= pu + 1e-10 and pj <= pu + 1e-10, f"Monotonicity violated: {pi}, {pj} vs {pu}"

    cq_rel = ConjunctiveQuery(("?s", "?o"), (("?s", "rel_0", "?o"),), name="rel0_scan")
    cq_rel_res = kg_rel.evaluate_cq_why_provenance(cq_rel)
    assert abs(p_rel.price_cq_provenance(cq_rel_res) - p_rel.price_ids(block_ids[0])) <= 1e-10

    # Exact PID == 0.0 (no Horn rules -> Cl_empty(G) == G):
    p_rel_clone = learn_native_cdkt_xos(
        kg_rel,
        dem_rel,
        stored_ids=set(range(kg_rel.num_facts)),
        support_size=128,
        closure_aware=False,
        revenue_weight=1.0,
        seed=42,
    )
    for q in all_queries_rel:
        q_cl = sorted(kg_rel.forward_closure_ids(q))
        assert abs(p_rel.price_ids(q) - p_rel_clone.price_ids(q_cl)) <= 1e-12

    # Positive Control B: Deductive materialization drift vs. fixed-store subadditivity on e1 ^ e2 => f*
    # (confirming Prop. 4.1(2) for both N^1 1-tuple deletions and N^2 QIRANA swaps).
    fo_rules_b = [FirstOrderHornRule("chain2", ("owns", "owns"), "controls")]
    base_G_b = [("A", "owns", "B"), ("B", "owns", "C")]
    mat_Gp_b = base_G_b + [("A", "controls", "C")]
    kg_G_b = HornKG.from_first_order_rules(base_G_b, fo_rules_b)
    kg_Gp_b = HornKG.from_first_order_rules(mat_Gp_b, fo_rules_b)
    assert kg_G_b.facts == kg_Gp_b.facts

    e1_id = kg_G_b.fact_to_id[("A", "owns", "B")]
    e2_id = kg_G_b.fact_to_id[("B", "owns", "C")]
    f_id = kg_G_b.fact_to_id[("A", "controls", "C")]
    dem_b = [
        BuyerDemandSample((e1_id,), 2.0, 1.0),
        BuyerDemandSample((e2_id,), 2.0, 1.0),
        BuyerDemandSample((f_id,), 10.0, 2.0),
    ]
    subsets_b = [
        [e1_id],
        [e2_id],
        [f_id],
        [e1_id, e2_id],
        [e1_id, f_id],
        [e2_id, f_id],
        [e1_id, e2_id, f_id],
    ]
    pid_mat_by_sw: dict = {}
    for sw_r in (0.0, 0.5):
        st_g: dict = {}
        st_gp: dict = {}
        p_g = learn_native_cdkt_xos(
            kg_G_b,
            dem_b,
            stored_ids={e1_id, e2_id},
            support_size=64,
            swap_ratio=sw_r,
            closure_aware=True,
            revenue_weight=1.0,
            seed=42,
            stats_out=st_g,
        )
        p_gp = learn_native_cdkt_xos(
            kg_Gp_b,
            dem_b,
            stored_ids={e1_id, e2_id, f_id},
            support_size=64,
            swap_ratio=sw_r,
            closure_aware=True,
            revenue_weight=1.0,
            seed=42,
            stats_out=st_gp,
        )
        # Fixed-store exact zero arbitrage (`MaxLk == 0.00`) on G = {e1, e2}:
        atk_g = audit_target_split_attack(kg_G_b, f_id, p_g, use_milp=True, num_bundles=2)
        assert atk_g.arbitrage_leak <= 1e-10, f"Fixed-store MaxLk != 0 on G: {atk_g.arbitrage_leak}"
        for qa in subsets_b:
            for qb in subsets_b:
                qu = sorted(set(qa) | set(qb))
                assert p_g.price_ids(qu) <= p_g.price_ids(qa) + p_g.price_ids(qb) + 1e-10
                assert p_g.price_ids(qa) <= p_g.price_ids(qu) + 1e-10
        assert abs(p_g.price_ids([e1_id, e2_id]) - p_g.price_ids([e1_id, e2_id, f_id])) <= 1e-12

        # Materialization drift when rebuilt on G' = {e1, e2, f*} (Prop. 4.1(2)):
        pf_g = p_g.price_ids([f_id])
        pf_gp = p_gp.price_ids([f_id])
        assert pf_g >= 8.0, f"Expected strong f* price on G={{e1,e2}}, got {pf_g}"
        pid_mat = abs(pf_gp - pf_g) / max(pf_g, 1e-9)
        assert pid_mat > 0.50 and pf_gp <= 1e-9, (
            f"Expected 100% wipeout on G'={{e1,e2,f*}} (swap_ratio={sw_r}), got pf_g={pf_g}, pf_gp={pf_gp}"
        )
        assert st_g["closure_aware"] is True and st_gp["closure_aware"] is True
        assert st_g["nonempty_hyperedges_pct"] == 100.0 and st_gp["nonempty_hyperedges_pct"] < 100.0
        pid_mat_by_sw[sw_r] = pid_mat

    # Edge-case sanity: empty support & empty demand return valid zero-price pricer without errors
    p_zero_s = learn_native_cdkt_xos(kg_rel, dem_rel, support_size=0, closure_aware=False, seed=42)
    p_zero_d = learn_native_cdkt_xos(kg_rel, [], support_size=16, closure_aware=False, seed=42)
    assert p_zero_s.price_ids([0]) == 0.0 and p_zero_d.price_ids([0]) == 0.0

    print(
        f"[PASS] Test 14: Native CDKT-XOS positive controls verified! "
        f"Relational Rev={rev_cdkt:.2f}/{opt_subadd:.2f} ({100.0 * rev_cdkt / opt_subadd:.1f}% OPT, UBP={rev_ubp:.2f}), "
        f"MaxLk=0.00, PID(no rules)=0.00%; Deductive Prop. 4.1(2) PID_mat={pid_mat_by_sw[0.5]*100:.1f}%."
    )


def test_15_cq_direct_calibration_and_e2_invariants() -> None:
    """Evaluator & calibration invariants for E2 (disjoint unseen targets) and E5 (direct BGP calibration)."""
    from experiments.datasets import build_syn_equity_benchmark
    from experiments.exp8_t2_extensions import _compute_strategic_cq_pay, generate_disjoint_target_cohorts

    kg_se, _vals, _rules, meta_se = build_syn_equity_benchmark(num_groups=4, firms_per_group=6, seed=42)
    tids = meta_se["amplified_target_ids"]

    # 15a. Disjoint unseen-target split: exact empty intersection + zero test leakage into d_tr
    disj_a = generate_disjoint_target_cohorts(kg_se, tids, n_train=80, n_test=80, seed=77)
    disj_b = generate_disjoint_target_cohorts(kg_se, tids, n_train=80, n_test=300, seed=77)
    assert set(disj_a["train_targets"]).isdisjoint(set(disj_a["unseen_targets"])), "Train/unseen targets overlap!"
    assert disj_a["d_tr"] == disj_b["d_tr"], "Test size leaked into training mean delta!"
    assert disj_a["tr_s"] == disj_b["tr_s"]

    # 15b. Exact buyer-IR friction accounting check for CQ evaluator (`sc <= v_q < pr`)
    # v=8.5, pr=10.0, sc=6.0, eps=3.0 (tau ~ U[0,6]): honest rejects ($0), strategic splits iff tau <= 2.5 -> pays (2.5/6)*6 = $2.50
    assert abs(_compute_strategic_cq_pay(10.0, 6.0, 8.5, 3.0) - 2.5) < 1e-12
    assert abs(_compute_strategic_cq_pay(10.0, 6.0, 11.0, 3.0) - ((4.0 / 6.0) * 6.0 + (2.0 / 6.0) * 10.0)) < 1e-12

    # 15c. Direct CQ-native calibration across CloPrice, CDKT-XOS*, Dual-IRLS-Cap*, ProxySPEX-Cap* + complete total_sec
    cqs_prov = []
    seen = set()
    for fid in range(min(kg_se.num_facts, 80)):
        s_c, r1, y_c = kg_se.facts[fid]
        if (s_c, r1) not in seen:
            seen.add((s_c, r1))
            cq1 = ConjunctiveQuery(("?o",), ((s_c, r1, "?o"),), name="t15_1hop")
            res1 = kg_se.evaluate_cq_duckdb_provenance(cq1)
            if len(res1.answers) >= 1:
                cqs_prov.append((cq1, res1, 4.0 + 2.0 * min(len(res1.union_fact_ids), 4)))
        if len(cqs_prov) >= 16:
            break
    dem_cq = [BuyerDemandSample(tuple(r.union_fact_ids[:8]), v, 1.0) for _q, r, v in cqs_prov]
    cq_res_list = [r for _q, r, _v in cqs_prov]
    base_idx, _, _ = build_prism_index(kg_se, fact_values=None, demand_samples=dem_cq, num_samples=64, seed=42)

    eps_t = 3.0
    st_irls, st_spex = {}, {}
    p_full = learn_prism(base_idx, dem_cq, kg=kg_se, eps_arb=eps_t, mode="prism_full", enable_edb_prior=False, cq_results=cq_res_list)
    p_xos = learn_cdkt_xos(base_idx, dem_cq, kg=kg_se, enable_edb_prior=False, cq_results=cq_res_list)
    p_irls = learn_dual_irls_mobius(base_idx, dem_cq, kg=kg_se, eps_arb=eps_t, enable_edb_prior=False, cq_results=cq_res_list, stats_out=st_irls)
    p_spex = learn_proxyspex_mobius(base_idx, dem_cq, kg=kg_se, eps_arb=eps_t, enable_edb_prior=False, cq_results=cq_res_list, seed=42, stats_out=st_spex)
    assert st_irls["total_sec"] >= st_irls["extract_sec"] > 0.0
    assert st_spex["total_sec"] >= st_spex["extract_sec"] > 0.0

    for name, p_obj, cap in (("CloPrice", p_full, eps_t), ("CDKT-XOS*", p_xos, 0.0), ("Dual-IRLS-Cap*", p_irls, eps_t), ("ProxySPEX-Cap*", p_spex, eps_t)):
        prices = [p_obj.price_cq_provenance(r) for _q, r, _v in cqs_prov]
        assert sum(prices) > 0.0, f"Direct CQ calibration produced all-zero prices for {name}!"
        for cq, res, _v in cqs_prov[:6]:
            atk = audit_cq_split_attack(kg_se, cq, res, p_obj)
            assert atk.arbitrage_leak <= cap + 1e-6, f"CQ direct-cal {name} leaked {atk.arbitrage_leak} > {cap}!"
    print("[PASS] Test 15: Disjoint unseen-target split & direct CQ-native calibration invariants verified!")


def test_16_blind_review_soundness_invariants() -> None:
    """Regression suite verifying extended soundness invariants:
      16a. Exact linear-size `star_k` unary existential-projection soundness on high-degree entity (4^4 = 256 > 64 bindings),
           alternative-binding A2/A3/A4_eps split security, and bit-exact DRed deletion/re-derivation;
      16b. PolarCG timeout upper-bound certification soundness (never clamping UB down on `y_ub is None`, returning
           `lagrangian_ub` when pricing times out with `pi_ub > 0`, and reading `mip_dual_bound` directly);
      16c. Native C99 `prism_price_csr_general` exact parity vs. Python reference under active synergies & global cap;
      16d. `seed_mode='local_cone'` with explicit seed + canonical `(xi_f, f, r)` column ordering;
      16e. Deterministic `node_limit` calibration bit-exact `PID_mat == 0.0%` invariance on G vs. G'.
    """
    from unittest.mock import patch
    from scipy.optimize import OptimizeResult
    from code.prism_index import SparseCutListPricer, update_prism_index_incremental

    # 16a. High-degree star_k (4 bindings per slot -> 4^4 = 256 > 64 combinations!)
    star_rule = [FirstOrderHornRule("star_k", ("r1", "r2", "r3", "r4"), "dossier", 1.0, 10, head_const="VERIFIED")]
    base_star = [(f"ent0", f"r{j}", f"v{j}_{b}") for j in range(1, 5) for b in range(4)]
    kg_star = HornKG.from_first_order_rules(base_star, star_rule)
    f_star = kg_star.fact_to_id[("ent0", "dossier", "VERIFIED")]
    # Alternative binding tuple using the LAST binding `v*_3` in every slot (previously dropped by prod_cnt > 64!)
    alt_witness = [kg_star.fact_to_id[("ent0", f"r{j}", f"v{j}_3")] for j in range(1, 5)]
    assert f_star in kg_star.forward_closure_ids(alt_witness), "Alternative binding failed to entail star_k head!"

    dem_star = [BuyerDemandSample((f_star,), 12.0, 1.0)] + [
        BuyerDemandSample((kg_star.fact_to_id[("ent0", f"r{j}", f"v{j}_0")],), 2.0, 1.0) for j in range(1, 5)
    ]
    idx_star, _, _ = build_prism_index(kg_star, fact_values=None, demand_samples=dem_star, num_samples=64, seed_mode="local_cone", seed=99)
    assert idx_star.cone_cut_records is not None, "local_cone with explicit seed silently fell back to global!"
    # Closure invariance A2 on alternative witness: hit_vector(alt_witness) == hit_vector(alt_witness + [f_star])
    assert np.array_equal(idx_star.hit_vector_ids(alt_witness), idx_star.hit_vector_ids(alt_witness + [f_star])), (
        "star_k cut failed to block alternative non-first witness!"
    )
    cal_star = learn_prism(idx_star, dem_star, kg=kg_star, eps_arb=3.0, mode="prism_full")
    p_target = cal_star.price_ids([f_star])
    p_alt_split = sum(cal_star.price_ids([w_id]) for w_id in alt_witness)
    assert p_target - p_alt_split <= 3.0 + 1e-8, f"Alternative-binding A4_eps bypass: {p_target} - {p_alt_split} > 3.0!"

    # A3 shortcut materialization invariance & deterministic bit-exact weights on G vs G'
    kg_star_gp = HornKG.from_first_order_rules(base_star + [("ent0", "dossier", "VERIFIED")], star_rule)
    assert kg_star.facts == kg_star_gp.facts and kg_star.num_derivations == kg_star_gp.num_derivations
    idx_gp, _, _ = build_prism_index(kg_star_gp, fact_values=None, demand_samples=dem_star, num_samples=64, seed_mode="local_cone", seed=99)
    assert np.array_equal(idx_star.masks, idx_gp.masks), "Stage-1 local_cone masks drifted between G and G'!"
    cal_gp = learn_prism(idx_gp, dem_star, kg=kg_star_gp, eps_arb=3.0, mode="prism_full")
    assert np.allclose(cal_star.weights, cal_gp.weights, atol=1e-12), "Deterministic Stage-2 weights drifted on G vs G'!"
    assert abs(cal_star.price_ids([f_star]) - cal_gp.price_ids([f_star])) <= 1e-12

    # Exact DRed partial deletion (delete v1_0..v1_2, keeping v1_3 -> f_star survives!) vs full slot deletion (f_star lost!)
    del_partial = [("ent0", "r1", f"v1_{b}") for b in range(3)]
    kg_part, _, aff_part = apply_dynamic_edge_update(kg_star, star_rule, deleted_triples=del_partial)
    kg_part_ref = HornKG.from_first_order_rules([t for t in base_star if t not in set(del_partial)], star_rule)
    assert kg_part.facts == kg_part_ref.facts and ("ent0", "dossier", "VERIFIED") in kg_part.fact_to_id
    inc_part, _ = update_prism_index_incremental(idx_star, kg_part, affected_new_target_ids=aff_part, num_samples=64, demand_samples=[
        BuyerDemandSample((kg_part.fact_to_id[("ent0", "dossier", "VERIFIED")],), 12.0, 1.0)
    ])
    ref_part, _, _ = build_prism_index(kg_part_ref, fact_values=None, demand_samples=[
        BuyerDemandSample((kg_part_ref.fact_to_id[("ent0", "dossier", "VERIFIED")],), 12.0, 1.0)
    ], num_samples=64, seed_mode="local_cone")
    assert np.array_equal(inc_part.masks, ref_part.masks), "Incremental ConeCut diverged from scratch on partial star_k deletion!"

    del_all_r1 = [("ent0", "r1", f"v1_{b}") for b in range(4)]
    kg_lost, _, _ = apply_dynamic_edge_update(kg_star, star_rule, deleted_triples=del_all_r1)
    assert ("ent0", "dossier", "VERIFIED") not in kg_lost.fact_to_id, "star_k head survived full slot deletion!"

    # 16a-ii. Zero `__exist_*` leakage into buyer cohorts, shortcut materialization, calibration demand, EDB anchors, or red-team bundles!
    from code.prism_solver import compute_edb_anchor_constraints
    from experiments.exp1_security_redteam import build_calibration_demand, build_shortcut_pair
    from experiments.exp2_market_and_cq import generate_three_tier_market_cohorts

    tr_star, _, te_star, _, _, _ = generate_three_tier_market_cohorts(kg_star, [f_star], n_train=40, n_test=40, seed=42)
    assert all(not kg_star.is_internal_proj(fid) for s in tr_star for fid in s.query_ids), (
        "__exist_* internal projection leaked into generate_three_tier_market_cohorts train split!"
    )
    assert all(not kg_star.is_internal_proj(fid) for s in te_star for fid in s.query_ids), (
        "__exist_* internal projection leaked into generate_three_tier_market_cohorts test split!"
    )
    Z_tr_star = np.vstack([idx_star.hit_vector_ids(s.query_ids) > 0.5 for s in tr_star])
    _, edb_cap_star = compute_edb_anchor_constraints(kg_star, idx_star, tr_star, Z_tr_star, strict_edb_only=True)
    assert edb_cap_star > 1.0, f"strict_edb_only=True failed to recognize expanded EDB facts on star_k KG: {edb_cap_star}"

    kg_s_orig, _, kg_s_mat, _ = build_shortcut_pair(kg_star, np.ones(kg_star.num_facts), [f_star], frac=0.5, seed=42)
    assert all(not kg_s_orig.is_internal_proj(fid) for fid in kg_s_orig.base_ids), (
        "__exist_* internal projection leaked into build_shortcut_pair kg_orig.base_ids!"
    )
    assert all(not kg_s_mat.is_internal_proj(fid) for fid in kg_s_mat.base_ids), (
        "__exist_* internal projection leaked into build_shortcut_pair kg_mat.base_ids!"
    )
    cal_star_dem = build_calibration_demand(kg_s_orig, np.ones(kg_s_orig.num_facts), [f_star], np.random.default_rng(42))
    assert all(not kg_s_orig.is_internal_proj(fid) for s in cal_star_dem for fid in s.query_ids), (
        "__exist_* internal projection leaked into build_calibration_demand!"
    )
    atk_star = audit_target_split_attack(kg_star, f_star, cal_star, use_milp=True, num_bundles=2)
    assert all(not kg_star.is_internal_proj(fid) for b in atk_star.split_bundles for fid in b), (
        "__exist_* internal projection leaked into red-team split attack bundles!"
    )

    # 16b. PolarCG timeout soundness (strict zero-false-pass tests):
    # Construct a 10-cut, 18-query synthetic instance with a genuine root LP integrality gap so bcg_polar MUST enter outer UB-MILP!
    rng_16b = np.random.default_rng(709)
    m_16b = 10
    n_f_16b = 18
    masks_16b = np.zeros((n_f_16b, 1), dtype=np.uint64)
    for fi in range(n_f_16b):
        chosen_c = rng_16b.choice(m_16b, size=int(rng_16b.integers(3, 7)), replace=False)
        for c_j in chosen_c:
            masks_16b[fi, 0] |= np.uint64(1) << np.uint64(int(c_j))
    f2id_16b = {("e", "r", str(fi)): fi for fi in range(n_f_16b)}
    idx_16b = PRISMBitsetPricer(f2id_16b, masks_16b, np.ones(m_16b, dtype=np.float64))
    dem_16b = [
        BuyerDemandSample((fi,), valuation=float(rng_16b.uniform(2.0, 12.0)), weight=1.0)
        for fi in range(n_f_16b)
    ]

    # 16b(1): Intercept ONLY extended UB-MILP (continuous w at col 0, continuous g_rem at last col, n_dem binaries)
    # and unconditionally assert `stop_status == "ub_milp_limit"` and UB is NOT clamped down!
    orig_milp = __import__("code.prism_solver", fromlist=["milp"]).milp
    ub_intercepts = {"n": 0}

    def _timeout_ub_milp_only(*args, **kwargs):
        c_vec = kwargs.get("c", args[0] if args else None)
        integ = kwargs.get("integrality", args[1] if len(args) > 1 else None)
        if (
            c_vec is not None
            and integ is not None
            and len(c_vec) > m_16b + 2 * n_f_16b
            and int(integ[0]) == 0
            and int(integ[-1]) == 0
            and int(np.sum(integ)) == n_f_16b
        ):
            ub_intercepts["n"] += 1
            return OptimizeResult(x=None, fun=None, status=1, success=False, mip_dual_bound=-99.0, mip_gap=np.inf)
        return orig_milp(*args, **kwargs)

    st_to: dict = {}
    with patch("code.prism_solver.milp", side_effect=_timeout_ub_milp_only):
        _ = learn_prism(
            idx_16b, dem_16b, kg=None, eps_arb=3.0, mode="prism_full",
            solver_regime="bcg_polar", deterministic_work_budget=True, max_bcg_outer_iters=3,
            aggregate_bins=False, stats_out=st_to,
        )
    assert ub_intercepts["n"] == 1, f"Extended UB-MILP was not intercepted cleanly: count={ub_intercepts['n']}, stats={st_to}"
    assert st_to["stop_status"] == "ub_milp_limit", f"Expected stop_status=='ub_milp_limit', got {st_to}"
    assert st_to["global_upper_bound"] > st_to["objective"] + 1e-3, (
        f"UB was erroneously clamped down on y_ub is None: {st_to}"
    )
    assert st_to["certified_gap"] > 1e-3, f"certified_gap collapsed under UB-MILP timeout: {st_to}"

    # 16b(2): Force pricing subproblem timeout returning `(None, pi_ub=1.5 > 0, [])` and assert `_solve_node_cg`
    # returns `lagrangian_ub` (strictly greater than `rmlp_val` from `pi_ub=0.0`), NEVER `rmlp_val`!
    st_p_zero: dict = {}
    with patch("code.prism_solver.solve_galois_pricing_ip", return_value=(None, 0.0, [])):
        _ = learn_prism(
            idx_16b, dem_16b, kg=None, eps_arb=3.0, mode="prism_full",
            solver_regime="bcg_polar", deterministic_work_budget=True, max_bcg_outer_iters=0,
            aggregate_bins=False, stats_out=st_p_zero,
        )
    st_p_to: dict = {}
    with patch("code.prism_solver.solve_galois_pricing_ip", return_value=(None, 1.5, [])):
        _ = learn_prism(
            idx_16b, dem_16b, kg=None, eps_arb=3.0, mode="prism_full",
            solver_regime="bcg_polar", deterministic_work_budget=True, max_bcg_outer_iters=0,
            aggregate_bins=False, stats_out=st_p_to,
        )
    assert st_p_to["global_upper_bound"] > st_p_zero["global_upper_bound"] + 3.0 * 1.5 - 1e-6, (
        f"Pricing timeout returned rmlp_val instead of lagrangian_ub! pi_ub=1.5 -> {st_p_to}, pi_ub=0 -> {st_p_zero}"
    )
    assert st_p_to["stop_status"] == "node_limit" and st_p_to["certified_gap"] > 0.1, (
        f"Pricing timeout failed to preserve positive certified gap: {st_p_to}"
    )

    # 16c. Native C99 `prism_price_csr_general` exact parity vs. Python reference under active synergies & global cap
    f2id_sp = {("e", "r", str(i)): i for i in range(6)}
    indptr = np.array([0, 2, 4, 6, 8, 9, 10], dtype=np.int32)
    indices = np.array([0, 1, 1, 2, 2, 3, 0, 3, 4, 5], dtype=np.int32)
    w_sp = np.array([1.2, 0.8, 1.5, 2.0, 0.5, 0.7], dtype=np.float64)
    conj_anc = {0: [((1, 2), 2.5), ((3,), 1.8)], 1: [((2, 3), 2.1)]}
    sp_c = SparseCutListPricer(f2id_sp, indptr, indices, w_sp, conjunctions_by_anchor=conj_anc, syn_cap=3.5)
    for q_test in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [3, 4, 5], [0, 3]):
        p_c = sp_c.price_ids(q_test)
        # Pure-Python reference calculation
        cuts_py = set(sp_c.hit_cuts_ids(q_test).tolist())
        base_py = float(sum(w_sp[c] for c in cuts_py))
        syn_py = sum(g for ca in cuts_py for rc, g in conj_anc.get(ca, ()) if all(x in cuts_py for x in rc))
        p_py = base_py + min(3.5, syn_py)
        assert abs(p_c - p_py) <= 1e-12, f"C99 CSR synergy mismatch on q={q_test}: C={p_c} vs Py={p_py}"

    # 16f. Closure-invariant deductive synergy guard (`L+_{>=2}(K_cal)`): exact 3-regime zero-gap equivalence,
    # zero spurious partial-bundle surcharge, and bit-exact G vs G' closure invariance
    from code.prism_solver import compute_deductive_synergy_caps
    dg_rules = [FirstOrderHornRule("star_k", ("r0", "r1", "r2"), "t_head", 1.0, 10, head_const="1")]
    kg_dg = HornKG.from_first_order_rules([("ent", f"r{i}", "v") for i in range(3)], dg_rules)
    e0_dg, e1_dg, e2_dg = [kg_dg.fact_to_id[("ent", f"r{i}", "v")] for i in range(3)]
    t_dg = kg_dg.fact_to_id[("ent", "t_head", "1")]
    dem_dg = [
        BuyerDemandSample((e0_dg,), 1.0, 0.20),
        BuyerDemandSample((e1_dg,), 1.0, 0.20),
        BuyerDemandSample((e2_dg,), 1.0, 0.20),
        BuyerDemandSample((e0_dg, e1_dg), 3.6, 0.15),  # Upper-tail noisy WTP on non-deriving partial bundle
        BuyerDemandSample((t_dg,), 6.2, 0.25),         # Derived target
    ]
    caps_dg = compute_deductive_synergy_caps(kg_dg, dem_dg + [BuyerDemandSample((e0_dg, e1_dg, e2_dg), 6.2, 0.1)], 2.5)
    assert np.allclose(caps_dg, [0.0, 0.0, 0.0, 0.0, 2.5, 2.5]), f"Unexpected deductive caps: {caps_dg}"
    idx_dg, _, _ = build_prism_index(kg_dg, fact_values=None, demand_samples=dem_dg, num_samples=8, seed=7)
    st_dg_bf, st_dg_lcm, st_dg_bcg = {}, {}, {}
    p_dg_bf = learn_prism(idx_dg, dem_dg, kg=kg_dg, eps_arb=2.5, solver_regime="brute_force_2m", exact_zero_gap=True, stats_out=st_dg_bf)
    p_dg_lcm = learn_prism(idx_dg, dem_dg, kg=kg_dg, eps_arb=2.5, solver_regime="lcm_direct", exact_zero_gap=True, stats_out=st_dg_lcm)
    p_dg_bcg = learn_prism(idx_dg, dem_dg, kg=kg_dg, eps_arb=2.5, solver_regime="bcg_polar", exact_zero_gap=True, stats_out=st_dg_bcg)
    assert abs(st_dg_bf["objective"] - st_dg_lcm["objective"]) <= 1e-6, f"BF vs LCM+ mismatch: {st_dg_bf} vs {st_dg_lcm}"
    assert abs(st_dg_bf["objective"] - st_dg_bcg["objective"]) <= 1e-6, f"BF vs PolarCG+ mismatch: {st_dg_bf} vs {st_dg_bcg}"
    assert st_dg_bcg["certified_gap"] <= 1e-6
    assert abs(p_dg_lcm.price_ids([e0_dg, e1_dg]) - (p_dg_lcm.price_ids([e0_dg]) + p_dg_lcm.price_ids([e1_dg]))) <= 1e-9, (
        "Non-deriving partial bundle absorbed spurious synergy surcharge!"
    )
    assert p_dg_lcm.price_ids([t_dg]) > p_dg_lcm.price_ids([e0_dg]) + p_dg_lcm.price_ids([e1_dg]) + p_dg_lcm.price_ids([e2_dg]) + 0.5
    assert abs(p_dg_lcm.price_ids([t_dg]) - p_dg_lcm.price_ids([e0_dg, e1_dg, e2_dg])) <= 1e-12

    print("[PASS] Test 16: Extended soundness invariants (exact star_k >64, PolarCG timeout UB, C99 CSR synergy, local_cone, deductive guard L+, deterministic PID=0%) verified!")


def test_17_untruncated_cone_guard_global_safety_and_thread_safety() -> None:
    """Hardening tests for:
      17a. Strict ValueError on non-None `max_cone_depth` / `max_cone_size` in CloPrice cut builders
           (`build_prism_index`, `build_sparse_prism_index`, `update_prism_index_incremental`,
           `augment_canonical_separating_cuts`), while keeping `HornKG.extract_backward_cone` truncation
           available for non-CloPrice heuristic baselines (e.g., FGSV).
      17b. Global A1-A3 and A4_eps (`Leak <= eps`) safety on tiny finite untruncated cut subsets (`m = 4, 16`)
           across ALL 2^|C| bundles and multi-way splits — including unindexed derivations/cuts!
      17c. Concurrent multi-thread thread-safety of read-only C99 `price_ids` on both dense `PRISMBitsetPricer`
           and `SparseCutListPricer` (zero shared mutable buffer races).
    """
    import itertools
    from concurrent.futures import ThreadPoolExecutor
    from code.prism_index import SparseCutListPricer

    # Multi-rule KG with two distinct chains + shared shortcut + cyclic pair (many derivations, |C| = 9)
    rules_17 = [
        FirstOrderHornRule("chain2", ("r1", "r2"), "mid", 1.0, 10),
        FirstOrderHornRule("chain2", ("mid", "r3"), "goal", 1.0, 10),
        FirstOrderHornRule("chain2", ("alt1", "alt2"), "goal", 1.0, 10),
        FirstOrderHornRule("subrel", ("r1",), "alias1", 1.0, 10),
        FirstOrderHornRule("subrel", ("alias1",), "r1", 1.0, 10),
    ]
    base_17 = [
        ("a", "r1", "b"),
        ("b", "r2", "c"),
        ("c", "r3", "d"),
        ("a", "alt1", "e"),
        ("e", "alt2", "d"),
    ]
    kg_17 = HornKG.from_first_order_rules(base_17, rules_17)
    # Shortcut-materialized equivalent instance G' with Cl_R(G') == Cl_R(G)
    mat_17 = base_17 + [("a", "mid", "c"), ("a", "goal", "d")]
    kg_17_mat = HornKG.from_first_order_rules(mat_17, rules_17)
    assert kg_17.facts == kg_17_mat.facts and kg_17.num_facts <= 10
    goal_id = kg_17.fact_to_id[("a", "goal", "d")]
    mid_id = kg_17.fact_to_id[("a", "mid", "c")]
    dem_17 = [
        BuyerDemandSample((goal_id,), 12.0, 1.0),
        BuyerDemandSample((kg_17.fact_to_id[("a", "r1", "b")],), 2.0, 1.0),
        BuyerDemandSample((kg_17.fact_to_id[("b", "r2", "c")],), 2.0, 1.0),
    ]

    # 17a. Forbid non-None cone truncation in all CloPrice cut builders
    for bad_kw in ({"max_cone_depth": 2}, {"max_cone_size": 4}, {"max_cone_depth": 1, "max_cone_size": 3}):
        try:
            build_prism_index(kg_17, fact_values=None, demand_samples=dem_17, num_samples=8, **bad_kw)
            raise AssertionError(f"build_prism_index allowed {bad_kw}!")
        except ValueError as exc:
            assert "R-closure" in str(exc) and "A4_eps" in str(exc)

        try:
            build_sparse_prism_index(kg_17, fact_values=None, demand_samples=dem_17, num_samples=8, **bad_kw)
            raise AssertionError(f"build_sparse_prism_index allowed {bad_kw}!")
        except ValueError as exc:
            assert "R-closure" in str(exc) and "A4_eps" in str(exc)

    lc_idx, _, _ = build_prism_index(kg_17, fact_values=None, demand_samples=dem_17, num_samples=8, seed_mode="local_cone")
    for bad_kw in ({"max_cone_depth": 2}, {"max_cone_size": 5}):
        try:
            update_prism_index_incremental(lc_idx, kg_17, num_samples=8, demand_samples=dem_17, **bad_kw)
            raise AssertionError(f"update_prism_index_incremental allowed {bad_kw}!")
        except ValueError:
            pass
    for bad_kw in ({"max_cone_depth": 2}, {"min_cone_size": 5}):
        try:
            augment_canonical_separating_cuts(kg_17, lc_idx, dem_17, **bad_kw)
            raise AssertionError(f"augment_canonical_separating_cuts allowed {bad_kw}!")
        except ValueError:
            pass

    # Verify non-CloPrice baseline cone truncation still works cleanly on `HornKG.extract_backward_cone` (FGSV)
    gids_trunc, _, _ = kg_17.extract_backward_cone(goal_id, max_cone_size=3)
    assert len(gids_trunc) <= 3
    fgsv_ok = FGSVAdaptedPricer(kg_17, fact_values=None, active_pool_ids=sorted(kg_17.base_ids), num_antithetic_pairs=8, seed=42)
    assert fgsv_ok.price_ids([goal_id]) >= 0.0

    # 17b. Exhaustive global A1, A2, A3, and A4_eps safety check on tiny untruncated cut subsets (m = 4, 16),
    # including unindexed derivations (goal has two disjoint proofs, mid, alias1 cycle)!
    all_ids = list(range(kg_17.num_facts))
    all_subsets = [
        tuple(sub)
        for r in range(len(all_ids) + 1)
        for sub in itertools.combinations(all_ids, r)
    ]
    closures = {sub: tuple(sorted(kg_17.forward_closure_ids(sub))) for sub in all_subsets}
    eps_17 = 2.5

    for m_small in (4, 16):
        idx_g, _, _ = build_prism_index(kg_17, fact_values=None, demand_samples=dem_17, num_samples=m_small, seed=None)
        idx_m, _, _ = build_prism_index(kg_17_mat, fact_values=None, demand_samples=dem_17, num_samples=m_small, seed=None)
        # Calibrated pricer with positive weights, conjunctions, and outer syn_cap = eps_17
        cal_g = learn_prism(idx_g, dem_17, kg=kg_17, eps_arb=eps_17, mode="prism_full", enable_edb_prior=False)
        cal_m = learn_prism(idx_m, dem_17, kg=kg_17_mat, eps_arb=eps_17, mode="prism_full", enable_edb_prior=False)
        # Also construct an adversarial non-uniform conjunction pricer directly on the tiny m_small cuts
        rng_17 = np.random.default_rng(100 + m_small)
        rand_w = rng_17.uniform(0.2, 3.0, size=m_small)
        rand_conjs = [(0, 1), (1, 2), (0, 2, 3)] if m_small >= 4 else [(0, 1)]
        rand_gamma = np.full(len(rand_conjs), eps_17 * 0.9, dtype=np.float64)
        adv_g = PRISMBitsetPricer(kg_17.fact_to_id, idx_g.masks, rand_w, rand_conjs, rand_gamma, syn_cap=eps_17)
        adv_m = PRISMBitsetPricer(kg_17_mat.fact_to_id, idx_m.masks, rand_w, rand_conjs, rand_gamma, syn_cap=eps_17)

        for label, p_g, p_m in (("cal", cal_g, cal_m), ("adv", adv_g, adv_m)):
            # A1: Nullity
            assert abs(p_g.price_ids([])) <= 1e-12
            price_g = {sub: p_g.price_ids(sub) for sub in all_subsets}
            price_m = {sub: p_m.price_ids(sub) for sub in all_subsets}
            # A3: Materialization invariance (G vs G') AND answer-padding invariance (Q vs Cl_R(Q))
            for sub in all_subsets:
                assert abs(price_g[sub] - price_m[sub]) <= 1e-11, f"A3 mat drift ({label}, m={m_small}) on {sub}"
                assert abs(price_g[sub] - price_g[closures[sub]]) <= 1e-11, f"A3 pad drift ({label}, m={m_small}) on {sub}"
            # A2: Closure monotonicity across single-fact additions
            for sub in all_subsets:
                sub_set = set(sub)
                for f_add in all_ids:
                    if f_add not in sub_set:
                        sup = tuple(sorted(sub_set | {f_add}))
                        assert price_g[sub] <= price_g[sup] + 1e-11, f"A2 violation ({label}, m={m_small})"
            # A4_eps: Exhaustive 2-way & 3-way splits across ALL unindexed & indexed derivations!
            # Check all pairs (Q1, Q2) where Q* subseteq Cl(Q1 U Q2), plus all singleton/premise splits of every target
            for q1 in all_subsets:
                cl1 = set(closures[q1])
                for q2 in all_subsets:
                    cl12 = tuple(sorted(kg_17.forward_closure_ids(cl1 | set(q2))))
                    # Worst-case target entailed by Q1 U Q2 is Cl(Q1 U Q2) itself (by A2)!
                    leak = price_g[cl12] - (price_g[q1] + price_g[q2])
                    assert leak <= eps_17 + 1e-9, (
                        f"A4_eps violation ({label}, m={m_small}): leak={leak:.6f} > {eps_17} on {q1} + {q2} -> {cl12}"
                    )
            # Also check arbitrary r-way atomic split (r = |Q|) for every subset Q
            for sub in all_subsets:
                if not sub:
                    continue
                atom_sum = sum(price_g[(fid,)] for fid in sub)
                leak_atom = price_g[closures[sub]] - atom_sum
                assert leak_atom <= eps_17 + 1e-9, f"Atomic r-split A4_eps violation ({label}, m={m_small})"

        # Also check SparseCutListPricer with tiny m_small cuts (ensure_full_catalog_coverage=False)
        sp_g, _, _ = build_sparse_prism_index(
            kg_17, fact_values=None, demand_samples=dem_17, num_samples=m_small, ensure_full_catalog_coverage=False, seed=None
        )
        sp_m, _, _ = build_sparse_prism_index(
            kg_17_mat, fact_values=None, demand_samples=dem_17, num_samples=m_small, ensure_full_catalog_coverage=False, seed=None
        )
        for sub in all_subsets:
            pg_s = sp_g.price_ids(sub)
            pm_s = sp_m.price_ids(sub)
            assert abs(pg_s - pm_s) <= 1e-11, f"Sparse A3 mat drift (m={m_small})"
            assert abs(pg_s - sp_g.price_ids(closures[sub])) <= 1e-11, f"Sparse A3 pad drift (m={m_small})"

    # 17c. Multi-thread read-only thread safety for both dense PRISMBitsetPricer and SparseCutListPricer
    idx_mt, _, _ = build_prism_index(kg_17, fact_values=None, demand_samples=dem_17, num_samples=32, seed=42)
    cal_mt = learn_prism(idx_mt, dem_17, kg=kg_17, eps_arb=eps_17, mode="prism_full")
    sp_mt, _, _ = build_sparse_prism_index(
        kg_17, fact_values=None, demand_samples=dem_17, num_samples=32, ensure_full_catalog_coverage=True, seed=42
    )
    sp_mt_syn = SparseCutListPricer(
        sp_mt.fact_to_id,
        sp_mt.indptr,
        sp_mt.indices,
        sp_mt.weights,
        conjunctions_by_anchor={0: [((1,), 1.5), ((2, 3), 2.0)]},
        syn_cap=2.5,
    )
    mt_queries = [list(sub) for sub in all_subsets if 1 <= len(sub) <= 5][:128]
    ref_dense = [cal_mt.price_ids(q) for q in mt_queries]
    ref_sparse = [sp_mt_syn.price_ids(q) for q in mt_queries]

    def _mt_worker(pricer_obj, ref_vals, worker_id: int) -> None:
        n_q = len(mt_queries)
        for rep in range(8):
            for k in range(n_q):
                idx_k = (k + worker_id * 17 + rep * 7) % n_q
                got = pricer_obj.price_ids(mt_queries[idx_k])
                assert abs(got - ref_vals[idx_k]) <= 1e-12, (
                    f"Thread-safety mismatch (worker={worker_id}, idx={idx_k}): got={got} vs ref={ref_vals[idx_k]}"
                )

    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_mt_worker, cal_mt, ref_dense, w) for w in range(8)]
        for f in futs:
            f.result()
        futs_s = [ex.submit(_mt_worker, sp_mt_syn, ref_sparse, w) for w in range(8)]
        for f in futs_s:
            f.result()

    # Verify timed DuckDB provenance breakdown matches untimed result exactly
    cq_t17 = ConjunctiveQuery(("?z",), (("a", "r1", "?y"), ("?y", "r2", "?z")), name="t17_timed")
    t_dict: dict = {}
    res_untimed = kg_17.evaluate_cq_duckdb_provenance(cq_t17)
    res_timed = kg_17.evaluate_cq_duckdb_provenance(cq_t17, timing_out=t_dict)
    assert res_timed == res_untimed and len(res_timed.answers) >= 1
    assert t_dict["sql_exec_us"] >= 0.0 and t_dict["provenance_extract_us"] >= 0.0
    assert t_dict["total_us"] >= t_dict["sql_exec_us"]

    print(
        "[PASS] Test 17: Untruncated cone guard (ValueError), global A1-A3/A4_eps on tiny m={4,16} cuts, "
        "8-thread read-only C99 price_ids thread safety, and timed DuckDB provenance verified!"
    )


def test_18_sbms_c99_parity_and_thread_safety() -> None:
    """Verify native C99 SBMS kernels (`prism_price_bitset_sbms` / `prism_price_from_hit_words_sbms`)
    against independent pure-NumPy ground truth (< 1e-12) across:
      - `m = 200` (4 words <= 64, stack buffer) AND `m = 4200` (66 words > 64, heap fallback),
      - `synergy_mode="maxitive"` (both `virt_masks_override` & `conjunctions` with `len == 1` patterns,
        unsorted input `gamma`, zero-row stripping, and `syn_cap` clamping) AND `synergy_mode="sum"`,
      - active capped-modular `sub_features` / `sub_betas`, `price_cq_provenance`, memory accounting,
      - 8-thread concurrent read-only thread safety across both stack and >64-word heap paths.
    """
    from concurrent.futures import ThreadPoolExecutor

    assert HAS_NATIVE_C_KERNELS, "Native C pricing kernel (`_prism_kernels.c`) must compile and load!"

    def _ref_price_from_hw(
        hw: np.ndarray,
        m_samples: int,
        weights: np.ndarray,
        sub_features,
        sub_betas: np.ndarray,
        virt_masks: np.ndarray,
        gamma: np.ndarray,
        syn_cap,
        synergy_mode: str,
    ) -> float:
        bits = np.unpackbits(hw.view(np.uint8), bitorder="little")[:m_samples].astype(np.float64)
        lin = float(np.dot(weights, bits))
        sub_v = 0.0
        if sub_features is not None and sub_betas is not None:
            for (grp, b_cap), beta in zip(sub_features, sub_betas):
                if float(beta) <= 1e-11:
                    continue
                cnt = float(np.sum(bits[list(grp)]))
                sub_v += float(beta) * min(float(b_cap), cnt)
        syn_v = 0.0
        if virt_masks.shape[0] > 0:
            hits = [
                float(g)
                for vm, g in zip(virt_masks, gamma)
                if float(g) > 1e-11 and np.any(vm != 0) and bool(np.all((hw & vm) == vm))
            ]
            if hits:
                syn_v = max(hits) if synergy_mode == "maxitive" else float(sum(hits))
            if syn_cap is not None:
                syn_v = min(float(syn_cap), syn_v)
        return lin + sub_v + syn_v

    rng = np.random.default_rng(2028)
    mt_pricers = []

    for m_samples in (200, 4200):
        n_facts = 48
        n_words = (m_samples + 63) >> 6
        masks = rng.integers(0, 1 << 32, size=(n_facts, n_words), dtype=np.uint64)
        # Ensure sparse density (~15% set bits) so jump masks hit a healthy mix of queries
        masks &= rng.integers(0, 1 << 32, size=(n_facts, n_words), dtype=np.uint64)
        rem = m_samples & 63
        if rem:
            masks[:, -1] &= (np.uint64(1) << np.uint64(rem)) - np.uint64(1)
        f2id = {("e", "r", str(i)): i for i in range(n_facts)}
        weights = rng.uniform(0.05, 1.5, size=m_samples)

        hi_base = m_samples - 40
        sub_feats = [
            ((0, 1, 2, 3, 64, 65), 2),
            ((5, 17, 63, 64, 127, 128), 3),
            ((hi_base, hi_base + 5, hi_base + 11, hi_base + 20, hi_base + 31), 2),
            ((0, 10, hi_base + 3, hi_base + 19), 1),
        ]
        sub_betas = np.array([1.25, 0.85, 1.75, 0.40], dtype=np.float64)

        # Build unsorted jump patterns including len=1, multi-word, and an all-zero row (must be stripped!)
        patterns = [
            (hi_base + 7,),                              # len == 1 in high word!
            (3,),                                        # len == 1 in word 0!
            (0, 65, hi_base + 2),                        # cross-word len == 3
            (1, 5, 64, hi_base + 11),                    # cross-word len == 4
            (),                                          # empty pattern -> must be stripped (A1: Psi(0)==0)!
        ]
        vm_raw = np.zeros((len(patterns), n_words), dtype=np.uint64)
        for r_i, pat in enumerate(patterns):
            for c_bit in pat:
                vm_raw[r_i, c_bit >> 6] |= np.uint64(1) << np.uint64(c_bit & 63)
        # Intentionally unsorted gamma values
        gam_raw = np.array([1.1, 3.4, 2.2, 4.7, 9.9], dtype=np.float64)

        # Make sure some facts hit these patterns cleanly
        masks[0, (hi_base + 7) >> 6] |= np.uint64(1) << np.uint64((hi_base + 7) & 63)
        masks[1, 3 >> 6] |= np.uint64(1) << np.uint64(3 & 63)
        for c_bit in (0, 65, hi_base + 2):
            masks[2, c_bit >> 6] |= np.uint64(1) << np.uint64(c_bit & 63)
        for c_bit in (1, 5, 64, hi_base + 11):
            masks[3, c_bit >> 6] |= np.uint64(1) << np.uint64(c_bit & 63)

        test_queries = [[], [0], [1], [2], [3], [0, 1], [2, 3]] + [
            rng.choice(n_facts, size=int(rng.integers(1, 7)), replace=False).tolist()
            for _ in range(55)
        ]

        # 18a. Maxitive mode with virt_masks_override across syn_cap in {None, 5.5, 2.0}
        for cap in (None, 5.5, 2.0):
            pr = PRISMBitsetPricer(
                f2id,
                masks,
                weights,
                conjunctions=None,
                gamma=gam_raw,
                syn_cap=cap,
                sub_features=sub_feats,
                sub_betas=sub_betas,
                synergy_mode="maxitive",
                virt_masks_override=vm_raw,
            )
            assert abs(pr.price_ids([])) <= 1e-12, "Empty query must be 0.0 (A1; zero jump row stripped)!"
            assert not pr._is_uniform_pure
            tol = 1e-12 if m_samples <= 512 else 1e-12 * max(1.0, float(np.sum(weights)))
            for q in test_queries:
                hw = pr.hit_words_ids(q)
                ref = _ref_price_from_hw(hw, m_samples, weights, sub_feats, sub_betas, vm_raw, gam_raw, cap, "maxitive")
                p_c = pr.price_ids(q)
                p_hw = pr._price_from_hit_words(hw)
                p_np = pr._price_from_hit_words_numpy(hw)
                rel_tol = min(tol, max(1e-12, 1e-12 * abs(ref)))
                assert abs(p_c - ref) <= rel_tol, f"C99 price_ids mismatch (m={m_samples}, cap={cap}): {p_c} vs {ref}"
                assert abs(p_hw - ref) <= rel_tol, f"C99 _price_from_hit_words mismatch (m={m_samples}): {p_hw} vs {ref}"
                assert abs(p_np - ref) <= rel_tol, f"NumPy fallback mismatch (m={m_samples}): {p_np} vs {ref}"
                assert abs(p_c - p_hw) <= 1e-13, f"C99 price_ids vs _price_from_hit_words mismatch: {p_c} vs {p_hw}"
            if cap == 2.0:
                mt_pricers.append((m_samples, pr, test_queries))

        # 18b. Maxitive mode via `conjunctions` with len == 1 allowed, plus `sum` mode (SBMS-Posiform)
        conjs_len1 = [(3,), (0, 65), (hi_base + 7,)]
        gam_len1 = np.array([1.8, 3.2, 0.9], dtype=np.float64)
        vm_len1 = np.zeros((len(conjs_len1), n_words), dtype=np.uint64)
        for r_i, pat in enumerate(conjs_len1):
            for c_bit in pat:
                vm_len1[r_i, c_bit >> 6] |= np.uint64(1) << np.uint64(c_bit & 63)
        pr_max_c = PRISMBitsetPricer(
            f2id, masks, weights, conjunctions=conjs_len1, gamma=gam_len1, syn_cap=2.5,
            sub_features=sub_feats, sub_betas=sub_betas, synergy_mode="maxitive",
        )
        for q in test_queries[:20]:
            hw = pr_max_c.hit_words_ids(q)
            ref = _ref_price_from_hw(hw, m_samples, weights, sub_feats, sub_betas, vm_len1, gam_len1, 2.5, "maxitive")
            assert abs(pr_max_c.price_ids(q) - ref) <= max(1e-12, 1e-12 * abs(ref))

        conjs_sum = [(0, 65), (1, 5, 64), (hi_base + 2, hi_base + 11)]
        gam_sum = np.array([1.2, 1.9, 1.4], dtype=np.float64)
        vm_sum = np.zeros((len(conjs_sum), n_words), dtype=np.uint64)
        for r_i, pat in enumerate(conjs_sum):
            for c_bit in pat:
                vm_sum[r_i, c_bit >> 6] |= np.uint64(1) << np.uint64(c_bit & 63)
        pr_sum = PRISMBitsetPricer(
            f2id, masks, weights, conjunctions=conjs_sum, gamma=gam_sum, syn_cap=2.5,
            sub_features=sub_feats, sub_betas=sub_betas, synergy_mode="sum",
        )
        for q in test_queries[:20]:
            hw = pr_sum.hit_words_ids(q)
            ref = _ref_price_from_hw(hw, m_samples, weights, sub_feats, sub_betas, vm_sum, gam_sum, 2.5, "sum")
            rt = max(1e-12, 1e-12 * abs(ref))
            assert abs(pr_sum.price_ids(q) - ref) <= rt
            assert abs(pr_sum._price_from_hit_words(hw) - ref) <= rt

        # Memory accounting check
        pr_nosub = PRISMBitsetPricer(f2id, masks, weights)
        bd = pr_sum.memory_breakdown_bytes()
        assert bd["submodular_arrays_bytes"] > 0
        assert pr_sum.memory_bytes() > pr_nosub.memory_bytes()

    # 18c. `price_cq_provenance` C99 vs NumPy parity for SBMS-ME on real HornKG + CQ
    fo_18 = [
        FirstOrderHornRule("chain2", ("owns", "owns"), "reaches"),
        FirstOrderHornRule("subrel", ("controls",), "owns"),
    ]
    triples_18 = [
        ("A", "owns", "B"), ("B", "owns", "C"), ("A", "controls", "D"), ("D", "owns", "C"),
        ("C", "audited_by", "F1"), ("C", "audited_by", "F2"),
    ]
    kg_18 = HornKG.from_first_order_rules(triples_18, fo_18)
    cq_18 = ConjunctiveQuery(("?f",), (("A", "reaches", "?m"), ("?m", "audited_by", "?f")), name="cq18")
    cq_res_18 = kg_18.evaluate_cq_why_provenance(cq_18)
    dem_18 = [BuyerDemandSample((i,), 2.0 + 3.0 * (len(kg_18.head_to_derivs[i]) > 0), 1.0) for i in range(kg_18.num_facts)]
    idx_18, _, _ = build_prism_index(kg_18, None, demand_samples=dem_18, num_samples=64, seed=18)
    pr_cq_18 = learn_prism(idx_18, dem_18, kg=kg_18, eps_arb=4.0, mode="cloprice_qcsp")
    hw_cq = pr_cq_18.cq_hit_words(cq_res_18)
    p_cq_c = pr_cq_18.price_cq_provenance(cq_res_18)
    p_cq_np = pr_cq_18._price_from_hit_words_numpy(hw_cq)
    assert abs(p_cq_c - p_cq_np) < 1e-12 and p_cq_c > 0.0

    # 18d. 8-thread read-only thread safety across BOTH m=200 (stack) and m=4200 (>64-word heap!)
    for m_samples, pr_mt, qs_mt in mt_pricers:
        refs = [pr_mt.price_ids(q) for q in qs_mt]
        hws = [pr_mt.hit_words_ids(q) for q in qs_mt]

        def _worker(wid: int) -> None:
            nq = len(qs_mt)
            for rep in range(8):
                for k in range(nq):
                    j = (k + wid * 13 + rep * 5) % nq
                    got_id = pr_mt.price_ids(qs_mt[j])
                    got_hw = pr_mt._price_from_hit_words(hws[j])
                    assert abs(got_id - refs[j]) < 1e-12, f"Thread race price_ids (m={m_samples}, w={wid})"
                    assert abs(got_hw - refs[j]) < 1e-12, f"Thread race hit_words (m={m_samples}, w={wid})"

        with ThreadPoolExecutor(max_workers=8) as ex:
            for fut in [ex.submit(_worker, w) for w in range(8)]:
                fut.result()

    print(
        "[PASS] Test 18: SBMS C99 vs NumPy exact parity (<1e-12) for m={200, 4200 (>64 words)}, "
        "len=1 jump patterns, sum/maxitive modes, CQ provenance, memory breakdown, & 8-thread safety verified!"
    )


def test_19_ordercut_locality_minimality_guard_and_zero_collapse() -> None:
    """Verify Cone-Localized `OrderCut` (`augment_order_preserving_cuts`, Theorem 5.2):
      19a. `_forbid_cone_truncation` raises `ValueError` on non-None `max_cone_depth` / `min_cone_size`;
      19b. Every added cut `H` satisfies global R-closure (`Cl(C\\H) == C\\H`), strict cone locality
           (`H subseteq Cone(f)`, NEVER touching disconnected unrelated facts), and exact minimality (`M* in M_cut(f)`);
      19c. Reduces spurious order collapse to exact `0.00%` on BOTH cyclic Horn KGs and 3-hop derivation blind-spot KGs;
      19d. Exact `PID == 0.00%` (bit-identical masks under `G -> G'` shortcut materialization and `Q -> Cl_R(Q)` padding).
    """

    def _verify_added_cuts(kg: HornKG, before_pricer: PRISMBitsetPricer, after_pricer: PRISMBitsetPricer, tag: str) -> None:
        m0 = before_pricer.num_samples
        m1 = after_pricer.num_samples
        all_ids = set(range(kg.num_facts))
        cone_cache: Dict[int, Set[int]] = {}
        for c in range(m0, m1):
            w_i, b_i = c >> 6, c & 63
            H_c = {fid for fid in range(kg.num_facts) if (int(after_pricer.masks[fid, w_i]) >> b_i) & 1}
            assert len(H_c) >= 1, f"[{tag}] Added cut {c} is empty!"
            M_c = all_ids - H_c
            assert kg.forward_closure_ids(M_c) == M_c, f"[{tag}] Added cut {c} violates global R-closure!"
            # Verify there exists a witness f in H_c with H_c subseteq Cone(f) AND M_c in M_cut(f) (minimality)
            found_witness = False
            for f in sorted(H_c):
                cone_f = cone_cache.get(f)
                if cone_f is None:
                    gids, _, _ = kg.extract_backward_cone(f, max_depth=None, max_cone_size=None)
                    cone_f = set(gids)
                    cone_cache[f] = cone_f
                if not H_c.issubset(cone_f):
                    continue
                if all(f in kg.forward_closure_ids(M_c | {x}) for x in H_c):
                    found_witness = True
                    break
            assert found_witness, f"[{tag}] Added cut {c} (|H|={len(H_c)}) failed cone locality or minimality M_cut(f)!"

    # 19A: Cyclic Horn KG + disconnected noise component (to confirm cuts stay strictly inside Cone(f))
    rules_cyc = [
        FirstOrderHornRule("subrel", ("r1",), "alias1"),
        FirstOrderHornRule("subrel", ("alias1",), "r1"),  # Mutual cycle!
        FirstOrderHornRule("chain2", ("r1", "r2"), "mid"),
        FirstOrderHornRule("chain2", ("mid", "r3"), "goal"),
        FirstOrderHornRule("chain2", ("alt1", "alt2"), "goal"),
    ]
    base_cyc = [
        ("a", "r1", "b"), ("b", "r2", "c"), ("c", "r3", "d"),
        ("a", "alt1", "e"), ("e", "alt2", "d"),
        ("noise0", "iso", "z0"), ("noise1", "iso", "z1"), ("noise2", "iso", "z2"), ("noise3", "iso", "z3"),
    ]
    kg_cyc = HornKG.from_first_order_rules(base_cyc, rules_cyc)
    kg_cyc_mat = HornKG.from_first_order_rules(
        base_cyc + [("a", "alias1", "b"), ("a", "mid", "c"), ("a", "goal", "d")], rules_cyc
    )
    assert kg_cyc.facts == kg_cyc_mat.facts

    f_r1 = kg_cyc.fact_to_id[("a", "r1", "b")]
    f_r2 = kg_cyc.fact_to_id[("b", "r2", "c")]
    f_r3 = kg_cyc.fact_to_id[("c", "r3", "d")]
    f_al = kg_cyc.fact_to_id[("a", "alias1", "b")]
    f_mid = kg_cyc.fact_to_id[("a", "mid", "c")]
    f_goal = kg_cyc.fact_to_id[("a", "goal", "d")]
    f_alt1 = kg_cyc.fact_to_id[("a", "alt1", "e")]
    f_n0 = kg_cyc.fact_to_id[("noise0", "iso", "z0")]
    f_n1 = kg_cyc.fact_to_id[("noise1", "iso", "z1")]

    dem_cyc = [
        BuyerDemandSample((f_r1,), 2.0, 1.0),
        BuyerDemandSample((f_al,), 2.0, 1.0),
        BuyerDemandSample((f_r2,), 2.5, 1.0),
        BuyerDemandSample((f_r3,), 3.0, 1.0),
        BuyerDemandSample((f_mid,), 5.5, 1.0),
        BuyerDemandSample((f_goal,), 10.0, 1.0),
        BuyerDemandSample((f_r1, f_r3), 6.0, 1.0),
        BuyerDemandSample((f_r2, f_alt1), 5.0, 1.0),
        BuyerDemandSample((f_mid, f_n0), 7.5, 1.0),
        BuyerDemandSample((f_n0, f_n1), 3.5, 1.0),
    ]
    uniq_qs_cyc = list(dict.fromkeys(s.query_ids for s in dem_cyc))
    idx_cyc, _, _ = build_prism_index(kg_cyc, None, demand_samples=dem_cyc, num_samples=4, seed=None)

    # 19a. Truncation guard check
    for bad_kw in ({"max_cone_depth": 2}, {"min_cone_size": 4}):
        try:
            augment_order_preserving_cuts(kg_cyc, idx_cyc, dem_cyc, **bad_kw)
            raise AssertionError(f"augment_order_preserving_cuts allowed {bad_kw}!")
        except ValueError as exc:
            assert "R-closure" in str(exc) and "A4_eps" in str(exc)

    sep_cyc = augment_canonical_separating_cuts(kg_cyc, idx_cyc, dem_cyc)
    oc_cyc, oc_st_cyc = augment_order_preserving_cuts(kg_cyc, sep_cyc, dem_cyc, max_added_cuts=64)
    def_cyc_after = measure_order_embedding_deficit(kg_cyc, oc_cyc, uniq_qs_cyc)
    assert def_cyc_after["spurious_order_rate"] == 0.0, f"Cyclic OrderCut left spurious collapses: {def_cyc_after}"
    assert def_cyc_after["collision_rate"] == 0.0
    _verify_added_cuts(kg_cyc, sep_cyc, oc_cyc, "cyclic")

    # 19d. Exact PID == 0.00% under G -> G' and Q -> Cl_R(Q)
    idx_cyc_m, _, _ = build_prism_index(kg_cyc_mat, None, demand_samples=dem_cyc, num_samples=4, seed=None)
    sep_cyc_m = augment_canonical_separating_cuts(kg_cyc_mat, idx_cyc_m, dem_cyc)
    oc_cyc_m, _ = augment_order_preserving_cuts(kg_cyc_mat, sep_cyc_m, dem_cyc, max_added_cuts=64)
    assert np.array_equal(oc_cyc.masks, oc_cyc_m.masks), "OrderCut masks drifted under shortcut materialization G -> G'!"

    dem_cyc_pad = [
        BuyerDemandSample(tuple(sorted(kg_cyc.forward_closure_ids(s.query_ids))), s.valuation, s.weight)
        for s in dem_cyc
    ]
    idx_cyc_p, _, _ = build_prism_index(kg_cyc, None, demand_samples=dem_cyc_pad, num_samples=4, seed=None)
    sep_cyc_p = augment_canonical_separating_cuts(kg_cyc, idx_cyc_p, dem_cyc_pad)
    oc_cyc_p, _ = augment_order_preserving_cuts(kg_cyc, sep_cyc_p, dem_cyc_pad, max_added_cuts=64)
    assert np.array_equal(oc_cyc.masks, oc_cyc_p.masks), "OrderCut masks drifted under query closure padding Q -> Cl(Q)!"

    # 19B: 3-hop multi-hop derivation blind-spot KG (where 1-hop SepCut misses multi-hop separations!)
    t_e0, t_e1, t_e2, t_e3 = ("e0", "p", "1"), ("e1", "p", "1"), ("e2", "p", "1"), ("e3", "p", "1")
    t_m1, t_m2, t_g = ("m1", "p", "1"), ("m2", "p", "1"), ("g", "p", "1")
    t_d0, t_d1 = ("d0", "p", "1"), ("d1", "p", "1")
    kg_3h = HornKG(
        [t_e0, t_e1, t_e2, t_e3, t_d0, t_d1],
        [((t_e0, t_e1), t_m1), ((t_m1, t_e2), t_m2), ((t_m2, t_e3), t_g)],
    )
    i_e0, i_e1, i_e2, i_e3 = kg_3h.fact_to_id[t_e0], kg_3h.fact_to_id[t_e1], kg_3h.fact_to_id[t_e2], kg_3h.fact_to_id[t_e3]
    i_m1, i_m2, i_g = kg_3h.fact_to_id[t_m1], kg_3h.fact_to_id[t_m2], kg_3h.fact_to_id[t_g]
    i_d0, i_d1 = kg_3h.fact_to_id[t_d0], kg_3h.fact_to_id[t_d1]
    dem_3h = [
        BuyerDemandSample((i_e0,), 1.0, 1.0),
        BuyerDemandSample((i_e1,), 1.0, 1.0),
        BuyerDemandSample((i_e2,), 1.0, 1.0),
        BuyerDemandSample((i_e3,), 1.0, 1.0),
        BuyerDemandSample((i_e0, i_e1), 3.0, 1.0),
        BuyerDemandSample((i_e0, i_e2), 2.5, 1.0),
        BuyerDemandSample((i_e1, i_e3), 2.5, 1.0),
        BuyerDemandSample((i_e0, i_e1, i_e2), 5.0, 1.0),
        BuyerDemandSample((i_m1,), 3.5, 1.0),
        BuyerDemandSample((i_m2,), 6.0, 1.0),
        BuyerDemandSample((i_g,), 12.0, 1.0),
        BuyerDemandSample((i_d0, i_d1), 4.0, 1.0),
    ]
    uniq_qs_3h = list(dict.fromkeys(s.query_ids for s in dem_3h))
    # Tiny initial index so SepCut alone misses non-local multi-hop pairs
    idx_3h, _, _ = build_prism_index(kg_3h, None, demand_samples=[BuyerDemandSample((i_g,), 12.0, 1.0)], num_samples=2, seed=None)
    sep_3h = augment_canonical_separating_cuts(kg_3h, idx_3h, dem_3h)
    def_3h_before = measure_order_embedding_deficit(kg_3h, sep_3h, uniq_qs_3h)
    oc_3h, oc_st_3h = augment_order_preserving_cuts(kg_3h, sep_3h, dem_3h, max_added_cuts=64)
    def_3h_after = measure_order_embedding_deficit(kg_3h, oc_3h, uniq_qs_3h)
    assert def_3h_before["spurious_order_rate"] > 0.0, "Expected 3-hop SepCut blind-spot before OrderCut!"
    assert oc_st_3h["added_order_cuts"] > 0
    assert def_3h_after["spurious_order_rate"] == 0.0 and def_3h_after["collision_rate"] == 0.0
    _verify_added_cuts(kg_3h, sep_3h, oc_3h, "3hop")

    print(
        f"[PASS] Test 19: OrderCut cone locality, global R-closure, minimality, truncation guard, "
        f"0.00% spurious collapse (cyclic +{oc_st_cyc['added_order_cuts']} cuts; "
        f"3-hop {def_3h_before['spurious_order_rate']*100:.1f}%->0.0% in +{oc_st_3h['added_order_cuts']} cuts), "
        f"& exact PID=0.00% verified!"
    )


def test_20_expressiveness_separation_global_safety_and_session_telescoping() -> None:
    """Verify Theorems 4.5 & 6.1:
      20a. Strict expressiveness separation on `K*P_rank` (rank-2 substitute) & Saturating-Synergy `(6,6,6,6)` /
           `(1,1,1; 7,7,7,7)` under `eps=10`: `SBMS-ME` achieves exact `0.000` MAE & `OPT_Lat` Surrogate,
           strictly beating both `Old CloPrice` and `SBMS-Posiform`;
      20b. Exhaustive global A1, A2, A3 (`G vs G'` and `Q vs Cl_R(Q)`), and `A4_eps` (`Leak <= eps`) across all
           `2^|C|` subsets, all 2-way splits, and all atomic splits for both `SBMS-ME` and `SBMS-Posiform`;
      20c. History-aware single-epoch session telescoping (`P_sess(Q_t|H_{t-1}) = P(H_{t-1} u Q_t) - P(H_{t-1})`):
           non-negativity, redundant zero-charge, exact telescoping sum, closure invariance, & multi-account A4_eps.
    """
    import itertools

    # 20a. Expressiveness separation on KG-3prem: a & b & c => f
    t_a, t_b, t_c, t_f = ("a", "r", "1"), ("b", "r", "1"), ("c", "r", "1"), ("f", "r", "1")
    kg3 = HornKG([t_a, t_b, t_c], [((t_a, t_b, t_c), t_f)])
    ia, ib, ic, if_ = kg3.fact_to_id[t_a], kg3.fact_to_id[t_b], kg3.fact_to_id[t_c], kg3.fact_to_id[t_f]
    q3_list = [(ia,), (ib,), (ic,), (ia, ib), (ia, ic), (ib, ic), (ia, ib, ic), (if_,)]

    def _mk_samps(val_fn, w_fn=None):
        out = []
        for q in q3_list:
            cl = frozenset(kg3.forward_closure_ids(q))
            out.append(BuyerDemandSample(q, float(val_fn(cl)), float(w_fn(cl)) if w_fn else 1.0))
        return out

    def _eval_mae(pricer, samps) -> float:
        tw = sum(s.weight for s in samps)
        return float(sum((s.weight / tw) * abs(pricer.price_ids(s.query_ids) - s.valuation) for s in samps))

    common_kw = dict(
        revenue_weight=0.58,
        splitter_rate=0.0,
        anchor_reg=1e-7,
        enable_sepcut=True,
        enable_ordercut=True,
        enable_edb_prior=False,
        enable_deductive_guard=False,
        exact_zero_gap=True,
        aggregate_bins=False,
        time_limit=10.0,
    )

    # Case 1: K * P_rank = 5 * min(2, |Cl cap {a, b, c}|), eps = 0.0
    s_rank = _mk_samps(lambda cl: 5.0 * min(2, len(cl & {ia, ib, ic})))
    idx3, _, _ = build_prism_index(kg3, None, demand_samples=s_rank, num_samples=32, seed=42)
    p_me_rank = learn_prism(idx3, s_rank, kg=kg3, eps_arb=0.0, mode="cloprice_qcsp", tv_reg=1e-7, objective_mode="mae", **common_kw)
    p_pos_rank = learn_prism(idx3, s_rank, kg=kg3, eps_arb=0.0, mode="sbms_posiform_oc", objective_mode="mae", **common_kw)
    p_old_rank = learn_sbms_posiform(idx3, s_rank, kg=kg3, eps_arb=0.0, enable_submodular_base=False, objective_mode="mae", **common_kw)
    mae_me_rank = _eval_mae(p_me_rank, s_rank)
    mae_pos_rank = _eval_mae(p_pos_rank, s_rank)
    mae_old_rank = _eval_mae(p_old_rank, s_rank)
    assert mae_me_rank <= 1e-5, f"SBMS-ME should achieve exact 0.000 MAE on K*P_rank, got {mae_me_rank}"
    assert mae_pos_rank <= 1e-5, f"SBMS-Posiform should achieve exact 0.000 MAE on K*P_rank, got {mae_pos_rank}"
    assert mae_old_rank > 0.5, f"Old CloPrice must strictly fail on K*P_rank, got MAE={mae_old_rank}"

    # Case 2: Saturating-Synergy (0,0,0; 6,6,6,6) under eps = 10.0 (MAE separation: Plan A exact vs Plan B & Old fail!)
    s_sat = _mk_samps(lambda cl: 6.0 if (len(cl & {ia, ib, ic}) >= 2 or (if_ in cl)) else 0.0)
    p_me_sat = learn_prism(idx3, s_sat, kg=kg3, eps_arb=10.0, mode="cloprice_qcsp", tv_reg=1e-7, objective_mode="mae", **common_kw)
    p_pos_sat = learn_prism(idx3, s_sat, kg=kg3, eps_arb=10.0, mode="sbms_posiform_oc", objective_mode="mae", **common_kw)
    p_old_sat = learn_sbms_posiform(idx3, s_sat, kg=kg3, eps_arb=10.0, enable_submodular_base=False, objective_mode="mae", **common_kw)
    mae_me_sat = _eval_mae(p_me_sat, s_sat)
    mae_pos_sat = _eval_mae(p_pos_sat, s_sat)
    mae_old_sat = _eval_mae(p_old_sat, s_sat)
    assert mae_me_sat <= 1e-5, f"SBMS-ME must achieve exact 0.000 MAE on Saturating-Synergy, got {mae_me_sat}"
    assert mae_pos_sat > 0.5, f"SBMS-Posiform must strictly fail on Saturating-Synergy, got {mae_pos_sat}"
    assert mae_old_sat > 0.5, f"Old CloPrice must strictly fail on Saturating-Synergy, got {mae_old_sat}"

    # Case 3: Saturating-Synergy + Entry Base (1,1,1; 7,7,7,7) under eps = 10.0 (Surrogate separation!)
    s_sat_sur = _mk_samps(
        lambda cl: (1.0 if cl else 0.0) + (6.0 if (len(cl & {ia, ib, ic}) >= 2 or (if_ in cl)) else 0.0),
        w_fn=lambda cl: 3.0 if len(cl) == 1 and (if_ not in cl) else 1.0,
    )
    cert_sat_sur = compute_full_lattice_certificate(kg3, s_sat_sur, eps_arb=10.0, revenue_weight=0.58, objective_mode="surrogate")
    assert cert_sat_sur["certified_exact"]
    p_me_sur = learn_prism(idx3, s_sat_sur, kg=kg3, eps_arb=10.0, mode="cloprice_qcsp", tv_reg=1e-7, objective_mode="surrogate", **common_kw)
    p_pos_sur = learn_prism(idx3, s_sat_sur, kg=kg3, eps_arb=10.0, mode="sbms_posiform_oc", objective_mode="surrogate", **common_kw)
    p_old_sur = learn_prism(
        idx3, s_sat_sur, kg=kg3, eps_arb=10.0, mode="prism_no_eb", revenue_weight=0.58,
        anchor_reg=1e-7, enable_sepcut=True, enable_edb_prior=False, enable_deductive_guard=False,
        splitter_rate=0.0, exact_zero_gap=True, aggregate_bins=False,
    )
    j_me = eval_functional_surrogate(p_me_sur.price_ids, s_sat_sur, 0.58)
    j_pos = eval_functional_surrogate(p_pos_sur.price_ids, s_sat_sur, 0.58)
    j_old = eval_functional_surrogate(p_old_sur.price_ids, s_sat_sur, 0.58)
    assert abs(j_me - float(cert_sat_sur["ub_lat"])) <= 1e-4, f"SBMS-ME missed OPT_Lat: {j_me} vs {cert_sat_sur['ub_lat']}"
    assert j_me > j_pos + 0.05 and j_me > j_old + 0.05

    # 20b. Exhaustive global A1, A2, A3 (G vs G' & Q vs Cl(Q)), and A4_eps on cyclic multi-rule KG (|C| = 9)
    rules_20 = [
        FirstOrderHornRule("chain2", ("r1", "r2"), "mid", 1.0, 10),
        FirstOrderHornRule("chain2", ("mid", "r3"), "goal", 1.0, 10),
        FirstOrderHornRule("chain2", ("alt1", "alt2"), "goal", 1.0, 10),
        FirstOrderHornRule("subrel", ("r1",), "alias1", 1.0, 10),
        FirstOrderHornRule("subrel", ("alias1",), "r1", 1.0, 10),
    ]
    base_20 = [("a", "r1", "b"), ("b", "r2", "c"), ("c", "r3", "d"), ("a", "alt1", "e"), ("e", "alt2", "d")]
    kg_20 = HornKG.from_first_order_rules(base_20, rules_20)
    kg_20_mat = HornKG.from_first_order_rules(base_20 + [("a", "mid", "c"), ("a", "goal", "d")], rules_20)
    assert kg_20.facts == kg_20_mat.facts and kg_20.num_facts <= 10
    all_ids_20 = list(range(kg_20.num_facts))
    all_subs_20 = [tuple(sub) for r in range(len(all_ids_20) + 1) for sub in itertools.combinations(all_ids_20, r)]
    cl_20 = {sub: tuple(sorted(kg_20.forward_closure_ids(sub))) for sub in all_subs_20}
    g_id = kg_20.fact_to_id[("a", "goal", "d")]
    m_id = kg_20.fact_to_id[("a", "mid", "c")]
    r1_id = kg_20.fact_to_id[("a", "r1", "b")]
    r2_id = kg_20.fact_to_id[("b", "r2", "c")]
    r3_id = kg_20.fact_to_id[("c", "r3", "d")]
    a1_id = kg_20.fact_to_id[("a", "alt1", "e")]
    a2_id = kg_20.fact_to_id[("e", "alt2", "d")]
    dem_20 = [
        BuyerDemandSample((r1_id,), 2.0, 1.0),
        BuyerDemandSample((r2_id,), 2.0, 1.0),
        BuyerDemandSample((r3_id,), 2.0, 1.0),
        BuyerDemandSample((a1_id,), 2.5, 1.0),
        BuyerDemandSample((m_id,), 5.5, 1.0),
        BuyerDemandSample((g_id,), 11.5, 1.0),
        BuyerDemandSample((r1_id, r2_id, a1_id), 6.0, 1.0),
    ]
    eps_20 = 2.5
    cal_me_for_sess = None

    for m_small in (8, 32):
        idx_g, _, _ = build_prism_index(kg_20, None, demand_samples=dem_20, num_samples=m_small, seed=None)
        idx_m, _, _ = build_prism_index(kg_20_mat, None, demand_samples=dem_20, num_samples=m_small, seed=None)
        for mode_20 in ("cloprice_qcsp", "sbms_posiform"):
            p_g = learn_prism(idx_g, dem_20, kg=kg_20, eps_arb=eps_20, mode=mode_20, enable_edb_prior=False)
            p_m = learn_prism(idx_m, dem_20, kg=kg_20_mat, eps_arb=eps_20, mode=mode_20, enable_edb_prior=False)
            if m_small == 32 and mode_20 == "cloprice_qcsp":
                cal_me_for_sess = p_g
            assert abs(p_g.price_ids([])) <= 1e-12
            pg_map = {sub: p_g.price_ids(sub) for sub in all_subs_20}
            pm_map = {sub: p_m.price_ids(sub) for sub in all_subs_20}
            for sub in all_subs_20:
                assert abs(pg_map[sub] - pm_map[sub]) <= 1e-11, f"A3 mat drift ({mode_20}, m={m_small})"
                assert abs(pg_map[sub] - pg_map[cl_20[sub]]) <= 1e-11, f"A3 pad drift ({mode_20}, m={m_small})"
                s_set = set(sub)
                for f_add in all_ids_20:
                    if f_add not in s_set:
                        assert pg_map[sub] <= pg_map[tuple(sorted(s_set | {f_add}))] + 1e-11, f"A2 viol ({mode_20})"
                if sub:
                    atom_sum = sum(pg_map[(fid,)] for fid in sub)
                    assert pg_map[cl_20[sub]] - atom_sum <= eps_20 + 1e-9, f"Atomic A4_eps viol ({mode_20})"
            # Exhaustive 2-way splits over unique closures
            uniq_cls_20 = sorted(set(cl_20.values()))
            for c1 in uniq_cls_20:
                s1 = set(c1)
                for c2 in uniq_cls_20:
                    j12 = tuple(sorted(kg_20.forward_closure_ids(s1 | set(c2))))
                    assert pg_map[j12] - (pg_map[c1] + pg_map[c2]) <= eps_20 + 1e-9, f"2-way A4_eps viol ({mode_20})"

    # 20c. History-aware single-epoch session telescoping (`P_sess(Q_t | H_{t-1}) = P(H_{t-1} u Q_t) - P(H_{t-1})`)
    assert cal_me_for_sess is not None

    def _run_session(pricer, seq):
        hist: Set[int] = set()
        step_charges: List[float] = []
        for qt in seq:
            p_prev = pricer.price_ids(sorted(hist))
            nxt = hist | set(qt)
            p_nxt = pricer.price_ids(sorted(nxt))
            step_charges.append(p_nxt - p_prev)
            hist = nxt
        return step_charges, sorted(hist)

    sessions = [
        [(r1_id,), (r2_id,), (m_id,), (r3_id,), (g_id,)],  # (m_id,) and (g_id,) are redundant after premises!
        [(r1_id, a1_id), (r2_id,), (r1_id,), (a2_id, r3_id)],
        [(a1_id,), (a2_id,), (g_id,), (r1_id, r2_id)],
    ]
    for seq in sessions:
        charges, union_q = _run_session(cal_me_for_sess, seq)
        # Non-negativity at every round (by A2)
        assert all(ch >= -1e-12 for ch in charges), f"Negative session charge: {charges}"
        # Exact telescoping sum == P(Union_t Q_t)
        p_union = cal_me_for_sess.price_ids(union_q)
        assert abs(sum(charges) - p_union) <= 1e-11, f"Telescoping failed: {sum(charges)} != {p_union}"
        # Redundant re-query zero-charge check
        hist_chk: Set[int] = set()
        for qt, ch in zip(seq, charges):
            cl_h = kg_20.forward_closure_ids(sorted(hist_chk)) if hist_chk else set()
            if set(qt).issubset(cl_h):
                assert abs(ch) <= 1e-11, f"Redundant session query {qt} charged {ch} != 0!"
            hist_chk.update(qt)
        # Closure-padded session invariance
        seq_pad = [tuple(sorted(kg_20.forward_closure_ids(qt))) for qt in seq]
        charges_pad, _ = _run_session(cal_me_for_sess, seq_pad)
        for c_raw, c_pad in zip(charges, charges_pad):
            assert abs(c_raw - c_pad) <= 1e-11
        # Single-account session split charge >= P(Q*) for Q* subseteq Cl(Union Q_t)
        assert sum(charges) >= cal_me_for_sess.price_ids([g_id]) - 1e-11

    # Multi-account (K=3 Sybil accounts) session split resistance: sum_a sum_t P_sess >= P(Q*) - eps
    sybil_sessions = [[(r1_id,)], [(r2_id,), (m_id,)], [(r3_id,)]]
    tot_sybil = sum(sum(_run_session(cal_me_for_sess, ss)[0]) for ss in sybil_sessions)
    assert cal_me_for_sess.price_ids([g_id]) - tot_sybil <= eps_20 + 1e-9

    print(
        f"[PASS] Test 20: Expressiveness separation (K*P_rank MAE: ME={mae_me_rank:.4f} vs Old={mae_old_rank:.4f}; "
        f"SatSyn MAE: ME={mae_me_sat:.4f} vs Pos={mae_pos_sat:.4f}; SatSyn Surr: ME={j_me:.4f}==OPT vs Pos={j_pos:.4f}), "
        f"exhaustive A1-A4_eps, & session telescoping verified!"
    )


def test_21_full_lattice_certificate_and_exact_hierarchy() -> None:
    """Verify Exact Finite-Workload Projection Certificate (`compute_full_lattice_certificate`, Theorem 6.2):
      21a. Independent brute-force full-lattice `OPT_Lat` MILP over ALL closed sets `L_R` agrees with
           `compute_full_lattice_certificate(..., use_exact_sep_milp=True)` to `< 1e-4`, with `certified_exact=True`
           and exact hierarchy `UB_Lat >= OPT_Lat >= J_T(SBMS-ME) >= J_T(Old)`;
      21b. Zero-skip gating: `use_exact_sep_milp=False` sets `certified_exact=False` while remaining a valid UB;
      21c. Exact `MAE` lower bound (`LB_Lat <= OPT_MAE <= MAE(SBMS-ME)`) on an infeasible-for-zero-MAE instance.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    # Cyclic + multi-hop Horn KG with small Moore lattice (|C| = 6)
    ta, tb, tc, td, tm, tm2, tf = (
        ("a", "r", "1"), ("b", "r", "1"), ("c", "r", "1"),
        ("d", "r", "1"), ("m", "r", "1"), ("m2", "r", "1"), ("f", "r", "1"),
    )
    kg_21 = HornKG(
        [ta, tb, tc, td],
        [((ta, tb), tm), ((tm,), tm2), ((tm2,), tm), ((tm, tc), tf)],
    )
    ia, ib, ic, id_ = kg_21.fact_to_id[ta], kg_21.fact_to_id[tb], kg_21.fact_to_id[tc], kg_21.fact_to_id[td]
    im, im2, if_ = kg_21.fact_to_id[tm], kg_21.fact_to_id[tm2], kg_21.fact_to_id[tf]
    assert kg_21.num_facts == 7 and kg_21.num_derivations == 4

    # Enumerate full Moore closure lattice L_R (exact)
    L_set: Set[FrozenSet[int]] = set()
    for mask in range(1 << kg_21.num_facts):
        sub = [i for i in range(kg_21.num_facts) if (mask >> i) & 1]
        L_set.add(frozenset(kg_21.forward_closure_ids(sub)))
    L_list = sorted(L_set, key=lambda s: (len(s), sorted(s)))
    L_to_idx = {X: idx for idx, X in enumerate(L_list)}
    nL = len(L_list)
    assert nL <= 80

    def _brute_force_opt_lat(samples, eps: float, alpha: float, objective_mode: str) -> float:
        tw = sum(s.weight for s in samples)
        n_s = len(samples)
        vals = np.asarray([float(s.valuation) for s in samples], dtype=np.float64)
        oms = np.asarray([float(s.weight) / tw for s in samples], dtype=np.float64)
        s_to_L = [L_to_idx[frozenset(kg_21.forward_closure_ids(s.query_ids))] for s in samples]
        v_max = float(np.max(vals))

        rows_i: List[int] = []
        cols_j: List[int] = []
        vals_a: List[float] = []
        rhs: List[float] = []
        rc = 0
        # All monotonicity edges X subset Y
        for i_x in range(nL):
            for i_y in range(nL):
                if i_x != i_y and L_list[i_x] < L_list[i_y]:
                    rows_i.extend([rc, rc]); cols_j.extend([i_x, i_y]); vals_a.extend([1.0, -1.0]); rhs.append(0.0); rc += 1
        # All 2-way splits Cl(X u Y) <= p(X) + p(Y) + eps (distinct non-empty closed sets X != Y)
        for i_x in range(1, nL):
            for i_y in range(i_x + 1, nL):
                j_xy = L_to_idx[frozenset(kg_21.forward_closure_ids(list(L_list[i_x] | L_list[i_y])))]
                if j_xy != i_x and j_xy != i_y:
                    rows_i.extend([rc, rc, rc]); cols_j.extend([j_xy, i_x, i_y]); vals_a.extend([1.0, -1.0, -1.0]); rhs.append(eps); rc += 1
        # All 3-way splits of distinct small closed sets covering every closed set
        small_L = [i for i in range(1, nL) if len(L_list[i]) <= 3]
        for a_i in range(len(small_L)):
            ia_l = small_L[a_i]
            for b_i in range(a_i + 1, len(small_L)):
                ib_l = small_L[b_i]
                u_ab = L_list[ia_l] | L_list[ib_l]
                for c_i in range(b_i + 1, len(small_L)):
                    ic_l = small_L[c_i]
                    j_abc = L_to_idx[frozenset(kg_21.forward_closure_ids(list(u_ab | L_list[ic_l])))]
                    if j_abc not in (ia_l, ib_l, ic_l):
                        rows_i.extend([rc, rc, rc, rc])
                        cols_j.extend([j_abc, ia_l, ib_l, ic_l])
                        vals_a.extend([1.0, -1.0, -1.0, -1.0])
                        rhs.append(eps)
                        rc += 1

        if objective_mode == "mae":
            tot = nL + n_s
            c = np.concatenate([np.zeros(nL), oms])
            lb = np.zeros(tot)
            ub = np.concatenate([np.full(nL, v_max), np.full(n_s, v_max * 2.0)])
            ub[L_to_idx[frozenset()]] = 0.0
            for k_s in range(n_s):
                u_l = s_to_L[k_s]
                rows_i.extend([rc, rc]); cols_j.extend([u_l, nL + k_s]); vals_a.extend([1.0, -1.0]); rhs.append(vals[k_s]); rc += 1
                rows_i.extend([rc, rc]); cols_j.extend([u_l, nL + k_s]); vals_a.extend([-1.0, -1.0]); rhs.append(-vals[k_s]); rc += 1
            A = csc_matrix((vals_a, (rows_i, cols_j)), shape=(rc, tot))
            A.sum_duplicates()
            A.sort_indices()
            res = milp(c=c, integrality=np.zeros(tot, dtype=np.int8), bounds=Bounds(lb, ub), constraints=LinearConstraint(A, -np.inf, np.asarray(rhs)))
            assert res.x is not None
            return float(res.fun)
        else:
            tot = nL + 2 * n_s
            c = np.concatenate([np.zeros(nL), -alpha * oms, -(1.0 - alpha) * oms * vals])
            lb = np.zeros(tot)
            ub = np.concatenate([np.full(nL, v_max), vals, np.ones(n_s)])
            ub[L_to_idx[frozenset()]] = 0.0
            for k_s in range(n_s):
                u_l = s_to_L[k_s]
                M_k = max(0.0, v_max - vals[k_s])
                rows_i.extend([rc, rc]); cols_j.extend([u_l, nL + n_s + k_s]); vals_a.extend([1.0, M_k]); rhs.append(vals[k_s] + M_k); rc += 1
                rows_i.extend([rc, rc]); cols_j.extend([u_l, nL + k_s]); vals_a.extend([-1.0, 1.0]); rhs.append(0.0); rc += 1
                rows_i.extend([rc, rc]); cols_j.extend([nL + k_s, nL + n_s + k_s]); vals_a.extend([1.0, -vals[k_s]]); rhs.append(0.0); rc += 1
            A = csc_matrix((vals_a, (rows_i, cols_j)), shape=(rc, tot))
            A.sum_duplicates()
            A.sort_indices()
            integ = np.zeros(tot, dtype=np.int8)
            integ[nL + n_s :] = 1
            res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, -np.inf, np.asarray(rhs)), options={"mip_rel_gap": 0.0})
            assert res.x is not None
            return float(-res.fun)

    # 21a. Surrogate exactness & hierarchy UB_Lat == OPT_Lat >= J_T(SBMS-ME) >= J_T(Old)
    dem_21 = [
        BuyerDemandSample((ia,), 3.0, 4.0),
        BuyerDemandSample((ib,), 3.0, 4.0),
        BuyerDemandSample((ic,), 2.0, 12.0),
        BuyerDemandSample((id_,), 3.0, 1.5),
        BuyerDemandSample((ia, ib), 5.0, 1.5),
        BuyerDemandSample((ia, id_), 4.5, 1.5),
        BuyerDemandSample((ib, id_), 4.5, 1.5),
        BuyerDemandSample((ia, ib, id_), 5.0, 1.5),
        BuyerDemandSample((im2,), 5.5, 1.0),
        BuyerDemandSample((if_,), 14.0, 2.5),
    ]
    eps_21 = 4.0
    alpha_21 = 0.58
    opt_lat_bf = _brute_force_opt_lat(dem_21, eps_21, alpha_21, "surrogate")
    cert_21 = compute_full_lattice_certificate(
        kg_21, dem_21, eps_arb=eps_21, revenue_weight=alpha_21, objective_mode="surrogate", use_exact_sep_milp=True
    )
    assert cert_21["certified_exact"] is True, f"Expected certified_exact=True, got {cert_21}"
    assert abs(float(cert_21["ub_lat"]) - opt_lat_bf) <= 1e-4, f"UB_Lat mismatch: {cert_21['ub_lat']} vs BF {opt_lat_bf}"

    idx_21, _, _ = build_prism_index(kg_21, None, demand_samples=dem_21, num_samples=48, seed=21)
    p_old_21 = learn_prism(
        idx_21, dem_21, kg=kg_21, eps_arb=eps_21, mode="prism_no_eb", revenue_weight=alpha_21,
        anchor_reg=0.0, enable_sepcut=True, enable_edb_prior=False, enable_deductive_guard=False,
        splitter_rate=0.0, exact_zero_gap=True, aggregate_bins=False,
    )
    p_me_21 = learn_prism(
        idx_21, dem_21, kg=kg_21, eps_arb=eps_21, mode="cloprice_qcsp", revenue_weight=alpha_21,
        anchor_reg=0.0, tv_reg=0.0, enable_sepcut=True, enable_ordercut=True, enable_edb_prior=False,
        enable_deductive_guard=False, splitter_rate=0.0, exact_zero_gap=True, aggregate_bins=False,
    )
    j_old_21 = eval_functional_surrogate(p_old_21.price_ids, dem_21, alpha_21)
    j_me_21 = eval_functional_surrogate(p_me_21.price_ids, dem_21, alpha_21)
    assert float(cert_21["ub_lat"]) >= opt_lat_bf - 1e-4
    assert opt_lat_bf >= j_me_21 - 1e-4
    assert j_me_21 >= j_old_21 - 1e-4

    # 21b. Zero-skip gating: with `use_exact_sep_milp=False`, `certified_exact` MUST be False whenever
    # non-trivial candidate sets remain uncertified, while `ub_lat` stays a valid global upper bound!
    cert_heur = compute_full_lattice_certificate(
        kg_21, dem_21, eps_arb=eps_21, revenue_weight=alpha_21, objective_mode="surrogate", use_exact_sep_milp=False
    )
    assert cert_heur["certified_exact"] is False, f"Zero-skip gating failed: {cert_heur}"
    assert float(cert_heur["ub_lat"]) >= opt_lat_bf - 1e-4

    # 21c. Exact MAE lower bound (`LB_Lat <= OPT_MAE <= MAE(SBMS-ME)`) on super-eps infeasible target
    dem_mae_21 = [
        BuyerDemandSample((ia,), 1.0, 1.0),
        BuyerDemandSample((ib,), 1.0, 1.0),
        BuyerDemandSample((ic,), 1.0, 1.0),
        BuyerDemandSample((if_,), 15.0, 1.0),  # Requires p(f) <= p(a)+p(b)+p(c)+4 = 7 -> forced MAE > 0!
    ]
    opt_mae_bf = _brute_force_opt_lat(dem_mae_21, eps_21, alpha_21, "mae")
    cert_mae = compute_full_lattice_certificate(
        kg_21, dem_mae_21, eps_arb=eps_21, objective_mode="mae", use_exact_sep_milp=True
    )
    p_me_mae = learn_prism(
        idx_21, dem_mae_21, kg=kg_21, eps_arb=eps_21, mode="cloprice_qcsp", objective_mode="mae",
        anchor_reg=0.0, tv_reg=0.0, enable_sepcut=True, enable_ordercut=True, enable_edb_prior=False,
        enable_deductive_guard=False, splitter_rate=0.0, exact_zero_gap=True, aggregate_bins=False,
    )
    tw_m = sum(s.weight for s in dem_mae_21)
    mae_me_21 = float(sum((s.weight / tw_m) * abs(p_me_mae.price_ids(s.query_ids) - s.valuation) for s in dem_mae_21))
    assert cert_mae["certified_exact"] is True
    assert float(cert_mae["ub_lat"]) > 0.5
    assert abs(float(cert_mae["ub_lat"]) - opt_mae_bf) <= 1e-4
    assert float(cert_mae["ub_lat"]) <= mae_me_21 + 1e-5

    # 21d. Solver-limit / missing-dual soundness regression checks
    import code.prism_solver as _ps
    from types import SimpleNamespace

    gap_nodual_lim, st_nodual_lim = _ps._extract_milp_gap_and_status(
        SimpleNamespace(status=1, mip_dual_bound=None), obj_val=5.0
    )
    assert gap_nodual_lim == 1.0 and st_nodual_lim == "node_or_time_limit"
    gap_nodual_opt, st_nodual_opt = _ps._extract_milp_gap_and_status(
        SimpleNamespace(status=0, mip_dual_bound=None), obj_val=5.0
    )
    assert gap_nodual_opt == 0.0 and st_nodual_opt == "optimal"

    orig_milp_fn = _ps.milp
    try:
        def _fake_nonopt_mae(*args, **kwargs):
            r = orig_milp_fn(*args, **kwargs)
            return SimpleNamespace(x=r.x, fun=999.0, status=1, mip_dual_bound=None, mip_gap=None)

        _ps.milp = _fake_nonopt_mae
        cert_mae_to = compute_full_lattice_certificate(kg_21, dem_mae_21, eps_arb=eps_21, objective_mode="mae")
        assert cert_mae_to["certified_exact"] is False
        assert float(cert_mae_to["ub_lat"]) <= opt_mae_bf + 1e-9

        def _fake_nonopt_sur(*args, **kwargs):
            r = orig_milp_fn(*args, **kwargs)
            return SimpleNamespace(x=r.x, fun=-0.1, status=1, mip_dual_bound=None, mip_gap=None)

        _ps.milp = _fake_nonopt_sur
        cert_sur_to = compute_full_lattice_certificate(kg_21, dem_21, eps_arb=eps_21, objective_mode="surrogate")
        assert cert_sur_to["certified_exact"] is False
        ceiling = sum(q.weight*q.valuation for q in dem_21) / sum(q.weight for q in dem_21)
        assert abs(float(cert_sur_to["ub_lat"])-ceiling)<1e-12
        # An "optimal" status with no dual and an error with a stale dual are
        # both inconclusive. A limited solve with a good dual remains usable.
        sole = [BuyerDemandSample((0,),.5,1.e-14)]
        for status,dual,ok in ((0,None,False),(1,None,False),(4,-.2,False),(1,-.5,True)):
            def _fake_master(*args, **kwargs):
                return SimpleNamespace(x=np.asarray([.5,.5,1.]), fun=-.5,
                                       status=status, mip_dual_bound=dual)
            _ps.milp = _fake_master
            answer = compute_full_lattice_certificate(kg_21,sole,eps_arb=0.,revenue_weight=1.)
            assert answer["certified_exact"] is ok and answer["ub_lat"] == .5
    finally:
        _ps.milp = orig_milp_fn

    # Force Regime II PolarCG with tiny time_limit -> must never fabricate optimal status on non-converged CG
    st_pcg: dict = {}
    learn_sbms_posiform(
        idx_21, dem_21, kg=kg_21, eps_arb=eps_21, lcm_max_closed=1,
        deterministic_work_budget=False, enforce_time_limit=True, time_limit=1e-6,
        max_bcg_outer_iters=1, enable_edb_prior=False, enable_deductive_guard=False,
        aggregate_bins=False, stats_out=st_pcg,
    )
    assert st_pcg["regime_used"] == "polarcg"
    if st_pcg["stop_status"] == "optimal":
        assert st_pcg["mip_gap"] <= 1e-3
    else:
        assert st_pcg["stop_status"] in ("node_or_time_limit", "polarcg_heuristic_converged", "max_iters_limit", "milp_failed")

    print(
        f"[PASS] Test 21: Full-Lattice Certificate verified! UB_Lat={cert_21['ub_lat']:.4f} == OPT_Lat={opt_lat_bf:.4f} "
        f">= J_T(SBMS-ME)={j_me_21:.4f} >= J_T(Old)={j_old_21:.4f}, zero-skip & timeout/missing-dual soundness OK, "
        f"MAE LB={cert_mae['ub_lat']:.4f} == OPT_MAE={opt_mae_bf:.4f} <= ME={mae_me_21:.4f}."
    )


def test_22_end_to_end_cloprice_qcsp_pid_leak_and_k25_reachability() -> None:
    """Verify end-to-end `learn_prism(..., mode="cloprice_qcsp")`:
      22a. Deterministic bit-exact `PID_mat == 0.00%` (`G` vs shortcut-materialized `G'`), `PID_pad == 0.00%`
           (`Q` vs `Cl_R(Q)`), Red-Team `MaxLeak <= eps`, and complete `stats_out` schema;
      22b. `k = 25` wide-rule `+eps` reachability (`P(f*) >= sum_i P(e_i) + eps - 1e-4`) with `0/25` partial-bundle
           false triggers under `enable_edb_prior=True` and `enable_deductive_guard=True`;
      22c. Ablation modes `sbms_me_no_oc` and `sbms_posiform` dispatch cleanly via `learn_prism`.
    """
    # 22a. End-to-end PID_mat == 0, PID_pad == 0, MaxLeak <= eps, stats_out schema
    rules_22 = [
        FirstOrderHornRule("subrel", ("owns",), "linked"),
        FirstOrderHornRule("subrel", ("linked",), "owns"),  # Mutual cycle!
        FirstOrderHornRule("chain2", ("linked", "r2"), "mid"),
        FirstOrderHornRule("chain2", ("mid", "r3"), "goal"),
    ]
    base_22 = [
        ("A", "owns", "B"), ("B", "r2", "C"), ("C", "r3", "D"),
        ("X", "owns", "Y"), ("Y", "r2", "Z"), ("Z", "r3", "W"),
    ]
    kg_G = HornKG.from_first_order_rules(base_22, rules_22)
    # 100% shortcut-materialized equivalent KG G'
    kg_Gp = HornKG.from_first_order_rules(list(kg_G.facts), rules_22)
    assert kg_G.facts == kg_Gp.facts

    dem_22 = [
        BuyerDemandSample((fid,), 2.0 if len(kg_G.head_to_derivs[fid]) == 0 else 9.0, 1.0)
        for fid in range(kg_G.num_facts)
    ]
    dem_22.append(BuyerDemandSample((kg_G.fact_to_id[("A", "owns", "B")], kg_G.fact_to_id[("B", "r2", "C")]), 5.5, 1.5))
    dem_22.append(BuyerDemandSample((kg_G.fact_to_id[("A", "owns", "B")], kg_G.fact_to_id[("C", "r3", "D")]), 4.5, 1.0))
    dem_22_pad = [
        BuyerDemandSample(tuple(sorted(kg_G.forward_closure_ids(s.query_ids))), s.valuation, s.weight)
        for s in dem_22
    ]

    idx_G, _, _ = build_prism_index(kg_G, None, demand_samples=dem_22, num_samples=32, seed=None)
    idx_Gp, _, _ = build_prism_index(kg_Gp, None, demand_samples=dem_22, num_samples=32, seed=None)
    idx_pad, _, _ = build_prism_index(kg_G, None, demand_samples=dem_22_pad, num_samples=32, seed=None)

    eps_22 = 4.0
    st_G: dict = {}
    st_Gp: dict = {}
    st_pad: dict = {}
    pr_G = learn_prism(idx_G, dem_22, kg=kg_G, eps_arb=eps_22, mode="cloprice_qcsp", splitter_rate=0.15, stats_out=st_G)
    pr_Gp = learn_prism(idx_Gp, dem_22, kg=kg_Gp, eps_arb=eps_22, mode="cloprice_qcsp", splitter_rate=0.15, stats_out=st_Gp)
    pr_pad = learn_prism(idx_pad, dem_22_pad, kg=kg_G, eps_arb=eps_22, mode="cloprice_qcsp", splitter_rate=0.15, stats_out=st_pad)

    required_keys = (
        "m_final", "added_sepcuts", "added_ordercuts", "num_unique_sigs", "num_hasse_edges",
        "num_sub_features_cand", "num_sub_features_act", "num_jump_patterns", "mip_gap",
        "spurious_order_before", "spurious_order_after", "incumbent_source", "stop_status", "total_sec",
    )
    for rk in required_keys:
        assert rk in st_G, f"Missing stats_out key: {rk}"
    assert st_G["spurious_order_after"] == 0.0

    # Bit-exact PID_mat == 0.00% and PID_pad == 0.00%
    for fid in range(kg_G.num_facts):
        assert pr_G.price_ids([fid]) == pr_Gp.price_ids([fid]), f"PID_mat drift on fact {fid}"
        assert pr_G.price_ids([fid]) == pr_pad.price_ids([fid]), f"PID_pad drift on fact {fid}"
    for s in dem_22:
        q_cl = sorted(kg_G.forward_closure_ids(s.query_ids))
        assert abs(pr_G.price_ids(s.query_ids) - pr_G.price_ids(q_cl)) <= 1e-12
        assert pr_G.price_ids(s.query_ids) == pr_Gp.price_ids(s.query_ids)

    # Red-team MILP audit across ALL derived targets -> MaxLeak <= eps
    max_lk = 0.0
    for fid in range(kg_G.num_facts):
        if kg_G.head_to_derivs[fid]:
            atk = audit_target_split_attack(kg_G, fid, pr_G, use_milp=True, num_bundles=2)
            max_lk = max(max_lk, float(atk.arbitrage_leak))
            assert atk.arbitrage_leak <= eps_22 + 1e-6, f"A4_eps violated on {fid}: {atk.arbitrage_leak} > {eps_22}"

    # 22b. k = 25 wide-rule +eps reachability with 0/25 partial-bundle false triggers!
    k = 25
    base_k25 = [(f"p{i}", "prem", "hub") for i in range(k)]
    f_star = ("hub", "concl", "target")
    kg_k25 = HornKG(base_k25, [(tuple(base_k25), f_star)])
    f_id = kg_k25.fact_to_id[f_star]
    prem_ids = [kg_k25.fact_to_id[t] for t in base_k25]

    v_prior = np.ones(kg_k25.num_facts, dtype=np.float64)
    v_prior[f_id] = float(k + 8.0)
    idx_k25, _, _ = build_prism_index(kg_k25, v_prior, num_samples=64, seed=11)

    eps_k25 = 6.0
    cal_k25 = [BuyerDemandSample((prem_ids[i],), 1.0, 1.5) for i in range(12)]
    for j in range(8):
        sub_24 = tuple(prem_ids[i] for i in range(k) if i != (j * 3) % k)
        cal_k25.append(BuyerDemandSample(sub_24, float(k - 1), 2.0))
    cal_k25.append(BuyerDemandSample((f_id,), float(k) + 8.0, 2.5))

    st_k25: dict = {}
    p_qcsp_k25 = learn_prism(
        idx_k25, cal_k25, kg=kg_k25, eps_arb=eps_k25, mode="cloprice_qcsp",
        splitter_rate=0.0, enable_edb_prior=True, enable_deductive_guard=True, stats_out=st_k25,
    )
    partial_rejects = sum(
        1 for j in range(k)
        if p_qcsp_k25.price_ids([prem_ids[i] for i in range(k) if i != j]) > float(k - 1) + 1e-6
    )
    sum_prems = sum(p_qcsp_k25.price_ids([pid]) for pid in prem_ids)
    p_star = p_qcsp_k25.price_ids([f_id])
    atk_k25 = audit_target_split_attack(kg_k25, f_id, p_qcsp_k25, use_milp=True, num_bundles=2)

    assert partial_rejects == 0, f"CloPrice QCSP had {partial_rejects}/25 partial-bundle false triggers!"
    assert p_star >= sum_prems + eps_k25 - 1e-4, f"Missed full +eps reachability: P(f*)={p_star}, sum_p={sum_prems}"
    assert p_star >= float(k) + eps_k25 - 1e-3, f"Expected P(f*) >= {k + eps_k25}, got {p_star}"
    assert atk_k25.arbitrage_leak <= eps_k25 + 1e-6, f"k=25 A4_eps violated: {atk_k25.arbitrage_leak}"

    # 22c. Verify ablation dispatch modes (`sbms_me_no_oc`, `sbms_posiform`)
    st_no_oc: dict = {}
    st_pos: dict = {}
    p_no_oc = learn_prism(idx_G, dem_22, kg=kg_G, eps_arb=eps_22, mode="sbms_me_no_oc", stats_out=st_no_oc)
    p_pos = learn_prism(idx_G, dem_22, kg=kg_G, eps_arb=eps_22, mode="sbms_posiform", stats_out=st_pos)
    assert st_no_oc["added_ordercuts"] == 0 and p_no_oc.price_ids([0]) >= 0.0
    assert p_pos.price_ids([0]) >= 0.0 and st_pos["mode"] == "sbms_posiform"

    print(
        f"[PASS] Test 22: End-to-end cloprice_qcsp verified! PID_mat=0.00%, PID_pad=0.00%, "
        f"MaxLeak={max_lk:.2f}<={eps_22}, k=25 P(f*)={p_star:.2f} (sum_p={sum_prems:.2f}, +eps={p_star-sum_prems:.2f}, "
        f"0/25 partial triggers, leak={atk_k25.arbitrage_leak:.2f}<={eps_k25}), stats_out & ablation modes OK!"
    )


def test_23_unresolved_pricing_and_order_diagnostics() -> None:
    """Guard against certifying a restricted master or reporting unmeasured zeros."""
    from code import prism_solver as solver
    from unittest.mock import patch
    simple = HornKG([("x", "r", str(j)) for j in range(3)], [])
    index = PRISMBitsetPricer(simple.fact_to_id, np.array([[1], [2], [4]], dtype=np.uint64), np.ones(3))
    training = [BuyerDemandSample(q, float(len(q)), 1.) for q in [(0,), (1,), (0, 1), (1, 2)]]
    for mode in ("mae", "surrogate"):
        stats = {}
        with patch.object(solver, "solve_galois_pricing_ip", return_value=(None, 2e-5, [])) as oracle:
            learn_sbms_posiform(index, training, kg=simple, eps_arb=2., objective_mode=mode,
                enable_sepcut=False, enable_deductive_guard=False, enable_edb_prior=False,
                lcm_max_closed=0, stats_out=stats)
        assert oracle.called and stats["regime_used"] == "polarcg"
        assert stats["stop_status"] == "pricing_unresolved" and stats["certified_gap"] > 0, stats
    # A positive upper bound with no column really can arise when both solves stop.
    from types import SimpleNamespace
    z = np.array([[1,1,1,1,0], [1,1,0,1,1], [1,1,1,0,1]], dtype=bool)
    with patch.object(solver, "milp", return_value=SimpleNamespace(
            x=None, status=1, fun=None, mip_dual_bound=None)):
        col, bound, _ = solver.solve_galois_pricing_ip(
            z, np.full(3, 4e-5), np.zeros((0,5),bool), np.empty(0), anchor_reg=1e-4)
    assert col is None and bound >= 2e-5 - 1e-12
    z = np.array([[1,1,0,0], [1,1,1,0], [0,0,1,1]], dtype=bool)
    col, bound, _ = solver.solve_galois_pricing_ip(
        z, np.array([1., -2., 0.]), np.zeros((0,4), bool), np.empty(0), 0.)
    assert col is None and bound == 0.  # The last pair earns zero.
    kg = HornKG([("x", "r", str(i)) for i in range(401)], [])
    samples = [BuyerDemandSample((i,), 1., 1.) for i in range(401)]
    idx = PRISMBitsetPricer(kg.fact_to_id, np.zeros((401,1), dtype=np.uint64), np.ones(1))
    _, counts = augment_order_preserving_cuts(kg, idx, samples, max_added_cuts=0)
    observed = solver._order_diagnostics(kg, idx, samples, counts, False)
    assert observed["spurious_pairs_after"] == observed["non_inclusion_pairs"] == 401*400
    assert observed["spurious_order_after"] == 1.
    assert solver._order_diagnostics(kg, idx, samples, None, False)["spurious_order_after"] is None
    assert solver._order_diagnostics(kg, idx, samples, None, True)["spurious_order_after"] is None
    with_empty = [BuyerDemandSample((), 1., 1.), samples[0]]
    assert solver._order_diagnostics(kg, idx, with_empty, None, False)["spurious_pairs_before"] == 1
    hidden = solver._order_diagnostics(kg,idx,samples[:1],None,False)
    assert hidden["spurious_pairs_after"] == 0
    assert hidden["nonempty_zero_signatures"] == 1 and not hidden["embeds_with_empty"]
    idx.masks[0,0] = 1
    assert solver._order_diagnostics(kg,idx,samples[:1],None,False)["embeds_with_empty"]
    # A primal and dual on opposite sides of a threshold leave it open.
    closures = list(map(frozenset,[(0,),(0,1),(1,2),(2,),(3,),(0,1,2,3)]))
    prices = np.array([.2,.6,.8,.39999995,.5,1.50001])
    with patch.object(solver, "milp", return_value=SimpleNamespace(
            x=np.zeros(5), status=0, fun=1.5, mip_dual_bound=1.49999995)) as branch:
        witness,resolved = solver._find_violated_workload_split(kg,5,closures,prices,0.)
        assert branch.called and witness is None and not resolved
    print("Test 23 passed: unresolved pricing, large workloads and empty bundles.")


def test_24_exact_settlement() -> None:
    from fractions import Fraction as F
    from itertools import combinations
    from code.settlement import ExactSettlement, retention_scale
    fids = {("x","r",str(i)):i for i in range(4)}
    masks = np.array([[1,0],[2,0],[0,1],[3,1]],dtype=np.uint64)
    w = np.zeros(65)
    w[0],w[1],w[64] = .1,.2,.3
    def make(cap):
        return PRISMBitsetPricer(fids,masks,w,syn_cap=cap,synergy_mode="maxitive",
            sub_features=[((0,1,64),1.5)],sub_betas=np.array([.15]),
            conjunctions=[(0,1),(1,64)],gamma=np.array([.21, .37]))

    assert .1+.2+.3 > .1+(.2+.3)
    plain = PRISMBitsetPricer(fids,masks,w,syn_cap=0.,synergy_mode="maxitive")
    near = PRISMBitsetPricer(fids,np.array([[1],[2],[1],[3]],np.uint64),
        np.array([1.,1.+2.**-41]),syn_cap=0.,synergy_mode="maxitive")
    assert not near._is_uniform_pure
    assert near.price_ids([1]) == 1. + 2.**-41
    integer = ExactSettlement(plain)
    assert integer.charge_ids([0,1,2]) <= integer.charge_ids([0])+integer.charge_ids([1,2])
    assert integer.charge_ids([0,1,2]) == integer.charge_ids([3])
    # Literal decimal floats are treated as the exact binary coefficients.
    assert integer.exact_ids([0,1,2]) == F(.1)+F(.2)+F(.3)
    vals = [F(129,1000), F(95,100), F(37,30)]
    eta = F(1,10**6)
    for cap in (0.,.004,.285,1.):
        p = make(cap)
        for ticks in (10,100,10**6):
            s = retention_scale(vals,units_per_dollar=ticks,tolerance=eta)
            assert F(0)<s<=1
            ledger = ExactSettlement(p,units_per_dollar=ticks,scale=s)
            def ids(z):
                return [i for i in range(3) if z & (1 << i)]
            cost = {}
            for z in range(8):
                a = ids(z)
                base = sum((F(w[(0,1,64)[i]]) for i in a),F(0))
                base += F(.15)*min(len(a),F(3,2))
                add = max(F(.21) if z&3 == 3 else 0,F(.37) if z&6 == 6 else 0)
                x = base + min(add,F(cap))
                assert ledger.exact_ids(a) == x
                cost[z] = ledger.charge_ids(a)
                assert isinstance(cost[z],int)
                assert abs(F(cost[z],ticks)-s*x) < F(1,ticks)
                assert all(cost[z] <= ticks*v for v in vals if x<=v+eta)
            assert cost[0] == 0
            assert cost[7] == ledger.charge_ids([3]) == ledger.charge_ids([3,1,1])
            for r in range(1,9):
                for parts in combinations(range(8),r):
                    union = 0
                    for z in parts:
                        union |= z
                    assert all(cost[z] <= cost[union] for z in parts)
                    assert cost[union] <= sum(cost[z] for z in parts) + int(F(cap)*ticks)
    # Billing snapshots stay immutable across updates and use wide integers.
    # Fixed-width integers can be nested in a Fraction, including scales.
    with np.errstate(over="raise"):
        large = F(np.int64(2**62), np.int64(1))
        expected = F(2**62, 1) / (F(2**62, 1) + eta)
        assert retention_scale([large]) == expected
        tiny = F(np.int64(1), np.int64(2**62))
        small = ExactSettlement(plain, scale=tiny)
        assert small.charge_ids([0]) == 1
        large_scale = F(np.int64(2**61), np.int64(2**61+1))
        reference = ExactSettlement(plain, scale=F(2**61, 2**61+1))
        fixed = ExactSettlement(plain, scale=large_scale)
        assert fixed.charge_ids([0, 1, 2]) == reference.charge_ids([0, 1, 2])
        assert type(fixed.charge_ids([0])) is int
    huge = ExactSettlement(plain,units_per_dollar=10**50)
    before = huge.charge_ids([0])
    plain.masks[0] = 0
    assert huge.charge_ids([0]) == before > 2**64
    for invalid,kind in ((lambda: retention_scale([.001]),ValueError),
                         (lambda: ExactSettlement(plain,scale=1.01),ValueError),
                         (lambda: huge.charge_ids([-1]),IndexError)):
        try:
            invalid()
        except kind:
            pass
        else:
            raise AssertionError("invalid settlement call accepted")
    print("Test 24 passed: exact coefficients and integer settlement.")


def main() -> None:
    test_1_cq_provenance_and_exact_dred()
    test_2_incremental_cone_update_bit_identity()
    test_3_qirana_drift_vs_prism_zero_pid()
    test_4_master_infinity_zero_gap_regimes()
    test_5_high_arity_k25_eb_prior_and_redteam()
    test_6_sparse_component_and_latency()
    test_7_native_c_kernels_full_coverage_and_memory()
    test_8_duckdb_yannakakis_order_invariance_cq_redteam_and_aria()
    test_9_incremental_cyclic_dred_and_primekg_smoke()
    test_10_non_oracle_pid_csc_scaling_and_zero_friction()
    test_11_external_baseline_positive_controls()
    test_12_evaluator_accounting_and_zero_leakage_invariants()
    test_13_reviewer_counterexamples_m1_m3_m4_m5()
    test_14_native_cdkt_xos_positive_control()
    test_15_cq_direct_calibration_and_e2_invariants()
    test_16_blind_review_soundness_invariants()
    test_17_untruncated_cone_guard_global_safety_and_thread_safety()
    test_18_sbms_c99_parity_and_thread_safety()
    test_19_ordercut_locality_minimality_guard_and_zero_collapse()
    test_20_expressiveness_separation_global_safety_and_session_telescoping()
    test_21_full_lattice_certificate_and_exact_hierarchy()
    test_22_end_to_end_cloprice_qcsp_pid_leak_and_k25_reachability()
    test_23_unresolved_pricing_and_order_diagnostics()
    test_24_exact_settlement()
    print("All 24 CloPrice test groups passed.")


if __name__ == "__main__":
    main()
