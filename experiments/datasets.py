"""
Unified Loader & Controlled Benchmark Generators for Deductive KG Pricing Benchmarks:
  1. `syn_equity`: Multi-tier corporate ownership & voting-pact Horn KG (with tractable exact ground truth).
  2. `syn_scalefree`: Barabasi-Albert power-law scale-free KGs (500 -> 1,050,000+ triples, true least fixpoint).
  3. `umls` + `kinship` + `fb15k237`: Public relational reasoning & Freebase KGs with mined closed-path Horn rules
     (plus optional deterministic 4-premise profile rules and rule-confidence sweeps).
  4. `primekg`: Million-scale real biomedical knowledge graph (`PrimeKG`, Chandak et al., Scientific Data 2023,
     Harvard Dataverse DOI `10.7910/DVN/IXA7BM`) with 100% deterministic (`confidence = 1.0`) ontological,
     multi-hop biological cascade (`chain2`/`chain3`/`chain4`), and `k=4` `star_k` clinical eligibility rules
     reaching `|C| >= 1,000,000` canonical triples at true least fixpoint (`max_closure_iters=None`).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import urllib.request
import numpy as np

from code.horn_engine import FirstOrderHornRule, HornKG, STAR_PROJ_PREFIX, Triple, mine_closed_horn_rules

DATA_ROOT = Path(__file__).resolve().parent / "data"

PRIMEKG_URLS: Tuple[str, ...] = (
    "https://dataverse.harvard.edu/api/access/datafile/6180620",
    "https://huggingface.co/datasets/mims-harvard/PrimeKG/resolve/main/kg.csv",
)


def read_tsv_triples(path: Path) -> List[Triple]:
    triples: List[Triple] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                triples.append((parts[0], parts[1], parts[2]))
    return triples


def build_syn_equity_benchmark(
    num_groups: int = 8,
    firms_per_group: int = 6,
    seed: int = 42,
    base_val: float = 1.0,
    amplified_val: float = 12.0,
) -> Tuple[HornKG, np.ndarray, List[FirstOrderHornRule], dict]:
    """Construct controlled corporate ownership KG (`Syn-Equity`) with 2-3 hop control & UBO rules.
    Local cones satisfy |Cone_R(f)| <= 10 so `Exact-IPP` and `LP-Oracle` have exact ground truth.
    """
    rng = np.random.default_rng(seed)
    base_triples: List[Triple] = []

    for g in range(num_groups):
        firms = [f"G{g}_F{i}" for i in range(firms_per_group)]
        # Primary ownership chain F0 -> F1 -> F2 -> F3
        base_triples.append((firms[0], "owns_majority", firms[1]))
        base_triples.append((firms[1], "owns_majority", firms[2]))
        base_triples.append((firms[2], "owns_majority", firms[3]))
        # Parallel voting-pact / board-control path F0 -> F4 -> F2 and F1 -> F5 -> F3
        base_triples.append((firms[0], "voting_pact", firms[4]))
        base_triples.append((firms[4], "controls", firms[2]))
        if rng.random() < 0.75:
            base_triples.append((firms[1], "board_rep", firms[5]))
            base_triples.append((firms[5], "owns_majority", firms[3]))

    rules = [
        FirstOrderHornRule("subrel", ("owns_majority",), "controls", 1.0, num_groups * 3),
        FirstOrderHornRule("chain2", ("controls", "controls"), "controls", 1.0, num_groups * 2),
        FirstOrderHornRule("chain2", ("voting_pact", "controls"), "controls", 1.0, num_groups),
        FirstOrderHornRule("chain2", ("board_rep", "controls"), "ubo_influence", 1.0, num_groups),
        FirstOrderHornRule("chain2", ("controls", "ubo_influence"), "ubo_influence", 1.0, num_groups),
    ]
    kg = HornKG.from_first_order_rules(base_triples, rules)

    # Inference-amplified value profile (Delta_inf > 0):
    # Literal base edges carry modest value `base_val`, while multi-hop derived corporate control / UBO
    # conclusions carry high due-diligence value `amplified_val`.
    vals = np.full(kg.num_facts, base_val, dtype=np.float64)
    base_set = set(base_triples)
    derived_multi_ids: List[int] = []
    for fid, t in enumerate(kg.facts):
        s, r, o = t
        if t not in base_set and (s, "owns_majority", o) not in base_set:
            vals[fid] = amplified_val * float(rng.uniform(0.85, 1.15))
            derived_multi_ids.append(fid)

    meta = {
        "dataset": "Syn-Equity",
        "num_base_triples": len(base_set),
        "num_canonical_facts": kg.num_facts,
        "num_ground_derivations": kg.num_derivations,
        "num_amplified_targets": len(derived_multi_ids),
        "amplified_target_ids": derived_multi_ids,
    }
    return kg, vals, rules, meta


def build_syn_scalefree_benchmark(
    target_triples: int = 10000,
    rule_density: str = "medium",
    max_closure_iters: Optional[int] = None,
    seed: int = 42,
) -> Tuple[HornKG, np.ndarray, List[FirstOrderHornRule], dict]:
    """Generate Barabasi-Albert power-law scale-free KG (`Syn-ScaleFree`) with controlled Horn rule density.
    Evaluates true least-fixpoint Horn closure (`max_closure_iters=None`) by default.
    """
    rng = np.random.default_rng(seed)
    density_cfg = {
        "low": {"num_rels": 12, "num_chain_rules": 2, "num_sub_rules": 1},
        "medium": {"num_rels": 10, "num_chain_rules": 4, "num_sub_rules": 2},
        "high": {"num_rels": 8, "num_chain_rules": 6, "num_sub_rules": 3},
    }[rule_density]

    n_rels = density_cfg["num_rels"]
    # Choose number of nodes so base + derived triples reaches ~target_triples cleanly without hub blowup
    raw_edges = max(80, int(target_triples * 0.72))
    n_nodes = max(40, raw_edges // 3)

    # O(E) amortized Barabasi-Albert preferential-attachment DAG generator (scales cleanly to >1,000,000 triples!)
    attach_pool = np.arange(n_nodes - 2, dtype=np.int64).tolist()
    base_triples_set: Set[Triple] = set()
    rels = [f"rel_{k}" for k in range(n_rels)]

    while len(base_triples_set) < raw_edges:
        batch = min(25000, max(2000, raw_edges - len(base_triples_set) + 500))
        pool_len = len(attach_pool)
        pick_idx = rng.integers(0, pool_len, size=batch)
        us = [attach_pool[int(k)] for k in pick_idx]
        offsets = rng.integers(1, min(30, n_nodes), size=batch)
        rs = rng.integers(0, n_rels - 2, size=batch)
        for u, off, r_idx in zip(us, offsets.tolist(), rs.tolist()):
            v = min(n_nodes - 1, u + off)
            if u < v:
                t = (f"E{u}", rels[r_idx], f"E{v}")
                if t not in base_triples_set:
                    base_triples_set.add(t)
                    attach_pool.append(u)
                    if v < n_nodes - 2:
                        attach_pool.append(v)
                    if len(base_triples_set) >= raw_edges:
                        break

    rules: List[FirstOrderHornRule] = []
    for i in range(density_cfg["num_sub_rules"]):
        rules.append(FirstOrderHornRule("subrel", (rels[i],), rels[n_rels - 2], 1.0, 50))
    for i in range(density_cfg["num_chain_rules"]):
        r_a = rels[i % (n_rels - 2)]
        r_b = rels[(i + 1) % (n_rels - 2)]
        r_h = rels[n_rels - 1] if i % 2 == 0 else rels[n_rels - 2]
        rules.append(FirstOrderHornRule("chain2", (r_a, r_b), r_h, 1.0, 50))

    t_cl0 = time.perf_counter()
    kg = HornKG.from_first_order_rules(sorted(base_triples_set), rules, max_closure_iters=max_closure_iters)
    closure_ground_sec = time.perf_counter() - t_cl0
    vals = np.ones(kg.num_facts, dtype=np.float64)
    for fid in kg.derived_only_ids:
        vals[fid] = 8.0

    meta = {
        "dataset": f"Syn-ScaleFree-{target_triples}-{rule_density}",
        "target_triples": target_triples,
        "rule_density": rule_density,
        "num_base_triples": len(base_triples_set),
        "num_canonical_facts": kg.num_facts,
        "num_ground_derivations": kg.num_derivations,
        "num_derived_facts": len(kg.derived_only_ids),
        "closure_ground_sec": float(closure_ground_sec),
    }
    return kg, vals, rules, meta


def _build_deterministic_star4_rules(observed_triples: Sequence[Triple], k: int = 4) -> List[FirstOrderHornRule]:
    """Construct 100% deterministic (`confidence = 1.0`) multi-premise `star_k` profile eligibility rules
    from frequent co-occurring k-relation attribute profiles on same-type entities.
    """
    ent_rels: Dict[str, Set[str]] = defaultdict(set)
    rel_freq: Counter[str] = Counter()
    for s_e, r_e, _ in observed_triples:
        ent_rels[s_e].add(r_e)
        rel_freq[r_e] += 1
    sig_counts: Counter[Tuple[str, ...]] = Counter()
    for rset in ent_rels.values():
        if len(rset) >= k:
            # Rank entity's outgoing relations by corpus frequency so same-type entities share canonical top-k profile
            ranked = tuple(sorted(sorted(rset, key=lambda r: (-rel_freq[r], r))[:k]))
            sig_counts[ranked] += 1
    chosen_rules: List[FirstOrderHornRule] = []
    for cand_rels, supp in sig_counts.most_common(4):
        if supp >= 10:
            chosen_rules.append(
                FirstOrderHornRule(
                    kind="star_k",
                    body_rels=cand_rels,
                    head_rel=f"det_verified_profile_{k}_{len(chosen_rules)}",
                    confidence=1.0,
                    support=int(supp),
                    head_const="VERIFIED_PROFILE",
                )
            )
            if len(chosen_rules) >= 2:
                break
    return chosen_rules


def load_real_kg_benchmark(
    name: str,
    min_support: int = 15,
    min_confidence: float = 0.85,
    max_rules: int = 100,
    max_closure_iters: Optional[int] = None,
    include_chain3: bool = True,
    include_deterministic_star4: bool = False,
    seed: int = 42,
) -> Tuple[HornKG, np.ndarray, List[FirstOrderHornRule], dict]:
    """Load real public KG (`umls`, `kinship`, or `fb15k237`), mine high-confidence 1/2/3-hop closed-path
    Horn rules from train+valid, and evaluate true least-fixpoint canonical HornKG closure (`max_closure_iters=None`).
    """
    rng = np.random.default_rng(seed)
    ds_dir = DATA_ROOT / name.lower().replace("-", "")
    train_triples = read_tsv_triples(ds_dir / "train.txt")
    valid_triples = read_tsv_triples(ds_dir / "valid.txt")
    test_triples = read_tsv_triples(ds_dir / "test.txt")

    observed_triples = list(dict.fromkeys(train_triples + valid_triples))
    test_set = set(test_triples)
    all_raw_count = len(set(observed_triples) | test_set)

    t_mine0 = time.perf_counter()
    rules = mine_closed_horn_rules(
        observed_triples,
        min_support=min_support,
        min_confidence=min_confidence,
        max_rules=max_rules,
        include_chain3=include_chain3,
        seed=seed,
    )
    if include_deterministic_star4:
        rules.extend(_build_deterministic_star4_rules(observed_triples, k=4))
    rule_mining_sec = time.perf_counter() - t_mine0

    t_cl0 = time.perf_counter()
    kg = HornKG.from_first_order_rules(
        observed_triples,
        rules,
        max_closure_iters=max_closure_iters,
    )
    closure_ground_sec = time.perf_counter() - t_cl0

    vals = np.ones(kg.num_facts, dtype=np.float64)
    amplified_targets: List[int] = []
    newly_inferred_in_test = 0
    for fid in range(kg.num_facts):
        if kg.is_internal_proj(fid):
            vals[fid] = 0.0
            continue
        derivs = kg.head_to_derivs[fid]
        if not derivs:
            continue
        has_multi = any(len(kg.deriv_bodies[d]) >= 2 for d in derivs)
        t = kg.facts[fid]
        if fid in kg.derived_only_ids and t in test_set:
            newly_inferred_in_test += 1
        if t[1].startswith(STAR_PROJ_PREFIX):
            vals[fid] = 0.0
            continue
        if has_multi or (t in test_set) or (fid in kg.derived_only_ids):
            vals[fid] = 10.0 * float(rng.uniform(0.9, 1.1))
            if has_multi:
                amplified_targets.append(fid)

    if not amplified_targets:
        amplified_targets = kg.visible_derivable_ids()

    entity_labels: Dict[str, str] = {}
    ent_label_path = ds_dir / "entity2text.txt"
    if ent_label_path.exists():
        with ent_label_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) == 2:
                    entity_labels[parts[0]] = parts[1].strip()

    meta = {
        "dataset": name,
        "raw_total_triples": all_raw_count,
        "observed_triples": len(observed_triples),
        "test_triples": len(test_set),
        "min_confidence": float(min_confidence),
        "max_closure_iters": max_closure_iters,
        "num_mined_rules": len(rules),
        "num_chain2_rules": sum(1 for r in rules if r.kind == "chain2"),
        "num_chain3_rules": sum(1 for r in rules if r.kind == "chain3"),
        "num_star_k_rules": sum(1 for r in rules if r.kind == "star_k"),
        "num_canonical_facts": kg.num_facts,
        "num_derived_only_facts": len(kg.derived_only_ids),
        "newly_inferred_test_hits": int(newly_inferred_in_test),
        "num_ground_derivations": kg.num_derivations,
        "num_derivable_facts": len(kg.derivable_ids),
        "num_amplified_chain_targets": len(amplified_targets),
        "amplified_target_ids": amplified_targets,
        "top_rules": [
            {
                "kind": r.kind,
                "body": list(r.body_rels),
                "head": r.head_rel,
                "confidence": round(r.confidence, 4),
                "support": r.support,
            }
            for r in rules[:10]
        ],
        "entity_labels_count": len(entity_labels),
        "rule_mining_sec": float(rule_mining_sec),
        "closure_ground_sec": float(closure_ground_sec),
    }
    return kg, vals, rules, meta


def _primekg_deterministic_rules() -> List[FirstOrderHornRule]:
    """100% deterministic (`confidence = 1.0`) OWL 2 RL ontological hierarchy & clinical safety rules over PrimeKG."""
    return [
        # 1. Subproperty normalization (`confidence = 1.0`)
        FirstOrderHornRule("subrel", ("indication",), "clinical_use_claim", 1.0, 1000),
        FirstOrderHornRule("subrel", ("off_label_use",), "clinical_use_claim", 1.0, 1000),
        FirstOrderHornRule("inv", ("contraindication",), "contraindicated_for_drug", 1.0, 1000),
        # 2. OWL 2 RL transitive ontological subsumption over DAG-oriented MONDO / GO hierarchies (`confidence = 1.0`)
        FirstOrderHornRule("chain2", ("disease_is_a", "disease_is_a"), "disease_is_a", 1.0, 1000),
        FirstOrderHornRule("chain2", ("bioprocess_is_a", "bioprocess_is_a"), "bioprocess_is_a", 1.0, 1000),
        # 3. Deterministic clinical safety inheritance: subtype of contraindicated superclass inherits contraindication!
        FirstOrderHornRule(
            "chain2",
            ("disease_is_a", "contraindicated_for_drug"),
            "inherited_contraindication",
            1.0,
            1000,
        ),
        # 4. 3-hop & 4-hop deterministic mechanistic cascades over curated core drug-target-pathway-bioprocess links
        FirstOrderHornRule(
            "chain3",
            ("drug_target_core", "protein_pathway_core", "pathway_bioprocess_core"),
            "drug_bioprocess_cascade_3",
            1.0,
            500,
        ),
        FirstOrderHornRule(
            "chain4",
            ("drug_target_core", "protein_pathway_core", "pathway_bioprocess_core", "bioprocess_is_a"),
            "drug_top_bioprocess_cascade_4",
            1.0,
            500,
        ),
        # 5. k = 4 multi-premise regulatory pharmacovigilance completeness rule (`star_k`, confidence = 1.0)
        FirstOrderHornRule(
            kind="star_k",
            body_rels=("drug_protein", "indication", "contraindication", "drug_effect"),
            head_rel="complete_safety_dossier_4",
            confidence=1.0,
            support=500,
            head_const="VERIFIED_DOSSIER",
        ),
    ]


def prepare_primekg_tsv(
    data_root: Path = DATA_ROOT,
    target_base_triples: int = 860_000,
    urls: Sequence[str] = PRIMEKG_URLS,
) -> Path:
    """Download real Harvard Dataverse `PrimeKG` (`kg.csv`, Chandak et al., Scientific Data 2023) if not cached,
    and extract a clean, deduplicated biomedical EDB triple table `experiments/data/primekg/base_triples.tsv`
    whose deterministic OWL 2 RL + `k=4` clinical compliance least-fixpoint closure exceeds `|C| >= 1,050,000` triples.
    """
    pkg_dir = data_root / "primekg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    tsv_path = pkg_dir / "base_triples.tsv"
    if tsv_path.exists() and tsv_path.stat().st_size > 1_000_000:
        return tsv_path

    raw_csv = pkg_dir / "raw_kg.csv"
    if not raw_csv.exists() or raw_csv.stat().st_size < 10_000_000:
        last_err: Optional[Exception] = None
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (PRISM-Benchmark)"})
                with urllib.request.urlopen(req, timeout=180) as resp, raw_csv.open("wb") as out_f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out_f.write(chunk)
                if raw_csv.stat().st_size > 10_000_000:
                    break
            except Exception as exc:
                last_err = exc
        if not raw_csv.exists() or raw_csv.stat().st_size < 10_000_000:
            raise RuntimeError(f"Failed to download PrimeKG raw_kg.csv from {urls}: {last_err}")

    # Stream raw_kg.csv and canonically orient hierarchy edges into strict DAGs (`idx_x < idx_y`) while preserving
    # directed biomedical interactions (`drug_protein`, `indication`, `contraindication`, `drug_effect`, etc.)
    kept: Set[Triple] = set()
    drug_deg: Counter[str] = Counter()
    prot_pw_deg: Counter[str] = Counter()
    pw_bp_deg: Counter[str] = Counter()
    dis_parent_deg: Counter[str] = Counter()
    bp_parent_deg: Counter[str] = Counter()

    with raw_csv.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel = row.get("relation", "").strip()
            x_type = row.get("x_type", "").strip()
            y_type = row.get("y_type", "").strip()
            x_id = f"{x_type}:{row.get('x_id', '').strip()}"
            y_id = f"{y_type}:{row.get('y_id', '').strip()}"
            try:
                xi = int(row.get("x_index", "0"))
                yi = int(row.get("y_index", "0"))
            except ValueError:
                xi, yi = 0, 1

            if rel == "drug_protein":
                s_e, o_e = (x_id, y_id) if x_type == "drug" else (y_id, x_id)
                kept.add((s_e, "drug_protein", o_e))
                if drug_deg[s_e] < 4:
                    kept.add((s_e, "drug_target_core", o_e))
                    drug_deg[s_e] += 1
            elif rel in ("indication", "contraindication", "off-label use", "drug_effect"):
                r_norm = "off_label_use" if rel == "off-label use" else rel
                s_e, o_e = (x_id, y_id) if x_type == "drug" else (y_id, x_id)
                kept.add((s_e, r_norm, o_e))
            elif rel == "pathway_protein":
                p_e, pw_e = (x_id, y_id) if "protein" in x_type or "gene" in x_type else (y_id, x_id)
                kept.add((p_e, "protein_pathway", pw_e))
                if prot_pw_deg[p_e] < 3:
                    kept.add((p_e, "protein_pathway_core", pw_e))
                    prot_pw_deg[p_e] += 1
            elif rel == "bioprocess_protein":
                p_e, bp_e = (x_id, y_id) if "protein" in x_type or "gene" in x_type else (y_id, x_id)
                kept.add((p_e, "protein_bioprocess", bp_e))
            elif rel == "disease_protein":
                d_e, p_e = (x_id, y_id) if "disease" in x_type else (y_id, x_id)
                kept.add((d_e, "disease_protein", p_e))
            elif rel == "disease_phenotype_positive":
                d_e, ph_e = (x_id, y_id) if "disease" in x_type else (y_id, x_id)
                kept.add((d_e, "disease_phenotype", ph_e))
            elif rel == "anatomy_protein_present":
                a_e, p_e = (x_id, y_id) if "anatomy" in x_type else (y_id, x_id)
                kept.add((a_e, "anatomy_protein_present", p_e))
            elif rel == "disease_disease" and xi < yi and dis_parent_deg[x_id] < 2:
                kept.add((x_id, "disease_is_a", y_id))
                dis_parent_deg[x_id] += 1
            elif rel == "bioprocess_bioprocess" and xi < yi and bp_parent_deg[x_id] < 2:
                kept.add((x_id, "bioprocess_is_a", y_id))
                bp_parent_deg[x_id] += 1

            if len(kept) >= target_base_triples:
                break

    # Derive deterministic pathway -> bioprocess core bridges via shared annotated proteins in PrimeKG
    # Strictly iterate in canonical sorted order so degree caps produce ONE deterministic snapshot across all runs!
    pw_to_prots: Dict[str, List[str]] = defaultdict(list)
    prot_to_bps: Dict[str, List[str]] = defaultdict(list)
    for s_e, r_e, o_e in sorted(kept):
        if r_e == "protein_pathway_core":
            pw_to_prots[o_e].append(s_e)
        elif r_e == "protein_bioprocess" and len(prot_to_bps[s_e]) < 2:
            prot_to_bps[s_e].append(o_e)
    for pw_e in sorted(pw_to_prots):
        for p_e in pw_to_prots[pw_e]:
            for bp_e in prot_to_bps.get(p_e, ()):
                if pw_bp_deg[pw_e] < 2:
                    kept.add((pw_e, "pathway_bioprocess_core", bp_e))
                    pw_bp_deg[pw_e] += 1

    sorted_kept = sorted(kept)
    with tsv_path.open("w", encoding="utf-8") as out_f:
        for s_e, r_e, o_e in sorted_kept:
            out_f.write(f"{s_e}\t{r_e}\t{o_e}\n")
    return tsv_path


def load_or_prepare_primekg_deterministic_benchmark(
    target_base_triples: int = 860_000,
    smoke_test: bool = False,
    seed: int = 42,
) -> Tuple[HornKG, np.ndarray, List[FirstOrderHornRule], dict]:
    """Load the million-scale deterministic biomedical ontology & clinical safety KG (`PrimeKG-Det`,
    `confidence = 1.0`, `|C| >= 1,000,000`, `max_closure_iters=None` true least fixpoint, including `k=4`
    `star_k` and `chain4` rules). When `smoke_test=True`, builds an offline miniature PrimeKG-schema KG
    in milliseconds for fast unit testing.
    """
    rng = np.random.default_rng(seed)
    rules = _primekg_deterministic_rules()

    if smoke_test:
        base_triples: List[Triple] = []
        for i in range(30):
            d = f"drug:DB{i:04d}"
            p = f"protein:P{i:04d}"
            pw = f"pathway:PW{i % 12:03d}"
            bp0 = f"bioprocess:GO{i % 12:04d}"
            bp1 = f"bioprocess:GO_TOP{i % 4:02d}"
            dis_sup = f"disease:MONDO_SUP{i % 8:03d}"
            dis_sub = f"disease:MONDO_SUB{i:03d}"
            dis_ind = f"disease:MONDO_IND{i % 10:03d}"
            eff = f"effect:HPO{i % 15:04d}"
            base_triples.extend(
                [
                    (d, "drug_protein", p),
                    (d, "drug_target_core", p),
                    (p, "protein_pathway_core", pw),
                    (pw, "pathway_bioprocess_core", bp0),
                    (bp0, "bioprocess_is_a", bp1),
                    (d, "indication", dis_ind),
                    (d, "contraindication", dis_sup),
                    (dis_sub, "disease_is_a", dis_sup),
                    (d, "drug_effect", eff),
                ]
            )
    else:
        tsv_path = prepare_primekg_tsv(DATA_ROOT, target_base_triples=target_base_triples)
        base_triples = read_tsv_triples(tsv_path)

    t_cl0 = time.perf_counter()
    kg = HornKG.from_first_order_rules(base_triples, rules, max_closure_iters=None)
    closure_sec = time.perf_counter() - t_cl0

    vals = np.ones(kg.num_facts, dtype=np.float64)
    amplified_targets: List[int] = []
    k4_targets: List[int] = []
    for fid in range(kg.num_facts):
        if kg.is_internal_proj(fid):
            vals[fid] = 0.0
            continue
        derivs = kg.head_to_derivs[fid]
        if not derivs:
            continue
        max_ar = max(len(kg.deriv_bodies[d]) for d in derivs)
        if max_ar >= 4:
            vals[fid] = 14.0 * float(rng.uniform(0.95, 1.05))
            k4_targets.append(fid)
            amplified_targets.append(fid)
        elif max_ar >= 2:
            vals[fid] = 10.0 * float(rng.uniform(0.95, 1.05))
            amplified_targets.append(fid)

    meta = {
        "dataset": "PrimeKG-Smoke" if smoke_test else "PrimeKG-Det-1M",
        "source": "Chandak et al., Scientific Data 2023 (Harvard Dataverse DOI 10.7910/DVN/IXA7BM)",
        "rule_confidence": 1.0,
        "max_closure_iters": None,
        "num_base_triples": len(set(base_triples)),
        "num_canonical_facts": kg.num_facts,
        "num_derived_only_facts": len(kg.derived_only_ids),
        "num_ground_derivations": kg.num_derivations,
        "num_k4_targets": len(k4_targets),
        "num_amplified_targets": len(amplified_targets),
        "amplified_target_ids": amplified_targets[:5000],
        "closure_ground_sec": float(closure_sec),
    }
    return kg, vals, rules, meta


def build_run_lineage(datasets_meta: Optional[Dict[str, Tuple[int, int]]] = None) -> dict:
    """Lightweight Gate-5 provenance metadata recorded at the top level of every `experiments/results/*.json`:
    SHA-256 prefix + mtime of core `code/` modules, locked solver budget constants, and per-dataset `(num_facts, num_derivs)`.
    """
    import datetime
    import hashlib
    from code.prism_solver import (
        DEFAULT_BCG_MILP_NODE_LIMIT,
        DEFAULT_BCG_NODE_CG_ITERS,
        DEFAULT_BCG_ROOT_CG_ITERS,
        DEFAULT_MAX_BCG_OUTER_ITERS,
        DEFAULT_MILP_NODE_LIMIT,
        DEFAULT_MIP_REL_GAP,
        DEFAULT_UB_MILP_NODE_LIMIT,
    )

    root_dir = Path(__file__).resolve().parents[1]
    tracked = [
        "code/horn_engine.py",
        "code/prism_index.py",
        "code/_prism_kernels.c",
        "code/prism_solver.py",
        "code/baselines.py",
        "code/redteam.py",
        "experiments/datasets.py",
    ]
    code_hashes: Dict[str, dict] = {}
    for rel in tracked:
        p = root_dir / rel
        if p.exists():
            data = p.read_bytes()
            st = p.stat()
            code_hashes[rel] = {
                "sha256_12": hashlib.sha256(data).hexdigest()[:12],
                "mtime_utc": datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
    out = {
        "generated_utc": datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "solver_defaults": {
            "mip_rel_gap": float(DEFAULT_MIP_REL_GAP),
            "node_limit": int(DEFAULT_MILP_NODE_LIMIT),
            "max_bcg_outer_iters": int(DEFAULT_MAX_BCG_OUTER_ITERS),
            "bcg_milp_node_limit": int(DEFAULT_BCG_MILP_NODE_LIMIT),
            "ub_milp_node_limit": int(DEFAULT_UB_MILP_NODE_LIMIT),
            "bcg_root_cg_iters": int(DEFAULT_BCG_ROOT_CG_ITERS),
            "bcg_node_cg_iters": int(DEFAULT_BCG_NODE_CG_ITERS),
        },
        "code_files": code_hashes,
    }
    if datasets_meta:
        out["datasets"] = {
            k: {"num_facts": int(v[0]), "num_derivs": int(v[1])} for k, v in datasets_meta.items()
        }
    return out


if __name__ == "__main__":
    if "--prepare-primekg" in sys.argv:
        kg_p, _, _, meta_p = load_or_prepare_primekg_deterministic_benchmark()
        print(f"Prepared PrimeKG deterministic benchmark: |C|={kg_p.num_facts:,}, meta={meta_p}")
