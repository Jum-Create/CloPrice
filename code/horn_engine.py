"""
§3 Preliminaries & Deductive Data Model:
  1. Safe Positive Horn / Datalog Deductive Engine (`HornKG`) with Exact Semi-Naive Least-Fixpoint Grounding
     (supporting unary `subrel`/`inv`, multi-hop `chain2`/`chain3`/`chain4`, and arbitrary `k`-premise `star_k` rules);
  2. Embedded `DuckDB` Vectorized SQL/SPARQL BGP Executor & Order-Invariant Untruncated Why-Provenance Extractor;
  3. True Incremental DRed + Semi-Naive Delta Grounding Dynamic KG Maintenance (`apply_dynamic_edge_update`).

ARCHITECTURAL INVARIANT:
Used exclusively in offline indexing, calibration, baseline construction, and red-team auditing.
The online pricing path (`prism_index.PRISMBitsetPricer` & `SparseCutListPricer`) executes ZERO Horn closure steps.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import sys
import time
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np

try:
    import duckdb as _duckdb
except ImportError:
    _duckdb = None

Triple = Tuple[str, str, str]
STAR_PROJ_PREFIX: str = "__exist_"
STAR_PROJ_OBJ: str = "__PRESENT__"


@dataclass(frozen=True)
class FirstOrderHornRule:
    """Safe positive Horn rule over KG relations:
    - kind == 'subrel':     r1(X, Y) => head_rel(X, Y)
    - kind == 'inv':        r1(X, Y) => head_rel(Y, X)
    - kind == 'chain2':     r1(X, Y) ^ r2(Y, Z) => head_rel(X, Z)
    - kind == 'chain3':     r1(X, Y) ^ r2(Y, Z) ^ r3(Z, W) => head_rel(X, W)
    - kind == 'chain4':     r1(X, Y) ^ r2(Y, Z) ^ r3(Z, W) ^ r4(W, U) => head_rel(X, U)
    - kind == 'star_k':     r_1(X, Y_1) ^ r_2(X, Y_2) ^ ... ^ r_k(X, Y_k) => head_rel(X, target_const or Y_1)
                            (factored exactly into linear-size unary existential projections + k-conjunction)
    - kind == 'unary_proj': r1(X, Y) => head_rel(X, head_const)
    - kind == 'conj_k':     r_1(X, Y_1) ^ ... ^ r_k(X, Y_k) => head_rel(X, head_const or Y_1) (exact Cartesian)
    """

    kind: str
    body_rels: Tuple[str, ...]
    head_rel: str
    confidence: float = 1.0
    support: int = 0
    head_const: Optional[str] = None


@dataclass(frozen=True)
class ConjunctiveQuery:
    """Safe Conjunctive Query (CQ) / SPARQL Basic Graph Pattern (BGP):
        q(head_vars) :- atom_0, atom_1, ..., atom_{h-1}
    Each atom is `(term_s, rel, term_o)` where terms starting with `'?'` are query variables
    and all other strings are ground entity constants.
    """

    head_vars: Tuple[str, ...]
    atoms: Tuple[Tuple[str, str, str], ...]
    name: str = "cq"


@dataclass(frozen=True)
class CQProvenanceResult:
    """Output tuples of a CQ over C = Cl_R(G) together with minimal Why-Provenance witness sets in C."""

    answers: Tuple[Tuple[str, ...], ...]
    answer_witnesses: Tuple[Tuple[Tuple[int, ...], ...], ...]
    union_fact_ids: Tuple[int, ...]


def _expand_star_k_rules(fo_rules: Sequence[FirstOrderHornRule]) -> Tuple[FirstOrderHornRule, ...]:
    """Factor every `star_k` rule into exact, linear-size unary existential-projection Horn rules
    `r_j(X, Y_j) => (__exist_{r_j})(X, __PRESENT__)` plus a single k-premise `conj_k` rule.
    Preserves 100% exact first-order Moore-lattice closure soundness with O(sum_j deg_j) grounding size
    and ZERO fanout/product truncation.
    """
    expanded: List[FirstOrderHornRule] = []
    seen_proj: Set[str] = set()
    for rule in fo_rules:
        if rule.kind != "star_k":
            expanded.append(rule)
            continue
        b_rels = rule.body_rels
        if rule.head_const is not None:
            proj_body: List[str] = []
            for rb in b_rels:
                p_rel = f"{STAR_PROJ_PREFIX}{rb}"
                if rb not in seen_proj:
                    seen_proj.add(rb)
                    expanded.append(
                        FirstOrderHornRule(
                            kind="unary_proj",
                            body_rels=(rb,),
                            head_rel=p_rel,
                            confidence=1.0,
                            support=rule.support,
                            head_const=STAR_PROJ_OBJ,
                        )
                    )
                proj_body.append(p_rel)
            expanded.append(
                FirstOrderHornRule(
                    kind="conj_k",
                    body_rels=tuple(proj_body),
                    head_rel=rule.head_rel,
                    confidence=rule.confidence,
                    support=rule.support,
                    head_const=rule.head_const,
                )
            )
        else:
            # Slot 0 preserves Y_1 in head_rel(X, Y_1); slots 1..k-1 are purely existential
            proj_body = [b_rels[0]]
            for rb in b_rels[1:]:
                p_rel = f"{STAR_PROJ_PREFIX}{rb}"
                if rb not in seen_proj:
                    seen_proj.add(rb)
                    expanded.append(
                        FirstOrderHornRule(
                            kind="unary_proj",
                            body_rels=(rb,),
                            head_rel=p_rel,
                            confidence=1.0,
                            support=rule.support,
                            head_const=STAR_PROJ_OBJ,
                        )
                    )
                proj_body.append(p_rel)
            expanded.append(
                FirstOrderHornRule(
                    kind="conj_k",
                    body_rels=tuple(proj_body),
                    head_rel=rule.head_rel,
                    confidence=rule.confidence,
                    support=rule.support,
                    head_const=None,
                )
            )
    return tuple(expanded)


def _ground_rules_semi_naive_step(
    known_src: Dict[str, Dict[str, List[str]]],
    known_dst: Dict[str, Dict[str, List[str]]],
    delta_by_rel: Dict[str, List[Tuple[str, str]]],
    fo_rules: Sequence[FirstOrderHornRule],
    known_set: Set[Triple],
    seen_pairs: Set[Tuple[Tuple[Triple, ...], Triple]],
    derivs_out: List[Tuple[Tuple[Triple, ...], Triple]],
) -> Set[Triple]:
    """Execute one exact semi-naive Datalog rule-grounding step with ZERO fanout or count truncation.
    Finds every ground rule instance `(body, head)` over `known_set` that uses at least one premise in `delta_by_rel`.
    """
    new_facts: Set[Triple] = set()

    def _record(b_tup: Tuple[Triple, ...], head: Triple) -> None:
        if head in b_tup:
            return
        key = (b_tup, head)
        if key not in seen_pairs:
            seen_pairs.add(key)
            derivs_out.append(key)
        if head not in known_set:
            new_facts.add(head)

    for rule in fo_rules:
        kind = rule.kind
        if kind == "subrel":
            r1 = rule.body_rels[0]
            if rule.head_rel == r1:
                continue
            for s, o in delta_by_rel.get(r1, ()):
                _record(((s, r1, o),), (s, rule.head_rel, o))

        elif kind == "inv":
            r1 = rule.body_rels[0]
            for s, o in delta_by_rel.get(r1, ()):
                head = (o, rule.head_rel, s)
                if head != (s, r1, o):
                    _record(((s, r1, o),), head)

        elif kind == "chain2":
            r1, r2 = rule.body_rels
            # Case A: first premise (x, r1, y) in delta
            r2_src = known_src.get(r2)
            if r2_src and r1 in delta_by_rel:
                for x, y in delta_by_rel[r1]:
                    zs = r2_src.get(y)
                    if not zs:
                        continue
                    p1 = (x, r1, y)
                    for z in zs:
                        p2 = (y, r2, z)
                        b_tup = (p1, p2) if p1 < p2 else ((p1,) if p1 == p2 else (p2, p1))
                        _record(b_tup, (x, rule.head_rel, z))
            # Case B: second premise (y, r2, z) in delta
            r1_dst = known_dst.get(r1)
            if r1_dst and r2 in delta_by_rel:
                for y, z in delta_by_rel[r2]:
                    xs = r1_dst.get(y)
                    if not xs:
                        continue
                    p2 = (y, r2, z)
                    for x in xs:
                        p1 = (x, r1, y)
                        b_tup = (p1, p2) if p1 < p2 else ((p1,) if p1 == p2 else (p2, p1))
                        _record(b_tup, (x, rule.head_rel, z))

        elif kind == "chain3":
            r1, r2, r3 = rule.body_rels
            r1_dst = known_dst.get(r1)
            r2_src = known_src.get(r2)
            r2_dst = known_dst.get(r2)
            r3_src = known_src.get(r3)
            # Pos 0 in delta: (x, r1, y)
            if r1 in delta_by_rel and r2_src and r3_src:
                for x, y in delta_by_rel[r1]:
                    p1 = (x, r1, y)
                    for z in r2_src.get(y, ()):
                        p2 = (y, r2, z)
                        for w in r3_src.get(z, ()):
                            p3 = (z, r3, w)
                            _record(tuple(sorted({p1, p2, p3})), (x, rule.head_rel, w))
            # Pos 1 in delta: (y, r2, z)
            if r2 in delta_by_rel and r1_dst and r3_src:
                for y, z in delta_by_rel[r2]:
                    p2 = (y, r2, z)
                    xs = r1_dst.get(y, ())
                    ws = r3_src.get(z, ())
                    if not xs or not ws:
                        continue
                    for x in xs:
                        p1 = (x, r1, y)
                        for w in ws:
                            p3 = (z, r3, w)
                            _record(tuple(sorted({p1, p2, p3})), (x, rule.head_rel, w))
            # Pos 2 in delta: (z, r3, w)
            if r3 in delta_by_rel and r1_dst and r2_dst:
                for z, w in delta_by_rel[r3]:
                    p3 = (z, r3, w)
                    for y in r2_dst.get(z, ()):
                        p2 = (y, r2, z)
                        for x in r1_dst.get(y, ()):
                            p1 = (x, r1, y)
                            _record(tuple(sorted({p1, p2, p3})), (x, rule.head_rel, w))

        elif kind == "chain4":
            r1, r2, r3, r4 = rule.body_rels
            r1_dst = known_dst.get(r1, {})
            r2_src = known_src.get(r2, {})
            r2_dst = known_dst.get(r2, {})
            r3_src = known_src.get(r3, {})
            r3_dst = known_dst.get(r3, {})
            r4_src = known_src.get(r4, {})
            if r1 in delta_by_rel:
                for x, y in delta_by_rel[r1]:
                    p1 = (x, r1, y)
                    for z in r2_src.get(y, ()):
                        p2 = (y, r2, z)
                        for w in r3_src.get(z, ()):
                            p3 = (z, r3, w)
                            for u in r4_src.get(w, ()):
                                p4 = (w, r4, u)
                                _record(tuple(sorted({p1, p2, p3, p4})), (x, rule.head_rel, u))
            if r2 in delta_by_rel:
                for y, z in delta_by_rel[r2]:
                    p2 = (y, r2, z)
                    xs = r1_dst.get(y, ())
                    if not xs:
                        continue
                    for w in r3_src.get(z, ()):
                        p3 = (z, r3, w)
                        us = r4_src.get(w, ())
                        if not us:
                            continue
                        for x in xs:
                            p1 = (x, r1, y)
                            for u in us:
                                p4 = (w, r4, u)
                                _record(tuple(sorted({p1, p2, p3, p4})), (x, rule.head_rel, u))
            if r3 in delta_by_rel:
                for z, w in delta_by_rel[r3]:
                    p3 = (z, r3, w)
                    us = r4_src.get(w, ())
                    if not us:
                        continue
                    for y in r2_dst.get(z, ()):
                        p2 = (y, r2, z)
                        for x in r1_dst.get(y, ()):
                            p1 = (x, r1, y)
                            for u in us:
                                p4 = (w, r4, u)
                                _record(tuple(sorted({p1, p2, p3, p4})), (x, rule.head_rel, u))
            if r4 in delta_by_rel:
                for w, u in delta_by_rel[r4]:
                    p4 = (w, r4, u)
                    for z in r3_dst.get(w, ()):
                        p3 = (z, r3, w)
                        for y in r2_dst.get(z, ()):
                            p2 = (y, r2, z)
                            for x in r1_dst.get(y, ()):
                                p1 = (x, r1, y)
                                _record(tuple(sorted({p1, p2, p3, p4})), (x, rule.head_rel, u))

        elif kind == "unary_proj":
            # Exact linear existential projection: r1(X, Y) => head_rel(X, head_const)
            r1 = rule.body_rels[0]
            h_obj = rule.head_const if rule.head_const is not None else STAR_PROJ_OBJ
            for x, y in delta_by_rel.get(r1, ()):
                _record(((x, r1, y),), (x, rule.head_rel, h_obj))

        elif kind in ("conj_k", "star_k"):
            # Exact untruncated k-premise conjunctive rule: r_1(X, Y_1) ^ ... ^ r_k(X, Y_k) => head_rel(X, head_const or Y_1)
            # For factored `conj_k` rules from `_expand_star_k_rules`, existential slots have cardinality <= 1,
            # guaranteeing O(deg_0) or O(1) exact grounding per entity X with ZERO truncation.
            b_rels = rule.body_rels
            if not any(r in delta_by_rel for r in b_rels):
                continue
            cand_xs: Set[str] = set()
            for r_b in b_rels:
                for x_d, _ in delta_by_rel.get(r_b, ()):
                    cand_xs.add(x_d)
            for x in sorted(cand_xs):
                lists_per_pos: List[List[Tuple[str, Triple]]] = []
                feasible = True
                for r_b in b_rels:
                    ys = known_src.get(r_b, {}).get(x)
                    if not ys:
                        feasible = False
                        break
                    lists_per_pos.append([(y_val, (x, r_b, y_val)) for y_val in sorted(set(ys))])
                if not feasible:
                    continue
                combos: List[Tuple[List[Triple], str]] = [([], "")]
                for idx_p, lst in enumerate(lists_per_pos):
                    nxt_c: List[Tuple[List[Triple], str]] = []
                    for prev_t, first_y in combos:
                        for y_v, tr in lst:
                            nxt_c.append((prev_t + [tr], y_v if idx_p == 0 else first_y))
                    combos = nxt_c
                for tr_list, y0 in combos:
                    h_obj = rule.head_const if rule.head_const is not None else y0
                    _record(tuple(sorted(set(tr_list))), (x, rule.head_rel, h_obj))

    return new_facts


class HornKG:
    """Grounded Knowledge Graph with linear-time Dowling-Gallier Horn closure,
    backward derivation cone extraction, and DuckDB / order-invariant SPARQL BGP Why-Provenance evaluation.
    """

    def __init__(
        self,
        base_triples: Iterable[Triple],
        ground_derivations: Sequence[Tuple[Tuple[Triple, ...], Triple]],
        fo_rules: Optional[Sequence[FirstOrderHornRule]] = None,
    ) -> None:
        base_set: Set[Triple] = set(base_triples)
        self.fo_rules: Tuple[FirstOrderHornRule, ...] = tuple(fo_rules) if fo_rules is not None else ()
        prem_to_rules: Dict[Triple, List[int]] = defaultdict(list)
        raw_bodies: List[Tuple[Triple, ...]] = []
        raw_heads: List[Triple] = []
        for body, head in ground_derivations:
            b_dedup = tuple(dict.fromkeys(body))
            if not b_dedup or head in b_dedup:
                continue
            r_id = len(raw_bodies)
            raw_bodies.append(b_dedup)
            raw_heads.append(head)
            for p in b_dedup:
                prem_to_rules[p].append(r_id)

        rem = [len(b) for b in raw_bodies]
        closure_set: Set[Triple] = set(base_set)
        q: deque[Triple] = deque(sorted(base_set))
        while q:
            f = q.popleft()
            for r_id in prem_to_rules.get(f, ()):
                rem[r_id] -= 1
                if rem[r_id] == 0:
                    h = raw_heads[r_id]
                    if h not in closure_set:
                        closure_set.add(h)
                        q.append(h)

        self.facts: List[Triple] = sorted(closure_set)
        self.fact_to_id: Dict[Triple, int] = {t: i for i, t in enumerate(self.facts)}
        self.num_facts: int = len(self.facts)
        self.base_ids: Set[int] = {self.fact_to_id[t] for t in base_set}

        # Relation index over canonical closure C for fast CQ / BGP & semi-naive delta evaluation
        self.rel_to_edges: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
        self.rel_src_index: Dict[str, Dict[str, List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        self.rel_dst_index: Dict[str, Dict[str, List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        for fid, (s_e, r_e, o_e) in enumerate(self.facts):
            self.rel_to_edges[r_e].append((s_e, o_e, fid))
            self.rel_src_index[r_e][s_e].append((o_e, fid))
            self.rel_dst_index[r_e][o_e].append((s_e, fid))

        seen_derivs: Set[Tuple[Tuple[int, ...], int]] = set()
        self.deriv_bodies: List[Tuple[int, ...]] = []
        self.deriv_heads: List[int] = []
        self.head_to_derivs: List[List[int]] = [[] for _ in range(self.num_facts)]
        self.prem_to_derivs: List[List[int]] = [[] for _ in range(self.num_facts)]

        for body, head in zip(raw_bodies, raw_heads):
            if head not in self.fact_to_id or not all(p in self.fact_to_id for p in body):
                continue
            b_ids = tuple(sorted({self.fact_to_id[p] for p in body}))
            h_id = self.fact_to_id[head]
            if h_id in b_ids:
                continue
            key = (b_ids, h_id)
            if key in seen_derivs:
                continue
            seen_derivs.add(key)
            d_id = len(self.deriv_bodies)
            self.deriv_bodies.append(b_ids)
            self.deriv_heads.append(h_id)
            self.head_to_derivs[h_id].append(d_id)
            for p_id in b_ids:
                self.prem_to_derivs[p_id].append(d_id)

        self.num_derivations: int = len(self.deriv_bodies)
        self.derived_only_ids: Set[int] = set(range(self.num_facts)) - self.base_ids
        self.derivable_ids: Set[int] = {i for i in range(self.num_facts) if self.head_to_derivs[i]}
        self._duckdb_con = None

    @classmethod
    def _from_mapped_incremental(
        cls,
        facts: List[Triple],
        fact_to_id: Dict[Triple, int],
        base_ids: Set[int],
        deriv_bodies: List[Tuple[int, ...]],
        deriv_heads: List[int],
        fo_rules: Optional[Sequence[FirstOrderHornRule]] = None,
    ) -> "HornKG":
        """Construct a HornKG directly from exact DRed + semi-naive delta integer state without re-running
        scratch Dowling-Gallier BFS or string-tuple re-hashing over unaffected derivations.
        """
        obj = cls.__new__(cls)
        obj.fo_rules = tuple(fo_rules) if fo_rules is not None else ()
        obj.facts = facts
        obj.fact_to_id = fact_to_id
        obj.num_facts = len(facts)
        obj.base_ids = base_ids

        rel_to_edges: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
        rel_src_index: Dict[str, Dict[str, List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        rel_dst_index: Dict[str, Dict[str, List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        for fid, (s_e, r_e, o_e) in enumerate(facts):
            rel_to_edges[r_e].append((s_e, o_e, fid))
            rel_src_index[r_e][s_e].append((o_e, fid))
            rel_dst_index[r_e][o_e].append((s_e, fid))
        obj.rel_to_edges = rel_to_edges
        obj.rel_src_index = rel_src_index
        obj.rel_dst_index = rel_dst_index

        obj.deriv_bodies = deriv_bodies
        obj.deriv_heads = deriv_heads
        head_to_derivs: List[List[int]] = [[] for _ in range(obj.num_facts)]
        prem_to_derivs: List[List[int]] = [[] for _ in range(obj.num_facts)]
        for d_id, (b_ids, h_id) in enumerate(zip(deriv_bodies, deriv_heads)):
            head_to_derivs[h_id].append(d_id)
            for p_id in b_ids:
                prem_to_derivs[p_id].append(d_id)
        obj.head_to_derivs = head_to_derivs
        obj.prem_to_derivs = prem_to_derivs
        obj.num_derivations = len(deriv_bodies)
        obj.derived_only_ids = set(range(obj.num_facts)) - base_ids
        obj.derivable_ids = {i for i, ds in enumerate(head_to_derivs) if ds}
        obj._duckdb_con = None
        return obj

    @classmethod
    def from_first_order_rules(
        cls,
        base_triples: Iterable[Triple],
        fo_rules: Sequence[FirstOrderHornRule],
        max_closure_iters: Optional[int] = None,
    ) -> "HornKG":
        """Instantiate first-order safe Horn rules over `base_triples` via exact semi-naive Datalog evaluation.
        By default (`max_closure_iters=None`), runs to the true least fixpoint `Cl_R(G)` with ZERO fanout/count caps,
        strictly guaranteeing shortcut-materialization invariance `Cl_R(G') == Cl_R(G)`!
        """
        known: Set[Triple] = set(base_triples)
        if not fo_rules or not known:
            return cls(known, [], fo_rules=fo_rules)
        eff_rules = _expand_star_k_rules(fo_rules)

        known_src: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        known_dst: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        delta_by_rel: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for s, r, o in sorted(known):
            known_src[r][s].append(o)
            known_dst[r][o].append(s)
            delta_by_rel[r].append((s, o))

        derivs: List[Tuple[Tuple[Triple, ...], Triple]] = []
        seen_pairs: Set[Tuple[Tuple[Triple, ...], Triple]] = set()
        it = 0

        while True:
            if max_closure_iters is not None and it >= max_closure_iters:
                break
            it += 1
            new_facts = _ground_rules_semi_naive_step(
                known_src, known_dst, delta_by_rel, eff_rules, known, seen_pairs, derivs
            )
            if not new_facts:
                break
            known |= new_facts
            delta_by_rel = defaultdict(list)
            for s, r, o in sorted(new_facts):
                known_src[r][s].append(o)
                known_dst[r][o].append(s)
                delta_by_rel[r].append((s, o))

        # All ground derivations over the exact least fixpoint `known` have been collected with zero truncation.
        return cls(base_triples, derivs, fo_rules=fo_rules)

    def is_internal_proj(self, fid: int) -> bool:
        """True iff `fid` is an internal existential-projection auxiliary fact (`__exist_*`) from `star_k` factoring."""
        return self.facts[int(fid)][1].startswith(STAR_PROJ_PREFIX)

    def visible_fact_ids(self) -> List[int]:
        """Sorted list of all user-visible canonical fact IDs in `C` (excluding internal `__exist_*` projections)."""
        return [i for i in range(self.num_facts) if not self.facts[i][1].startswith(STAR_PROJ_PREFIX)]

    def visible_derived_only_ids(self) -> List[int]:
        """Sorted list of visible unmaterialized derived fact IDs (`derived_only_ids` minus `__exist_*`)."""
        return [i for i in sorted(self.derived_only_ids) if not self.facts[i][1].startswith(STAR_PROJ_PREFIX)]

    def visible_derivable_ids(self) -> List[int]:
        """Sorted list of visible derivable fact IDs (`derivable_ids` minus `__exist_*`)."""
        return [i for i in sorted(self.derivable_ids) if not self.facts[i][1].startswith(STAR_PROJ_PREFIX)]

    def expand_visible_body(self, body: Sequence[int]) -> Tuple[int, ...]:
        """Replace any internal `__exist_*` premise in `body` with a canonical visible premise `(X, r_j, Y)`
        (preferring strict EDB facts `len(head_to_derivs) == 0`, then smallest canonical fact ID — strictly
        invariant between `G` and `G'`), preserving exact forward-closure entailment while ensuring ZERO
        internal `__exist_*` facts leak into buyer queries or materialized shortcut sets.
        """
        out: List[int] = []
        seen_out: Set[int] = set()

        def _resolve(fid: int, visiting: Set[int]) -> List[int]:
            fid_i = int(fid)
            if not self.is_internal_proj(fid_i):
                return [fid_i]
            if fid_i in visiting:
                return []
            visiting.add(fid_i)
            # Pick canonical visible unary witness `(e,) => fid_i`, preferring strict EDB (`head_to_derivs == []`)
            # and tie-breaking solely by canonical fact ID (100% invariant between G and G').
            best_cands: List[Tuple[int, int]] = []
            for d_p in self.head_to_derivs[fid_i]:
                b_p = self.deriv_bodies[d_p]
                if len(b_p) == 1:
                    e_i = int(b_p[0])
                    if not self.is_internal_proj(e_i):
                        tier = 0 if len(self.head_to_derivs[e_i]) == 0 else 1
                        best_cands.append((tier, e_i))
            if best_cands:
                best_cands.sort()
                return [best_cands[0][1]]
            for d_p in self.head_to_derivs[fid_i]:
                sub_res: List[int] = []
                for sub_p in self.deriv_bodies[d_p]:
                    sub_res.extend(_resolve(sub_p, visiting))
                if sub_res:
                    return sub_res
            return []

        for p in body:
            for r_id in _resolve(int(p), set()):
                if r_id not in seen_out:
                    seen_out.add(r_id)
                    out.append(r_id)
        return tuple(sorted(out))

    def memory_bytes(self) -> int:
        """Offline closure + derivation hypergraph memory footprint in bytes."""
        fact_b = sum(len(s) + len(r) + len(o) + 48 for s, r, o in self.facts)
        deriv_b = sum((len(b) + 2) * 8 for b in self.deriv_bodies)
        return int(sys.getsizeof(self.fact_to_id) + fact_b + deriv_b)

    def forward_closure_ids(self, seed_ids: Iterable[int]) -> Set[int]:
        """Linear-time O(|C| + ||R||) Horn closure via Dowling-Gallier unit propagation."""
        closed: Set[int] = set(seed_ids)
        if not closed or self.num_derivations == 0:
            return closed
        rem: Dict[int, int] = {}
        q: deque[int] = deque(closed)
        while q:
            f = q.popleft()
            for d_id in self.prem_to_derivs[f]:
                c = rem.get(d_id)
                c = (len(self.deriv_bodies[d_id]) - 1) if c is None else (c - 1)
                rem[d_id] = c
                if c == 0:
                    h = self.deriv_heads[d_id]
                    if h not in closed:
                        closed.add(h)
                        q.append(h)
        return closed

    def extract_backward_cone(
        self, target_id: int, max_depth: Optional[int] = None, max_cone_size: Optional[int] = None
    ) -> Tuple[List[int], List[Tuple[Tuple[int, ...], int]], int]:
        """Extract local backward derivation cone Cone_R(target_id) in local coordinates.

        SECURITY NOTE: Passing non-None `max_depth` or `max_cone_size` truncates the cone and drops
        derivations crossing the truncation boundary, so lifted complements M_loc U (C \\ T) are NOT
        globally R-closed (violating Axioms A2/A3/A4_eps). Truncation is strictly reserved for heuristic
        non-CloPrice baselines (e.g., FGSV pool bounding) and bounded red-team search, and is forbidden
        in CloPrice cut-index builders (`build_prism_index`, `build_sparse_prism_index`, etc.).
        """
        if not self.head_to_derivs[target_id]:
            return [target_id], [], 0

        visited: Dict[int, int] = {target_id: 0}
        q: deque[Tuple[int, int]] = deque([(target_id, 0)])
        active_d_ids: List[int] = []
        seen_d: Set[int] = set()

        while q:
            h_id, depth = q.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            for d_id in self.head_to_derivs[h_id]:
                body = self.deriv_bodies[d_id]
                if max_cone_size is not None and (
                    len(visited) + sum(1 for p in body if p not in visited) > max_cone_size
                ):
                    continue
                if d_id not in seen_d:
                    seen_d.add(d_id)
                    active_d_ids.append(d_id)
                for p_id in body:
                    if p_id not in visited:
                        visited[p_id] = depth + 1
                        q.append((p_id, depth + 1))

        global_ids = sorted(visited.keys())
        g2l = {gid: idx for idx, gid in enumerate(global_ids)}
        local_derivs = [
            (tuple(g2l[p] for p in self.deriv_bodies[d_id]), g2l[self.deriv_heads[d_id]])
            for d_id in active_d_ids
            if all(p in g2l for p in self.deriv_bodies[d_id])
        ]
        return global_ids, local_derivs, g2l[target_id]

    def _ensure_duckdb(self):
        """Lazily initialize an embedded in-memory DuckDB relational store over canonical closure `C`."""
        if self._duckdb_con is not None:
            return self._duckdb_con
        if _duckdb is None:
            return None
        con = _duckdb.connect(":memory:")
        con.execute("CREATE TABLE facts (fid INTEGER, s VARCHAR, r VARCHAR, o VARCHAR)")
        if self.num_facts > 0:
            rows = [(i, s_e, r_e, o_e) for i, (s_e, r_e, o_e) in enumerate(self.facts)]
            con.executemany("INSERT INTO facts VALUES (?, ?, ?, ?)", rows)
        con.execute("CREATE INDEX idx_facts_rs ON facts (r, s)")
        con.execute("CREATE INDEX idx_facts_ro ON facts (r, o)")
        self._duckdb_con = con
        return con

    @staticmethod
    def _minimize_witness_antichain(raw_wits: List[FrozenSet[int]]) -> Tuple[Tuple[int, ...], ...]:
        """Exact antichain minimization in PosBool[C] with fast O(|W|) path when all witnesses have equal arity."""
        if not raw_wits:
            return ()
        uniq_set = set(raw_wits)
        if len(uniq_set) == 1:
            only = next(iter(uniq_set))
            return (tuple(sorted(only)),)
        lengths = {len(w) for w in uniq_set}
        if len(lengths) == 1:
            # Distinct sets of identical cardinality can NEVER be strict subsets of each other -> O(|W| log |W|)!
            return tuple(sorted(tuple(sorted(w)) for w in uniq_set))
        unique_wits = sorted(uniq_set, key=lambda s: (len(s), tuple(sorted(s))))
        minimal: List[FrozenSet[int]] = []
        for w in unique_wits:
            if not any(m_prev.issubset(w) for m_prev in minimal):
                minimal.append(w)
        return tuple(tuple(sorted(w)) for w in minimal)

    def evaluate_cq_duckdb_provenance(
        self,
        cq: ConjunctiveQuery,
        timing_out: Optional[Dict[str, float]] = None,
    ) -> CQProvenanceResult:
        """Execute a positive set-semantics Conjunctive Query via DuckDB's vectorized C++ SQL join engine
        with ZERO `max_bindings` truncation, extracting complete minimal Why-Provenance witnesses (Proposition 3.2).
        When `timing_out` is provided, populates microsecond timings for `sql_compile_us`, `sql_exec_us`,
        `provenance_extract_us`, and `total_us` (plus row/answer/witness counts).
        """
        if not cq.atoms:
            if timing_out is not None:
                timing_out.update(
                    {
                        "sql_compile_us": 0.0,
                        "sql_exec_us": 0.0,
                        "provenance_extract_us": 0.0,
                        "total_us": 0.0,
                        "num_sql_rows": 0,
                        "num_answers": 0,
                        "num_total_witnesses": 0,
                    }
                )
            return CQProvenanceResult((), (), ())
        con = self._ensure_duckdb()
        if con is None:
            return self.evaluate_cq_why_provenance(cq, allowed_fact_ids=None, max_bindings=None, engine="python")

        t0 = time.perf_counter_ns() if timing_out is not None else 0
        var_first_col: Dict[str, str] = {}
        from_clauses: List[str] = []
        where_clauses: List[str] = []
        params: List[str] = []

        for idx_a, (term_s, rel, term_o) in enumerate(cq.atoms):
            alias = f"f{idx_a}"
            from_clauses.append(f"facts AS {alias}")
            where_clauses.append(f"{alias}.r = ?")
            params.append(rel)

            if term_s.startswith("?"):
                if term_s in var_first_col:
                    where_clauses.append(f"{alias}.s = {var_first_col[term_s]}")
                else:
                    var_first_col[term_s] = f"{alias}.s"
            else:
                where_clauses.append(f"{alias}.s = ?")
                params.append(term_s)

            if term_o.startswith("?"):
                if term_o in var_first_col:
                    where_clauses.append(f"{alias}.o = {var_first_col[term_o]}")
                else:
                    var_first_col[term_o] = f"{alias}.o"
            else:
                where_clauses.append(f"{alias}.o = ?")
                params.append(term_o)

        head_cols = [var_first_col[hv] for hv in cq.head_vars]
        fid_cols = [f"f{idx_a}.fid" for idx_a in range(len(cq.atoms))]
        select_expr = ", ".join(head_cols + fid_cols)
        sql = f"SELECT {select_expr} FROM {', '.join(from_clauses)} WHERE {' AND '.join(where_clauses)}"
        t1 = time.perf_counter_ns() if timing_out is not None else 0
        rows = con.execute(sql, params).fetchall()
        t2 = time.perf_counter_ns() if timing_out is not None else 0
        if not rows:
            if timing_out is not None:
                timing_out.update(
                    {
                        "sql_compile_us": (t1 - t0) / 1000.0,
                        "sql_exec_us": (t2 - t1) / 1000.0,
                        "provenance_extract_us": 0.0,
                        "total_us": (t2 - t0) / 1000.0,
                        "num_sql_rows": 0,
                        "num_answers": 0,
                        "num_total_witnesses": 0,
                    }
                )
            return CQProvenanceResult((), (), ())

        n_h = len(cq.head_vars)
        ans_to_wits: Dict[Tuple[str, ...], List[FrozenSet[int]]] = defaultdict(list)
        all_fids: Set[int] = set()
        for row in rows:
            ans_tup = tuple(str(x) for x in row[:n_h])
            w_set = frozenset(int(x) for x in row[n_h:])
            ans_to_wits[ans_tup].append(w_set)
            all_fids.update(w_set)

        sorted_answers = sorted(ans_to_wits.keys())
        final_wits = [self._minimize_witness_antichain(ans_to_wits[ans_t]) for ans_t in sorted_answers]
        res = CQProvenanceResult(
            answers=tuple(sorted_answers),
            answer_witnesses=tuple(final_wits),
            union_fact_ids=tuple(sorted(all_fids)),
        )
        if timing_out is not None:
            t3 = time.perf_counter_ns()
            timing_out.update(
                {
                    "sql_compile_us": (t1 - t0) / 1000.0,
                    "sql_exec_us": (t2 - t1) / 1000.0,
                    "provenance_extract_us": (t3 - t2) / 1000.0,
                    "total_us": (t3 - t0) / 1000.0,
                    "num_sql_rows": int(len(rows)),
                    "num_answers": int(len(sorted_answers)),
                    "num_total_witnesses": int(sum(len(w) for w in final_wits)),
                }
            )
        return res

    def evaluate_cq_why_provenance(
        self,
        cq: ConjunctiveQuery,
        allowed_fact_ids: Optional[Set[int]] = None,
        max_bindings: Optional[int] = None,
        engine: str = "auto",
    ) -> CQProvenanceResult:
        """Evaluate a safe SPARQL BGP / Conjunctive Query over C (or a restricted world `allowed_fact_ids`)
        and return exact minimal Why-Provenance witness sets Wit(q, t; C) per answer tuple (Proposition 3.2).
        By default (`max_bindings=None`), NO intermediate bindings are ever truncated, and atoms are ordered
        selectivity-first so results are 100% invariant to syntactic triple-pattern reordering!
        """
        if not cq.atoms:
            return CQProvenanceResult((), (), ())

        if allowed_fact_ids is None and max_bindings is None and engine == "duckdb" and _duckdb is not None:
            return self.evaluate_cq_duckdb_provenance(cq)

        # Canonical selectivity-driven greedy join plan (100% invariant to input atom permutation!)
        rem_atoms = sorted(set(cq.atoms))
        bound_vars: Set[str] = set()
        planned_atoms: List[Tuple[str, str, str]] = []
        while rem_atoms:
            best_idx = 0
            best_key = (10**12, 10**12, ("", "", ""))
            for idx_c, (ts, rl, to) in enumerate(rem_atoms):
                s_b = (not ts.startswith("?")) or (ts in bound_vars)
                o_b = (not to.startswith("?")) or (to in bound_vars)
                rel_sz = len(self.rel_to_edges.get(rl, ()))
                if s_b and o_b:
                    rank = 0
                elif s_b or o_b:
                    rank = 1
                else:
                    rank = 2
                cand_k = (rank, rel_sz, (ts, rl, to))
                if cand_k < best_key:
                    best_key = cand_k
                    best_idx = idx_c
            chosen = rem_atoms.pop(best_idx)
            planned_atoms.append(chosen)
            if chosen[0].startswith("?"):
                bound_vars.add(chosen[0])
            if chosen[2].startswith("?"):
                bound_vars.add(chosen[2])

        bindings: List[Tuple[Dict[str, str], FrozenSet[int]]] = [({}, frozenset())]

        for term_s, rel, term_o in planned_atoms:
            s_is_var = term_s.startswith("?")
            o_is_var = term_o.startswith("?")
            next_bindings: List[Tuple[Dict[str, str], FrozenSet[int]]] = []

            for env, wit in bindings:
                s_bound = env.get(term_s) if s_is_var else term_s
                o_bound = env.get(term_o) if o_is_var else term_o

                if s_bound is not None and o_bound is not None:
                    fid = self.fact_to_id.get((s_bound, rel, o_bound))
                    if fid is not None and (allowed_fact_ids is None or fid in allowed_fact_ids):
                        next_bindings.append((env, wit | {fid}))
                elif s_bound is not None and o_bound is None:
                    for cand_o, fid in self.rel_src_index.get(rel, {}).get(s_bound, ()):
                        if allowed_fact_ids is not None and fid not in allowed_fact_ids:
                            continue
                        new_env = dict(env)
                        new_env[term_o] = cand_o
                        next_bindings.append((new_env, wit | {fid}))
                        if max_bindings is not None and len(next_bindings) >= max_bindings:
                            break
                elif s_bound is None and o_bound is not None:
                    for cand_s, fid in self.rel_dst_index.get(rel, {}).get(o_bound, ()):
                        if allowed_fact_ids is not None and fid not in allowed_fact_ids:
                            continue
                        new_env = dict(env)
                        new_env[term_s] = cand_s
                        next_bindings.append((new_env, wit | {fid}))
                        if max_bindings is not None and len(next_bindings) >= max_bindings:
                            break
                else:
                    for cand_s, cand_o, fid in self.rel_to_edges.get(rel, ()):
                        if allowed_fact_ids is not None and fid not in allowed_fact_ids:
                            continue
                        if term_s == term_o and cand_s != cand_o:
                            continue
                        new_env = dict(env)
                        new_env[term_s] = cand_s
                        new_env[term_o] = cand_o
                        next_bindings.append((new_env, wit | {fid}))
                        if max_bindings is not None and len(next_bindings) >= max_bindings:
                            break

                if max_bindings is not None and len(next_bindings) >= max_bindings:
                    break

            bindings = next_bindings
            if not bindings:
                return CQProvenanceResult((), (), ())

        ans_to_wits: Dict[Tuple[str, ...], List[FrozenSet[int]]] = defaultdict(list)
        all_fids: Set[int] = set()
        for env, wit in bindings:
            ans_tup = tuple(env[v] for v in cq.head_vars)
            ans_to_wits[ans_tup].append(wit)
            all_fids.update(wit)

        sorted_answers = sorted(ans_to_wits.keys())
        final_wits = [self._minimize_witness_antichain(ans_to_wits[ans_tup]) for ans_tup in sorted_answers]

        return CQProvenanceResult(
            answers=tuple(sorted_answers),
            answer_witnesses=tuple(final_wits),
            union_fact_ids=tuple(sorted(all_fids)),
        )


def _exact_dred_lost_ids_internal(
    kg: HornKG,
    rem_base_ids: Set[int],
    deleted_base_ids: Sequence[int],
) -> Set[int]:
    """Two-phase Delete-and-Rederive (Gupta et al., SIGMOD 1993) computing exact lost closure IDs
    `C_old \\ Cl_R(rem_base_ids)` in O(|cand_lost| + ||R_local||) time without scanning unaffected facts!
    """
    cand_lost: Set[int] = set()
    q_del: deque[int] = deque()
    for df in deleted_base_ids:
        df_i = int(df)
        if df_i not in rem_base_ids and df_i not in cand_lost:
            cand_lost.add(df_i)
            q_del.append(df_i)

    while q_del:
        u = q_del.popleft()
        for d_id in kg.prem_to_derivs[u]:
            h = kg.deriv_heads[d_id]
            if h not in rem_base_ids and h not in cand_lost:
                cand_lost.add(h)
                q_del.append(h)

    if not cand_lost:
        return set()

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

    return cand_lost - surviving


def apply_dynamic_edge_update(
    old_kg: HornKG,
    fo_rules: Sequence[FirstOrderHornRule],
    added_triples: Iterable[Triple] = (),
    deleted_triples: Iterable[Triple] = (),
) -> Tuple[HornKG, Set[Triple], Set[int]]:
    """Apply a dynamic batch update G_new = (G \\ Delta^-) U Delta^+ via TRUE INCREMENTAL DRed + Semi-Naive
    Delta Rule Grounding (Theorem 5.1(4))—NEVER recomputing `from_first_order_rules` or scratch Dowling-Gallier BFS!
    Returns `(new_kg, delta_closure_triples, affected_new_target_ids)` matching a full from-scratch rebuild 100%.
    """
    del_req = set(deleted_triples)
    add_req = set(added_triples)
    old_facts = old_kg.facts
    old_f2id = old_kg.fact_to_id

    # Compute updated base IDs in O(|Delta^-| + |Delta^+|) over old_kg.base_ids instead of converting all base facts to strings
    del_base_old_ids = {old_f2id[t] for t in del_req if t in old_f2id and old_f2id[t] in old_kg.base_ids} - {
        old_f2id[t] for t in add_req if t in old_f2id
    }
    retained_in_old_ids: Set[int] = (old_kg.base_ids - del_base_old_ids) | {
        old_f2id[t] for t in add_req if t in old_f2id
    }
    deleted_old_ids = sorted(del_base_old_ids)
    lost_old_ids: Set[int] = (
        _exact_dred_lost_ids_internal(old_kg, retained_in_old_ids, deleted_old_ids) if deleted_old_ids else set()
    )
    lost_triples: Set[Triple] = {old_facts[i] for i in lost_old_ids}

    brand_new_seeds = {t for t in add_req if (t not in old_f2id) or (old_f2id[t] in lost_old_ids)}
    eff_rules = _expand_star_k_rules(fo_rules) if fo_rules else ()

    # Filter surviving old integer derivations without string allocation
    surv_old_d_indices: List[int] = []
    changed_deriv_heads: Set[Triple] = set()
    old_bodies = old_kg.deriv_bodies
    old_heads = old_kg.deriv_heads
    if not lost_old_ids:
        surv_old_d_indices = list(range(len(old_bodies)))
    else:
        for d_idx, (b_ids, h_id) in enumerate(zip(old_bodies, old_heads)):
            if (h_id in lost_old_ids) or any(p in lost_old_ids for p in b_ids):
                changed_deriv_heads.add(old_facts[h_id])
            else:
                surv_old_d_indices.append(d_idx)

    # 2. Incremental semi-naive rule grounding strictly from newly introduced triples (exact over factored `eff_rules`)
    new_str_derivs: List[Tuple[Tuple[Triple, ...], Triple]] = []
    added_closure_triples: Set[Triple] = set()
    if brand_new_seeds and eff_rules:
        known_set: Set[Triple] = (set(old_facts) - lost_triples) | brand_new_seeds
        added_closure_triples |= brand_new_seeds
        rule_body_rels = {rb for r in eff_rules for rb in r.body_rels}
        known_src: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        known_dst: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        for r_rel in rule_body_rels:
            for s_e, o_list in old_kg.rel_src_index.get(r_rel, {}).items():
                kept_os = [o_e for o_e, fid in o_list if fid not in lost_old_ids]
                if kept_os:
                    known_src[r_rel][s_e] = kept_os
            for o_e, s_list in old_kg.rel_dst_index.get(r_rel, {}).items():
                kept_ss = [s_e for s_e, fid in s_list if fid not in lost_old_ids]
                if kept_ss:
                    known_dst[r_rel][o_e] = kept_ss

        delta_by_rel: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        for s, r, o in sorted(brand_new_seeds):
            if r in rule_body_rels:
                known_src[r][s].append(o)
                known_src[r][s].sort()
                known_dst[r][o].append(s)
                known_dst[r][o].sort()
            delta_by_rel[r].append((s, o))

        seen_new_pairs: Set[Tuple[Tuple[Triple, ...], Triple]] = set()
        while delta_by_rel:
            new_derived = _ground_rules_semi_naive_step(
                known_src, known_dst, delta_by_rel, eff_rules, known_set, seen_new_pairs, new_str_derivs
            )
            if not new_derived:
                break
            known_set |= new_derived
            added_closure_triples |= new_derived
            delta_by_rel = defaultdict(list)
            for s, r, o in sorted(new_derived):
                if r in rule_body_rels:
                    known_src[r][s].append(o)
                    known_src[r][s].sort()
                    known_dst[r][o].append(s)
                    known_dst[r][o].sort()
                delta_by_rel[r].append((s, o))
        for _, h_tr in new_str_derivs:
            changed_deriv_heads.add(h_tr)
    elif brand_new_seeds:
        added_closure_triples |= brand_new_seeds

    # Build sorted `new_facts` in O(|C|) via two-pointer merge of sorted surviving old_facts and sorted new_only_triples
    new_only_sorted = sorted(t for t in added_closure_triples if t not in old_f2id)
    re_added_lost = {old_f2id[t] for t in added_closure_triples if t in old_f2id}
    final_lost_old_ids = lost_old_ids - re_added_lost

    old_to_new = [-1] * len(old_facts)
    new_facts: List[Triple] = []
    j_new = 0
    n_new_only = len(new_only_sorted)
    for old_i, tr_old in enumerate(old_facts):
        if old_i in final_lost_old_ids:
            continue
        while j_new < n_new_only and new_only_sorted[j_new] < tr_old:
            new_facts.append(new_only_sorted[j_new])
            j_new += 1
        old_to_new[old_i] = len(new_facts)
        new_facts.append(tr_old)
    while j_new < n_new_only:
        new_facts.append(new_only_sorted[j_new])
        j_new += 1

    new_f2id: Dict[Triple, int] = {t: i for i, t in enumerate(new_facts)}
    new_base_ids: Set[int] = {
        old_to_new[oid] for oid in (old_kg.base_ids - del_base_old_ids) if old_to_new[oid] >= 0
    } | {new_f2id[t] for t in add_req if t in new_f2id}

    mapped_bodies: List[Tuple[int, ...]] = []
    mapped_heads: List[int] = []
    for d_idx in surv_old_d_indices:
        mapped_bodies.append(tuple(old_to_new[p] for p in old_bodies[d_idx]))
        mapped_heads.append(old_to_new[old_heads[d_idx]])

    if new_str_derivs:
        existing_deriv_set = set(zip(mapped_bodies, mapped_heads))
        for b_tr, h_tr in new_str_derivs:
            if h_tr not in new_f2id or not all(p_tr in new_f2id for p_tr in b_tr):
                continue
            b_ids_new = tuple(sorted({new_f2id[p_tr] for p_tr in b_tr}))
            h_id_new = new_f2id[h_tr]
            if h_id_new in b_ids_new:
                continue
            key_int = (b_ids_new, h_id_new)
            if key_int not in existing_deriv_set:
                existing_deriv_set.add(key_int)
                mapped_bodies.append(b_ids_new)
                mapped_heads.append(h_id_new)

    new_kg = HornKG._from_mapped_incremental(
        new_facts, new_f2id, new_base_ids, mapped_bodies, mapped_heads, fo_rules=fo_rules
    )
    delta_triples = {old_facts[i] for i in final_lost_old_ids} | set(new_only_sorted)

    seed_triples = (delta_triples | changed_deriv_heads) & set(new_f2id.keys())
    affected_ids: Set[int] = {new_f2id[t] for t in seed_triples}
    q_aff: deque[int] = deque(sorted(affected_ids))
    while q_aff:
        u = q_aff.popleft()
        for d_id in new_kg.prem_to_derivs[u]:
            h_id = new_kg.deriv_heads[d_id]
            if h_id not in affected_ids:
                affected_ids.add(h_id)
                q_aff.append(h_id)

    return new_kg, delta_triples, affected_ids


def mine_closed_horn_rules(
    triples: Sequence[Triple],
    min_support: int = 10,
    min_confidence: float = 0.85,
    max_rules: int = 120,
    max_pairs_per_rel: int = 10000,
    include_chain3: bool = True,
    seed: int = 42,
) -> List[FirstOrderHornRule]:
    """Mine high-confidence safe Horn rules (subrelation, inverse, 2-hop & 3-hop closed-path composition)
    from a real Knowledge Graph (AMIE 3 / AnyBURL closed-path semantics).
    """
    rng = np.random.default_rng(seed)
    rel_pairs: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    rel_out: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for s, r, o in triples:
        if s != o:
            rel_pairs[r].add((s, o))

    rel_sorted_pairs: Dict[str, List[Tuple[str, str]]] = {r: sorted(pairs) for r, pairs in rel_pairs.items()}
    for r, sorted_pairs in rel_sorted_pairs.items():
        for s, o in sorted_pairs:
            rel_out[r][s].append(o)

    mined: List[FirstOrderHornRule] = []
    rels = sorted(rel_pairs.keys())

    # 1. 1-hop subrelation & inverse rules
    for r1 in rels:
        p1 = rel_pairs[r1]
        if len(p1) < min_support:
            continue
        inv_p1 = {(o, s) for (s, o) in p1}
        for r2 in rels:
            p2 = rel_pairs[r2]
            if r1 != r2:
                sup_sub = len(p1 & p2)
                if sup_sub >= min_support:
                    conf = sup_sub / len(p1)
                    if conf >= min_confidence:
                        mined.append(FirstOrderHornRule("subrel", (r1,), r2, conf, sup_sub))
            sup_inv = len(inv_p1 & p2)
            if sup_inv >= min_support:
                conf = sup_inv / len(p1)
                if conf >= min_confidence:
                    mined.append(FirstOrderHornRule("inv", (r1,), r2, conf, sup_inv))

    # 2. 2-hop chain composition r1(X,Y) ^ r2(Y,Z) => r3(X,Z)
    cand_rels = sorted(rels, key=lambda r: (-len(rel_pairs[r]), r))[:120]
    for r1 in cand_rels:
        p1_list = rel_sorted_pairs[r1]
        if len(p1_list) < min_support:
            continue
        if len(p1_list) > max_pairs_per_rel:
            idx = rng.choice(len(p1_list), size=max_pairs_per_rel, replace=False)
            p1_sample = [p1_list[i] for i in idx]
        else:
            p1_sample = p1_list

        by_y: Dict[str, List[str]] = defaultdict(list)
        for x, y in p1_sample:
            by_y[y].append(x)

        for r2 in cand_rels:
            r2_map = rel_out[r2]
            common_ys = [y for y in by_y if y in r2_map]
            if not common_ys:
                continue
            composed: Set[Tuple[str, str]] = set()
            capped = False
            for y in common_ys:
                xs = by_y[y]
                zs = r2_map[y]
                if len(xs) * len(zs) > 2500:
                    xs = xs[:50]
                    zs = zs[:50]
                for x in xs:
                    for z in zs:
                        if x != z:
                            composed.add((x, z))
                            if len(composed) >= 25000:
                                capped = True
                                break
                    if capped:
                        break
                if capped:
                    break
            denom = len(composed)
            if denom < min_support:
                continue
            for r3 in cand_rels:
                p3 = rel_pairs[r3]
                if len(p3) < min_support:
                    continue
                sup = len(composed & p3)
                if sup >= min_support:
                    conf = sup / denom
                    if conf >= min_confidence:
                        mined.append(FirstOrderHornRule("chain2", (r1, r2), r3, conf, sup))

    # 3. Optional 3-hop chain composition r1(X,Y) ^ r2(Y,Z) ^ r3(Z,W) => r4(X,W)
    if include_chain3 and len(rels) <= 60:
        top3_rels = cand_rels[:24]
        for r1 in top3_rels:
            p1_list = rel_sorted_pairs[r1][:800]
            if len(p1_list) < min_support:
                continue
            for r2 in top3_rels[:16]:
                r2_map = rel_out[r2]
                two_hop: List[Tuple[str, str, str]] = []
                for x, y in p1_list:
                    for z in r2_map.get(y, ())[:12]:
                        if z != x:
                            two_hop.append((x, y, z))
                            if len(two_hop) >= 2500:
                                break
                    if len(two_hop) >= 2500:
                        break
                if len(two_hop) < min_support:
                    continue
                for r3 in top3_rels[:12]:
                    r3_map = rel_out[r3]
                    comp3: Set[Tuple[str, str]] = set()
                    for x, y, z in two_hop:
                        for w in r3_map.get(z, ())[:10]:
                            if w != x and w != y:
                                comp3.add((x, w))
                                if len(comp3) >= 8000:
                                    break
                        if len(comp3) >= 8000:
                            break
                    if len(comp3) < min_support:
                        continue
                    for r4 in top3_rels:
                        p4 = rel_pairs[r4]
                        sup3 = len(comp3 & p4)
                        if sup3 >= min_support:
                            conf3 = sup3 / len(comp3)
                            if conf3 >= min_confidence:
                                mined.append(FirstOrderHornRule("chain3", (r1, r2, r3), r4, conf3, sup3))

    mined.sort(key=lambda r: (-r.confidence, -r.support, len(r.body_rels), r.head_rel, r.body_rels))
    return mined[:max_rules]
