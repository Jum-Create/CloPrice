"""Rational verifier for workload upper bounds on the full safe class.

An entry (u, I, T, multiplier) asserts that joining the requests in I
entails u. The caller supplies a predicate that verifies each entailment.
An empty T denotes a price inequality. A nonempty T gives the thresholds
for the corresponding implication. All ratios are interpreted exactly.
This module does not import an LP solver, an index or a pricing routine.
"""
from collections import defaultdict
from fractions import Fraction as F


def _amount(value):
    # Fixed-width integer scalars can overflow even inside Fraction. Always
    # canonicalize both components to arbitrary-precision Python integers.
    value = value.item() if hasattr(value, "item") else value
    q = F(value)
    return F(int(q.numerator), int(q.denominator))


def rational(pair):
    if len(pair) != 2 or any(type(t) is not int for t in pair) or pair[1] <= 0:
        raise ValueError("Expected a pair of integers with positive denominator")
    return F(*pair)


def upper_bound(groups, alpha, eps, terms, entails):
    """Groups in fixed order contain (ceiling, unnormalized weight) pairs."""
    alpha, eps = _amount(alpha), _amount(eps)
    rows = [[(_amount(v), _amount(w)) for v, w in observations] for observations in groups]
    if not (0 <= alpha <= 1 and eps >= 0 and rows and all(rows)):
        raise ValueError("Invalid profile or policy")
    if any(v < 0 or w < 0 for obs in rows for v, w in obs):
        raise ValueError("Negative ceiling or weight")
    total = sum(w for obs in rows for v, w in obs)
    if not total:
        raise ValueError("No positive weights")
    top = max(v for obs in rows for v, w in obs)
    def valid(j):
        return type(j) is int and 0 <= j < len(rows)
    slopes = [F(0) for _ in rows]
    shifts = [defaultdict(F) for _ in rows]
    offset = F(0)
    for u, support, levels, weight in terms:
        if (not valid(u) or not support or any(not valid(i) for i in support)
                or u in support or len(set(support)) != len(support)):
            raise ValueError("Invalid target or cover")
        if not entails(u, tuple(support)):
            raise ValueError("No proof of the workload cover")
        theta = rational(weight)
        if theta < 0:
            raise ValueError("Negative multiplier")
        b = eps if len(support) > 1 else F(0)
        if levels:
            cuts = list(map(rational, levels))
            if len(cuts) != len(support) or any(t < 0 for t in cuts):
                raise ValueError("Invalid thresholds")
            shifts[u][b + sum(cuts)] -= theta
            for i, t in zip(support, cuts):
                shifts[i][t] += theta
        else:
            offset += b * theta
            slopes[u] -= theta
            for i in support:
                slopes[i] += theta

    for obs, slope, steps in zip(rows, slopes, shifts):
        # The initial affine function serves all rows. At a breakpoint
        # the sale at equality still counts and a strict step has not fired.
        mass = defaultdict(F)
        intercept = F(0)
        for v, w in obs:
            m = w / total
            mass[v] += m
            slope += alpha * m
            intercept += (1 - alpha) * v * m
        best = None
        for t in sorted({F(0), top} | set(mass) | {k for k in steps if k <= top}):
            at = slope * t + intercept
            best = at if best is None else max(at, best)
            if t < top:
                slope -= alpha * mass[t]
                intercept += steps[t] - (1 - alpha) * t * mass[t]
                # Strict steps and lost sales act together on the right.
                best = max(best, slope * t + intercept)
        offset += best
    return offset


def self_test():
    from itertools import product

    def implies(u, I):
        return (u, I) in ((2, (0, 1)), (0, (2,)), (1, (2,)))

    # a AND b entails c. Query 2 buys both a and b and also entails c.
    groups = [[(0, 1), (2, 1)], [(1, 2)], [(3, 4), (5, 1)]]
    tests = [[], [(2, [0, 1], [], (2, 9))],
             [(2, [0, 1], [(2, 1), (1, 1)], (3, 5))],
             [(0, [2], [(0, 1)], (9, 5)), (2, [0, 1], [], (11, 7))],
             [(1, [2], [(3, 1)], (5, 7)), (2, [0, 1], [(0, 1), (1, 2)], (1, 5)),
              (0, [2], [], (1, 6))]]
    count = 0
    for cap, alpha in product((0, F(1, 2), 2), (0, F(29, 50), 1)):
        bounds = [upper_bound(groups, alpha, cap, terms, implies) for terms in tests]
        for p in product((F(k, 2) for k in range(11)), repeat=3):
            if not max(p[:2]) <= p[2] <= sum(p[:2]) + cap:
                continue
            score = sum(w * (alpha * x + (1-alpha) * v) for x, obs in zip(p, groups)
                        for v, w in obs if x <= v) / 9
            assert min(bounds) >= score
            count += len(bounds)
    # A positive strict step at zero followed by a negative slope can have
    # its supremum only at the right limit. The contribution of query 2
    # is 9/5 there. Query 0 pays the compensating step only above zero.
    rows = [[(0, 1)], [(0, 1)], [(1, 1)]]
    terms = [(0, [2], [(0, 1)], (9, 5)), (2, [0, 1], [], (11, 7))]
    assert upper_bound(rows, 1, 0, terms, implies) == F(9, 5) + F(11, 7)
    # The jump strictly above the highest ceiling is outside the domain.
    assert upper_bound(rows, 1, 0, [(1, [2], [(1, 1)], (1, 2))], implies) == F(1, 3)
    assert upper_bound([[(0, 1)]], 1, 0, [], implies) == 0
    assert upper_bound([[(2**53, 1)]], F(29, 50), 0, [], implies) == 2**53
    assert upper_bound([[(1, 2**62)], [(1, 2**62)]], 1, 0, [], implies) == 1
    for bad in ((1, [0], [], (1, 2)), (2, [0, 1], [], (-1, 2)),
                (0, [2], [(-1, 2)], (1, 3)), (2, [0, 1], [(0, 1)], (1, 2)),
                (2, [0, 1], [], (1, 0)), (0, [0], [], (1, 3))):
        try:
            upper_bound(groups, 1, 1, [bad], implies)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted a malformed certificate: {bad}")
    return count


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print("Exact workload bounds checked against", self_test(), "feasible score comparisons.")

