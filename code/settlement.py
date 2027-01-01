"""Optional exact settlement of a fixed, valid SBMS-ME index on fact bundles.

Interpret each retained binary64 coefficient as its exact rational value.
The immutable pricing epoch and globally closed cuts are assumptions, just as
for the floating-point scorer. No claim about the MILP dual is made here.
"""
from fractions import Fraction
from math import lcm
from operator import index


def _amount(value):
    # Convert NumPy integer scalars to Python integers before rational arithmetic.
    value = value.item() if hasattr(value, "item") else value
    q = Fraction(value)
    # Fractions constructed with NumPy integers can retain fixed-width
    # components, even after Fraction(q). Use arbitrary precision throughout.
    q = Fraction(int(q.numerator), int(q.denominator))
    if q < 0:
        raise ValueError("Prices and ceilings must be nonnegative")
    return q


def retention_scale(ceilings, *, units_per_dollar=100, tolerance=Fraction(1, 10**6)):
    """Choose one discount for a complete epoch, using training ceilings alone.

    Optional. To retain a sale within tolerance, its ceiling needs to cover at
    least one unit. A smaller ceiling can force the scale to zero, so require
    explicit handling by the caller instead of silently making all quotes free.
    """
    units = index(units_per_dollar)
    if units < 1:
        raise ValueError("Use a positive integer number of units per dollar")
    eta = _amount(tolerance)
    scale = Fraction(1)
    for value in ceilings:
        v = _amount(value)
        affordable = int(v * units)
        if not affordable:
            raise ValueError("Choose finer units or omit the optional retention scale")
        scale = min(scale, affordable / (units * (v + eta)))
    return scale


def _bitmap(words):
    return sum(int(w) << (64*j) for j,w in enumerate(words))


class ExactSettlement:
    """Snapshot a fitted ME price. All quotes from one snapshot share one scale.

    Use exact_ids for the mathematical price before scaling. charge_ids gives
    an integer in the chosen currency units, including the optional discount.
    Account balances, sums of charges and comparisons should stay integral.
    """

    def __init__(self, pricer, *, units_per_dollar=100, scale=1):
        if pricer.synergy_mode != "maxitive" or pricer.syn_cap is None:
            raise ValueError("A capped SBMS-ME index is required")
        self._units = index(units_per_dollar)
        self._scale = _amount(scale)
        if self._units < 1 or self._scale > 1:
            raise ValueError("Use positive units and a scale in [0,1]")
        # Independent copy: later refits and incremental updates belong to a new epoch.
        self._masks = pricer.masks.copy()
        self._masks.setflags(write=False)
        cap = _amount(pricer.syn_cap)
        weights = tuple(map(_amount, pricer.weights))
        features = [(_bitmap(row),_amount(beta),_amount(beta)*_amount(b))
                    for row,beta,b in zip(pricer.sub_group_masks,pricer.sub_betas,
                                           pricer.sub_caps,strict=True)]
        jumps = [(_bitmap(row),min(cap,_amount(value))) for row,value in
                 zip(pricer.virt_masks,pricer.gamma,strict=True)]
        if any(not mask for mask,_ in jumps):
            raise ValueError("A premium may not fire at the empty signature")
        # A common integer denominator works even for nonintegral group caps.
        den = 1
        for q in (*weights, *(x for _,b,c in features for x in (b,c)), *(v for _,v in jumps)):
            den = lcm(den, q.denominator)
        self._den = den
        self._linear = tuple(int(w*den) for w in weights)
        self._groups = tuple((mask,int(b*den),int(c*den)) for mask,b,c in features)
        self._jumps = tuple(sorted(((mask,int(v*den)) for mask,v in jumps),
                                   key=lambda j: -j[1]))
        self._num = self._units * self._scale.numerator
        self._div = self._den * self._scale.denominator

    def signature(self, fact_ids):
        z = 0
        for fid in fact_ids:
            i = index(fid)
            if not 0 <= i < len(self._masks):
                raise IndexError("Fact is outside the pricing epoch")
            z |= _bitmap(self._masks[i])
        return z

    def _components(self, z):
        base = 0
        bits = z
        while bits:
            bit = bits & -bits
            base += self._linear[bit.bit_length()-1]
            bits ^= bit
        for mask,weight,limit in self._groups:
            base += min(weight * (z & mask).bit_count(), limit)
        premium = next((v for mask,v in self._jumps if z & mask == mask), 0)
        return base,premium

    def exact_ids(self, fact_ids):
        base,premium = self._components(self.signature(fact_ids))
        return Fraction(base+premium, self._den)

    def charge_ids(self, fact_ids):
        base,premium = self._components(self.signature(fact_ids))
        # Ceiling of a subadditive base is subadditive. Flooring the monotone
        # premium keeps it monotone and at or below the declared split cap.
        return (base*self._num + self._div-1)//self._div + (premium*self._num)//self._div
