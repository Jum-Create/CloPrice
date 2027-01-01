#!/usr/bin/env python3
"""Offline verification of the 10-seed composite multi-rule workload (exp13_formal12.json)
and exact Galois-complete clipped-Posiform control (exp13_clipped3_exact.json)."""
import json
import math
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parent / "results"
T9 = 2.2621571627409915


def ci95(x):
    a = np.asarray(x, float)
    m = float(np.mean(a))
    sd = float(np.std(a, ddof=1))
    hw = T9 * sd / math.sqrt(len(a))
    return m, sd, m - hw, m + hw


def verify_formal():
    d = json.loads((RES / "exp13_formal12.json").read_text(encoding="utf-8"))
    json.dumps(d, allow_nan=False)
    assert len(d["seeds"]) == 20
    for s in d["seeds"]:
        ih = {a["index_hash"] for a in s["arms"]}
        assert len(ih) == 1
        by_wc = {}
        for a in s["arms"]:
            by_wc.setdefault((a["singleton_reps"], a["cap_mult"]), {})[a["regime"]] = a
        for pair in by_wc.values():
            sat, add = pair["saturating"], pair["additive"]
            assert sat["index_hash"] == add["index_hash"]
            assert sat["dict_hash"] == add["dict_hash"]
            assert sat["eps"] == add["eps"]
            assert sat["m_final"] == add["m_final"]
            assert sat["uniq_closures"] == add["uniq_closures"]
    arms = [a for s in d["seeds"] for a in s["arms"]]
    assert len(arms) == 160
    # Verify headline cap=0.8 w=3 saturating & interaction numbers
    for ds, exp_mp, exp_int in (("UMLS", 0.198, 0.200), ("FB15k-237", 0.385, 0.396)):
        sat = [a for a in arms if a["dataset"] == ds and a["cap_mult"] == 0.8 and a["singleton_reps"] == 3 and a["regime"] == "saturating"]
        add = [a for a in arms if a["dataset"] == ds and a["cap_mult"] == 0.8 and a["singleton_reps"] == 3 and a["regime"] == "additive"]
        assert len(sat) == len(add) == 10
        assert all(a["ub_tight"] and a["fits"]["ME"]["status"] == 0 and a["fits"]["Pos"]["status"] == 0 for a in sat)
        diff_sat = np.array([a["fits"]["ME"]["test_menu_rev"] - a["fits"]["Pos"]["test_menu_rev"] for a in sat])
        diff_add = np.array([a["fits"]["ME"]["test_menu_rev"] - a["fits"]["Pos"]["test_menu_rev"] for a in add])
        assert all(diff_sat > 1e-6)
        m_sat, _, lo_sat, _ = ci95(diff_sat)
        m_int, _, lo_int, _ = ci95(diff_sat - diff_add)
        assert abs(round(m_sat, 3) - exp_mp) <= 0.001, (ds, m_sat)
        assert abs(round(m_int, 3) - exp_int) <= 0.001, (ds, m_int)
        assert lo_sat > 0 and lo_int > 0


def verify_clipped():
    d = json.loads((RES / "exp13_clipped3_exact.json").read_text(encoding="utf-8"))
    json.dumps(d, allow_nan=False)
    arms = [a for s in d["seeds"] for a in s["arms"]]
    assert len(arms) == 80
    assert all(a["fits"]["PosClip"]["status"] == 0 for a in arms)
    # cap=0.8 saturating: exact tie with PosClip
    for ds in ("UMLS", "FB15k-237"):
        sub08 = [a for a in arms if a["dataset"] == ds and a["cap_mult"] == 0.8 and a["regime"] == "saturating"]
        assert all(abs(a["fits"]["ME"]["test_menu_rev"] - a["fits"]["PosClip"]["test_menu_rev"]) <= 1e-6 for a in sub08)
        sat16 = [a for a in arms if a["dataset"] == ds and a["cap_mult"] == 1.6 and a["regime"] == "saturating"]
        add16 = [a for a in arms if a["dataset"] == ds and a["cap_mult"] == 1.6 and a["regime"] == "additive"]
        assert all(abs(a["fits"]["ME"]["test_menu_rev"] - a["fits"]["PosClip"]["test_menu_rev"]) <= 1e-6 for a in add16)
        dr = np.array([a["fits"]["ME"]["test_menu_rev"] - a["fits"]["PosClip"]["test_menu_rev"] for a in sat16])
        dj = np.array([a["fits"]["ME"]["train_j_num"] - a["fits"]["PosClip"]["train_j_num"] for a in sat16])
        assert ci95(dr)[2] > 0 and ci95(dj)[2] > 0


if __name__ == "__main__":
    verify_formal()
    verify_clipped()
    print("PASS: exp13_formal12 (160 arms) and exp13_clipped3_exact (80 arms) verified.")
