"""Lesson 51 DEMO: production readiness review, the held-back verdict.

The held-back 32 traffic windows are opened exactly once, against
criteria declared before opening: SLO attainment at least 0.95,
TTFT p95 at most 1000 ms, routed cost at most $0.25 per million
tokens, and a margin over the naive server above 0.40. Weaknesses
are printed, not hidden. Deterministic, offline, stdlib only.

Usage:
    python3 -m lesson51.servestack --show
    python3 -m lesson51.servestack
"""
import sys

import servecommon as S
from lesson35.routelab import measure as routing

CRITERIA = {"slo_min": 0.95, "ttft_p95_max": 1000.0,
            "cost_max": 0.25, "margin_min": 0.40}


def measure():
    naive = S.aggregate(S.HELD_BACK, S.NAIVE)
    eng = S.aggregate(S.HELD_BACK, S.ENGINEERED)
    golden = S.aggregate(S.GOLDEN, S.ENGINEERED)
    routed_cost = eng["cost_per_m_out"] * routing()["cost_factor"]
    by_kind = {}
    for kind in S.KINDS:
        wins = [w for w in S.HELD_BACK if w["kind"] == kind]
        by_kind[kind] = S.aggregate(wins, S.ENGINEERED)["slo"]
    verdict = (eng["slo"] >= CRITERIA["slo_min"]
               and eng["ttft_p95"] <= CRITERIA["ttft_p95_max"]
               and routed_cost <= CRITERIA["cost_max"]
               and eng["slo"] - naive["slo"] >= CRITERIA["margin_min"])
    return {
        "naive": naive, "engineered": eng, "routed_cost": routed_cost,
        "by_kind": by_kind,
        "weakest": min(by_kind, key=by_kind.get),
        "generalisation_gap": golden["slo"] - eng["slo"],
        "verdict": "READY" if verdict else "NOT READY",
    }


def show():
    print("=== THE CRITERIA, DECLARED BEFORE OPENING ===")
    print("SLO >= %.2f, TTFT p95 <= %.0f ms, routed cost <= $%.2f/M,"
          % (CRITERIA["slo_min"], CRITERIA["ttft_p95_max"],
             CRITERIA["cost_max"]))
    print("margin over naive >= %.2f, held-back 32 windows"
          % CRITERIA["margin_min"])


def main():
    if "--show" in sys.argv:
        show()
        return
    r = measure()
    n, e = r["naive"], r["engineered"]
    print("=== HELD-BACK VERDICT, MEASURED ONCE ===")
    print("%-28s %10s %12s" % ("metric", "naive", "stack"))
    print("%-28s %10.3f %12.3f" % ("SLO attainment", n["slo"], e["slo"]))
    print("%-28s %10.0f %12.0f" % ("TTFT p95, ms", n["ttft_p95"],
                                   e["ttft_p95"]))
    print("%-28s %10.2f %12.2f" % ("routed cost per M, $",
                                   n["cost_per_m_out"], r["routed_cost"]))
    print("weakest kind: %s at %.3f SLO; generalisation gap %+.3f"
          % (r["weakest"], r["by_kind"][r["weakest"]],
             r["generalisation_gap"]))
    print("windows meeting SLO: naive %d of 32, stack %d of 32"
          % (n["windows_slo_met"], e["windows_slo_met"]))
    print()
    print("VERDICT: %s" % r["verdict"])
    print("servestack demo complete")


if __name__ == "__main__":
    main()
