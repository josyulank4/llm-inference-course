"""Lesson 35 DEMO: route the easy, admit the rest.

Not every request needs the 13B. A difficulty router sends easy
traffic to a 3B model; admission control sheds deferrable work when
the fleet saturates so interactive SLOs survive. This lab prices
routing and admission on the golden workload. Deterministic,
offline, standard library only.

Usage:
    python3 -m lesson35.routelab --show
    python3 -m lesson35.routelab
"""
import sys

import servecommon as S

# Share of requests a 3B model answers at full quality, by kind.
EASY_SHARE = {"extract": 0.85, "support": 0.70, "chat": 0.60,
              "voice": 0.65, "summary": 0.45, "rag": 0.40,
              "code": 0.35, "agent": 0.20}
SMALL_COST = 0.23        # 3B serving cost vs 13B, per token
ROUTER_ACCURACY = 0.92   # hard requests correctly kept on the 13B
HARD_ON_SMALL_QUALITY = 0.82
DEFERRABLE = {"extract", "summary"}   # shed first under overload


def routed(kind):
    """(cost factor, quality) for one kind under the router."""
    easy = EASY_SHARE[kind]
    hard_misrouted = (1 - easy) * (1 - ROUTER_ACCURACY)
    small_share = easy + hard_misrouted
    cost = small_share * SMALL_COST + (1 - small_share) * 1.0
    quality = 1 - hard_misrouted * (1 - HARD_ON_SMALL_QUALITY)
    return cost, quality


def measure():
    base = S.aggregate(S.GOLDEN, S.ENGINEERED)
    weights = {k: sum(S.KIND_PROFILE[w["kind"]][0] * w["load"]
                      for w in S.GOLDEN if w["kind"] == k)
               for k in S.KINDS}
    tot = sum(weights.values())
    cost_factor = sum(routed(k)[0] * weights[k] for k in S.KINDS) / tot
    quality = sum(routed(k)[1] * weights[k] for k in S.KINDS) / tot
    # Admission: under the naive fleet's overload, shedding deferrable
    # kinds protects interactive windows. Measured on naive config:
    naive_all = S.aggregate(S.GOLDEN, S.NAIVE)
    protected = [w for w in S.GOLDEN if w["protected"]]
    naive_protected = S.aggregate(protected, S.NAIVE)
    shed = [w for w in S.GOLDEN if w["kind"] in DEFERRABLE]
    return {
        "base_cost": base["cost_per_m_out"],
        "routed_cost": base["cost_per_m_out"] * cost_factor,
        "cost_factor": cost_factor,
        "quality": quality,
        "naive_slo_all": naive_all["slo"],
        "naive_slo_protected": naive_protected["slo"],
        "deferrable_windows": len(shed),
        "per_kind": {k: routed(k) for k in S.KINDS},
    }


def show():
    print("=== THE ROUTER, AS SET ===")
    print("small model cost %.2fx, router accuracy %.2f"
          % (SMALL_COST, ROUTER_ACCURACY))
    for kind in S.KINDS:
        print("%-9s easy share %.2f" % (kind, EASY_SHARE[kind]))


def main():
    if "--show" in sys.argv:
        show()
        return
    r = measure()
    print("=== ROUTING AND ADMISSION, MEASURED ===")
    print("%-9s %10s %10s" % ("kind", "cost x", "quality"))
    for kind, (cost, qual) in r["per_kind"].items():
        print("%-9s %10.3f %10.3f" % (kind, cost, qual))
    print()
    print("engineered cost per M tokens: $%.2f -> routed $%.2f "
          "(factor %.3f), quality retained %.3f"
          % (r["base_cost"], r["routed_cost"], r["cost_factor"],
             r["quality"]))
    print("naive fleet SLO: all windows %.3f, protected kinds %.3f; "
          "%d deferrable windows shed first under overload"
          % (r["naive_slo_all"], r["naive_slo_protected"],
             r["deferrable_windows"]))
    print()
    print("Routing is a cost lever with a quality meter attached; "
          "admission is how the tail survives the spike.")
    print("routelab demo complete")


if __name__ == "__main__":
    main()
