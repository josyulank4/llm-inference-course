"""Lesson 43 DEMO: price the tail.

Cost per million tokens is the vanity metric; cost per million
SLO-met tokens -- goodput -- is the bill. This lab builds the ledger
for the naive fleet, the engineered stack, and the routed stack,
including the tail: p95/p99 latency and the support cost of every
SLO breach. Deterministic, offline, standard library only.

Usage:
    python3 -m lesson43.costtail --show
    python3 -m lesson43.costtail
"""
import sys

import servecommon as S
from lesson35.routelab import measure as routing

BREACH_COST_USD = 0.02    # support/refund cost per SLO-breached request
REQUESTS_PER_M_OUT = 3200  # at ~312 output tokens per request


def ledger(name, agg, cost_factor=1.0):
    cost_m = agg["cost_per_m_out"] * cost_factor
    goodput_cost = cost_m / max(agg["slo"], 0.01)
    breaches_per_m = (1 - agg["slo"]) * REQUESTS_PER_M_OUT
    breach_usd = breaches_per_m * BREACH_COST_USD
    return {
        "name": name,
        "slo": agg["slo"],
        "ttft_p95": agg["ttft_p95"],
        "cost_per_m": cost_m,
        "goodput_cost": goodput_cost,
        "breach_usd_per_m": breach_usd,
        "true_cost_per_m": goodput_cost + breach_usd,
    }


def measure():
    naive = S.aggregate(S.GOLDEN, S.NAIVE)
    eng = S.aggregate(S.GOLDEN, S.ENGINEERED)
    route = routing()
    return [
        ledger("naive", naive),
        ledger("engineered", eng),
        ledger("routed", eng, route["cost_factor"]),
    ]


def show():
    print("=== THE LEDGER, AS SET ===")
    print("breach cost $%.2f/request, %d requests per M output tokens"
          % (BREACH_COST_USD, REQUESTS_PER_M_OUT))
    print("GPU $%.2f/hour, golden 64 windows" % S.GPU_USD_PER_HOUR)


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== COST AND TAIL, MEASURED ===")
    print("%-12s %7s %10s %10s %11s %11s" % ("stack", "SLO",
          "TTFT p95", "$/M tok", "$/M good", "true $/M"))
    for r in rows:
        print("%-12s %7.3f %10.0f %10.2f %11.2f %11.2f" % (
            r["name"], r["slo"], r["ttft_p95"], r["cost_per_m"],
            r["goodput_cost"], r["true_cost_per_m"]))
    print()
    print("The naive fleet looks 4.5x dearer per token and is "
          "orders of magnitude dearer per good token: the tail "
          "is where the money was.")
    print("costtail demo complete")


if __name__ == "__main__":
    main()
