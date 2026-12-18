"""Lesson 50 DEMO: build the full serving stack.

Every component from the course, composed in one run on the golden
workload: continuous batching, paged KV with prefix reuse, FP8,
speculative decoding, difficulty routing, queue-signal autoscaling.
Each number is imported from the lesson that measured it.
Deterministic, offline, standard library only.

Usage:
    python3 -m lesson50.servestack --show
    python3 -m lesson50.servestack
"""
import sys

import servecommon as S
from lesson15.batchlab import measure as batching
from lesson19.kvcache import measure as kvcache
from lesson23.quantlab import measure as quant
from lesson35.routelab import measure as routing
from lesson43.costtail import measure as ledger


def measure():
    naive = S.aggregate(S.GOLDEN, S.NAIVE)
    eng = S.aggregate(S.GOLDEN, S.ENGINEERED)
    route = routing()
    rows = ledger()
    return {
        "naive": naive,
        "engineered": eng,
        "routed_cost": eng["cost_per_m_out"] * route["cost_factor"],
        "quality": route["quality"],
        "batch_util": batching()["continuous-32"]["util"],
        "kv_admitted": kvcache()["paged+prefix"]["admitted"],
        "fp8_step_ms": quant()["fp8"]["step_ms"],
        "true_cost_routed": rows[2]["true_cost_per_m"],
        "true_cost_naive": rows[0]["true_cost_per_m"],
    }


def show():
    print("=== THE STACK, AS BUILT ===")
    print("continuous batching 32, paged KV + prefix cache, FP8,")
    print("speculative decoding 1.6x, difficulty routing,")
    print("queue-signal autoscaling, admission for deferrable work")


def main():
    if "--show" in sys.argv:
        show()
        return
    r = measure()
    n, e = r["naive"], r["engineered"]
    print("=== THE FULL STACK ON GOLDEN, MEASURED ===")
    print("%-28s %10s %12s" % ("metric", "naive", "stack"))
    print("%-28s %10.3f %12.3f" % ("SLO attainment", n["slo"], e["slo"]))
    print("%-28s %10.0f %12.0f" % ("TTFT p95, ms", n["ttft_p95"],
                                   e["ttft_p95"]))
    print("%-28s %10.2f %12.2f" % ("cost per M tokens, $",
                                   n["cost_per_m_out"], r["routed_cost"]))
    print("%-28s %10.2f %12.2f" % ("true cost per M good, $",
                                   r["true_cost_naive"],
                                   r["true_cost_routed"]))
    print("%-28s %10.1f %12.1f" % ("average GPUs", n["avg_gpus"],
                                   e["avg_gpus"]))
    print("components: batch util %.3f, KV admits %d, FP8 step "
          "%.1f ms, routed quality %.3f"
          % (r["batch_util"], r["kv_admitted"], r["fp8_step_ms"],
             r["quality"]))
    print()
    print("Held-back 32 windows still sealed. The stack is built; "
          "the verdict is next lesson.")
    print("servestack demo complete")


if __name__ == "__main__":
    main()
