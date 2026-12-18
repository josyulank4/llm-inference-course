"""Course 17 validator: frozen workload + per-lesson measured checks.

Run: python3 validate.py  ->  CHECKS n, FAILURES m, OVERALL: PASS/FAIL
Checks grow by four per DEMO lesson as modules land; each pins the
numbers the narration claims, so voice and code can never drift apart.
"""
import servecommon as S

FAILURES = []
CHECKS = [0]


def check(name, cond):
    CHECKS[0] += 1
    if not cond:
        FAILURES.append(name)
        print("FAIL", name)


def approx(a, b, tol):
    return abs(a - b) <= tol


def foundation():
    check("96 windows", len(S.WINDOWS) == 96)
    check("golden 64 held 32", len(S.GOLDEN) == 64 and len(S.HELD_BACK) == 32)
    check("8 kinds x 12", all(
        sum(1 for w in S.WINDOWS if w["kind"] == k) == 12 for k in S.KINDS))
    check("fingerprint pinned",
          S.fingerprint() ==
          "441926c7aaf3becfec807cba9c16b3e0b0b22291ce9102ec6f4874a96aa7e275")
    check("kv bytes/token 163840", S.KV_BYTES_PER_TOKEN == 163840)
    naive = S.aggregate(S.GOLDEN, S.NAIVE)
    eng = S.aggregate(S.GOLDEN, S.ENGINEERED)
    check("naive golden SLO ~0.415", approx(naive["slo"], 0.415, 0.01))
    check("engineered golden SLO ~0.991", approx(eng["slo"], 0.991, 0.01))
    check("naive cost/M ~1.45", approx(naive["cost_per_m_out"], 1.45, 0.05))
    check("engineered cost/M ~0.32", approx(eng["cost_per_m_out"], 0.32, 0.03))
    check("engineered ttft p95 under 700ms", eng["ttft_p95"] < 700)
    check("naive ttft p95 over 10s", naive["ttft_p95"] > 10000)


def lesson7():
    from lesson7 import servegap
    naive, eng = servegap.measure()
    check("l07 naive SLO 0.415", approx(naive["slo"], 0.415, 0.01))
    check("l07 engineered SLO 0.991", approx(eng["slo"], 0.991, 0.01))
    check("l07 cost ratio > 4x",
          naive["cost_per_m_out"] / eng["cost_per_m_out"] > 4)
    check("l07 windows met 18 vs 57",
          naive["windows_slo_met"] == 18 and eng["windows_slo_met"] == 57)


def lesson11():
    from lesson11 import phaselab
    rows = phaselab.measure()
    check("l11 colocated stalls over 50ms exist",
          rows["colocated"]["stalls_over_50ms"] >= 20)
    check("l11 chunked p99 under 40ms",
          rows["chunked"]["tpot_p99"] < 40)
    check("l11 disaggregated stalls zero",
          rows["disaggregated"]["stalls_over_50ms"] == 0)
    check("l11 disaggregated TTFT pays transfer",
          rows["disaggregated"]["ttft"] > rows["colocated"]["ttft"])


def lesson15():
    from lesson15 import batchlab
    rows = batchlab.measure()
    check("l15 continuous util > 0.7", rows["continuous-32"]["util"] > 0.7)
    check("l15 static-32 util < 0.6", rows["static-32"]["util"] < 0.6)
    check("l15 continuous tok/s beats static-8",
          rows["continuous-32"]["tok_s"] > rows["static-8"]["tok_s"])
    check("l15 continuous p95 latency lowest",
          rows["continuous-32"]["lat_p95"] < rows["static-32"]["lat_p95"])


def lesson19():
    from lesson19 import kvcache
    rows = kvcache.measure()
    check("l19 contiguous admits under 60",
          rows["contiguous"]["admitted"] < 60)
    check("l19 paged admits over 2.5x contiguous",
          rows["paged"]["admitted"] > 2.5 * rows["contiguous"]["admitted"])
    check("l19 prefix beats paged",
          rows["paged+prefix"]["admitted"] > rows["paged"]["admitted"])
    check("l19 capacity tokens pinned",
          kvcache.capacity_tokens() == 366210)


def lesson23():
    from lesson23 import quantlab
    rows = quantlab.measure()
    check("l23 fp8 step faster than bf16",
          rows["fp8"]["step_ms"] < rows["bf16"]["step_ms"])
    check("l23 int4 KV tokens over 400k",
          rows["int4"]["kv_tokens"] > 400000)
    check("l23 fp8 agent quality over 0.99",
          rows["fp8"]["quality_agent"] > 0.99)
    check("l23 int4 agent quality under 0.95",
          rows["int4"]["quality_agent"] < 0.95)


def lesson27():
    from lesson27 import speclab
    rows = speclab.measure()
    check("l27 extract speedup over 2.5x",
          rows["extract"]["best_speedup"] > 2.5)
    check("l27 agent speedup under 1.7x",
          rows["agent"]["best_speedup"] < 1.7)
    check("l27 sim matches formula at k=4",
          approx(rows["chat"]["sim_tokens_k4"],
                 rows["chat"]["formula_tokens_k4"], 0.05))
    check("l27 best k grows with acceptance",
          rows["extract"]["best_k"] >= rows["agent"]["best_k"])


def lesson31():
    from lesson31 import parallellab
    rows = parallellab.measure()
    check("l31 TP4 step faster than TP1",
          rows[4]["step_ms"] < rows[1]["step_ms"])
    check("l31 tok/s per GPU falls with TP",
          rows[8]["tok_s_per_gpu"] < rows[1]["tok_s_per_gpu"])
    check("l31 PCIe TP8 slower than NVLink TP4",
          rows[8]["step_pcie_ms"] > rows[4]["step_ms"])
    check("l31 PP efficiency rises with microbatches",
          rows["pp"][(4, 32)] > rows["pp"][(4, 4)])


def lesson35():
    from lesson35 import routelab
    r = routelab.measure()
    check("l35 routed cost factor under 0.65", r["cost_factor"] < 0.65)
    check("l35 quality retained over 0.99", r["quality"] > 0.99)
    check("l35 extract routes cheapest",
          r["per_kind"]["extract"][0] < r["per_kind"]["agent"][0])
    check("l35 deferrable windows counted",
          r["deferrable_windows"] == 16)


def lesson39():
    from lesson39 import scalelab
    rows = scalelab.measure()
    check("l39 cpu violations worst",
          rows["cpu"]["violation_minutes"]
          > rows["queue"]["violation_minutes"])
    check("l39 queue violations under 20",
          rows["queue"]["violation_minutes"] < 20)
    check("l39 kv violations under cpu",
          rows["kv"]["violation_minutes"]
          < rows["cpu"]["violation_minutes"])
    check("l39 queue cheapest of the three signals",
          rows["queue"]["replica_minutes"]
          < rows["cpu"]["replica_minutes"])


def lesson43():
    from lesson43 import costtail
    rows = costtail.measure()
    check("l43 naive true cost over 20x routed",
          rows[0]["true_cost_per_m"] > 20 * rows[2]["true_cost_per_m"])
    check("l43 routed cheapest per M",
          rows[2]["cost_per_m"] < rows[1]["cost_per_m"])
    check("l43 goodput cost exceeds token cost",
          rows[0]["goodput_cost"] > rows[0]["cost_per_m"])
    check("l43 engineered SLO 0.991",
          approx(rows[1]["slo"], 0.991, 0.01))


def lesson50():
    from lesson50 import servestack
    r = servestack.measure()
    check("l50 stack SLO 0.991",
          approx(r["engineered"]["slo"], 0.991, 0.01))
    check("l50 routed cost under $0.20", r["routed_cost"] < 0.20)
    check("l50 quality retained over 0.99", r["quality"] > 0.99)
    check("l50 fewer GPUs than naive",
          r["engineered"]["avg_gpus"] < r["naive"]["avg_gpus"])


def lesson51():
    from lesson51 import servestack
    r = servestack.measure()
    check("l51 verdict READY", r["verdict"] == "READY")
    check("l51 held-back SLO over 0.95", r["engineered"]["slo"] > 0.95)
    check("l51 margin over naive over 0.40",
          r["engineered"]["slo"] - r["naive"]["slo"] > 0.40)
    check("l51 generalisation gap under 0.02",
          abs(r["generalisation_gap"]) < 0.02)


def main():
    foundation()
    lesson7()
    lesson11()
    lesson15()
    lesson19()
    lesson23()
    lesson27()
    lesson31()
    lesson35()
    lesson39()
    lesson43()
    lesson50()
    lesson51()
    print("CHECKS", CHECKS[0], "FAILURES", len(FAILURES))
    print("OVERALL:", "PASS" if not FAILURES else "FAIL")
    raise SystemExit(0 if not FAILURES else 1)


if __name__ == "__main__":
    main()
