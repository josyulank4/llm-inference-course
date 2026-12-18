"""Lesson 7 DEMO: the serving gap, measured.

Runs the naive server and the engineered stack over the same frozen
golden workload (64 traffic windows) and reports the gap in SLO
attainment, p95 time-to-first-token, and cost per million output
tokens. Deterministic, offline, standard library only.

Usage:
    python3 -m lesson7.servegap --show   # print the two configurations
    python3 -m lesson7.servegap          # measure the gap
"""
import sys

import servecommon as S


def show():
    print("=== THE TWO CONFIGURATIONS, AS SET ===")
    for cfg in (S.NAIVE, S.ENGINEERED):
        print("%-11s batch=%-3d precision=%-5s prefix_cache=%-5s "
              "spec=%.1fx fleet=%s" % (
                  cfg["name"], cfg["batch"], cfg["precision"],
                  cfg["prefix_cache"], cfg["spec_factor"],
                  "autoscaled" if cfg["autoscale"]
                  else "%d fixed" % cfg["gpus"]))
    print("Model Helios-13B, KV %d bytes/token, GPU $%.2f/hour"
          % (S.KV_BYTES_PER_TOKEN, S.GPU_USD_PER_HOUR))


def measure():
    naive = S.aggregate(S.GOLDEN, S.NAIVE)
    eng = S.aggregate(S.GOLDEN, S.ENGINEERED)
    return naive, eng


def by_kind():
    rows = []
    for kind in S.KINDS:
        wins = [w for w in S.GOLDEN if w["kind"] == kind]
        rows.append((kind,
                     S.aggregate(wins, S.NAIVE)["slo"],
                     S.aggregate(wins, S.ENGINEERED)["slo"]))
    return rows


def main():
    if "--show" in sys.argv:
        show()
        return
    naive, eng = measure()
    print("=== THE SERVING GAP, MEASURED ===")
    print("Golden set: 64 frozen traffic windows, 8 workload kinds")
    print("%-28s %10s %12s" % ("metric", "naive", "engineered"))
    print("%-28s %10.3f %12.3f" % ("SLO attainment", naive["slo"],
                                   eng["slo"]))
    print("%-28s %10.0f %12.0f" % ("TTFT p95, ms", naive["ttft_p95"],
                                   eng["ttft_p95"]))
    print("%-28s %10.1f %12.1f" % ("TPOT p95, ms", naive["tpot_p95"],
                                   eng["tpot_p95"]))
    print("%-28s %10.2f %12.2f" % ("cost per M output tokens, $",
                                   naive["cost_per_m_out"],
                                   eng["cost_per_m_out"]))
    print("%-28s %10.1f %12.1f" % ("average GPUs per window",
                                   naive["avg_gpus"], eng["avg_gpus"]))
    print("%-28s %10d %12d" % ("windows meeting SLO, of 64",
                               naive["windows_slo_met"],
                               eng["windows_slo_met"]))
    print()
    print("=== SLO ATTAINMENT BY WORKLOAD KIND ===")
    for kind, n_slo, e_slo in by_kind():
        print("%-10s naive %.3f   engineered %.3f" % (kind, n_slo, e_slo))
    print()
    print("The naive fleet is bigger and slower: it pays for 8 fixed "
          "GPUs and still misses the SLO on most windows.")
    print("servegap demo complete")


if __name__ == "__main__":
    main()
