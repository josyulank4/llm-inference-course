"""Lesson 27 DEMO: speculate, verify, count.

Speculative decoding drafts k tokens with a small model and verifies
them in one target-model step. The speedup is arithmetic, not magic:
expected tokens per step from the acceptance rate, divided by the
draft cost. This lab sweeps draft length per workload kind and finds
where speculation stops paying. Deterministic, offline, stdlib only.

Usage:
    python3 -m lesson27.speclab --show
    python3 -m lesson27.speclab
"""
import random
import sys

# Per-token acceptance probability of the draft model, by kind:
# formulaic text (extract, support) drafts well; open reasoning
# (agent, summary) does not.
ACCEPTANCE = {"extract": 0.88, "support": 0.84, "code": 0.80,
              "chat": 0.76, "voice": 0.74, "rag": 0.72,
              "summary": 0.66, "agent": 0.61}
DRAFT_COST = 0.12    # one draft step, as a fraction of a target step
DRAFT_LENGTHS = [1, 2, 3, 4, 5, 6, 8]


def expected_tokens(accept, k):
    """Tokens produced per verify step, bonus token included."""
    return (1 - accept ** (k + 1)) / (1 - accept)


def speedup(accept, k):
    return expected_tokens(accept, k) / (1 + k * DRAFT_COST)


def simulate(accept, k, steps=20000):
    """Seeded token-level check of the closed form."""
    rng = random.Random(27027)
    produced = 0
    for _ in range(steps):
        n = 1  # bonus token always lands
        for _i in range(k):
            if rng.random() < accept:
                n += 1
            else:
                break
        produced += n
    return produced / steps


def measure():
    rows = {}
    for kind, accept in ACCEPTANCE.items():
        best_k = max(DRAFT_LENGTHS, key=lambda k: speedup(accept, k))
        rows[kind] = {
            "accept": accept,
            "best_k": best_k,
            "best_speedup": speedup(accept, best_k),
            "speedup_k4": speedup(accept, 4),
            "sim_tokens_k4": simulate(accept, 4),
            "formula_tokens_k4": expected_tokens(accept, 4),
        }
    return rows


def show():
    print("=== SPECULATION, AS SET ===")
    print("draft cost %.2f of a target step, draft lengths %s"
          % (DRAFT_COST, DRAFT_LENGTHS))
    for kind, a in ACCEPTANCE.items():
        print("%-9s acceptance %.2f" % (kind, a))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== SPECULATIVE DECODING, MEASURED ===")
    print("%-9s %8s %7s %10s %10s" % ("kind", "accept", "best k",
          "speedup", "at k=4"))
    for kind, r in rows.items():
        print("%-9s %8.2f %7d %10.2f %10.2f" % (
            kind, r["accept"], r["best_k"], r["best_speedup"],
            r["speedup_k4"]))
    print()
    print("Formulaic workloads draft long and win; open reasoning "
          "drafts short or not at all. Acceptance is the product.")
    print("speclab demo complete")


if __name__ == "__main__":
    main()
