"""Lesson 11 DEMO: split prefill from decode.

Prefill is compute-bound, decode is memory-bound; on one GPU they
fight. This lab simulates a decode batch streaming tokens while long
agent prompts arrive, under three postures: colocated (prefill blocks
decode), chunked prefill (prefill sliced between decode steps), and
disaggregated (separate prefill and decode pools, KV shipped across).
Deterministic, offline, standard library only.

Usage:
    python3 -m lesson11.phaselab --show
    python3 -m lesson11.phaselab
"""
import random
import sys

import servecommon as S

DECODE_BATCH = 32
DECODE_CTX = 1800
LONG_PROMPT = 5200          # agent-kind mean prompt
PREFILL_EVERY_S = 0.9       # a long prompt lands this often
CHUNK_TOKENS = 512
LINK_GBPS = 50.0            # KV transfer link between pools
STEPS = 4000


def decode_step_ms():
    return S.decode_step_s(DECODE_BATCH, DECODE_CTX, "fp8") * 1000 / 1.6


def prefill_ms(tokens=LONG_PROMPT):
    return tokens / S.prefill_tok_s("fp8") * 1000


def simulate(posture):
    """Inter-token latencies (ms) seen by the streaming batch."""
    rng = random.Random(11011)
    step = decode_step_ms()
    lat = []
    t = 0.0
    next_prefill = PREFILL_EVERY_S
    pending_chunks = 0
    while len(lat) < STEPS:
        if t >= next_prefill:
            if posture == "colocated":
                lat.append(step + prefill_ms())   # decode stalls whole
                t += (step + prefill_ms()) / 1000
            elif posture == "chunked":
                pending_chunks += -(-LONG_PROMPT // CHUNK_TOKENS)
                lat.append(step)
                t += step / 1000
            else:  # disaggregated: decode pool never sees prefill
                lat.append(step)
                t += step / 1000
            next_prefill += PREFILL_EVERY_S * rng.uniform(0.7, 1.3)
            continue
        extra = 0.0
        if posture == "chunked" and pending_chunks > 0:
            extra = prefill_ms(CHUNK_TOKENS)
            pending_chunks -= 1
        lat.append(step + extra)
        t += (step + extra) / 1000
    lat.sort()
    return {
        "tpot_p50": lat[len(lat) // 2],
        "tpot_p95": lat[int(len(lat) * 0.95)],
        "tpot_p99": lat[int(len(lat) * 0.99)],
        "stalls_over_50ms": sum(1 for x in lat if x > 50),
    }


def ttft_ms(posture):
    """Time to first token for the long prompt itself."""
    base = prefill_ms()
    if posture == "colocated":
        return base
    if posture == "chunked":
        # chunks share the GPU with decode: stretch by decode duty
        return base * 1.9
    kv_gb = LONG_PROMPT * S.KV_BYTES_PER_TOKEN / 1e9
    return base + kv_gb / LINK_GBPS * 1000


def measure():
    return {p: dict(simulate(p), ttft=ttft_ms(p))
            for p in ("colocated", "chunked", "disaggregated")}


def show():
    print("=== THE PHASES, AS SET ===")
    print("decode batch %d, ctx %d, clean step %.1f ms"
          % (DECODE_BATCH, DECODE_CTX, decode_step_ms()))
    print("long prompt %d tokens, prefill %.0f ms, every %.1f s"
          % (LONG_PROMPT, prefill_ms(), PREFILL_EVERY_S))
    print("chunk %d tokens (%.0f ms), KV link %.0f GB/s"
          % (CHUNK_TOKENS, prefill_ms(CHUNK_TOKENS), LINK_GBPS))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== PREFILL AGAINST DECODE, MEASURED ===")
    print("%-15s %9s %9s %9s %10s %9s" % ("posture", "TPOT p50",
          "TPOT p95", "TPOT p99", "stalls>50", "TTFT ms"))
    for name, r in rows.items():
        print("%-15s %9.1f %9.1f %9.1f %10d %9.0f" % (
            name, r["tpot_p50"], r["tpot_p95"], r["tpot_p99"],
            r["stalls_over_50ms"], r["ttft"]))
    print()
    print("Colocated, one long prompt freezes every stream in the "
          "batch; chunking bounds the freeze; disaggregation removes "
          "it and pays KV transfer instead.")
    print("phaselab demo complete")


if __name__ == "__main__":
    main()
