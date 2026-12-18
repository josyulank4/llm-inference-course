"""Lesson 15 DEMO: schedule the batch.

Static batching pads every request to the longest in its batch and
holds finished slots hostage; continuous batching admits and retires
requests at iteration granularity. Same request stream, same GPU,
three schedulers: static-8, static-32, continuous-32. Deterministic,
offline, standard library only.

Usage:
    python3 -m lesson15.batchlab --show
    python3 -m lesson15.batchlab
"""
import random
import sys

import servecommon as S

N_REQUESTS = 600
ARRIVAL_RPS = 20.0
PROMPT = 700
OUT_MEAN = 220


def stream():
    rng = random.Random(15015)
    reqs, t = [], 0.0
    for _ in range(N_REQUESTS):
        t += rng.expovariate(ARRIVAL_RPS)
        out = max(16, int(rng.gauss(OUT_MEAN, OUT_MEAN * 0.55)))
        reqs.append((t, out))
    return reqs


def step_s(batch):
    return S.decode_step_s(batch, PROMPT + OUT_MEAN / 2, "fp8") / 1.6


def prefill_s():
    return PROMPT * 0.65 / S.prefill_tok_s("fp8")  # prefix cache on


def run_static(reqs, batch):
    """Form a batch, run it to the longest output, repeat."""
    lat, useful, slot_steps = [], 0, 0
    t, i = 0.0, 0
    while i < len(reqs):
        group = reqs[i:i + batch]
        t = max(t, group[-1][0])          # wait for the batch to fill
        longest = max(o for _a, o in group)
        t += prefill_s() * len(group) + longest * step_s(batch)
        for arr, out in group:
            lat.append(t - arr)
            useful += out
        slot_steps += batch * longest
        i += batch
    return lat, useful, slot_steps, t


def run_continuous(reqs, batch):
    """Iteration-level: retire and admit every step."""
    lat, useful = [], 0
    t, i = 0.0, 0
    active = []  # [arrival, remaining]
    slot_steps = 0
    while i < len(reqs) or active:
        while i < len(reqs) and reqs[i][0] <= t and len(active) < batch:
            active.append([reqs[i][0], reqs[i][1]])
            t += prefill_s()
            i += 1
        if not active:
            t = reqs[i][0]
            continue
        t += step_s(len(active))
        slot_steps += batch
        nxt = []
        for arr, rem in active:
            rem -= 1
            useful += 1
            if rem <= 0:
                lat.append(t - arr)
            else:
                nxt.append([arr, rem])
        active = nxt
    return lat, useful, slot_steps, t


def measure():
    reqs = stream()
    rows = {}
    for name, fn in (("static-8", lambda: run_static(reqs, 8)),
                     ("static-32", lambda: run_static(reqs, 32)),
                     ("continuous-32", lambda: run_continuous(reqs, 32))):
        lat, useful, slot_steps, t = fn()
        lat.sort()
        rows[name] = {
            "tok_s": useful / t,
            "lat_p50": lat[len(lat) // 2],
            "lat_p95": lat[int(len(lat) * 0.95)],
            "util": useful / slot_steps,
            "makespan": t,
        }
    return rows


def show():
    print("=== THE SCHEDULERS, AS SET ===")
    print("%d requests, %.0f rps, prompt %d, output ~%d tokens"
          % (N_REQUESTS, ARRIVAL_RPS, PROMPT, OUT_MEAN))
    print("decode step: batch8 %.1f ms, batch32 %.1f ms"
          % (step_s(8) * 1000, step_s(32) * 1000))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== BATCHING, MEASURED ===")
    print("%-15s %9s %9s %9s %8s" % ("scheduler", "tok/s",
          "lat p50 s", "lat p95 s", "GPU util"))
    for name, r in rows.items():
        print("%-15s %9.0f %9.2f %9.2f %8.3f" % (
            name, r["tok_s"], r["lat_p50"], r["lat_p95"], r["util"]))
    print()
    print("Static batches pay for the longest request in the group; "
          "continuous batching pays only for tokens that exist.")
    print("batchlab demo complete")


if __name__ == "__main__":
    main()
