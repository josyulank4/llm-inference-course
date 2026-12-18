"""Lesson 39 DEMO: scale the fleet on the right signal.

Autoscaling on CPU watches the wrong organ: the GPU queue and the KV
cache saturate while CPU idles. This lab replays a day of traffic
with a launch spike under three signals -- CPU, queue depth, and
KV-cache utilisation -- with real cold-start delay. Deterministic,
offline, standard library only.

Usage:
    python3 -m lesson39.scalelab --show
    python3 -m lesson39.scalelab
"""
import math
import random
import sys

MINUTES = 360            # six hours, one-minute steps
CAP_PER_GPU = 28.0       # requests/s one engineered GPU sustains
COLD_START_MIN = 2       # model load + warmup, minutes
TARGET_UTIL = 0.80


def traffic():
    """Requests/s per minute: diurnal curve plus a launch spike."""
    rng = random.Random(39039)
    out = []
    for m in range(MINUTES):
        base = 55 + 35 * math.sin(m / MINUTES * math.pi)
        spike = 130 * math.exp(-((m - 210) ** 2) / (2 * 18 ** 2))
        out.append(base + spike + rng.gauss(0, 3))
    return out


def run(signal):
    """Replica-minutes and SLO-violation minutes under one signal."""
    load = traffic()
    replicas = 3
    pending = []          # (ready_minute, count)
    replica_minutes = 0
    violations = 0
    queue = 0.0
    for m, rps in enumerate(load):
        ready = sum(c for t, c in pending if t <= m)
        pending = [(t, c) for t, c in pending if t > m]
        replicas += ready
        cap = replicas * CAP_PER_GPU
        rho = rps / cap
        queue = max(0.0, queue + (rps - cap) * 60)
        if rho > 0.95 or queue > 400:
            violations += 1
        replica_minutes += replicas
        # the signal each controller actually sees
        if signal == "cpu":
            seen = min(0.48, rho * 0.42)   # CPU never looks busy
            want = math.ceil(rps / (CAP_PER_GPU * TARGET_UTIL)) \
                if seen > 0.45 else replicas
        elif signal == "queue":
            want = math.ceil((rps + queue / 120)
                             / (CAP_PER_GPU * TARGET_UTIL))
        else:  # kv: cache fills before compute saturates
            kv_util = min(1.0, rho * 1.25)
            want = math.ceil(rps / (CAP_PER_GPU * TARGET_UTIL)) \
                if kv_util > 0.75 else replicas
        want = max(2, min(want, 14))
        if want > replicas + sum(c for _t, c in pending):
            pending.append((m + COLD_START_MIN,
                            want - replicas
                            - sum(c for _t, c in pending)))
        elif want < replicas and m % 10 == 0:
            replicas = max(2, replicas - 1)   # slow scale-down
    return {"replica_minutes": replica_minutes,
            "violation_minutes": violations,
            "gpu_hours": replica_minutes / 60}


def measure():
    return {s: run(s) for s in ("cpu", "queue", "kv")}


def show():
    load = traffic()
    print("=== THE FLEET, AS SET ===")
    print("%d minutes, load %.0f-%.0f rps, %.0f rps/GPU, cold start "
          "%d min" % (MINUTES, min(load), max(load), CAP_PER_GPU,
                      COLD_START_MIN))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== AUTOSCALING SIGNALS, MEASURED ===")
    print("%-8s %16s %18s %10s" % ("signal", "replica-min",
          "violation-min", "GPU-hours"))
    for name, r in rows.items():
        print("%-8s %16d %18d %10.1f" % (name, r["replica_minutes"],
              r["violation_minutes"], r["gpu_hours"]))
    print()
    print("CPU scaling saves money until the spike, then pays in "
          "violations; queue and KV signals see the fire earlier.")
    print("scalelab demo complete")


if __name__ == "__main__":
    main()
