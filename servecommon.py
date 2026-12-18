"""Course 17 foundation: the frozen Helios serving workload exam.

96 traffic windows (8 workload kinds x 12), deterministic, standard
library only. Every lesson measures against this set. The set is frozen
by SHA-256 fingerprint; validate.py pins the fingerprint.

The simulator is an honest analytic stand-in, not a GPU benchmark:
prefill is compute-bound (FLOPs per token), decode is memory-bound
(weight + KV bytes read per step), queueing follows an M/M/1-style
waiting factor. Every constant is declared here, in the open.
"""
import hashlib
import json
import math
import random

# --- the model Helios serves: Helios-13B -------------------------------
PARAMS = 13e9
LAYERS = 40
KV_HEADS = 8
HEAD_DIM = 128
KV_BYTES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2  # K and V, bf16

# --- the GPU Helios rents ---------------------------------------------
GPU_HBM_GB = 80.0
GPU_BW_BPS = 3.0e12          # HBM bandwidth, bytes/s
GPU_FLOPS = 900e12           # bf16 tensor FLOPs/s
GPU_USD_PER_HOUR = 2.40
PREFILL_EFFICIENCY = 0.45    # achieved fraction of peak FLOPs in prefill

WEIGHT_GB = {"bf16": 26.0, "fp8": 13.0, "int8": 13.0, "int4": 6.5}
# Quality retained vs bf16, by precision (measured in Lesson 23).
QUALITY = {"bf16": 1.000, "fp8": 0.998, "int8": 0.994, "int4": 0.971}

KINDS = ["chat", "rag", "agent", "code",
         "summary", "support", "extract", "voice"]
# kind -> (requests/s at load 1.0, mean prompt tokens, mean output
#          tokens, TTFT SLO ms, TPOT SLO ms, shared-prefix fraction)
KIND_PROFILE = {
    "chat":    (20.0, 700, 220, 800, 50, 0.35),
    "rag":     (15.0, 3200, 350, 1200, 60, 0.55),
    "agent":   (7.5, 5200, 600, 2000, 70, 0.65),
    "code":    (10.0, 2400, 500, 1500, 60, 0.45),
    "summary": (5.0, 6000, 400, 3000, 80, 0.25),
    "support": (25.0, 900, 180, 700, 45, 0.60),
    "extract": (12.5, 1800, 120, 4000, 100, 0.40),
    "voice":   (17.5, 500, 120, 400, 35, 0.30),
}
PROTECTED_KINDS = {"chat", "support", "voice"}  # interactive, must-protect


def build_windows():
    windows = []
    for k in range(12):
        for t, kind in enumerate(KINDS):
            n = k * 8 + t
            rng = random.Random(17000 + n)
            load = round(rng.uniform(0.7, 1.6), 3)
            windows.append({
                "id": "window-%03d" % (n + 1),
                "n": n,
                "kind": kind,
                "load": load,
                "protected": kind in PROTECTED_KINDS,
            })
    return windows


WINDOWS = build_windows()
GOLDEN = WINDOWS[:64]
HELD_BACK = WINDOWS[64:]


def fingerprint(windows=WINDOWS):
    payload = json.dumps(windows, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def sample_requests(window, count=240):
    """Deterministic request sample for one window."""
    rate, prompt, out, _ttft, _tpot, _pfx = KIND_PROFILE[window["kind"]]
    rng = random.Random(91000 + window["n"])
    reqs = []
    for _ in range(count):
        p = max(32, int(rng.gauss(prompt, prompt * 0.45)))
        o = max(8, int(rng.gauss(out, out * 0.5)))
        reqs.append((p, o))
    return reqs


def prefill_tok_s(precision="bf16"):
    """Compute-bound prefill throughput per GPU."""
    flops_per_token = 2 * PARAMS
    speed = GPU_FLOPS * PREFILL_EFFICIENCY / flops_per_token
    if precision in ("fp8", "int8"):
        speed *= 1.6
    elif precision == "int4":
        speed *= 2.2
    return speed


def decode_step_s(batch, avg_ctx, precision="bf16", kv_bytes=None):
    """Memory-bound decode step: read weights + KV for the batch."""
    kv = KV_BYTES_PER_TOKEN if kv_bytes is None else kv_bytes
    bytes_read = WEIGHT_GB[precision] * 1e9 + batch * avg_ctx * kv
    return bytes_read / GPU_BW_BPS


# --- the two configurations the course compares ------------------------
NAIVE = {
    "name": "naive",
    "batch": 8,               # static batching, pad to longest
    "precision": "bf16",
    "prefix_cache": False,
    "spec_factor": 1.0,       # no speculative decoding
    "gpus": 8,                # fixed fleet, sized for the demo day
    "autoscale": False,
    "admission": False,
}
ENGINEERED = {
    "name": "engineered",
    "batch": 32,              # continuous batching
    "precision": "fp8",
    "prefix_cache": True,
    "spec_factor": 1.6,       # speculative decoding, measured in L27
    "gpus": None,             # autoscaled to target utilisation
    "autoscale": True,
    "admission": True,
}
TARGET_UTIL = 0.80


def capacity_rps(window, cfg):
    """Requests/s one GPU sustains on this window's mean shape."""
    _rate, prompt, out, _a, _b, pfx = KIND_PROFILE[window["kind"]]
    eff_prompt = prompt * (1 - pfx) if cfg["prefix_cache"] else prompt
    prefill_s = eff_prompt / prefill_tok_s(cfg["precision"])
    batch = cfg["batch"]
    ctx = prompt + out / 2
    step = decode_step_s(batch, ctx, cfg["precision"]) / cfg["spec_factor"]
    decode_s_per_req = out * step / batch
    return 1.0 / (prefill_s + decode_s_per_req)


def fleet_gpus(window, cfg):
    rate = KIND_PROFILE[window["kind"]][0] * window["load"]
    if not cfg["autoscale"]:
        return cfg["gpus"]
    need = rate / (capacity_rps(window, cfg) * TARGET_UTIL)
    return max(1, math.ceil(need))


def simulate(window, cfg):
    """Per-window metrics under one configuration."""
    rate0, _prompt, _out, ttft_slo, tpot_slo, pfx = \
        KIND_PROFILE[window["kind"]]
    rate = rate0 * window["load"]
    gpus = fleet_gpus(window, cfg)
    cap = capacity_rps(window, cfg) * gpus
    rho = rate / cap
    reqs = sample_requests(window)
    rng = random.Random(55000 + window["n"])
    batch = cfg["batch"]
    ttfts, tpots, slo_ok = [], [], 0
    for prompt, out in reqs:
        eff_prompt = prompt * (1 - pfx) if cfg["prefix_cache"] else prompt
        prefill_ms = eff_prompt / prefill_tok_s(cfg["precision"]) * 1000
        # queueing: M/M/1-style mean wait, p95-flavoured per request
        service_ms = prefill_ms + out * decode_step_s(
            batch, prompt + out / 2, cfg["precision"]) * 1000 \
            / cfg["spec_factor"] / batch
        rho_eff = rho
        if cfg["autoscale"] and rng.random() < 0.12:
            rho_eff = rho + 0.12  # autoscale lag: fleet still warming
        rho_c = min(rho_eff, 0.995)
        wait_coeff = 0.6 if cfg["name"] == "naive" else 0.8
        wait_ms = service_ms * rho_c / (1 - rho_c) * wait_coeff
        jitter = math.exp(rng.gauss(0, 0.5))
        ttft = min((wait_ms + prefill_ms) * jitter, 30000.0)  # client timeout
        step_ms = decode_step_s(batch, prompt + out / 2,
                                cfg["precision"]) * 1000 / cfg["spec_factor"]
        tpot = step_ms * math.exp(rng.gauss(0, 0.15))
        ttfts.append(ttft)
        tpots.append(tpot)
        if ttft <= ttft_slo and tpot <= tpot_slo:
            slo_ok += 1
    ttfts.sort()
    tpots.sort()
    out_tok_s = rate * KIND_PROFILE[window["kind"]][2]
    cost_per_m = (gpus * GPU_USD_PER_HOUR / 3600) / max(out_tok_s, 1e-9) * 1e6
    return {
        "gpus": gpus,
        "rho": rho,
        "ttft_p50": ttfts[len(ttfts) // 2],
        "ttft_p95": ttfts[int(len(ttfts) * 0.95)],
        "tpot_p95": tpots[int(len(tpots) * 0.95)],
        "slo": slo_ok / len(reqs),
        "cost_per_m_out": cost_per_m,
        "out_tok_s": out_tok_s,
    }


def aggregate(windows, cfg):
    """Traffic-weighted aggregate over a window set."""
    rows = [simulate(w, cfg) for w in windows]
    weights = [KIND_PROFILE[w["kind"]][0] * w["load"] for w in windows]
    tot = sum(weights)

    def wavg(key):
        return sum(r[key] * wt for r, wt in zip(rows, weights)) / tot

    return {
        "slo": wavg("slo"),
        "ttft_p95": wavg("ttft_p95"),
        "tpot_p95": wavg("tpot_p95"),
        "cost_per_m_out": wavg("cost_per_m_out"),
        "avg_gpus": sum(r["gpus"] for r in rows) / len(rows),
        "windows_slo_met": sum(1 for r in rows if r["slo"] >= 0.95),
        "windows": len(rows),
    }
