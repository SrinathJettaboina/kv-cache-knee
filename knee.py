"""Bounded, closed-loop capacity sweep of a local vLLM server."""
import argparse
import concurrent.futures as cf
import json
import math
import re
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

FIELDS = {
    "base_url", "model", "concurrency", "requests_per_step", "prompt_words",
    "max_tokens", "timeout_s", "p95_slo_ms", "max_error_fraction",
    "sample_interval_s",
}
METRICS = ("vllm:kv_cache_usage_perc", "vllm:num_requests_waiting",
           "vllm:num_requests_running")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate(c):
    if not isinstance(c, dict) or set(c) != FIELDS:
        raise ValueError("configuration must contain exactly: " + ", ".join(sorted(FIELDS)))
    if not isinstance(c["base_url"], str):
        raise ValueError("base_url must be a string")
    u = urlsplit(c["base_url"])
    if (u.scheme != "http" or u.hostname not in ("127.0.0.1", "::1")
            or u.username or u.password or u.path not in ("", "/")
            or u.query or u.fragment or not u.port):
        raise ValueError("base_url must be an explicit loopback HTTP port")
    if not isinstance(c["model"], str) or not c["model"].strip():
        raise ValueError("model must be a nonempty string")
    def integer(key, low, high):
        v = c[key]
        if type(v) is not int or not low <= v <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}")
    for key, low, high in (("requests_per_step", 2, 128), ("prompt_words", 8, 2048),
                           ("max_tokens", 1, 512), ("timeout_s", 1, 180)):
        integer(key, low, high)
    levels = c["concurrency"]
    if (not isinstance(levels, list) or not levels or len(levels) > 6
            or any(type(x) is not int or not 1 <= x <= 16 for x in levels)
            or levels != sorted(set(levels))
            or levels[-1] > c["requests_per_step"]):
        raise ValueError("concurrency: increasing unique integers 1–16; at most six")
    for key, low, high in (("p95_slo_ms", 1, 600000), ("max_error_fraction", 0, 1),
                           ("sample_interval_s", 0.2, 10)):
        v = c[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
            raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
    return c


def request(c, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(c["base_url"].rstrip("/") + path, data=data,
                  headers={"Content-Type": "application/json"})
    # No inherited proxy or redirect: only the configured local server.
    with build_opener(ProxyHandler({}), NoRedirect()).open(
            req, timeout=c["timeout_s"]) as response:
        return response.read(4_000_001)


def metric_sample(raw):
    values = {}
    for line in raw.splitlines():
        match = re.match(r'^([\w:]+)(?:\{.*\})?\s+([^\s]+)(?:\s+\d+)?$', line)
        if not match or match[1] not in METRICS:
            continue
        try:
            value = float(match[2])
        except ValueError:
            continue
        if not math.isfinite(value) or value < 0:
            continue
        if match[1] == METRICS[0] and value > 1:
            continue
        values[match[1]] = max(value, values.get(match[1], value))
    return values


def completion(c, index):
    # Distinct prefix, deterministic synthetic text; not a tokenizer-length claim.
    prompt = f"Case {index}. Summarize these notes: " + " ".join(
        ["queue", "cache", "request", "latency", "capacity"][i % 5]
        for i in range(c["prompt_words"]))
    start = time.monotonic()
    try:
        raw = request(c, "/v1/completions", {
            "model": c["model"], "prompt": prompt, "max_tokens": c["max_tokens"],
            "temperature": 0, "stream": False,
        })
        response = json.loads(raw)
        usage = response["usage"]
        counts = [usage["prompt_tokens"], usage["completion_tokens"]]
        if (not response["choices"] or any(type(n) is not int or n < 0 for n in counts)
                or counts[1] == 0):
            raise ValueError("invalid completion")
        return {"ok": True, "ms": (time.monotonic()-start)*1000,
                "input_tokens": counts[0], "output_tokens": counts[1]}
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        return {"ok": False, "ms": (time.monotonic()-start)*1000,
                "error": f"http_{exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__}


def p95(values):
    return sorted(values)[math.ceil(0.95*len(values))-1] if values else None


def step(c, level, offset):
    stop = threading.Event()
    samples, scrape_errors = [], []
    started = time.monotonic()

    def scrape():
        while not stop.is_set():
            try:
                sample = metric_sample(request(c, "/metrics").decode())
                samples.append({"elapsed_s": time.monotonic()-started, **sample})
            except (OSError, ValueError) as exc:
                scrape_errors.append(type(exc).__name__)
            stop.wait(c["sample_interval_s"])

    sampler = threading.Thread(target=scrape, daemon=True)
    sampler.start()
    start = time.monotonic()
    try:
        with cf.ThreadPoolExecutor(max_workers=level) as pool:
            rows = list(pool.map(lambda i: completion(c, i),
                                 range(offset, offset+c["requests_per_step"])))
    finally:
        elapsed = time.monotonic()-start
        stop.set()
        sampler.join()
    successful = [x for x in rows if x["ok"]]
    errors = len(rows)-len(successful)
    latency = [x["ms"] for x in successful]
    peaks = {m: max((s[m] for s in samples if m in s), default=None) for m in METRICS}
    p = p95(latency)
    passed = (p is not None and p <= c["p95_slo_ms"]
              and errors/len(rows) <= c["max_error_fraction"])
    return {"concurrency": level, "attempted": len(rows), "successes": len(successful),
            "errors": errors, "elapsed_s": elapsed, "p95_ms": p,
            "median_ms": statistics.median(latency) if latency else None,
            "output_tokens_per_s": sum(x["output_tokens"] for x in successful)/elapsed,
            "peak_metrics": peaks, "scrape_errors": scrape_errors,
            "passes_slo": passed, "requests": rows, "samples": samples}


def run(c):
    validate(c)
    warmup = completion(c, -1)
    if not warmup["ok"]:
        raise RuntimeError("warmup failed: " + warmup["error"])
    stages = []
    for i, level in enumerate(c["concurrency"]):
        stage = step(c, level, i*c["requests_per_step"])
        stages.append(stage)
        if not stage["passes_slo"]:
            break
    first_failure = next((s["concurrency"] for s in stages if not s["passes_slo"]), None)
    return {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "workload": "synthetic_text", "config": c, "warmup_excluded": True,
            "stages": stages, "first_slo_failure": first_failure,
            "highest_passing_tested": max((s["concurrency"] for s in stages
                                           if s["passes_slo"]), default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        c = json.loads(args.config.read_text())
        report = run(c)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    except (OSError, ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print("conc  ok/total  p95_ms  output_tok/s  peak_KV  SLO")
    for s in report["stages"]:
        p, k = s["p95_ms"], s["peak_metrics"][METRICS[0]]
        print(f'{s["concurrency"]:4}  {s["successes"]:2}/{s["attempted"]:<5} '
              f'{p if p is None else round(p, 1)!s:>7} '
              f'{s["output_tokens_per_s"]:12.1f} '
              f'{k if k is None else round(k, 3)!s:>8}  '
              f'{"PASS" if s["passes_slo"] else "FAIL"}')
    print("First SLO failure:", report["first_slo_failure"])
    print("Report:", args.out)
    return 1 if report["first_slo_failure"] is not None else 0


if __name__ == "__main__":
    sys.exit(main())
