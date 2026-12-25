# kv-cache-knee

Status: early development. Local fixture tests pass; real GPU validation is pending.

Run a bounded concurrency sweep against a local vLLM server. Record successful
request latency, output throughput, errors, and sampled KV-cache/queue gauges.
Stop at the first failed latency or error-budget check.

Designed for developers testing their own isolated serving endpoint before
changing concurrency limits. This is not a load generator for production traffic.

## Quick start

Python 3.10+; no third-party Python dependencies for the client.

```sh
python -m unittest discover -s tests -v
```

The tests use a synthetic loopback HTTP server and fixed metric values. They
do not measure GPU performance.

Start vLLM in a separate GPU environment (install a compatible version following
the [vLLM installation guide](https://docs.vllm.ai/en/stable/getting_started/installation/)).
Example for a small model; adjust GPU/model settings for your machine:

```sh
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name local-model --host 127.0.0.1 --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.8
```

In a second terminal:

```sh
mkdir -p runs
python knee.py configs/local.json --out runs/first.json
```

Change the JSON config's model alias and SLO to match your server and actual
requirements. The included SLO (5 seconds at p95) is an example budget,
not an industry standard. The output contains individual request records and
metric samples, not just summary means.

Exit codes: 0 all tested levels pass; 1 first SLO violation (report written);
2 config, warmup, or output failure. Use a new output filename each run.

## Configuration

The executable schema is `validate()` in `knee.py`; unknown keys are rejected.
See `configs/local.json` for every required field.

- `base_url`: explicit loopback HTTP URL and port; no redirects or proxy.
- `model`: alias exposed by the server.
- `concurrency`: increasing levels from 1–16 (at most six).
- `requests_per_step`: 2–128; at least the largest concurrency.
- `prompt_words`: 8–2048 synthetic words; actual token counts reported by server.
- `max_tokens`: 1–512 requested output-token cap; actual output can be shorter.
- `timeout_s`: 1–180 seconds, HTTP socket timeout per operation.
- `p95_slo_ms`: 1–600000 ms; nearest-rank p95 of successful requests.
- `max_error_fraction`: 0–1 inclusive.
- `sample_interval_s`: 0.2–10 seconds between metric scrapes after each response.

## Architecture & Trade-offs

```text
JSON config -> validate -> one excluded warmup
                               |
       repeat levels until first failed SLO
                               |
                +--------------+-------------+
                |                            |
           worker pool               /metrics sampler
         /v1/completions               KV / queue / running
                |                            |
                +-------------+--------------+
                              |
                     per-stage JSON evidence
```

The pool is closed-loop: a worker starts another request only after its prior
request finishes. This models a fixed number of in-flight clients, not a
fixed arrivals-per-second workload. Client p95 covers the whole non-streaming
HTTP request, including network and decoding time. A failed request is counted
separately, never treated as a fast success.

Throughput is total completion tokens in successful responses divided by the
stage's wall-clock time, including failed requests. The one warmup is excluded.
The three native vLLM gauge names are taken from the
[vLLM metrics reference](https://docs.vllm.ai/en/stable/design/metrics/).
For each gauge we save the maximum observed value over labeled series, not
a sum; the KV fraction is accepted only in [0, 1]. Missing values are null.
No additional exporter or Grafana service is needed for this version.

The first failing level is the first *observed SLO violation*, not proof of
a physical saturation knee. Correlated cache and queue observations are
diagnostic context. Confirm by repeated runs with the same conditions.

## Known Limitations

- Only vLLM-compatible non-streaming completions; no TTFT/ITL or TensorRT-LLM.
- Sampled gauge peaks can miss brief excursions. A slow scrape can finish
  after the stage; no exact attribution to individual requests.
- Successful requests only contribute to latency quantiles; the error
  budget guards against survivorship bias. Small sample counts make p95 noisy.
- No open-loop load, background traffic isolation, multi-node topology or MIG
  accounting. No load against remote hosts, no automatic server reconfiguration.
- Synthetic repetitive prompts and early EOS differ from production traffic.
  Prefix caching and dynamic batching affect results. One warmup is not
  sufficient to prove a warmed steady state.
- GPU hardware validation has not yet been performed for this draft. Do not
  interpret the included HTTP fixture as a GPU benchmark.

See [experiment and troubleshooting notes](docs/experiments.md) before
publishing any measurements. Licensed under Apache-2.0.
