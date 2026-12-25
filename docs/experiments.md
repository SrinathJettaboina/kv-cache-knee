# Experiment protocol

Run on a personal lab GPU, with no shared traffic. Do not copy employer or
customer configuration, logs, model files, hostnames, IPs or screenshots.

1. Install vLLM in a separate environment. Record its actual version, Python
   version, GPU model/memory/driver, model revision, dtype/quantization,
   CUDA version, server arguments, prefix caching policy and GPU utilization.
2. Start the server and verify readiness:
   ```sh
   curl --fail --silent http://127.0.0.1:8000/v1/models
   curl --fail --silent http://127.0.0.1:8000/metrics | grep '^vllm:kv_cache_usage_perc'
   nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
   python -c 'import vllm; print(vllm.__version__)'
   ```
3. Run three separate trials of the same config. Let the server return to
   idle between trials. Record whether it was restarted or not; do not mix
   cold/warm results. Repeat with 512 versus 256 prompt words and document
   actual token usage. Avoid changing multiple parameters at once.
   ```sh
   mkdir -p runs
   for i in 1 2 3; do
     python knee.py configs/local.json --out "runs/trial-${i}.json"
     case $? in 0|1) ;; *) exit 2 ;; esac
     printf 'Confirm the server is idle, then press Enter: '
     read -r _
   done
   ```
4. Publish sanitized original JSON, exact config, model revision, hardware
   provenance and actual command lines. Include failures and all repetitions.
   No selective screenshots, generated numbers, or inferred hardware tests.
5. If the sweep passes all levels, state that the knee was not observed. If
   a level fails, report that tested boundary, not an interpolated capacity.

## Troubleshooting

- Warmup fails: check model alias, server readiness and context length.
- Null cache gauge: inspect native metric names and version. Null means no
  usable sample, not zero cache usage.
- High p95 plus rising queue: look at waiting/running gauges and try a lower
  concurrency with the same workload. Do not infer cache as sole cause.
- High cache utilization alone: compare p95 and throughput; a high fraction
  can be healthy with batching. Do not classify an OOM from this gauge.
- Timeouts/HTTP errors: inspect isolated server logs; reduce concurrency or
  prompt length as a separate experiment. Do not increase bounds blindly.
- Low throughput: compare actual generated tokens and duration, including
  early EOS. Measure identical model revision and settings.
