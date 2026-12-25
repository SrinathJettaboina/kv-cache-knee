"""Synthetic HTTP fixture: assertions test harness logic, not GPU performance."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import knee


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(b'vllm:kv_cache_usage_perc{model="fixture"} 0.42\n'
                   b'vllm:num_requests_waiting 2\n')

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/completions" or data["model"] != "fixture":
            self.reply(b'{}', 400)
        else:
            self.reply(json.dumps({"choices": [{"text": "sample"}],
                       "usage": {"prompt_tokens": 100, "completion_tokens": 8}}).encode())


class Tests(unittest.TestCase):
    def setUp(self):
        self.c = json.loads((Path(__file__).resolve().parents[1]/"configs/local.json").read_text())

    def test_invalid_config(self):
        for changes in ({"base_url": "http://example.com:8000"},
                        {"concurrency": [4, 2]}, {"max_tokens": True},
                        {"p95_slo_ms": float("nan")}, {"typo": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                knee.validate(self.c | changes)

    def test_percentile(self):
        self.assertEqual(knee.p95(list(range(1, 21))), 19)
        self.assertIsNone(knee.p95([]))

    def test_metric_parser(self):
        self.assertEqual(knee.metric_sample(
            'vllm:kv_cache_usage_perc{x="a"} 0.25\n'
            'vllm:kv_cache_usage_perc{x="b"} 0.75\n'
            'vllm:num_requests_running NaN\n'
            'vllm:num_requests_waiting 3\n'),
            {knee.METRICS[0]: .75, knee.METRICS[1]: 3})
        self.assertEqual(knee.metric_sample("vllm:kv_cache_usage_perc 45"), {})

    def test_loopback_sweep(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                c = self.c | {"base_url": f"http://127.0.0.1:{server.server_port}",
                              "model": "fixture", "concurrency": [1, 2],
                              "requests_per_step": 4, "p95_slo_ms": 10000}
                result = knee.run(c)
                self.assertEqual(result["highest_passing_tested"], 2)
                self.assertIsNone(result["first_slo_failure"])
                for stage in result["stages"]:
                    self.assertEqual(stage["successes"], 4)
                    self.assertEqual(stage["peak_metrics"][knee.METRICS[0]], .42)
                    self.assertEqual(sum(r["output_tokens"] for r in stage["requests"]), 32)
                # Force a client-side SLO violation independently of GPU behavior.
                from unittest.mock import patch
                with patch("knee.completion", return_value={"ok": True, "ms": 20,
                           "input_tokens": 5, "output_tokens": 2}):
                    failed = knee.run(c | {"p95_slo_ms": 1})
                    self.assertEqual(failed["first_slo_failure"], 1)
                    self.assertEqual(len(failed["stages"]), 1)
                    self.assertIsNone(failed["highest_passing_tested"])
            finally:
                server.shutdown()
                thread.join()

    def test_failed_requests_are_not_successes(self):
        from unittest.mock import patch
        with patch("knee.completion", return_value={"ok": False, "ms": 2, "error": "fixture"}), \
             patch("knee.request", return_value=b""):
            stage = knee.step(self.c | {"requests_per_step": 2}, 1, 0)
        self.assertEqual(stage["errors"], 2)
        self.assertIsNone(stage["p95_ms"])
        self.assertIsNone(stage["peak_metrics"][knee.METRICS[0]])
        self.assertFalse(stage["passes_slo"])


if __name__ == "__main__":
    unittest.main()
