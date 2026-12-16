import contextlib
import io
import json
import tempfile
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

from emmy_moe import client, experiment

STREAM = [
    b'data: {"choices":[{"index":0,"token_ids":[8,9],"prompt_token_ids":[1,2]}]}',
    b'data: {"choices":[{"index":0,"token_ids":[10]}]}',
    b'data: {"choices":[],"usage":{"completion_tokens":3}}',
    b"data: [DONE]",
]


def observation():
    return client.parse_stream(STREAM, 0, 3, iter([0.2, 0.7, 1.0]).__next__)


def measurements():
    return [
        dict(
            observation(),
            launch=i,
            policy=p,
            workload="math",
            prompt_sha256="abc",
            repeat=0,
        )
        for i, p in enumerate(experiment.SEQUENCE)
    ]


class ClientTests(unittest.TestCase):
    def test_chunk_boundaries(self):
        row = observation()
        self.assertEqual(row["tokens_sha256"], client.digest([8, 9, 10]))
        self.assertEqual(row["first_token_ms"], 200)
        self.assertAlmostEqual(row["post_first_tok_s"], 2)

    def test_invalid_sse(self):
        for lines in (
            STREAM[:-1],
            STREAM[1:],
            STREAM[:2] + STREAM[3:],
            [b'data: {"error":"test"}'],
            [b"garbage"],
        ):
            with self.assertRaises(ValueError):
                client.parse_stream(lines, 0, 3)

    def test_blocked_single_chunk(self):
        with self.assertRaises(ValueError):
            client.parse_stream(
                [b'data: {"choices":[{"index":0,"token_ids":[8,9,10]}]}', *STREAM[2:]],
                0,
                3,
            )

    def test_cost_and_pairing(self):
        rows = measurements()
        for i in (1, 2):
            rows[i]["post_first_tok_s"] *= 1.25
        report = client.summarize(rows, 1.08)["math"]
        self.assertAlmostEqual(report["median_paired_rate_ratio"], 1.25)
        self.assertAlmostEqual(
            report["checkpoint"]["estimated_usd_per_million_at_load"], 100
        )

    def test_reject_unpaired(self):
        rows = measurements()
        for bad in [[], rows[:3], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                client.summarize(bad)
        for field in ["tokens_sha256", "repeat", "policy", "prompt_sha256", "tokens"]:
            rows = measurements()
            rows[1][field] = "changed"
            with self.assertRaises(ValueError):
                client.summarize(rows)


class ExperimentTests(unittest.TestCase):
    def test_policy_isolation(self):
        baseline = experiment.settings("checkpoint", 64, "foo")
        self.assertNotIn("EMMY_GEN_EXPERTS_ORDER", baseline)
        self.assertEqual(baseline["EMMY_GEN_ROUTING_HISTOGRAM_INTERVAL"], "0")
        self.assertNotIn(
            "EMMY_GEN_ROUTING_HISTOGRAM_FILE",
            experiment.settings("profiled", 64, "foo"),
        )
        self.assertNotIn(
            "EMMY_GEN_EXPERTS_ORDER", experiment.settings("calibrate", 64, "foo")
        )

    def test_prompt_overlap(self):
        bank = experiment.load_prompts(experiment.PROMPTS)
        bank["warmup"] = bank["calibration"][0].strip()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.json"
            path.write_text(json.dumps(bank))
            with self.assertRaises(ValueError):
                experiment.load_prompts(path)

    def test_local_http_experiment(self):
        """Real HTTP requests and pairing, with a tiny fixture instead of a GPU server."""
        requests = []
        launches = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                requests.append(
                    (
                        self.path,
                        json.loads(
                            self.rfile.read(int(self.headers["Content-Length"]))
                        ),
                    )
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"\n\n".join(STREAM) + b"\n\n")

        @contextmanager
        def fixture(port, env, log):
            launches.append(env)
            if "EMMY_GEN_ROUTING_HISTOGRAM_FILE" in env:
                experiment.write(
                    Path(env["EMMY_GEN_ROUTING_HISTOGRAM_FILE"]),
                    {"layers": {str(i): list(reversed(range(128))) for i in range(48)}},
                )
            yield

        with (
            tempfile.TemporaryDirectory() as root,
            HTTPServer(("127.0.0.1", 0), Handler) as http,
        ):
            thread = Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                args = SimpleNamespace(
                    port=http.server_port,
                    out=Path(root) / "trial",
                    budget=64,
                    tokens=3,
                    repeats=1,
                    hourly_usd=None,
                )
                prompts = experiment.load_prompts(experiment.PROMPTS)
                with (
                    patch.object(experiment, "server", fixture),
                    patch.object(experiment, "preflight", return_value={}),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    experiment.run(args, prompts, {})
                self.assertEqual(len(launches), 5)
                self.assertEqual(len(requests), 44)
                self.assertTrue(
                    all(
                        url == "/v1/completions" and body["return_token_ids"]
                        for url, body in requests
                    )
                )
                self.assertEqual(
                    len((args.out / "requests.jsonl").read_text().splitlines()), 36
                )
                result = json.loads((args.out / "summary.json").read_text())
                self.assertEqual(set(result["workloads"]), {"code", "math", "chat"})
                with (
                    self.assertRaises(FileExistsError),
                    patch.object(experiment, "preflight", return_value={}),
                ):
                    experiment.run(args, prompts, {})
            finally:
                http.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
