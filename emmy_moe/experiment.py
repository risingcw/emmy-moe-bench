"""Plan or run a single-host, single-GPU Emmy expert-order experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from urllib.error import URLError

from .client import MODEL, MODEL_REV, OPENER, digest, request, summarize
from .contract import REVISION, RUNNER_SHA256
from .replay import validate_order

SEQUENCE = ("checkpoint", "profiled", "profiled", "checkpoint")
PROMPTS = Path(__file__).resolve().parents[1] / "examples/prompts.json"


def load_prompts(path):
    prompts = json.loads(path.read_text())
    folds = prompts["evaluation"]
    if not prompts["calibration"] or not folds or not all(folds.values()):
        raise ValueError("empty prompt split")
    data = [
        *prompts["calibration"],
        prompts["warmup"],
        *(s for prompts_in_group in folds.values() for s in prompts_in_group),
    ]
    if any(not isinstance(s, str) or not s.strip() for s in data) or len(
        {s.strip() for s in data}
    ) != len(data):
        raise ValueError("prompts must be nonempty and unique across all splits")
    return prompts


def command(port):
    return [
        str(Path(sys.executable).with_name("emmy")),
        "serve",
        f"{MODEL}@{MODEL_REV}",
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--runner",
        "generate",
        "--max-num-seqs",
        "1",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--no-enable-prefix-caching",
        "--enforce-eager",
        "--seed",
        "42",
    ]


def settings(policy, budget, order):
    env = {
        "EMMY_GEN_EXPERTS_GPU": str(budget),
        "EMMY_GEN_ROUTING_HISTOGRAM_INTERVAL": "0",
    }
    if policy == "calibrate":
        env.update(
            EMMY_GEN_ROUTING_HISTOGRAM_FILE=str(order),
            EMMY_GEN_ROUTING_HISTOGRAM_INTERVAL="1",
        )
    elif policy == "profiled":
        env["EMMY_GEN_EXPERTS_ORDER"] = str(order)
    elif policy != "checkpoint":
        raise ValueError("unknown policy")
    return env


def preflight():
    import torch
    from emmy import config

    if not (
        hasattr(config, "gen_experts_order")
        and hasattr(config, "gen_routing_histogram_file")
    ):
        raise RuntimeError(
            "this Emmy build lacks expert ordering. See docs/gpu.md for the pinned source build"
        )
    runner = Path(config.__file__).parent / "serving/gen_runner.py"
    if hashlib.sha256(runner.read_bytes()).hexdigest() != RUNNER_SHA256:
        raise RuntimeError("wrong Emmy runner revision")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one CUDA device")
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": props.name,
        "vram_bytes": props.total_memory,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "vllm": version("vllm"),
        "emmy_ml": version("emmy-ml"),
        "runner_sha256": RUNNER_SHA256,
    }


@contextmanager
def server(port, overrides, log):
    env = {k: v for k, v in os.environ.items() if not k.startswith("EMMY_")}
    env.update(overrides)
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind(("127.0.0.1", port))
    with log.open("xb") as stdout:
        proc = subprocess.Popen(
            command(port),
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"server stopped, inspect {log}")
                try:
                    with OPENER.open(
                        f"http://127.0.0.1:{port}/v1/models", timeout=3
                    ) as response:
                        if MODEL in {m["id"] for m in json.load(response)["data"]}:
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"server not ready, inspect {log}")
            yield
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            # The wrapper can finish before its vLLM child releases the port.
            for _ in range(60):
                with socket.socket() as test:
                    test.settimeout(1)
                    if test.connect_ex(("127.0.0.1", port)) != 0:
                        break
                time.sleep(1)


def write(path, data):
    with path.open("x") as f:
        print(json.dumps(data, indent=2), file=f)


def run(args, prompts, plan):
    meta = preflight()
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "plan.json", {**plan, **meta})
    order = dest / "order.json"
    with server(
        args.port, settings("calibrate", args.budget, order), dest / "calibrate.log"
    ):
        for prompt in prompts["calibration"]:
            request(args.port, prompt, args.tokens)
    layers = validate_order(json.loads(order.read_text()), range(48), 128)
    fixed = args.budget - 8
    if not any(set(row[:fixed]) != set(range(fixed)) for row in layers.values()):
        raise RuntimeError("no change to resident sets, stopping before timing")
    order_hash = digest(layers)
    rows = []
    with (dest / "requests.jsonl").open("x") as out:
        for launch, policy in enumerate(SEQUENCE):
            if digest(json.loads(order.read_text())["layers"]) != order_hash:
                raise ValueError("order changed after calibration")
            with server(
                args.port,
                settings(policy, args.budget, order),
                dest / f"{launch}-{policy}.log",
            ):
                request(args.port, prompts["warmup"], args.tokens)
                for rep in range(args.repeats):
                    work = [
                        (key, prompt)
                        for key, bank in prompts["evaluation"].items()
                        for prompt in bank
                    ]
                    random.Random(91 + rep).shuffle(work)
                    for kind, prompt in work:
                        row = {
                            "launch": launch,
                            "policy": policy,
                            "workload": kind,
                            "prompt_sha256": digest(prompt),
                            "repeat": rep,
                            **request(args.port, prompt, args.tokens),
                        }
                        print(json.dumps(row), file=out, flush=True)
                        rows.append(row)
    result = {"order_sha256": order_hash, "workloads": summarize(rows, args.hourly_usd)}
    write(dest / "summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--execute",
        action="store_true",
        help="start local servers and download model weights",
    )
    p.add_argument("--prompts", type=Path, default=PROMPTS)
    p.add_argument("--port", type=int, default=8123)
    p.add_argument(
        "--budget",
        type=int,
        default=64,
        help="experts per layer, including eight slots",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--hourly-usd", type=float)
    p.add_argument("--out", type=Path, default=Path("runs/experiment"))
    args = p.parse_args()
    if not (
        8 < args.budget < 128
        and args.repeats >= 1
        and 2 <= args.tokens <= 1024
        and 1024 <= args.port <= 65535
    ):
        p.error(
            "require budget 9..127, repeats >= 1, tokens 2..1024 and port 1024..65535"
        )
    if args.hourly_usd is not None and not 0 < args.hourly_usd < math.inf:
        p.error("a positive finite hourly price is required")
    prompts = load_prompts(args.prompts)
    plan = {
        "model": MODEL,
        "model_revision": MODEL_REV,
        "emmy_revision": REVISION,
        "budget": args.budget,
        "resident": args.budget - 8,
        "slots": 8,
        "sequence": SEQUENCE,
        "tokens": args.tokens,
        "repeats": args.repeats,
        "hourly_usd": args.hourly_usd,
        "prompts_sha256": digest(prompts),
        "measured_requests": 4
        * args.repeats
        * sum(map(len, prompts["evaluation"].values())),
        "server_command": command(args.port)[1:],
    }
    if args.execute:
        run(args, prompts, plan)
    else:
        print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
