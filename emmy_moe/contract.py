"""Exercise the CPU order writer, reader and routed combine in a clean, pinned Emmy checkout."""

import argparse
import hashlib
import json
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from .replay import fit, synthetic

REVISION = "c35a9fd46bf107de282c89e684ab035a90ca1cd6"
RUNNER_SHA256 = "2193337703d170bb774186910b16064cec4cdf41d25f81da7f32c3b9ceb9df7b"


def check_checkout(path):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != REVISION or git(
        "status", "--porcelain", "--", "emmy"
    ):
        raise ValueError("expected a clean checkout of Emmy at " + REVISION)
    source = path / "emmy/serving/gen_runner.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != RUNNER_SHA256:
        raise ValueError("unexpected gen_runner.py")
    return source


def verify(path):
    source = check_checkout(path)
    import emmy.serving
    import torch

    # Use only the PR serving modules here. The compiler and Rust extensions come
    # from the wheel. Live serving uses a separate, complete source build.
    emmy.serving.__path__.insert(0, str(source.parent))
    from emmy.serving import gen_runner as runner

    if Path(runner.__file__).resolve() != source.resolve():
        raise RuntimeError("incorrect runner loaded")
    calibration = synthetic(1, 0)
    expected = fit(calibration, 128)
    probe = runner.EmmyGenRunner.__new__(runner.EmmyGenRunner)
    probe._routing_histogram_counts = torch.zeros(2, 2, 128, dtype=torch.long)
    probe._routing_histogram_interval = 1
    probe._routing_histogram_calls = 0
    probe._moe = [
        {"local_layer": i, "layer": i, "num_experts": 128, "top_k": 8} for i in range(2)
    ]
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "order.json"
        probe._routing_histogram_file = str(output)
        for layer, steps in calibration.items():
            probe._record_routing(probe._moe[layer], torch.tensor(steps), 1)
            # A prefill-heavy prefix must not skew the decode profile.
            probe._record_routing(probe._moe[layer], torch.arange(8).repeat(1024, 1), 0)
        probe.maybe_log_routing_histogram()
        if json.loads(output.read_text()) != expected:
            raise AssertionError("decode order differs from upstream")
    torch.manual_seed(231)
    weights = torch.randn(128, 16, 16)

    def combine(table, x, scores, picks, position=None):
        def dispatch(inputs, take, counts):
            places = torch.arange(128).repeat_interleave(torch.tensor(counts))
            y = torch.bmm(inputs[take, None, :], table[places]).squeeze(1)
            return y, torch.arange(len(take))

        return runner.combine_routed_experts(
            x, (scores, picks), dispatch, num_experts=128, position=position
        )

    cases = []
    for shift in [0, 32]:
        for layer, steps in synthetic(2, shift).items():
            order = runner._expert_order(expected["layers"], layer, 128)
            for batch in [1, 7, 48]:
                x = torch.randn(batch, 16)
                picks = torch.tensor(steps[:batch])
                scores = torch.softmax(torch.randn(batch, 8), dim=-1)

                a = combine(weights, x, scores, picks)
                b = combine(weights[order], x, scores, picks, order.argsort())
                torch.testing.assert_close(a, b, atol=0, rtol=0)
                cases.append(
                    {
                        "shift": shift,
                        "layer": layer,
                        "rows": batch,
                        "max_abs_error": (a - b).abs().max().item(),
                    }
                )
    return {
        "device": "cpu",
        "inputs": "synthetic float32",
        "compiler_wheel": version("emmy-ml"),
        "torch": version("torch"),
        "serving_revision": REVISION,
        "runner_sha256": RUNNER_SHA256,
        "decode_order_matches": True,
        "routed_combine": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkout",
        type=Path,
        help="trusted official Emmy source at the pinned revision",
    )
    print(json.dumps(verify(parser.parse_args().checkout.resolve()), indent=2))
