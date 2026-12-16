"""Compare all expert budgets in the native pager with the independent Python replay."""

import argparse
import json
import subprocess
from pathlib import Path

from .client import digest
from .replay import check_ids, fit, load, run_layer, synthetic

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("resident", "slot_hits", "copies", "direct")


def sweep(exe, steps, order):
    n, k = len(order), len(steps[0])
    check_ids(order, n, n)
    for row in steps:
        check_ids(row, n, k)
    payload = [f"{n} {k} {len(steps)}", " ".join(map(str, order))]
    payload.extend(" ".join(map(str, row)) for row in steps)
    proc = subprocess.run(
        [str(exe)],
        check=False,
        input="\n".join(payload) + "\n",
        text=True,
        capture_output=True,
    )
    if proc.returncode:
        raise RuntimeError(f"{exe.name}: {proc.stderr.strip()}")
    rows = []
    for expected, line in enumerate(proc.stdout.splitlines(), 1):
        budget, *values = map(int, line.split())
        if (
            budget != expected
            or len(values) != 4
            or min(values) < 0
            or sum(values) != k * len(steps)
        ):
            raise ValueError("invalid native counters")
        rows.append(dict(zip(FIELDS, values, strict=True)))
    if len(rows) != n:
        raise ValueError("incomplete budget sweep")
    return rows


def compare(exe, calibration, test, n):
    if set(test) != set(calibration):
        raise ValueError("trace layers differ")
    learned = fit(calibration, n)["layers"]
    reports = []
    for layer, steps in sorted(test.items()):
        for name, order in (
            ("checkpoint", list(range(n))),
            ("profiled", learned[str(layer)]),
        ):
            rows = sweep(exe, steps, order)
            for budget, row in enumerate(rows, 1):
                reference = run_layer(steps, order, budget)
                if any(row[field] != reference[field] for field in FIELDS):
                    raise AssertionError(
                        f"counter mismatch for layer {layer}, {name}, budget {budget}"
                    )
            reports.append(
                {
                    "layer": layer,
                    "policy": name,
                    "budgets_checked": len(rows),
                    "steps": len(steps),
                    "counter_sha256": digest(rows),
                }
            )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sm",
        choices=("86", "89", "120"),
        help="also verify resident counts on this CUDA device target",
    )
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    exe = ROOT / "runs/native" / ("sweep-sm" + args.sm if args.sm else "sweep")
    if not exe.is_file():
        parser.error(
            f"missing {exe.name}. Run make native or make cuda SM=<target> first"
        )
    if args.calibration or args.evaluation:
        if not (
            args.calibration
            and args.evaluation
            and 1 <= args.top_k <= args.experts <= 256
        ):
            parser.error("supply two traces and valid dimensions")
        a, b = (
            load(p, args.experts, args.top_k)
            for p in (args.calibration, args.evaluation)
        )
        if a == b:
            parser.error("supply held-out evaluation data")
        cases = {"provided": compare(exe, a, b, args.experts)}
    else:
        if args.experts != 128 or args.top_k != 8:
            parser.error("custom dimensions require two traces")
        cases = {
            name: compare(exe, synthetic(1, 0), synthetic(2, shift), 128)
            for name, shift in (("matched", 0), ("shifted", 32))
        }
    print(
        json.dumps(
            {
                "backend": exe.name,
                "cuda_resident_cross_check": bool(args.sm),
                "total_comparisons": sum(
                    row["budgets_checked"] for v in cases.values() for row in v
                ),
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
