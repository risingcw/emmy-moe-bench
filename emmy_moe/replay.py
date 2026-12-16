"""Decode-only trace analysis. Each JSON line is one layer's top-k picks at one step."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def check_ids(ids, experts, count):
    if (
        not isinstance(ids, list)
        or len(ids) != count
        or any(type(x) is not int or not 0 <= x < experts for x in ids)
        or len(set(ids)) != count
    ):
        raise ValueError(f"expected {count} distinct integer IDs in [0, {experts})")


def validate_order(data, layers, experts):
    order = data.get("layers") if isinstance(data, dict) else None
    if not isinstance(order, dict) or set(order) != {str(i) for i in layers}:
        raise ValueError("expert order must specify exactly the expected layers")
    for row in order.values():
        check_ids(row, experts, experts)
    return order


def load(path, experts, k):
    groups = defaultdict(list)
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if (
            not isinstance(row, dict)
            or set(row) != {"layer", "picks"}
            or type(row["layer"]) is not int
            or row["layer"] < 0
        ):
            raise ValueError(f"{path}:{line_no}: expected layer and picks")
        check_ids(row["picks"], experts, k)
        groups[row["layer"]].append(row["picks"])
    if not groups:
        raise ValueError("empty trace")
    return dict(groups)


def fit(calibration, experts):
    """Rank by decode counts only. Ties break by original checkpoint ID."""
    order = {}
    for layer, steps in sorted(calibration.items()):
        freq = Counter(x for step in steps for x in step)
        order[str(layer)] = sorted(range(experts), key=lambda e: (-freq[e], e))
    return {"layers": order}


def run_layer(steps, order, budget, *, verify=False):
    """Replay in physical order, protecting every marked page before choosing victims."""
    n, k = len(order), len(steps[0])
    check_ids(order, n, n)
    if not 1 <= budget <= n:
        raise ValueError(f"budget must be within [1, {n}]")
    slots = min(budget, k) if budget < n else 0
    fixed = budget - slots
    position = {expert: i for i, expert in enumerate(order)}
    if verify and slots:
        from .upstream import Oracle

        oracle = Oracle(n, k, budget)
    cache = [n] * slots
    ages = [0] * slots
    counts = Counter(picks=0, resident=0, slot_hits=0, copies=0, direct=0)
    for tick, picks in enumerate(steps, 1):
        check_ids(picks, n, k)
        marked = {position[e] for e in picks}
        counts["picks"] += k
        counts["resident"] += sum(e < fixed for e in marked)
        misses = sorted(e for e in marked if e >= fixed and e not in cache)
        victims = sorted((ages[i], i) for i, e in enumerate(cache) if e not in marked)
        for i, e in enumerate(cache):
            if e in marked:
                ages[i] = tick
                counts["slot_hits"] += 1
        moves = [(e, i) for e, (_, i) in zip(misses, victims)]
        counts["copies"] += len(moves)
        counts["direct"] += len(misses) - len(moves)
        for e, i in moves:
            cache[i], ages[i] = e, tick
        if verify and slots:
            oracle.check(marked, moves, cache, ages)
    return counts


def evaluate(calibration, test, experts, budgets, verify=False):
    if set(test) != set(calibration):
        raise ValueError("calibration and evaluation layer sets differ")
    learned = fit(calibration, experts)
    rows = []
    for budget in budgets:
        for policy in ("checkpoint", "profiled"):
            counts = Counter()
            for layer, steps in sorted(test.items()):
                order = (
                    list(range(experts))
                    if policy == "checkpoint"
                    else learned["layers"][str(layer)]
                )
                counts.update(run_layer(steps, order, budget, verify=verify))
            if counts["picks"] != sum(
                counts[k] for k in ("resident", "slot_hits", "copies", "direct")
            ):
                raise RuntimeError("pick accounting failed")
            rows.append({"budget": budget, "policy": policy, **counts})
    return rows


def synthetic(seed, shift):
    """Artificially concentrated routes with optional rotation of each layer's hot set."""
    rng = random.Random(seed)
    traces = {}
    for layer in range(2):
        ids = list(range(128))
        random.Random(707 + layer).shuffle(ids)
        hot = ids[shift : shift + 32]
        other = [e for e in ids if e not in hot]
        traces[layer] = [rng.sample(hot, 6) + rng.sample(other, 2) for _ in range(48)]
    return traces


def demo(verify=False):
    calibration = synthetic(1, 0)
    rows = []
    for name, shift in (("matched", 0), ("shifted", 32)):
        result = evaluate(
            calibration, synthetic(2, shift), 128, [32, 48, 64, 80], verify
        )
        rows.extend({"scenario": name, **row} for row in result)
    return {
        "source": "synthetic",
        "experts": 128,
        "top_k": 8,
        "layers": 2,
        "steps_per_layer": 48,
        "upstream_checked": verify,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--order", type=Path, help="new file for a fitted order")
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--budgets", nargs="+", type=int, default=[32, 48, 64, 80])
    parser.add_argument(
        "--verify", action="store_true", help="cross-check the Emmy pager on CPU"
    )
    args = parser.parse_args()
    if args.calibration is None and args.evaluation is None:
        if (
            args.order
            or args.experts != 128
            or args.top_k != 8
            or args.budgets != [32, 48, 64, 80]
        ):
            parser.error("custom settings require --calibration and --evaluation")
        report = demo(args.verify)
    else:
        if not (
            args.calibration and args.evaluation and 0 < args.top_k <= args.experts
        ):
            parser.error("provide both traces and a valid top-k")
        train, test = [
            load(p, args.experts, args.top_k)
            for p in (args.calibration, args.evaluation)
        ]
        if train == test:
            parser.error("use a held-out trace, not a copy of the calibration data")
        rows = evaluate(train, test, args.experts, args.budgets, args.verify)
        report = {
            "source": "provided",
            "experts": args.experts,
            "top_k": args.top_k,
            "upstream_checked": args.verify,
            "rows": rows,
            "sha256": {
                k: hashlib.sha256(p.read_bytes()).hexdigest()
                for k, p in (
                    ("calibration", args.calibration),
                    ("evaluation", args.evaluation),
                )
            },
        }
        if args.order:
            with args.order.open("x") as f:
                print(json.dumps(fit(train, args.experts)), file=f)
    if args.verify:
        from importlib.metadata import version

        report["emmy_ml"] = version("emmy-ml")
        report["torch"] = version("torch")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
