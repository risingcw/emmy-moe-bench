"""Generate a multilingual experiment matrix locally. No jobs are submitted."""

import argparse
import itertools
import json
import math
import shlex
from pathlib import Path

from .client import digest
from .experiment import SEQUENCE, load_prompts, write

LANGS = ("en", "zh", "es")
DOMAINS = ("code", "math", "chat")
GPUS = ("4090", "5090")
HOSTS = ("h1", "h2", "h3")
BUDGETS = (32, 48, 64, 80)
LENGTHS = (128, 256, 512)
REPEATS = 3


def banks():
    path = Path(__file__).resolve().parents[1] / "examples/languages"
    data = {lang: json.loads((path / f"{lang}.json").read_text()) for lang in LANGS}
    seen = set()
    for bank in data.values():
        for split, n in (("calibration", 4), ("evaluation", 3)):
            if set(bank[split]) != set(DOMAINS):
                raise ValueError("unexpected task set")
            for values in bank[split].values():
                if len(values) != n:
                    raise ValueError("unbalanced prompt bank")
                for prompt in values:
                    if not prompt.strip() or prompt.strip() in seen:
                        raise ValueError("empty or overlapping prompts")
                    seen.add(prompt.strip())
    evaluation = {
        f"{lang}-{task}": data[lang]["evaluation"][task]
        for lang in LANGS
        for task in DOMAINS
    }
    return {
        f"{lang}-{task}": {
            "calibration": data[lang]["calibration"][task],
            "warmup": "Give a short explanation of how a sundial works.",
            "evaluation": evaluation,
        }
        for lang in LANGS
        for task in DOMAINS
    }


def matrix(profiles):
    for gpu, host, profile, budget, length in itertools.product(
        GPUS, HOSTS, profiles, BUDGETS, LENGTHS
    ):
        yield {
            "id": f"{gpu}-{host}-{profile}-b{budget}-t{length}",
            "gpu": gpu,
            "host": host,
            "profile": profile,
            "budget": budget,
            "tokens": length,
        }


def overview(profiles, trials):
    measured = (
        sum(map(len, next(iter(profiles.values()))["evaluation"].values()))
        * REPEATS
        * len(SEQUENCE)
    )
    return {
        "status": "planned only",
        "gpu_classes": list(GPUS),
        "host_labels_per_gpu": len(HOSTS),
        "languages": list(LANGS),
        "tasks": list(DOMAINS),
        "calibration_profiles": len(profiles),
        "budgets": list(BUDGETS),
        "lengths": list(LENGTHS),
        "trials": len(trials),
        "measured_requests_per_trial": measured,
        "measured_requests": measured * len(trials),
        "measured_output_tokens": measured * sum(t["tokens"] for t in trials),
        "bank_sha256": digest(profiles),
    }


def emit(root, profiles, trials):
    root.mkdir(parents=True, exist_ok=False)
    for name, bank in profiles.items():
        path = root / f"{name}.json"
        write(path, bank)
        load_prompts(path)
    with (root / "trials.jsonl").open("x") as stream:
        for trial in trials:
            args = [
                "python",
                "-m",
                "emmy_moe.experiment",
                "--prompts",
                str(root / (trial["profile"] + ".json")),
                "--budget",
                str(trial["budget"]),
                "--tokens",
                str(trial["tokens"]),
                "--repeats",
                str(REPEATS),
                "--out",
                str(root / trial["id"]),
            ]
            print(json.dumps({**trial, "plan_command": shlex.join(args)}), file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--emit", type=Path, help="new directory for prompt banks and dry-run commands"
    )
    parser.add_argument(
        "--minutes",
        type=float,
        nargs=3,
        metavar=("T128", "T256", "T512"),
        help="pilot wall minutes per complete trial at each length, including startup",
    )
    args = parser.parse_args()
    profiles = banks()
    trials = list(matrix(profiles))
    report = overview(profiles, trials)
    if args.minutes:
        if not all(math.isfinite(t) and t > 0 for t in args.minutes):
            parser.error("supply positive finite durations")
        mins = dict(zip(LENGTHS, args.minutes, strict=True))
        report["assumed_min_per_trial"] = mins
        report["estimated_gpu_hours"] = round(
            math.fsum(mins[t["tokens"]] for t in trials) / 60, 2
        )
    if args.emit:
        emit(args.emit, profiles, trials)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
