"""Generate a standalone replay explorer, with optional SQLite and CSV exports."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from string import Template

from .replay import evaluate, load, synthetic

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "analytics/replay.sql"


def populate(db, cases, experts):
    db.executescript(SCHEMA.read_text(encoding="utf-8"))
    with db:
        for scenario, rows in cases.items():
            db.executemany(
                """INSERT INTO observations VALUES
              (:scenario,:budget,:policy,:picks,:resident,:slot_hits,:copies,:direct)""",
                (dict(row, scenario=scenario) for row in rows),
            )
            budgets = [
                r[0]
                for r in db.execute(
                    "SELECT budget FROM comparisons WHERE scenario=? ORDER BY budget",
                    (scenario,),
                )
            ]
            if budgets != list(range(1, experts + 1)) or len(rows) != 2 * experts:
                raise ValueError(
                    "missing, extra or inconsistent checkpoint/profiled pairs"
                )


def aggregate(db, experts, k, provided=False):
    db.row_factory = sqlite3.Row
    rows = [
        dict(r)
        for r in db.execute("SELECT * FROM comparisons ORDER BY scenario,budget")
    ]
    summary = [
        dict(r) for r in db.execute("SELECT * FROM workload_summary ORDER BY scenario")
    ]
    return {
        "source": "provided" if provided else "synthetic",
        "experts": experts,
        "topK": k,
        "rows": rows,
        "summary": summary,
    }


def html(data):
    def read(name):
        return (ROOT / "web" / name).read_text(encoding="utf-8")

    logo = base64.b64encode((ROOT / "assets/emmy-mark.png").read_bytes()).decode(
        "ascii"
    )
    # Embed aggregates only. No user-supplied prompt or sequence of picks is needed to view the chart.
    return Template(read("report.html")).substitute(
        style=read("report.css"),
        javascript=read("report.js"),
        logo=logo,
        payload=json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        ),
    )


def export(data, out, table=None):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(html(data))
    if table:
        table.parent.mkdir(parents=True, exist_ok=True)
        with table.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data["rows"][0]))
            writer.writeheader()
            writer.writerows(data["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/explorer.html"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--experts", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    outputs = [p.resolve() for p in (args.out, args.csv, args.db) if p]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("choose distinct new paths for each output")
    n, k = args.experts, args.top_k
    if not 1 <= k <= n <= 256:
        parser.error("require 1 <= top-k <= experts <= 256")
    supplied = bool(args.calibration or args.evaluation)
    if supplied:
        if not (args.calibration and args.evaluation):
            parser.error("both traces are required")
        train, test = [load(p, n, k) for p in (args.calibration, args.evaluation)]
        if train == test:
            parser.error("evaluation must be held out")
        traces = {"provided": (train, test)}
    else:
        if (n, k) != (128, 8):
            parser.error("custom dimensions require both traces")
        traces = {
            name: (synthetic(1, 0), synthetic(2, offset))
            for name, offset in [("matched", 0), ("shifted", 32)]
        }
    cases = {
        name: evaluate(a, b, n, range(1, n + 1)) for name, (a, b) in traces.items()
    }
    with closing(sqlite3.connect(":memory:")) as db:
        populate(db, cases, n)
        data = aggregate(db, n, k, supplied)
        export(data, args.out, args.csv)
        if args.db:
            args.db.parent.mkdir(parents=True, exist_ok=True)
            args.db.touch(exist_ok=False)
            with closing(sqlite3.connect(args.db)) as disk:
                db.backup(disk)
    print(f"Wrote {len(data['rows'])} paired observations to {args.out}")


if __name__ == "__main__":
    main()
