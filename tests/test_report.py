import csv
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from emmy_moe import replay, report


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.cases = {
            "toy": replay.evaluate(
                {0: [[0, 1], [1, 2]]}, {0: [[0, 2], [1, 0]]}, 3, [1, 2, 3]
            )
        }

    def test_null_and_direct(self):
        report.populate(self.db, self.cases, 3)
        data = report.aggregate(self.db, 3, 2, True)
        low, _, full = data["rows"]
        self.assertEqual(low["baseline_direct"], 2)
        self.assertEqual(
            low["baseline_misses"], low["baseline_direct"] + low["baseline_moves"]
        )
        self.assertIsNone(full["change_pct"])
        self.assertEqual(full["profiled_resident"], 4)
        self.assertEqual(data["summary"][0]["budgets"], 3)

    def test_detect_bad_counts(self):
        self.cases["toy"][0]["copies"] += 1
        with self.assertRaises(sqlite3.IntegrityError):
            report.populate(self.db, self.cases, 3)

    def test_reject_missing_pair(self):
        self.cases["toy"].pop()
        with self.assertRaises(ValueError):
            report.populate(self.db, self.cases, 3)

    def test_recorded_synthetic_values(self):
        cases = {
            name: replay.evaluate(
                replay.synthetic(1, 0), replay.synthetic(2, shift), 128, range(1, 129)
            )
            for name, shift in (("matched", 0), ("shifted", 32))
        }
        report.populate(self.db, cases, 128)
        result = report.aggregate(self.db, 128, 8)
        lookup = {(r["scenario"], r["budget"]): r for r in result["rows"]}
        self.assertEqual(len(lookup), 256)
        for raw in json.loads((report.ROOT / "evidence/replay.json").read_text())[
            "rows"
        ]:
            key = "baseline" if raw["policy"] == "checkpoint" else "profiled"
            self.assertEqual(
                raw["copies"], lookup[raw["scenario"], raw["budget"]][key + "_moves"]
            )

    def test_export_is_local_and_no_overwrite(self):
        report.populate(self.db, self.cases, 3)
        data = report.aggregate(self.db, 3, 2, True)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            page, table = root / "report.html", root / "data.csv"
            report.export(data, page, table)
            content = page.read_text()
            self.assertIn("data:image/png;base64,", content)
            self.assertNotIn("<script src=", content)
            self.assertNotIn('"picks":[', content)
            with table.open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            with self.assertRaises(FileExistsError):
                report.export(data, page)
            target = root / "replay.db"
            with closing(sqlite3.connect(target)) as dest:
                self.db.backup(dest)
                self.assertEqual(
                    dest.execute("SELECT count(*) FROM comparisons").fetchone()[0], 3
                )

    def run_report(self, *options):
        return subprocess.run(
            [sys.executable, "-m", "emmy_moe.report", *options],
            cwd=report.ROOT,
            check=False,
            capture_output=True,
            text=True,
        )

    def test_custom_trace_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            page, table, store = (
                root / "index.html",
                root / "rows.csv",
                root / "rows.sqlite",
            )
            proc = self.run_report(
                "--calibration",
                "examples/calibration.jsonl",
                "--evaluation",
                "examples/heldout.jsonl",
                "--experts",
                "8",
                "--top-k",
                "2",
                "--out",
                page,
                "--csv",
                table,
                "--db",
                store,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn('"source":"provided"', page.read_text())
            with table.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 8)
            self.assertEqual(
                (rows[3]["baseline_moves"], rows[3]["profiled_moves"]), ("3", "2")
            )
            with closing(sqlite3.connect(store)) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT baseline_moves, profiled_moves FROM comparisons WHERE budget=4"
                    ).fetchone(),
                    (3, 2),
                )

    def test_reject_collisions_or_data_leakage_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "result.html"
            fixture = "examples/calibration.jsonl"
            inputs = [
                ["--csv", target],
                ["--calibration", fixture],
                [
                    "--calibration",
                    fixture,
                    "--evaluation",
                    fixture,
                    "--experts",
                    "8",
                    "--top-k",
                    "2",
                ],
            ]
            for args in inputs:
                with self.subTest(args=args):
                    proc = self.run_report("--out", target, *args)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertFalse(target.exists())
