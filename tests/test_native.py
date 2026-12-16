import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from emmy_moe import cloud, native, study

EXE = native.ROOT / "runs/native/sweep"


@unittest.skipUnless(EXE.exists(), "run make native first")
class NativeTests(unittest.TestCase):
    def test_random_orders_all_budgets(self):
        rand = random.Random(903)
        for n, k in [(1, 1), (2, 2), (17, 3), (64, 8), (256, 4)]:
            a, b = (
                {1: [rand.sample(range(n), k) for _ in range(15)]} for _ in range(2)
            )
            result = native.compare(EXE, a, b, n)
            self.assertEqual(sum(row["budgets_checked"] for row in result), 2 * n)

    def test_invalid_streams(self):
        for data in [
            "0 1 1",
            "257 1 3",
            "2 1 1 0 0 1",
            "2 2 1 1 0 0 0",
            "2 1 1 0 1 2",
            "2 1 1 1 0",
            "2 1 1 1 0 1 junk",
            "2 2 999999999",
        ]:
            with self.subTest(data=data):
                result = subprocess.run(
                    [str(EXE)], check=False, text=True, input=data, capture_output=True
                )
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    def test_full_residency_boundary(self):
        rows = native.sweep(EXE, [[1, 0], [1, 0]], [1, 0])
        self.assertEqual(
            rows[0], {"resident": 0, "slot_hits": 1, "copies": 1, "direct": 2}
        )
        self.assertEqual(rows[1]["resident"], 4)


class StudyTests(unittest.TestCase):
    def test_summary_matches(self):
        banks = study.banks()
        trials = list(study.matrix(banks))
        self.assertEqual(len({t["id"] for t in trials}), 648)
        saved = json.loads((native.ROOT / "evidence/study.json").read_text())
        self.assertEqual(study.overview(banks, trials), saved)
        self.assertEqual(saved["measured_output_tokens"], 62705664)

    def test_preview_only(self):
        profiles = study.banks()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan"
            study.emit(out, profiles, study.matrix(profiles))
            lines = (out / "trials.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 648)
            self.assertTrue(
                all(
                    "--execute" not in json.loads(line)["plan_command"]
                    for line in lines
                )
            )
            with self.assertRaises(FileExistsError):
                study.emit(out, profiles, [])

    def test_device_match(self):
        for target, name, mib, cap in [
            ("aws", "L4", 23034, "8.9"),
            ("azure", "A10", 23028, "8.6"),
            ("gcp", "L4", 23034, "8.9"),
            ("4090", "GeForce RTX 4090", 24564, "8.9"),
            ("5090", "GeForce RTX 5090", 32607, "12.0"),
        ]:
            actual = cloud.validate(
                cloud.plan(target), f"NVIDIA {name}, {mib}, {cap}, 580.0"
            )
            self.assertEqual(actual["status"], "device matched")

    def test_reject_wrong_device(self):
        for raw in [
            "",
            "NVIDIA L40, 48000, 8.9, 580.0",
            "NVIDIA L4, 6000, 8.9, 580.0",
            "NVIDIA L4, 23034, 8.6, 580.0",
            "L4,24000,8.9,580\nL4,24000,8.9,580",
        ]:
            with self.assertRaises(ValueError):
                cloud.validate(cloud.plan("aws"), raw)
