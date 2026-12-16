"""Compare an existing single-GPU host with a named hardware target. No cloud credentials."""

import argparse
import csv
import json
import re
import subprocess

TARGETS = {
    "aws": ("g6.4xlarge", "L4", 89),
    "azure": ("Standard_NV36ads_A10_v5", "A10", 86),
    "gcp": ("g2-standard-16", "L4", 89),
    "4090": ("single GPU", "RTX 4090", 89),
    "5090": ("single GPU", "RTX 5090", 120),
}


def plan(name):
    sku, model, sm = TARGETS[name]
    return {
        "target": name,
        "instance": sku,
        "expected_gpu": model,
        "sm": sm,
        "build": f"make cuda SM={sm}",
        "verify": f"python -m emmy_moe.native --sm {sm}",
        "status": "planned",
    }


def validate(record, raw):
    rows = list(csv.reader(raw.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError("expected one physical GPU from nvidia-smi")
    gpu, memory, cap, driver = (v.strip() for v in rows[0])
    if not re.search(
        r"\b" + re.escape(record["expected_gpu"]) + r"\b", gpu
    ) or cap.replace(".", "") != str(record["sm"]):
        raise ValueError("GPU model or compute capability differs from the plan")
    if int(memory) < (30000 if record["sm"] == 120 else 21000):
        raise ValueError("GPU reports less memory than expected for this target")
    return {
        **record,
        "observed_gpu": gpu,
        "memory_mib": int(memory),
        "driver": driver,
        "status": "device matched",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", choices=TARGETS)
    p.add_argument(
        "--inspect", action="store_true", help="query local hardware with nvidia-smi"
    )
    args = p.parse_args()
    row = plan(args.target)
    if args.inspect:
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,compute_cap,driver_version",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=15,
            )
            row = validate(row, raw)
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            p.error(str(err))
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
