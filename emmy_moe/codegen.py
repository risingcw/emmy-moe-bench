"""Cross-compile Emmy's paging decision program. No GPU or checkpoint is needed."""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

# One sentinel after the pages and the slots. The eight-entry move list has no sentinel.
PROGRAM = """from emmy.compiler.backend.paging import PagingProgram
def z(n): return torch.zeros(n, dtype=torch.int64)
PagingProgram()(torch.zeros(129, dtype=torch.int32), z(9), z(129), z(9), z(1), z(8), z(8))"""


def split_kernels(text, target):
    parts = re.split(r"^=== [0-9]+: (\w+) ===\s*$", text, flags=re.MULTILINE)
    if parts[0].strip() or len(parts) < 3:
        raise ValueError("unrecognized Emmy PTX listing")
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        if not re.search(rf"^\.target\s+{re.escape(target)}\b", body, re.MULTILINE):
            raise ValueError(f"wrong PTX target for {name}")
        if not re.search(rf"\.entry\s+{re.escape(name)}\(", body):
            raise ValueError(f"missing PTX entry for {name}")
        yield name, body.strip() + "\n"


def build(target, out, assembler):
    out.mkdir(parents=True, exist_ok=True)
    emmy = Path(sys.executable).with_name("emmy")
    kernels = []
    with TemporaryDirectory() as temp:
        listing = Path(temp) / "listing.txt"
        subprocess.run(
            [
                str(emmy),
                "compile",
                "--target",
                target,
                "--ir",
                "ptx",
                "-c",
                PROGRAM,
                "-o",
                str(listing),
            ],
            check=True,
        )
        for i, (name, body) in enumerate(split_kernels(listing.read_text(), target)):
            path = out / f"decide-{i}.ptx"
            path.write_text(body)
            item = {
                "file": path.name,
                "entry": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            if assembler:
                binary = Path(temp) / f"{i}.cubin"
                subprocess.run(
                    [assembler, f"-arch={target}", str(path), "-o", str(binary)],
                    check=True,
                )
                if not binary.read_bytes().startswith(b"\x7fELF"):
                    raise RuntimeError("ptxas produced no CUDA binary")
                item["cubin_bytes"] = binary.stat().st_size
            kernels.append(item)
    return kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/codegen"))
    parser.add_argument(
        "--targets", nargs="+", choices=["sm_89", "sm_120"], default=["sm_89", "sm_120"]
    )
    parser.add_argument(
        "--assemble", action="store_true", help="add a ptxas check for every kernel"
    )
    args = parser.parse_args()
    assembler = None
    if args.assemble:
        assembler = shutil.which("ptxas")
        if not assembler:
            from importlib.metadata import distribution

            assembler = str(
                distribution("nvidia-cuda-nvcc-cu12").locate_file(
                    "nvidia/cuda_nvcc/bin/ptxas"
                )
            )
    report = {
        "program": "emmy.compiler.backend.paging.PagingProgram",
        "shape": {"pages": 128, "slots": 8, "max_moves": 8},
        "execution": "offline cross-compilation only",
        "emmy_ml": version("emmy-ml"),
        "torch": version("torch"),
        "python": platform.python_version(),
        "ptxas": subprocess.check_output([assembler, "--version"], text=True)
        .strip()
        .splitlines()[-1]
        if assembler
        else None,
        "targets": {},
    }
    for target in args.targets:
        kernels = build(target, args.out / target, assembler)
        report["targets"][target] = kernels
        print(
            f"{target}: {len(kernels)} kernels compiled"
            + (" and assembled" if assembler else "")
        )
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
