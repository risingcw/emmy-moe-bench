# emmy-moe-bench

**When does changing which experts stay in GPU memory actually help?**

A reproducible study of [Emmy](https://github.com/cloudrift-ai/emmy)'s paging decisions and the expert-order interface proposed in [PR #1541](https://github.com/cloudrift-ai/emmy/pull/1541). Start on a CPU. The target for hardware measurements is Qwen3-30B-A3B-FP8 on a single RTX 4090.

## Evidence

| Check | What ran | Output |
| --- | --- | --- |
| Paging | Reference replay checked step by step against Emmy's PyTorch paging modules on CPU | [16 synthetic cases](evidence/replay.json) |
| Compiler | Offline PTX emission and assembly with NVIDIA ptxas | [SM 89 and SM 120](evidence/ptx/manifest.json) |
| Expert order | CPU contract against the pinned draft serving code | [Order agreement and 12 routed-combine comparisons](evidence/contract.json) |

No GPU performance measurements have been collected. The synthetic inputs exercise paging behavior and do not represent a Qwen routing trace.

## Reproduce

Use Linux x86-64 and Python 3.12. From the repository root, run the offline demo with the standard library alone.

```bash
python3 -m emmy_moe.replay
```

For the CPU oracle and compiler checks, install the exact CPU PyTorch build first.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
python -m emmy_moe.replay --verify
python -m emmy_moe.codegen --assemble
```
