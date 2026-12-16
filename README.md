# emmy-moe-bench

**When does changing which experts stay in GPU memory actually help?**

A reproducible study of [Emmy](https://github.com/cloudrift-ai/emmy)'s paging decisions and the expert-order interface proposed in [PR #1541](https://github.com/cloudrift-ai/emmy/pull/1541). Start on a CPU. The target for hardware measurements is Qwen3-30B-A3B-FP8 on a single RTX 4090.

[CPU quick start](#reproduce) · [GPU protocol](docs/gpu.md) · [Raw results](evidence/replay.json) · [Automated checks](https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml)

## What the replay shows

A profile learned on past requests can make paging worse when the next workload uses different experts. With a budget of 64 experts per layer, the pager moved **333 → 128** pages when the popular experts stayed the same, but **352 → 456** after a shift. These are synthetic counts. The next question is whether the change is visible in token delivery time on real hardware.

![Counts of page moves per 768 synthetic picks for checkpoint and profiled order at four budgets](docs/replay.svg)

Each synthetic step picks six of 32 popular experts and two of the other 96. Calibration and evaluation use different random streams. The shifted case replaces all 32 popular experts. Every case starts with an empty movable cache. The full [method](docs/method.md) explains the two kinds of hits and how to replay a custom trace.

## Evidence

| Check | What ran | Output |
| --- | --- | --- |
| Paging | Reference replay checked step by step against Emmy's PyTorch paging modules on CPU | [16 synthetic cases](evidence/replay.json) |
| Compiler | Offline PTX emission and assembly with NVIDIA ptxas | [SM 89 and SM 120](evidence/ptx/manifest.json) |
| Expert order | CPU contract against the pinned draft serving code | [Order agreement and 12 routed-combine comparisons](evidence/contract.json) |

**GPU measurements are pending.** No Qwen weights were used for the CPU checks. The [planned experiment](evidence/plan.json) uses a separate calibration pass and four server launches with 108 measured requests across code, math and chat.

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

To reproduce the draft API check, fetch the exact source revision in a separate folder. The command executes the upstream serving code on synthetic CPU tensors. It checks the checkout revision and the runner's hash before loading it.

```bash
git init -q ../emmy-1541
git -C ../emmy-1541 fetch --depth 1 https://github.com/cloudrift-ai/emmy.git c35a9fd46bf107de282c89e684ab035a90ca1cd6
git -C ../emmy-1541 checkout --detach FETCH_HEAD
OMP_NUM_THREADS=1 python -m emmy_moe.contract ../emmy-1541
```

## On a GPU

```bash
python3 -m emmy_moe.experiment --budget 64
```

The default command only prints the plan. Follow the [single-GPU protocol](docs/gpu.md) to build the pinned serving environment, collect an order and time both policies on an existing host. The launcher checks the installed runner, disables profiling for timed trials and refuses to summarize unequal output token sequences.

## Upstream and scope

This independent project uses [CloudRift's Emmy compiler](https://github.com/cloudrift-ai/emmy). The [expert-order proposal](https://github.com/cloudrift-ai/emmy/pull/1541) belongs to its upstream authors. Our contribution is a reference replay, a check against the upstream implementation, reproducible PTX builds and a held-out experiment that tests the effect of changing workloads. There is no claim of sponsorship or measured acceleration.
