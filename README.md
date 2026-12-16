<p align="center">
  <img src="assets/emmy-mark.png" width="128" height="128" alt="Emmy MoE Bench logo">
</p>
<h1 align="center">Emmy MoE Bench</h1>
<p align="center"><strong>Which experts should stay on a 24 GB GPU?</strong></p>
<p align="center">
  <a href="https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml"><img alt="Verify" src="https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml/badge.svg"></a>
  <a href="docs/build.md"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-27608B"></a>
  <a href="native"><img alt="Native code in C, C++ and CUDA" src="https://img.shields.io/badge/native-C%20%C2%B7%20C%2B%2B%20%C2%B7%20CUDA-087967"></a>
  <a href="docs/report.md"><img alt="Offline explorer" src="https://img.shields.io/badge/explorer-offline-C57125"></a>
</p>
<p align="center">
  English · <a href="README.zh-CN.md">简体中文</a>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/report.md">Replay explorer</a> ·
  <a href="docs/gpu.md">GPU protocol</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

A classroom switches from Python exercises in English to geometry questions in Mandarin. Will keeping yesterday’s most popular model weights on the GPU help the next class, or make it wait longer?

**Emmy MoE Bench** replays mixture-of-experts (MoE) routing decisions, checks them against [CloudRift’s Emmy compiler](https://github.com/cloudrift-ai/emmy) and tests how much data a new expert order might move. Our first hardware target is **Qwen3-30B-A3B-FP8 on a single RTX 4090**. Its checkpoint exceeds the card’s 24 GB of memory. A practical way to select resident experts could help schools and small labs run a multilingual assistant with the hardware they have.

> [!NOTE]
> The results here come from synthetic CPU replay and offline compilation. Full-model fit, GPU throughput and serving cost remain open questions.

## Quick start

With Python 3.12, generate an interactive report using only the standard library. No account, model download or GPU is required.

```bash
git clone https://github.com/risingcw/emmy-moe-bench.git
cd emmy-moe-bench
python3 -m emmy_moe.report
```

Open `runs/explorer.html` in a browser. Switch from **Same hot set** to **Different hot set** at the default budget of 64. Then drag the slider down to one slot and compare **Page moves** with **Direct host reads**. The [explorer guide](docs/report.md) explains how to bring your own traces and export CSV or SQLite.

| I want to… | Run from the repository root |
| --- | --- |
| Inspect the four reference budgets | `python3 -m emmy_moe.replay` |
| Compare native and Python counters | `make native && python3 -m emmy_moe.native` |
| Check the C API, replay, reports and plans | [`./scripts/check.sh`](docs/build.md) |
| Inspect a single-GPU pilot without launching a server | `python3 -m emmy_moe.experiment --budget 64` |
| Preview the multilingual study | `python3 -m emmy_moe.study` |

## What the replay shows

We rank experts by how frequently calibration requests use them. We then freeze the ranking and replay separate evaluation requests in both the original checkpoint order and the learned order. Each case below has 768 expert selections. With 64 positions per layer, 56 experts remain resident and eight slots rotate.

| Evaluation traffic | Checkpoint moves | Profiled moves | Change |
| --- | ---: | ---: | ---: |
| Same popular experts | 333 | 128 | −61.6% |
| New popular experts | 352 | 456 | +29.5% |

![Synthetic page moves across four budgets. The profile helps when the hot set stays stable and can hurt when it changes.](docs/replay.svg)

**The profile can go stale.** In the shifted case, the learned order increases page moves at 101 of 128 budgets. In the matched case it reduces them at 125. Both are controlled synthetic workloads. [Read how we generate the routes](docs/method.md) or [reproduce the full sweep with SQL](docs/report.md).

## Evidence you can reproduce

| Question | What we checked | Record |
| --- | --- | --- |
| Does replay agree with Emmy? | Moves, ages, slots and address tables at each step | [1,536 layer steps](evidence/replay.json) |
| Do the C and C++ implementations agree with Python? | Four counters at every budget across two workloads | [1,024 comparisons](evidence/native.json) |
| Does expert reordering preserve the routed output? | Draft order reader, writer and combine on synthetic FP32 tensors | [12 CPU comparisons](evidence/contract.json) |
| Can Emmy compile the paging program? | Emit PTX and assemble it with NVIDIA ptxas for two targets | [Five kernels per target](evidence/ptx/manifest.json) |
| Can the CUDA coverage check build? | Compile and link with NVCC for SM 86, 89 and 120 | [Build record and checksums](evidence/cuda-build.json) |

For the pinned [Emmy expert-order proposal](https://github.com/cloudrift-ai/emmy/pull/1541), see the [build guide](docs/build.md). It separates the released compiler wheel, the draft serving code and the GPU experiment environment.

## The multilingual study

The first milestone is a [108-request pilot](evidence/plan.json) on one RTX 4090. We will verify model fit, check that the resident set changes and compare complete output token hashes before interpreting latency. A failed launch or mismatched output is itself a result worth reporting.

The [larger study](docs/study.md) varies language, task, device, host, budget and output length. The [prompt bank](examples/languages) covers English, Mandarin and Spanish across code, math and chat. The full plan contains **648 proposed trials**, up to **209,952 timed requests**. We will use pilot durations to estimate GPU hours and run only feasible configurations.

[Study design](docs/study.md) · [Single-GPU protocol](docs/gpu.md) · [Machine-readable plan](evidence/study.json)

## Project map

| Path | Role |
| --- | --- |
| [`emmy_moe/`](emmy_moe) | Python reference, Emmy checks, serving client and study planner |
| [`native/`](native) | C11 pager, C++17 budget sweep and CUDA prefix-coverage kernels |
| [`analytics/`](analytics) | SQLite constraints and views for paired observations |
| [`web/`](web) | Self-contained HTML, CSS and JavaScript explorer |
| [`tests/`](tests) | Replay, API, output parity, data export and chart checks |
| [`evidence/`](evidence) | Reproducible counts, compiler output and proposed runs |

## Cloud test targets

[![Potential deployment targets on AWS, Microsoft Azure and Google Cloud. Hardware validation is pending.](docs/cloud-targets.svg)](docs/cloud/README.md)

The [host checker](emmy_moe/cloud.py) can print a build plan for `aws`, `azure` or `gcp`. These are candidate portability tests outside the consumer GPU study. Provider marks identify platforms only. No sponsorship or endorsement is claimed. [Instance references and icon credits](docs/cloud/README.md)

## Contribute

A small trace that breaks an assumption is as useful as a successful run. Start with the [contribution guide](CONTRIBUTING.md), [report a reproduction problem](https://github.com/risingcw/emmy-moe-bench/issues/new?template=bug_report.yml) or [share a hardware result](https://github.com/risingcw/emmy-moe-bench/issues/new?template=hardware_report.yml).

This independent project builds on the work of the [Emmy contributors](https://github.com/cloudrift-ai/emmy). The benchmark, original project mark and study design belong to this repository. The [PTX provenance](evidence/ptx/README.md) and [cloud icon credits](docs/cloud/README.md) describe the third-party material.
