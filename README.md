# Emmy MoE Bench

![Emmy MoE Bench. In a full cache with a 64-expert device budget, 56 experts stay resident, 8 slots rotate and 64 experts are off the GPU at a time.](docs/placement.svg)

[![Verify](https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml/badge.svg)](https://github.com/risingcw/emmy-moe-bench/actions/workflows/verify.yml)
[Quick start](#quick-start) · [CPU results](#what-the-replay-shows) · [GPU study](#the-multilingual-study) · [Cloud targets](#cloud-test-targets) · [Reproduction guide](docs/method.md)

**Can a single 24 GB GPU serve a multilingual classroom well when students switch languages and tasks?** This project tests a small part of that question. We use [CloudRift's Emmy compiler](https://github.com/cloudrift-ai/emmy) to study which parts of a mixture-of-experts model should stay in GPU memory, how often the rest must move, and when a placement learned from past requests stops helping.

The initial hardware target is **Qwen3-30B-A3B-FP8 on one RTX 4090**. The checkpoint exceeds the card's memory. A model that activates only eight experts per token can still spend much of its time waiting for weights. Choosing which experts stay on the card could change the cost of running an educational assistant on hardware a school or small lab already owns.

> **Research status.** CPU replay, output checks and offline compiler builds are reproducible today. GPU execution, full-model fit and serving latency remain open measurements. The figures below use synthetic routes.

## What the replay shows

At a budget of 64 experts per layer, learning from earlier requests cut page moves from **333 to 128** when the same experts stayed popular. When a different set became popular, the same policy increased moves from **352 to 456**. Both cases have 768 expert selections.

![Synthetic replay across four budgets. Reordering reduces page copies under matched traffic but increases them after the popular experts change.](docs/replay.svg)

The experiment deliberately changes the popular set to isolate a failure mode. Each step picks six of 32 popular experts and two of the remaining 96. Calibration and evaluation use different random streams. A page move counts one logical expert transfer. Its duration depends on tensor layout, host memory and bandwidth. See the [method](docs/method.md) and [individual counts](evidence/replay.json).

## Quick start

Clone the repository and run the two previews with Python 3.12. Neither command downloads a model, rents a GPU or needs credentials.

```bash
git clone https://github.com/risingcw/emmy-moe-bench.git
cd emmy-moe-bench
python3 -m emmy_moe.replay
python3 -m emmy_moe.study
```

To compare the independent implementations, install a C11 compiler, a C++17 compiler and Make. The standard-library tests also exercise a local HTTP fixture. The upstream oracle test runs when PyTorch and Emmy are installed.

```bash
make native
python3 -m emmy_moe.native
python3 -m unittest discover -s tests -v
```

## Evidence you can reproduce

| Question | Method | Recorded evidence |
| --- | --- | --- |
| Does the reference follow Emmy's paging decisions? | Compare moves, ages, slots and address tables on every step | [1,536 layer steps in 16 synthetic cases](evidence/replay.json) |
| Does the native implementation agree across budgets? | Compare four counters for every budget from 1 through 128 | [1,024 CPU comparisons](evidence/native.json) |
| Does a different expert order preserve the routed output? | Exercise the draft order reader, writer and routed combine on synthetic FP32 tensors | [12 CPU comparisons with zero maximum absolute error](evidence/contract.json) |
| Can the Emmy pager compile for both consumer targets? | Emit PTX and assemble it using NVIDIA ptxas | [Five kernels per target](evidence/ptx/manifest.json) |
| Can the separate CUDA coverage check build? | Compile and link with NVCC for SM 86, 89 and 120 | [Build record and source checksums](evidence/cuda-build.json) |

These checks address different failure modes. Matching page counts does not establish equal model outputs. Equal CPU outputs leave the GPU path and end-to-end cost unmeasured.

## The multilingual study

An English programming session may train a placement that works poorly for the next class, which might ask for geometry proofs in Mandarin or conversation practice in Spanish. The goal is to publish **when to keep the original ordering, when to use a learned ordering, and when to collect a fresh profile**. A negative result can save a small deployment the work of maintaining a profile.

The [prompt collection](examples/languages) contains 36 calibration prompts and 27 held-out prompts. The same underlying problems appear in three languages to help isolate language shifts. The bank is deliberately small. It measures serving behavior and cannot establish learning outcomes, answer quality or fairness.

| Experimental axis | Planned values | Why it matters |
| --- | --- | --- |
| Device | RTX 4090 and RTX 5090 | Test a 24 GB deployment and a second consumer architecture |
| Host | Three independent machines per GPU class | Estimate sensitivity to host memory and interconnects |
| Calibration | English, Mandarin and Spanish × code, math and chat | Separate language changes from task changes |
| Expert budget | 32, 48, 64 or 80 per layer | Sweep the trade-off between permanent placement and available memory |
| Output length | 128, 256 or 512 tokens | Test short and sustained generation |

The [full proposed matrix](evidence/study.json) contains **648 trials**. Each trial evaluates 27 prompts three times in each of four timed server launches. That is **209,952 measured requests** and **62,705,664 output tokens** if every configuration fits and completes. Calibration and warmup are additional work. No GPU time has been claimed for this plan.

### Start small and decide whether to expand

1. **Verify feasibility.** Begin with the [108-request pilot](evidence/plan.json) on a single RTX 4090. Confirm that paging works, that the fitted resident set changes and that complete output token hashes match. Step down to smaller budgets after a memory failure.
2. **Test transfer.** Freeze one code profile. Compare matched prompts with held-out math and chat across languages. Record first-token delay, post-first-chunk token rate, whole-request throughput and estimated cost per million output tokens.
3. **Replicate.** Test feasible budgets across independent hosts. Keep the original checkpoint order as the control. Publish slowdowns and failures alongside gains. Stop a comparison if token parity fails.
4. **Return the evidence.** Release sanitized request rows, model and compiler revisions, hardware details, cost assumptions and concise reproductions of regressions that Emmy maintainers can investigate.

Generate dry-run commands locally. Each output directory must be new.

```bash
python3 -m emmy_moe.study --emit runs/study
python3 -m emmy_moe.experiment --prompts runs/study/zh-math.json --budget 64
```

GPU time is a measurement to collect during the pilot. Each trial includes one calibration launch and four timed launches. Use the three observed whole-trial durations with `python3 -m emmy_moe.study --minutes T128 T256 T512`, replacing the labels with minutes. For example, a **hypothetical** 60-minute average per trial would mean 648 GPU-hours. Actual rental cost depends on completed trials, load times, hardware, retries and hourly rates. The [GPU protocol](docs/gpu.md) explains how to run a trial on an existing host.

## Cloud test targets

[![Proposed test targets on AWS EC2 G6, Microsoft Azure NVads A10 v5 and Google Cloud G2. Hardware validation is pending.](docs/cloud-targets.svg)](docs/cloud/README.md)

The [device checker](emmy_moe/cloud.py) prints a build plan for each candidate. On an existing host, add `--inspect` to check the reported GPU, memory and compute capability. These portability checks sit outside the consumer GPU matrix.

```bash
python3 -m emmy_moe.cloud aws
python3 -m emmy_moe.cloud azure
python3 -m emmy_moe.cloud gcp
```

The provider marks identify potential deployment targets. No sponsorship or endorsement is claimed. See [instance references and icon credits](docs/cloud/README.md).

## How the code fits together

| Component | Responsibility |
| --- | --- |
| [C11 pager](native/pager.c) | Protect all hits before eviction and break ties by physical slot ID |
| [C++17 sweep](native/sweep.cpp) | Validate expert permutations, map logical IDs to physical positions and replay every budget |
| [CUDA kernels](native/coverage.cu) | Accumulate a histogram of selected physical positions and scan it to compute permanent hits for every prefix |
| [Python cross-check](emmy_moe/native.py) | Compare the native counters with the Python reference, optionally enforcing CUDA parity |
| [Emmy integration](emmy_moe/upstream.py) | Call the upstream paging modules and compare decisions step by step |
| [Serving experiment](emmy_moe/experiment.py) | Calibrate once, freeze the ordering and restart servers in A-B-B-A order |
| [Streaming client](emmy_moe/client.py) | Measure token arrival, verify output hashes and reject broken pairs |

### Build the CUDA cross-check

Use a CUDA toolkit with NVCC. The first command builds offline. The second requires a compatible GPU and checks every resident count against the CPU implementation. Replace 89 with 86 for A10 or 120 for RTX 5090.

```bash
make cuda SM=89
python3 -m emmy_moe.native --sm 89
```

The CUDA histogram counts permanent hits. It discards time order, so the C implementation still computes movable-slot hits and evictions. The CUDA source and the PTX emitted by Emmy implement distinct checks.

### Reproduce the Emmy compiler results

Use Linux x86-64 and Python 3.12. The CPU wheel setup below is separate from the GPU serving environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
make check
python -m emmy_moe.replay --verify
python -m emmy_moe.codegen --assemble
```

The expert-order interface comes from [Emmy PR #1541](https://github.com/cloudrift-ai/emmy/pull/1541). The [contract check](emmy_moe/contract.py) loads the pinned draft's serving modules alongside the released compiler wheel. It checks the checkout revision and the runner's hash before running synthetic CPU tensors.

```bash
git init -q ../emmy-1541
git -C ../emmy-1541 fetch --depth 1 https://github.com/cloudrift-ai/emmy.git c35a9fd46bf107de282c89e684ab035a90ca1cd6
git -C ../emmy-1541 checkout --detach FETCH_HEAD
OMP_NUM_THREADS=1 python -m emmy_moe.contract ../emmy-1541
```

## Contribute

Useful contributions include independent reproductions on 24 GB cards, separately authored prompts in additional languages, and anonymized decode traces with disjoint calibration and evaluation requests. For a hardware report, include the GPU, driver, model revision, budget, full command, billing assumptions and any failed cases. Remove credentials, machine identifiers, private prompts and account data from logs before sharing.

This is an independent project. The underlying compiler and expert-order proposal are the work of the [Emmy contributors](https://github.com/cloudrift-ai/emmy). This repository adds replay implementations, compiler checks and an experimental protocol for testing how placement transfers between workloads.
