# Documentation

[Project home](../README.md) · [简体中文](../README.zh-CN.md) · [Contributing](../CONTRIBUTING.md)

Start with the question you want to answer. The first three paths work without a GPU.

| Goal | Guide | Output |
| --- | --- | --- |
| See when expert reordering fails | [Replay explorer](report.md) | Offline chart, CSV and SQLite |
| Check an existing route trace | [Replay method](method.md) | Per-layer order and logical move counts |
| Reproduce the native and Emmy checks | [Build and verify](build.md) | CPU comparisons and assembled PTX |
| Design a multilingual replication | [Study design](study.md) | Prompt banks and a trial matrix |
| Measure first-token delay and throughput | [GPU protocol](gpu.md) | Timed requests with output hashes |
| Inspect an existing instance | [Cloud test targets](cloud/README.md) | Device checks and suggested build flags |

## How a trace becomes a comparison

![At a budget of 64 experts per layer, 56 positions stay resident and eight rotate. The remaining 64 experts are off the GPU.](placement.svg)

Calibration ranks each layer’s experts by frequency. Evaluation preserves the original order of decode steps. Using evaluation picks to fit the profile would give it advance knowledge of the workload.

```mermaid
flowchart TD
  A["Calibration picks"] --> B["Rank experts per layer"]
  B --> C["Frozen profile"]
  D["Checkpoint order"] --> F["Paired Python replay"]
  C --> F
  E["Held-out picks"] --> F
  F --> G["SQLite comparisons"]
  G --> H["Offline explorer"]
  G --> I["CSV table"]
  F --> J["Compare counters with C and C++"]
  F --> K["Check paging decisions against Emmy"]
```

The diagram groups the checks by purpose. The report command executes Python replay and SQLite queries. The native and Emmy comparisons have separate entry points in the [build guide](build.md).

## Which result can I trust for which question?

- **Ordering and eviction.** The [C pager](../native/pager.c) protects hits within a step. The [C++ driver](../native/sweep.cpp) runs budgets from one position through full residency. The [Python verifier](../emmy_moe/native.py) compares their counters with the reference.
- **Permanent coverage.** The [CUDA kernels](../native/coverage.cu) form a histogram and prefix sum. That operation loses time order, so it cannot tell whether a movable slot was recently used.
- **Compiler behavior.** The [upstream adapter](../emmy_moe/upstream.py) compares decisions on CPU. The [code generator](../emmy_moe/codegen.py) compiles the Emmy paging program separately. The [manifest](../evidence/ptx/manifest.json) identifies the emitted kernels.
- **Serving cost.** The [experiment launcher](../emmy_moe/experiment.py) controls server order. The [streaming client](../emmy_moe/client.py) checks output hashes and timestamps. Only timed hardware runs can answer the latency question.

To report a mismatch, include the smallest public input and the first divergent counter or output hash. See the [contribution guide](../CONTRIBUTING.md).
