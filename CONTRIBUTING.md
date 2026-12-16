# Contributing to Emmy MoE Bench

A useful contribution makes one claim easier to test. A tiny trace that exposes a wrong eviction, an unexpected slow path or a card that runs out of memory can change the study design.

## Choose an entry point

| I have… | Where to start |
| --- | --- |
| A build error or a disagreement between implementations | [Reproduction form](https://github.com/risingcw/emmy-moe-bench/issues/new?template=bug_report.yml) |
| A GPU result, including a failed launch | [Hardware form](https://github.com/risingcw/emmy-moe-bench/issues/new?template=hardware_report.yml) |
| A new workload | [Example prompts](examples/languages) and [study design](docs/study.md) |
| A paging or reporting fix | A focused pull request with a regression test |

## Run the checks

The [build guide](docs/build.md) lists dependencies and separate environments for CPU and GPU work. From the project root, use `./scripts/check.sh` for the local suite, or run a narrower check while editing.

```bash
make native
python3 -m unittest discover -s tests -v
node --test tests/report.test.js
```

For a C or C++ change also run CTest. For a report change, generate the default and [eight-expert reports](docs/report.md) and test a narrow screen. Switch the metric, move the slider to both extremes and compare exported rows to the source counts. The scripts write outputs under `runs/`.

## Preserve the experiment

1. **Keep splits independent.** Fit orders only on calibration requests. Do not put a translation of a calibration prompt in the evaluation set. Keep the same problem identifiers across translations within a split.
2. **Pin what changed.** Record the repository commit, Emmy revision, checkpoint revision and flags. If a counter changes, show the smallest reproducing trace and identify the first affected step.
3. **Separate compilation and execution.** Say whether you compiled, launched kernels or ran the full model. For timing comparisons include repeated runs, complete token parity, failed cases and the actual hourly rate used in cost calculations.
4. **Protect inputs.** Use synthetic examples whenever possible. Strip credentials, private prompts, account data, IP addresses and machine identifiers. Keep full model weights, raw private traces and local build products out of Git.

## Send a focused pull request

Create a branch from `main`, make one reviewable change and describe the expected behavior in the [pull request template](.github/PULL_REQUEST_TEMPLATE.md). List the checks you ran and hardware you could not test. If a source change affects committed evidence, provide the regeneration command and explain the difference. Keep generated chart changes alongside their inputs.

Changes to the compiler itself belong in [Emmy](https://github.com/cloudrift-ai/emmy). A concise reproduction here can help establish the effect of an upstream change.
