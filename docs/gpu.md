# Single-GPU protocol

**Question.** When does a profile collected from code prompts improve the arrival rate of generated tokens on held-out prompts? The comparison uses one host, one visible GPU, one checkpoint revision and one expert budget per experiment. This is a proposed hardware experiment. The offline checks in this repository run without a GPU.

## 1. Inspect the plan

Run from the project root. This command prints a plan without loading a model, contacting a cloud service or provisioning anything.

```bash
python3 -m emmy_moe.experiment --budget 64
```

The [default plan](../evidence/plan.json) pins [Qwen3-30B-A3B-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782). The [config](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json) specifies 48 layers with 128 experts and eight picks per token. At budget 64, each layer has 56 permanent experts and eight movable slots. The full checkpoint exceeds 24 GB. The experiment requires enough host memory for loading and pinning off-device experts. A successful 24 GB launch remains to be demonstrated.

## 2. Build the serving environment

Use a dedicated Linux NVIDIA host. Start with an RTX 4090 and a compatible CUDA toolkit including `ptxas`, Rust, a C++ toolchain, Python 3.12, and enough local disk for model and build caches. Keep the CPU wheel environment separate. This step installs source code from the [specific Emmy draft revision](https://github.com/cloudrift-ai/emmy/tree/c35a9fd46bf107de282c89e684ab035a90ca1cd6).

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install 'emmy-ml[compile,serving] @ git+https://github.com/cloudrift-ai/emmy.git@c35a9fd46bf107de282c89e684ab035a90ca1cd6'
python -c 'import torch, emmy.emmy_ir, emmy.emmy_runtime, vllm; print(torch.cuda.get_device_name())'
```

The launcher checks the order configuration hooks and the SHA-256 of the installed serving runner. The standard 0.3.27 wheel lacks the draft order hook and will fail this check. If the draft changes, revalidate the contract before changing the pin. The GPU installation and model launch are unverified.

## 3. Run on the current machine

```bash
CUDA_VISIBLE_DEVICES=0 python -m emmy_moe.experiment --execute \
  --budget 64 --repeats 3 --tokens 128 --out runs/4090-b64-01
```

Add `--hourly-usd` followed by the **actual total hourly rate** to get a steady-load cost estimate. The command downloads model files and starts five local Emmy servers in sequence. It never reserves or releases a VM. Stop any paid rental separately. Use a new output path each time. If 64 fails to fit, try 48 and then 32, retaining each failed configuration in the experiment log. Compare policies only within the same budget.

1. **Calibrate.** Four code prompts generate a per-layer order file through the draft histogram writer. Only fixed-slot decode counts determine the ranking. Startup activity may also contribute. The launcher rejects missing layers, invalid permutations and unchanged resident sets.
2. **Control timing.** A is checkpoint order and B is the frozen profile. Start fresh servers in A-B-B-A order. Each launch has one excluded warmup. All four use the same seeded prompt order, a concurrency of one, eager serving and disabled prefix caching. Histogram collection is off during measurement.
3. **Check generalization.** Measure three unseen prompts each for code, math and chat over three repeats. The small [prompt bank](../examples/prompts.json) is a smoke study. Expand it with a disjoint bank via `--prompts` for any larger claim.
4. **Check output.** Compare complete generated token-ID hashes across all four launches at fixed length and greedy sampling. A mismatched hash, missing token count, interrupted stream or incomplete pair blocks the summary. Keep the raw file and investigate.

## 4. Interpret and publish

| Field | Definition |
| --- | --- |
| `first_token_ms` | Client time from request start to the first chunk containing generated token IDs |
| `post_first_tok_s` | Tokens after the first nonempty chunk divided by elapsed time from that chunk to the last token-bearing chunk |
| `median_paired_rate_ratio` | Median of B/A post-first rates for matching prompts and repeats within the A-B and B-A pairs |
| `serial_request_tok_s` | Sum of output tokens divided by sum of whole request times, including prompt processing |
| `estimated_usd_per_million_at_load` | Hourly rate × 1,000,000 ÷ (3,600 × serial request tokens/s). Excludes startup, idle periods, storage and calibration. |

These are client observations. Streaming buffers, host traffic and request handling affect them. Treat the two server pairs as separate launches. Repeated prompts on a single machine cannot establish fleet-wide confidence. For a broader study, rotate calibration domains, alternate which policy goes first across independent runs, vary the GPU host and repeat at fixed budgets. Report slowdowns and memory failures alongside improvements.

The output directory contains the plan and environment, per-launch logs, order JSON, individual request rows and a summary after successful parity checks. Record driver version, host memory, PCIe link, GPU power limits and billed runtime separately. Review logs for sensitive information before sharing. The live histogram is aggregated, so the trace replay cannot infer measured page moves from an order file alone.
