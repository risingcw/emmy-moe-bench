# Designing the multilingual study

An English programming session may train a placement that works poorly for the next class, which might ask for geometry proofs in Mandarin or conversation practice in Spanish. The goal is to publish **when to keep the original ordering, when to use a learned ordering, and when to collect a fresh profile**. A negative result can save a small deployment the work of maintaining a profile.

The [prompt collection](../examples/languages) contains 36 calibration prompts and 27 held-out prompts. The same underlying problems appear in three languages to help isolate language shifts. The bank is deliberately small. It measures serving behavior and cannot establish learning outcomes, answer quality or fairness.

| Experimental axis | Planned values | Why it matters |
| --- | --- | --- |
| Device | RTX 4090 and RTX 5090 | Test a 24 GB deployment and a second consumer architecture |
| Host | Three independent machines per GPU class | Estimate sensitivity to host memory and interconnects |
| Calibration | English, Mandarin and Spanish × code, math and chat | Separate language changes from task changes |
| Expert budget | 32, 48, 64 or 80 per layer | Sweep the trade-off between permanent placement and available memory |
| Output length | 128, 256 or 512 tokens | Test short and sustained generation |

The [full proposed matrix](../evidence/study.json) contains **648 trials**. Each trial evaluates 27 prompts three times in each of four timed server launches. That is **209,952 measured requests** and **62,705,664 output tokens** if every configuration fits and completes. Calibration and warmup are additional work. No GPU time has been claimed for this plan.

## Start small and decide whether to expand

1. **Verify feasibility.** Begin with the [108-request pilot](../evidence/plan.json) on a single RTX 4090. Confirm that paging works, that the fitted resident set changes and that complete output token hashes match. Step down to smaller budgets after a memory failure.
2. **Test transfer.** Freeze one code profile. Compare matched prompts with held-out math and chat across languages. Record first-token delay, post-first-chunk token rate, whole-request throughput and estimated cost per million output tokens.
3. **Replicate.** Test feasible budgets across independent hosts. Keep the original checkpoint order as the control. Publish slowdowns and failures alongside gains. Stop a comparison if token parity fails.
4. **Return the evidence.** Release sanitized request rows, model and compiler revisions, hardware details, cost assumptions and concise reproductions of regressions that Emmy maintainers can investigate.

Generate dry-run commands locally. Each output directory must be new.

```bash
python3 -m emmy_moe.study --emit runs/study
python3 -m emmy_moe.experiment --prompts runs/study/zh-math.json --budget 64
```

GPU time is a measurement to collect during the pilot. Each trial includes one calibration launch and four timed launches. Use the three observed whole-trial durations with `python3 -m emmy_moe.study --minutes T128 T256 T512`, replacing the labels with minutes. For example, a **hypothetical** 60-minute average per trial would mean 648 GPU-hours. Actual rental cost depends on completed trials, load times, hardware, retries and hourly rates. The [GPU protocol](gpu.md) explains how to run a trial on an existing host.
