# Measuring the cost of an expert order

An expert can be in one of three places before a decode step. Some stay in device memory permanently. Others hold movable slots after a recent access. The rest live in host memory. A resident hit rate counts only the first group, so it cannot describe all page traffic.

## What gets counted

Each row in the [replay report](../evidence/replay.json) aggregates two synthetic layers, 48 decode steps per layer and eight distinct picks per step. Every pick falls in exactly one column.

| Field | Meaning |
| --- | --- |
| `resident` | An expert in the permanent prefix |
| `slot_hits` | A non-permanent expert already in a slot at step start |
| `copies` | A missing expert that gets a slot this step |
| `direct` | A missing expert with no available slot, read in place |

The four counts sum to `picks`. One expert is modeled as one logical page. Actual layers have multiple tensors and transfer sizes. These counts cannot be converted directly to PCIe bytes, cost or tokens per second.

The default run contains 1,536 layer steps across 16 cases. For a partial budget, the number of movable slots is the smaller of the budget and the number of picks per step. The remaining budget stays resident. A full budget keeps all experts resident. For the profiled policy, the ranking uses only calibration picks, breaking ties by checkpoint ID. The reference maps picks to physical page positions before resolving misses. Hits in the same step are protected together. Misses take free or least recently used slots in physical page order, with slot ID breaking age ties.

With `--verify`, the program calls Emmy's `paged_split`, `PagingProgram` and `PagingUpdate` on CPU. It checks the moves, cache entries, slot ages and logical address table after each paged step. The code uses integer address labels. It never dereferences pointers or transfers weights. The separate [compiler check](../emmy_moe/codegen.py) lowers the decision module with 128 pages, eight slots and a move list of length eight, then optionally assembles each kernel.

## Bring a decode trace

Each JSONL line must be a single decode step at one layer, in chronological order within that layer. Provide a nonnegative integer `layer` and a list of distinct integer `picks` in original checkpoint coordinates. Keep training and test requests separate upstream. The loader rejects identical traces and different layer sets, but cannot detect shared requests without request IDs.

```json
{"layer":0,"picks":[7,4]}
```

Try the small eight-expert fixture below. Its generated order applies to this fixture only.

```bash
mkdir -p runs
python3 -m emmy_moe.replay \
  --calibration examples/calibration.jsonl --evaluation examples/heldout.jsonl \
  --experts 8 --top-k 2 --budgets 4 --order runs/toy-order.json
```

At budget four the example makes three copies in checkpoint order and two under the fitted order. The command refuses to overwrite the order file. A valid [Emmy order](https://github.com/cloudrift-ai/emmy/blob/c35a9fd46bf107de282c89e684ab035a90ca1cd6/emmy/serving/gen_runner.py) has a `layers` object with each paged layer's complete permutation. A histogram or an order file does not contain enough temporal information for replay.

## What the draft check covers

The [contract test](../emmy_moe/contract.py) loads the pinned PR's serving modules with the released compiler wheel. It feeds synthetic counts through the draft histogram path, including a deliberately large prefill count, and checks the emitted order against the independent ranking. It compares the upstream routed combine before and after permutation on random FP32 matrices for two layers, two workload conditions and batch sizes 1, 7 and 48. It requires zero numerical tolerance. This covers the CPU functions in isolation. The full GPU runtime, pinned-memory transfers and fixed-slot CUDA path need separate hardware validation.

Rebuild the chart from the recorded JSON with `python -m emmy_moe.figure`.
