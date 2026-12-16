# Explore a replay

The explorer compares the original checkpoint order against a profile fitted to a separate calibration trace. It runs locally. Python generates the entire page, including its JavaScript, chart data and logo. No web server or network access is needed to view it.

## Generate all three formats

From the repository root, use a fresh path for each output. The generator refuses to replace existing files.

```bash
python3 -m emmy_moe.report \
  --out runs/first/explorer.html \
  --db runs/first/replay.sqlite \
  --csv runs/first/replay.csv
```

Open `runs/first/explorer.html`. Select a workload, then click the chart or use the slider. The arrow keys change the budget by one. Home and End jump to the extremes. **Export CSV** includes every paired row, even when the chart shows only one workload.

## Three checks worth trying

| Setting | Observation | Interpretation |
| --- | --- | --- |
| Budget 64, page moves | The profile saves 205 moves in matched traffic and adds 104 after a shift | Reusing a stale profile can increase transfers |
| Budget 1, same hot set, checkpoint | 80 moves and 672 direct reads | All 752 misses matter when there are too few slots |
| Budget 128 | Both orders have 768 resident hits and zero moves | Relative change has a zero denominator. SQL returns NULL and the CSV cell is empty |

**Resident hits** count permanent positions. **Movable-slot hits** count experts still in a rotating slot from an earlier step. **All misses** combines **Page moves** and **Direct host reads**. The layout tiles show the number of positions in each class, without tracking the identity of the expert in a slot.

## Query the same data

The [SQLite schema](../analytics/replay.sql) enforces nonnegative counts and accounts for every selection. The generator checks that every budget has exactly one matching pair. The synthetic dataset has 512 observations and 256 pairs. Use any SQLite client, or run this command with Python.

```bash
python3 - <<'PY'
import sqlite3
with sqlite3.connect("file:runs/first/replay.sqlite?mode=ro", uri=True) as db:
    for row in db.execute("""
        SELECT scenario, budgets, fewer_moves, equal_moves, more_moves
        FROM workload_summary ORDER BY scenario
    """):
        print(*row)
PY
```

| Scenario | Budgets | Fewer | Equal | More |
| --- | ---: | ---: | ---: | ---: |
| matched | 128 | 125 | 2 | 1 |
| shifted | 128 | 25 | 2 | 101 |

Find the largest regressions for budgets with enough space to hold eight simultaneous picks. The change is the profiled count minus the checkpoint count.

```sql
SELECT scenario, budget, baseline_moves, profiled_moves, change_moves
FROM comparisons
WHERE budget >= 8 AND change_moves > 0
ORDER BY change_moves DESC, scenario, budget
LIMIT 5
```

## Use two local traces

```bash
python3 -m emmy_moe.report \
  --calibration examples/calibration.jsonl \
  --evaluation examples/heldout.jsonl \
  --experts 8 --top-k 2 --out runs/fixture.html
```

The fixture has eight budgets. At four positions you should see three moves in checkpoint order and two with the profile. Supplied traces display a single evaluation scenario. The report accepts from 1 to 256 experts, with a fixed number of distinct picks at every step. See the [trace format](method.md#bring-a-decode-trace).

Split requests before recording traces. The loader can catch identical files but cannot detect overlapping requests from anonymous picks. The exported files contain aggregate counts, without prompt text, file paths or ordered picks. Review those aggregates before sharing workload data.

## Scope of the chart

The horizontal axis is an expert count **per layer**, independent of bytes per expert or KV cache use. One logical move may involve several tensor transfers. To measure time, run the [GPU protocol](gpu.md) and preserve both output hashes and timings.
