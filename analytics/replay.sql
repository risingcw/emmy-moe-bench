-- One aggregate observation per workload, budget and expert order.
CREATE TABLE observations (
    scenario TEXT NOT NULL,
    budget INTEGER NOT NULL CHECK (budget > 0),
    policy TEXT NOT NULL CHECK (policy IN ('checkpoint','profiled')),
    picks INTEGER NOT NULL CHECK (picks > 0),
    resident INTEGER NOT NULL CHECK (resident >= 0),
    slot_hits INTEGER NOT NULL CHECK (slot_hits >= 0),
    copies INTEGER NOT NULL CHECK (copies >= 0),
    direct INTEGER NOT NULL CHECK (direct >= 0),
    CHECK (resident + slot_hits + copies + direct = picks),
    PRIMARY KEY (scenario, budget, policy)
) WITHOUT ROWID;

-- Total misses include direct reads when a launch needs more than the available slots.
CREATE VIEW comparisons AS
SELECT a.scenario, a.budget, a.picks,
       a.copies AS baseline_moves, b.copies AS profiled_moves,
       a.direct AS baseline_direct, b.direct AS profiled_direct,
       a.resident AS baseline_resident, b.resident AS profiled_resident,
       a.slot_hits AS baseline_slot_hits, b.slot_hits AS profiled_slot_hits,
       a.copies + a.direct AS baseline_misses, b.copies + b.direct AS profiled_misses,
       b.copies - a.copies AS change_moves,
       round(100.0 * (b.copies - a.copies) / nullif(a.copies, 0), 2) AS change_pct
FROM observations AS a JOIN observations AS b
  ON a.scenario = b.scenario AND a.budget = b.budget AND a.picks = b.picks
WHERE a.policy = 'checkpoint' AND b.policy = 'profiled';

-- Count ranges in which a policy wins on page traffic, irrespective of elapsed time.
CREATE VIEW workload_summary AS
SELECT scenario, count(*) AS budgets,
       sum(change_moves < 0) AS fewer_moves,
       sum(change_moves = 0) AS equal_moves,
       sum(change_moves > 0) AS more_moves,
       min(change_moves) AS best_change, max(change_moves) AS worst_change
FROM comparisons GROUP BY scenario;
