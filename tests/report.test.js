"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { compare, layout, csv } = require("../web/report.js");

test("low, partial and full budgets use the same split as replay", () => {
  assert.deepEqual(layout(128, 8, 2), { fixed: 0, slots: 2, off: 126 });
  assert.deepEqual(layout(128, 8, 64), { fixed: 56, slots: 8, off: 64 });
  assert.deepEqual(layout(128, 8, 128), { fixed: 128, slots: 0, off: 0 });
  for (const b of [0, 0.5, 129, NaN])
    assert.throws(() => layout(128, 8, b), RangeError);
});
test("a reduction in moves and a rise in hits have different signs", () => {
  const a = compare({ baseline_moves: 333, profiled_moves: 128 }, "moves");
  assert.equal(a.delta, -205);
  assert.equal(a.percent.toFixed(1), "-61.6");
  assert.equal(a.tone, "good");
  assert.equal(
    compare({ baseline_resident: 4, profiled_resident: 6 }, "resident").tone,
    "good",
  );
  assert.equal(
    compare({ baseline_moves: 352, profiled_moves: 456 }, "moves").tone,
    "warning",
  );
});
test("percent change is undefined at zero baseline", () => {
  assert.equal(
    compare({ baseline_moves: 0, profiled_moves: 3 }, "moves").percent,
    null,
  );
  assert.equal(
    compare({ baseline_moves: 0, profiled_moves: 0 }, "moves").tone,
    "neutral",
  );
  assert.throws(() => compare({}, "resident"));
});
test("CSV preserves zero and exports SQL null as an empty cell", () => {
  assert.equal(
    csv([{ scenario: "matched", a: 0, b: null }]),
    "scenario,a,b\r\nmatched,0,\r\n",
  );
});
