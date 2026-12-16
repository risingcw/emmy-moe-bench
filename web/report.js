"use strict";

const metrics = {
  moves: "page moves",
  misses: "total misses",
  resident: "resident hits",
  slot_hits: "movable-slot hits",
  direct: "direct host reads",
};

function layout(n, k, budget) {
  if (
    ![n, k, budget].every(Number.isInteger) ||
    k < 1 ||
    k > n ||
    budget < 1 ||
    budget > n
  )
    throw new RangeError("Invalid expert budget");
  const slots = budget === n ? 0 : Math.min(budget, k);
  return { fixed: budget - slots, slots, off: n - budget };
}

function compare(row, field) {
  const a = row["baseline_" + field],
    b = row["profiled_" + field];
  if (![a, b].every((n) => Number.isInteger(n) && n >= 0))
    throw new Error("Invalid comparison");
  const delta = b - a;
  const percent = a ? (100 * delta) / a : null;
  const positive = field === "resident" || field === "slot_hits";
  const tone = !delta ? "neutral" : delta > 0 === positive ? "good" : "warning";
  return { a, b, delta, percent, tone };
}

function csv(rows) {
  if (!rows.length) return "";
  const fields = Object.keys(rows[0]);
  return (
    [
      fields.join(","),
      ...rows.map((r) => fields.map((key) => r[key] ?? "").join(",")),
    ].join("\r\n") + "\r\n"
  );
}

function mount() {
  const el = (id) => document.getElementById(id);
  const data = JSON.parse(el("dataset").textContent);
  const n = data.experts,
    k = data.topK;
  const slider = el("budget"),
    svg = el("chart"),
    fmt = (n) => n.toLocaleString("en-US");
  const sign = (x) => (x > 0 ? "+" : x < 0 ? "−" : "");
  let scenario = data.source === "synthetic" ? "matched" : "provided";
  el("scenarios").hidden = scenario === "provided";
  el("scope").textContent =
    scenario === "provided"
      ? "Provided trace · offline replay"
      : "Synthetic trace · offline replay";
  el("notes").textContent =
    scenario === "provided"
      ? "These counts come from the supplied evaluation trace. The profile uses only the calibration trace."
      : "Each layer has 32 popular experts. In the shifted case the evaluation prompts switch to a disjoint set of 32. Both cases use a separate stream for calibration.";
  slider.max = n;
  slider.value = Math.ceil(n / 2);
  el("limit").textContent = n === 1 ? "Full budget" : n + " experts";
  el("tiles").style.setProperty("--n", Math.min(n, n > 128 ? 32 : 16));
  const cells = Array.from({ length: n }, () =>
    el("tiles").appendChild(document.createElement("i")),
  );
  function add(tag, attrs, text = "") {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs))
      node.setAttribute(key, value);
    node.textContent = text;
    svg.append(node);
  }
  const x = (i) => (n === 1 ? 335 : 66 + ((i - 1) * 550) / (n - 1));
  function draw(rows, field, budget) {
    svg.replaceChildren();
    const max = Math.max(
      1,
      ...rows.flatMap((r) => [r["baseline_" + field], r["profiled_" + field]]),
    );
    const step = Math.max(1, Math.ceil(max / 4));
    const y = (v) => 235 - (v * 207) / (step * 4);
    for (let j = 0; j <= 4; j++) {
      const h = y(j * step);
      add("line", { x1: 66, x2: 616, y1: h, y2: h, stroke: "#dce6eb" });
      add("text", { x: 54, y: h + 5, "text-anchor": "end" }, fmt(j * step));
    }
    const ticks =
      n < 8
        ? [1, n]
        : [1, Math.round(n / 4), Math.round(n / 2), Math.round(n * 0.75), n];
    for (const b of new Set(ticks))
      add("text", { x: x(b), y: 265, "text-anchor": "middle" }, b);
    add("line", {
      x1: x(budget),
      x2: x(budget),
      y1: 17,
      y2: 235,
      stroke: "#637a86",
      "stroke-dasharray": "4 5",
    });
    for (const [policy, color] of [
      ["baseline", "#536bc1"],
      ["profiled", "#00856e"],
    ]) {
      const key = policy + "_" + field;
      const points = rows.map((r) => x(r.budget) + "," + y(r[key])).join(" ");
      add("polyline", {
        points,
        fill: "none",
        stroke: color,
        "stroke-width": 3.4,
        "stroke-linejoin": "round",
      });
      add("circle", {
        cx: x(budget),
        cy: y(rows[budget - 1][key]),
        r: 6,
        stroke: "#fff",
        "stroke-width": 2,
        fill: color,
      });
    }
    svg.setAttribute(
      "aria-label",
      metrics[field] + " by budget. Use the slider for exact counts.",
    );
  }
  function render() {
    const b = Number(slider.value),
      field = el("metric").value;
    const rows = data.rows.filter((row) => row.scenario === scenario);
    const row = rows[b - 1],
      { a, b: after, delta, percent, tone } = compare(row, field);
    const label = metrics[field];
    for (const id of ["matched", "shifted"])
      el(id).setAttribute("aria-pressed", String(scenario === id));
    el("subtitle").textContent =
      n +
      " experts per layer · " +
      k +
      " picks per step · " +
      fmt(row.picks) +
      " total picks";
    el("selection").textContent = b + " / " + n;
    el("first").textContent = fmt(a);
    el("second").textContent = fmt(after);
    el("difference").textContent = sign(delta) + fmt(Math.abs(delta));
    el("delta").textContent =
      delta === 0
        ? "Equal"
        : percent === null
          ? "+" + fmt(after)
          : sign(percent) + Math.abs(percent).toFixed(1) + "%";
    el("delta").dataset.tone = tone;
    el("insight").textContent =
      delta === 0
        ? "Both orders have the same number of " + label + "."
        : fmt(Math.abs(delta)) +
          (delta > 0 ? " more " : " fewer ") +
          label +
          " with the profiled order.";
    const summary = data.summary.find((s) => s.scenario === scenario);
    el("other").textContent =
      b < k
        ? "Some misses may read from host memory directly. Compare all misses before interpreting fewer moves."
        : "Across " +
          n +
          " budgets the profile causes fewer page moves at " +
          summary.fewer_moves +
          ", more at " +
          summary.more_moves +
          " and no change at " +
          summary.equal_moves +
          ".";
    const state = layout(n, k, b);
    el("memory").textContent =
      state.fixed +
      " resident · " +
      state.slots +
      " movable · " +
      state.off +
      " off device";
    cells.forEach((cell, i) => {
      cell.className = i < state.fixed ? "fixed" : i < b ? "moving" : "off";
    });
    el("values").replaceChildren();
    for (const [key, description] of Object.entries(metrics)) {
      const tr = document.createElement("tr");
      for (const value of [
        description,
        fmt(row["baseline_" + key]),
        fmt(row["profiled_" + key]),
      ]) {
        const td = document.createElement("td");
        td.textContent = value;
        tr.append(td);
      }
      el("values").append(tr);
    }
    draw(rows, field, b);
  }
  for (const name of ["matched", "shifted"])
    el(name).onclick = () => {
      scenario = name;
      render();
    };
  slider.oninput = render;
  el("metric").onchange = render;
  svg.onclick = (e) => {
    const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(
      svg.getScreenCTM().inverse(),
    );
    slider.value = 1 + Math.round(((point.x - 66) * (n - 1)) / 550);
    render();
  };
  el("download").onclick = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([csv(data.rows)], { type: "text/csv;charset=utf-8" }),
    );
    a.download = "emmy-replay.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  render();
}

if (typeof document !== "undefined") mount();
if (typeof module !== "undefined") module.exports = { layout, compare, csv };
