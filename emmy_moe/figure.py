"""Render the synthetic page-copy counts as an accessible, dependency-free SVG."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def draw(rows):
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 1000 420",
        role="img",
        **{
            "aria-labelledby": "title desc",
            "font-family": "DejaVu Sans, Arial, sans-serif",
        },
    )
    ET.SubElement(
        svg, "title", id="title"
    ).text = "Synthetic decode replay, page moves per 768 expert selections"
    ET.SubElement(
        svg, "desc", id="desc"
    ).text = "Profiled placement reduces moves when the hot set is unchanged and increases them after a shift. Counts only, no GPU timing."

    def rect(x, y, w, h, color, r=0):
        ET.SubElement(
            svg,
            "rect",
            x=str(x),
            y=str(y),
            width=str(w),
            height=str(h),
            fill=color,
            rx=str(r),
        )

    def label(x, y, text, size=15, color="#dee7f3", weight=400, anchor="start"):
        ET.SubElement(
            svg,
            "text",
            x=str(x),
            y=str(y),
            fill=color,
            **{
                "font-size": str(size),
                "font-weight": str(weight),
                "text-anchor": anchor,
            },
        ).text = str(text)

    def line(x, y, x2, y2, color, w=1):
        ET.SubElement(
            svg,
            "line",
            x1=str(x),
            y1=str(y),
            x2=str(x2),
            y2=str(y2),
            stroke=color,
            **{"stroke-width": str(w)},
        )

    rect(0, 0, 1000, 420, "#0e1827", 16)
    muted = "#a9bdd3"
    label(
        34, 35, "SYNTHETIC REPLAY    /    768 EXPERT PICKS PER CASE", 14, "#94dcd7", 700
    )
    label(34, 74, "How often does the pager move a page?", 27, "white", 700)
    colors = ["#9aaed6", "#4ad7b0"]
    for i, policy in enumerate(["Checkpoint order", "Profiled order"]):
        y = 37 + i * 28
        rect(766, y - 12, 17, 12, colors[i], 2)
        label(794, y, policy, 16)
    for x, scenario, title in [
        (34, "matched", "Same hot set"),
        (518, "shifted", "Different hot set"),
    ]:
        rect(x, 102, 448, 288, "#162439", 9)
        label(x + 19, 136, title, 19, "#fff", 700)
        label(x + 428, 135, "Page moves", 14, muted, 400, "end")
        for i, budget in enumerate([32, 48, 64, 80]):
            y = 159 + i * 49
            label(x + 20, y + 21, budget, 16, muted, 700)
            for j, policy in enumerate(["checkpoint", "profiled"]):
                count = next(
                    r["copies"]
                    for r in rows
                    if (r["scenario"], r["budget"], r["policy"])
                    == (scenario, budget, policy)
                )
                length = round(315 * count / 640, 1)
                rect(x + 60, y + j * 17, length, 12, colors[j], 2)
                label(x + 68 + length, y + 11 + j * 17, count, 14, colors[j], 700)
        line(x + 18, 354, x + 430, 354, "#34465c")
        label(x + 20, 377, "Rows show the expert budget per layer", 14, muted)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    rows = json.loads((ROOT / "evidence/replay.json").read_text())["rows"]
    (ROOT / "docs/replay.svg").write_text(draw(rows))
