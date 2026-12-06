"""Compare zero-shot NIAH results with NIAH-fine-tuned results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def compare(baseline_path: str, finetuned_path: str, output_path: str) -> dict:
    baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    finetuned = json.loads(Path(finetuned_path).read_text(encoding="utf-8"))
    key = lambda row: (int(row["context_length"]), float(row["needle_position"]))
    before = {key(row): row for row in baseline["results"]}
    after = {key(row): row for row in finetuned["results"]}
    if before.keys() != after.keys():
        raise ValueError("baseline and fine-tuned reports must use identical contexts and positions")
    rows = []
    for context, position in sorted(before):
        base, tuned = before[(context, position)], after[(context, position)]
        base_pairs = [(sample["key"], sample["expected"]) for sample in base.get("samples", [])]
        tuned_pairs = [(sample["key"], sample["expected"]) for sample in tuned.get("samples", [])]
        if base_pairs != tuned_pairs:
            raise ValueError("baseline and fine-tuned reports must evaluate identical key/answer pairs")
        rows.append({"context_length": context, "needle_position": position,
                     "baseline_correct": int(base["correct"]),
                     "finetuned_correct": int(tuned["correct"]),
                     "total": int(base["total"]),
                     "baseline_accuracy": float(base["accuracy"]),
                     "finetuned_accuracy": float(tuned["accuracy"]),
                     "accuracy_delta": float(tuned["accuracy"] - base["accuracy"])})
    total = sum(row["total"] for row in rows)
    report = {"method": "exact four-digit answer match",
              "baseline_checkpoint": baseline["checkpoint"],
              "finetuned_checkpoint": finetuned["checkpoint"],
              "baseline_samples": total, "finetuned_samples": sum(row["total"] for row in rows),
              "baseline_accuracy": sum(row["baseline_correct"] for row in rows) / total,
              "finetuned_accuracy": sum(row["finetuned_correct"] for row in rows) / total,
              "accuracy_delta": (sum(row["finetuned_correct"] for row in rows) -
                                 sum(row["baseline_correct"] for row in rows)) / total,
              "results": rows,
              "warning": "Synthetic held-out-key retrieval is a narrow diagnostic, not general language ability."}
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_svg(rows, output.with_suffix(".svg"))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    print(f"Saved: {output}, {csv_path}, {output.with_suffix('.svg')}")
    return report


def _write_svg(rows: list[dict], path: Path) -> None:
    contexts = sorted({row["context_length"] for row in rows})
    positions = sorted({row["needle_position"] for row in rows})
    width, height = 820, 460
    left, right, top, bottom = 86, 34, 55, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    colors = ["#2563eb", "#dc2626", "#16a34a"]
    points = []
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="410" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">NIAH exact-match accuracy: before vs after fine-tuning</text>']
    for tick in range(6):
        value = tick / 5
        y = top + plot_h * (1 - value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.0%}</text>')
    for p_idx, position in enumerate(positions):
        color = colors[p_idx % len(colors)]
        for series, field, dash in (("Before", "baseline_accuracy", ""), ("After SFT", "finetuned_accuracy", "stroke-dasharray=\"6 4\"")):
            coords = []
            for c_idx, context in enumerate(contexts):
                row = next(item for item in rows if item["needle_position"] == position and item["context_length"] == context)
                x = left + plot_w * c_idx / max(len(contexts) - 1, 1)
                y = top + plot_h * (1 - row[field])
                coords.append((x, y))
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            points.append((position, series, color, coords, dash))
    for position, series, color, coords, dash in points:
        coord_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        parts.append(f'<polyline points="{coord_text}" fill="none" stroke="{color}" stroke-width="2" {dash}/>')
    for index, context in enumerate(contexts):
        x = left + plot_w * index / max(len(contexts) - 1, 1)
        parts.append(f'<text x="{x:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-family="sans-serif" font-size="11">{context}</text>')
    parts += [f'<text x="{width/2}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="12">Context length (tokens)</text>',
              f'<text transform="translate(20 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="12">Exact match accuracy</text>']
    legend_y = height - 55
    x = left
    for p_idx, position in enumerate(positions):
        color = colors[p_idx % len(colors)]
        parts.append(f'<line x1="{x}" y1="{legend_y}" x2="{x+22}" y2="{legend_y}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{x+27}" y="{legend_y+4}" font-family="sans-serif" font-size="11">position {position:.1f}</text>')
        x += 145
    x = left + 470
    for series, dash in (("Before", ""), ("After SFT", "stroke-dasharray=\"6 4\"")):
        parts.append(f'<line x1="{x}" y1="{legend_y}" x2="{x+22}" y2="{legend_y}" stroke="#111" stroke-width="2" {dash}/>')
        parts.append(f'<text x="{x+27}" y="{legend_y+4}" font-family="sans-serif" font-size="11">{series}</text>')
        x += 110
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--finetuned", required=True)
    parser.add_argument("--output", default="reports/benchmark_niah_ft.json")
    args = parser.parse_args()
    compare(args.baseline, args.finetuned, args.output)


if __name__ == "__main__":
    main()
