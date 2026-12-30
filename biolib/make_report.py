import json
import os
import sys
from tabulate import tabulate

# ---------------------------------------------------------------------------
# Load predictions
# ---------------------------------------------------------------------------
try:
    with open("results/predictions.json", "r") as f:
        results = json.load(f)
except FileNotFoundError:
    print("ERROR: results/predictions.json not found.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_prediction(entry: dict) -> bool:
    """Return True if this entry is a real prediction (has an 'id' field)."""
    return "id" in entry


# Class order of the membrane type classifier (index into
# membrane_types_probabilities). Kept in sync with
# deeptmhmm2_predictor.constants.MEMBRANE_TYPE_NAMES; duplicated here because
# the biolib report runs standalone against the JSON output.
MEMBRANE_TYPE_NAMES = [
    "Archaebacterial membrane",
    "Bacterial Gram-negative inner membrane",
    "Bacterial Gram-negative outer membrane",
    "Eukaryotic plasma membrane",
    "Mitochondrial inner membrane",
    "Endoplasmic reticulum membrane",
    "Thylakoid membrane",
    "Bacterial Gram-positive plasma membrane",
    "Golgi membrane",
    "Vesicle membrane",
    "Viral membrane",
    "Chloroplast outer membrane",
    "Mitochondrial outer membrane",
]


def _mem_prob_index(type_name: str, mem_probs: list) -> int:
    """Index of a membrane type name in the probability vector; -1 if unknown."""
    try:
        return MEMBRANE_TYPE_NAMES.index(type_name)
    except ValueError:
        return -1


def render_entry(entry: dict) -> str:
    """Render a single prediction entry as a Markdown block."""
    lines = []

    seq_id   = entry["id"]
    prot_type = entry["type"]

    # --- Header ---
    lines.append(f"## {seq_id} | {prot_type}")
    lines.append("")

    # --- Embedded figure + per-entry download (topology is the primary output) ---
    figure_path = f"{seq_id}_plot.png"       # relative path for Markdown
    figure_abs  = os.path.join("results", figure_path)
    if os.path.exists(figure_abs):
        lines.append(f"**Download:** [PNG]({figure_path})")
        lines.append("")
        lines.append(f"![Topology plot for {seq_id}]({figure_path})")
        lines.append("")

    # --- Membrane type probability table (only for non-globular) ---
    # One table carries the whole story: all assigned types (however many)
    # plus the top unassigned ones so near-misses are visible. Assigned rows
    # are bolded, which IS the prediction. Zero-probability rows are dropped.
    if not prot_type.lower().startswith("globular"):
        mem_types = entry.get("membrane_types", [])
        mem_probs = entry.get("membrane_types_probabilities", [])
        ranked_all = sorted(
            ((name, float(mem_probs[i])) for i, name in enumerate(MEMBRANE_TYPE_NAMES)
             if i < len(mem_probs) and mem_probs[i] > 0.0),
            key=lambda kv: kv[1], reverse=True,
        )
        assigned = [(n, p) for n, p in ranked_all if n in mem_types]
        others = [(n, p) for n, p in ranked_all if n not in mem_types][:3]
        ranked = assigned + others
        if ranked:
            lines.append("**Membrane type probabilities** (threshold 0.5):")
            lines.append("")
            prob_rows = [
                [f"**{name}**" if name in mem_types else name, f"{p:.2f}",
                 "**yes**" if name in mem_types else "no"]
                for name, p in ranked
            ]
            lines.append(tabulate(prob_rows, headers=["Type", "Probability", "Predicted"], tablefmt="github"))
            lines.append("")
        else:
            lines.append("**Membrane type probabilities:** —")
            lines.append("")

    # --- Segments table ---
    segments = entry.get("segments", [])
    if segments:
        rows = [[seg[0], seg[1], seg[2], seg[2] - seg[1] + 1] for seg in segments]
        table = tabulate(
            rows,
            headers=["Region", "Start", "End", "Length"],
            tablefmt="github",
        )
        lines.append("**Segments:**")
        lines.append("")
        lines.append(table)
    else:
        lines.append("**Segments:** —")

    lines.append("")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Build report
# ---------------------------------------------------------------------------
output_md = "# DeepTMHMM 2 — Predictions\n\n"

output_md += "### Downloads\n\n"
output_md += "[JSON summary](predictions.json) / "
output_md += "[Topology strings](predicted_topologies.3line) / "
output_md += "[GFF3](TMRs.gff3) / "
output_md += "[Membrane type probabilities](membrane_types.tsv)\n\n"
output_md += "---\n\n"

predictions = [e for e in results if is_prediction(e)]

if not predictions:
    output_md += "No predictions available.\n"
else:
    for entry in predictions:
        output_md += render_entry(entry)

with open("output.md", "w") as f:
    f.write(output_md)

print(f"Report written to output.md ({len(predictions)} prediction(s)).")
