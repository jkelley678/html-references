#!/usr/bin/env python3
"""
plot_worm_stats.py

Reads several .txt result files that share the same format ("Label: value" lines)
and creates one graph per variable, with one result per input file.

For variables that have summary statistics (Mean / Standard deviation /
Error on Mean / Median):
    plotted value = Mean
    error bar     = Error on Mean (default) or Standard deviation (--error sd)
    black dot   = Median (if present)
Variables with a single value (e.g. "Moving ratio") are plotted without error bars.

Usage examples
--------------
    python plot_worm_stats.py control.txt drug_A.txt drug_B.txt
    python plot_worm_stats.py data/*.txt --plot-type line
    python plot_worm_stats.py data/*.txt --outdir figures --error sd
    python plot_worm_stats.py a.txt b.txt --labels "Control" "Treated"
    python plot_worm_stats.py a.txt b.txt --unit "BPM=bpm"
    python plot_worm_stats.py data/*.txt --format pdf

Requires: matplotlib, numpy
"""

import argparse
import glob
import os
import re
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")  # no display needed; just save files
import matplotlib.pyplot as plt
import numpy as np

# Matches lines like "BPM Mean: 39.69812" (also handles negatives / sci notation)
LINE_RE = re.compile(r"^\s*(.+?)\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")

# Order matters: check longer suffixes before "Mean"
STAT_SUFFIXES = [
    ("sd",     re.compile(r"\s+standard deviation$", re.I)),
    ("sem",    re.compile(r"\s+error on mean$", re.I)),
    ("median", re.compile(r"\s+median$", re.I)),
    ("mean",   re.compile(r"\s+mean$", re.I)),
]


def split_stat(label):
    """'Moving BPM Mean' -> ('Moving BPM', 'mean'); 'Moving ratio' -> ('Moving ratio', 'value')"""
    for stat, rx in STAT_SUFFIXES:
        if rx.search(label):
            return rx.sub("", label).strip(), stat
    return label.strip(), "value"


def parse_file(path):
    """Return {variable: {stat: value}} for one file."""
    data = OrderedDict()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = LINE_RE.match(line)
            if not m:
                continue  # skips separators, headings, blank lines
            label, value = m.group(1), float(m.group(2))
            var, stat = split_stat(label)
            data.setdefault(var, {})[stat] = value
    return data


def safe_name(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def plot_variable(var, labels, per_file, outdir, error_kind, fmt, dpi, unit=None,
                  plot_type="bar"):
    """per_file: list of {stat: value} dicts (empty dict if var missing in that file)."""
    has_mean = any("mean" in d for d in per_file)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(max(4, 1.1 * len(labels) + 2), 4.5))

    if has_mean:
        heights = [d.get("mean", np.nan) for d in per_file]
        err_key = "sem" if error_kind == "sem" else "sd"
        errs = [d.get(err_key, np.nan) for d in per_file]
        err_label = "SEM" if error_kind == "sem" else "SD"
        if plot_type == "bar":
            ax.bar(x, heights, yerr=np.nan_to_num(errs), capsize=5,
                   color="steelblue", edgecolor="black", alpha=0.85,
                   label=f"Mean ± {err_label}")
        else:
            ax.errorbar(x, heights, yerr=np.nan_to_num(errs), capsize=5,
                        color="steelblue", marker="o", linewidth=1.5,
                        label=f"Mean ± {err_label}")
        medians = [d.get("median", np.nan) for d in per_file]
        if not np.all(np.isnan(medians)):
            ax.scatter(x, medians, color="black", zorder=3, s=25, label="Median")
        ax.legend(fontsize=8, frameon=False)
    else:
        heights = [d.get("value", np.nan) for d in per_file]
        if plot_type == "bar":
            ax.bar(x, heights, color="steelblue", edgecolor="black", alpha=0.85)
        else:
            ax.plot(x, heights, color="steelblue", marker="o", linewidth=1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45 if len(labels) > 4 else 0,
                       ha="right" if len(labels) > 4 else "center")
    ax.set_xlabel("Result")
    ax.set_ylabel(f"{var} ({unit})" if unit else var)
    ax.set_title(var)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = os.path.join(outdir, f"{safe_name(var)}.{fmt}")
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def pick_files():
    """Open file-browser windows so the user can add files, as many batches as they like."""
    import tkinter as tk
    from tkinter import filedialog, messagebox

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = []
    while True:
        new = filedialog.askopenfilenames(
            parent=root,
            title="Select result .txt files (Ctrl/Shift-click for several)",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        files += [f for f in sorted(new) if f not in files]
        if not files:
            break
        more = messagebox.askyesno(
            "Add more files?",
            f"{len(files)} file(s) selected so far.\n\nAdd more files (e.g. from another folder)?",
            parent=root,
        )
        if not more:
            break
    root.destroy()
    return files


def main():
    ap = argparse.ArgumentParser(description="Bar or line graphs per variable from result .txt files.")
    ap.add_argument("files", nargs="*",
                    help="Input .txt files (wildcards allowed). Leave empty to pick files in a window.")
    ap.add_argument("--outdir", default=None,
                    help="Output folder (default: a 'graphs' folder next to the first file)")
    ap.add_argument("--labels", nargs="+", help="Custom x-axis labels (one per file, same order)")
    ap.add_argument("--unit", action="append", metavar="VARIABLE=UNIT",
                    help="Measurement unit for a variable's y-axis label (repeatable)")
    ap.add_argument("--error", choices=["sem", "sd"], default="sem",
                    help="Error bars: sem = 'Error on Mean' (default), sd = standard deviation")
    ap.add_argument("--plot-type", choices=["bar", "line"], default="bar",
                    help="Graph style: bar (default) or line")
    ap.add_argument("--format", default="png", choices=["png", "pdf", "svg"], help="Image format")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    interactive = not args.files
    if interactive:
        files = pick_files()
        if not files:
            print("No files selected. Nothing to do.")
            return
    else:
        # Expand wildcards (useful on Windows) and keep order
        files = []
        for pattern in args.files:
            files.extend(sorted(glob.glob(pattern)) or [pattern])

    if args.outdir is None:
        args.outdir = os.path.join(os.path.dirname(os.path.abspath(files[0])), "graphs")

    if args.labels and len(args.labels) != len(files):
        ap.error(f"--labels got {len(args.labels)} names but there are {len(files)} files")
    labels = args.labels or [str(i + 1) for i in range(len(files))]

    units = {}
    for spec in args.unit or []:
        variable, separator, unit = spec.partition("=")
        variable, unit = variable.strip(), unit.strip()
        if not separator or not variable or not unit:
            ap.error(f"invalid --unit value {spec!r}; expected VARIABLE=UNIT")
        units[variable] = unit

    parsed = [parse_file(f) for f in files]

    # Union of variables across files, preserving first-seen order
    variables = OrderedDict()
    for d in parsed:
        for v in d:
            variables.setdefault(v, None)

    unknown_units = set(units) - set(variables)
    if unknown_units:
        ap.error(f"--unit specified for unknown variable(s): {', '.join(sorted(unknown_units))}")

    os.makedirs(args.outdir, exist_ok=True)
    for var in variables:
        per_file = [d.get(var, {}) for d in parsed]
        out = plot_variable(var, labels, per_file, args.outdir, args.error, args.format, args.dpi,
                            unit=units.get(var), plot_type=args.plot_type)
        print("saved", out)

    print(f"\nDone: {len(variables)} graphs from {len(files)} files in '{args.outdir}'")
    if interactive:
        input("Press Enter to close...")


if __name__ == "__main__":
    main()
    