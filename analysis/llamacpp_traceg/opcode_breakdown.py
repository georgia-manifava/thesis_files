#!/usr/bin/env python3
"""Instruction breakdown of an Accel-Sim .traceg / .traceg.xz file.

Counts every instruction line (one line = one warp-level dynamic instruction)
and produces: a pie chart PNG, a bar chart PNG, and a CSV.

Usage:
  python3 instruction_breakdown.py kernel-2-....traceg.xz
  python3 instruction_breakdown.py kernel-2-....traceg.xz --full --top 12 --out k2
  python3 instruction_breakdown.py kernel-2-....traceg.xz --weight-active   # weight by active lanes
"""
import argparse, collections, lzma, os, sys

def open_in(p):
    return lzma.open(p, "rt") if p.endswith(".xz") else open(p, "rt")

HEX = set("0123456789abcdefABCDEF")

def find_pc(t):
    """Index of the PC token. 0 for .traceg; larger for raw .trace lines (extra prefix columns)."""
    for i in range(min(len(t) - 3, 14)):
        m = t[i + 1]
        if len(m) == 8 and set(m) <= HEX and set(t[i]) <= HEX and t[i + 2].isdigit():
            return i
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out", default=None, help="output prefix (default: trace name)")
    ap.add_argument("--top", type=int, default=10, help="slices before grouping into 'other'")
    ap.add_argument("--full", action="store_true",
                    help="keep modifiers (IMAD.MOV.U32); default groups by base opcode (IMAD)")
    ap.add_argument("--weight-active", action="store_true",
                    help="weight each instruction by its number of active threads")
    a = ap.parse_args()

    cnt = collections.Counter()
    total_lines = 0
    with open_in(a.trace) as f:
        for line in f:
            t = line.split()
            if len(t) < 5:
                continue
            i = find_pc(t)
            if i is None:
                continue
            try:
                nd = int(t[i + 2]); op = t[i + 3 + nd]
                mask = t[i + 1]
            except (ValueError, IndexError):
                continue
            key = op if a.full else op.split(".")[0]
            w = bin(int(mask, 16)).count("1") if a.weight_active else 1
            cnt[key] += w
            total_lines += 1
    total = sum(cnt.values())
    if not total:
        sys.exit("no instructions found - is this a .traceg file?")

    prefix = a.out or os.path.basename(a.trace).split(".traceg")[0]
    ranked = cnt.most_common()
    with open(prefix + "_breakdown.csv", "w") as o:
        o.write("opcode,count,percent\n")
        for k, v in ranked:
            o.write("%s,%d,%.3f\n" % (k, v, 100.0 * v / total))
    print("instructions (lines):", total_lines, "| weighted total:", total)
    for k, v in ranked[:a.top]:
        print("%-16s %12d  %6.2f%%" % (k, v, 100.0 * v / total))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: only the CSV was written (pip install matplotlib)")
        return
    top = ranked[:a.top]
    rest = sum(v for _, v in ranked[a.top:])
    labels = [k for k, _ in top] + (["other (%d opcodes)" % (len(ranked) - a.top)] if rest else [])
    vals = [v for _, v in top] + ([rest] if rest else [])
    title = "Instruction breakdown: %s\n(%d %s)" % (
        os.path.basename(a.trace), total, "thread-instructions" if a.weight_active else "warp instructions")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(vals, labels=labels, autopct=lambda p: "%.1f%%" % p if p >= 2 else "",
           startangle=90, counterclock=False, pctdistance=0.8)
    ax.set_title(title); fig.tight_layout(); fig.savefig(prefix + "_pie.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels[::-1], vals[::-1]); ax.set_xlabel("count")
    ax.set_title(title); fig.tight_layout(); fig.savefig(prefix + "_bar.png", dpi=150)
    print("wrote %s_pie.png, %s_bar.png, %s_breakdown.csv" % (prefix, prefix, prefix))

if __name__ == "__main__":
    main()
