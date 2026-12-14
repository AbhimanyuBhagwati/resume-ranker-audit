"""Shared figure style and the bridge from result files to LaTeX, so papers contain no hand-typed results."""
import json, pathlib, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0 #f47230 #00b894 #f2a600 #ee7fac #008a17 #6a4ce2 #ec4647".split()
INK, MUTED, GRID, AXIS, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#cfd3d8"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": .7, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "legend.frameon": False, "legend.fontsize": 8, "savefig.bbox": "tight", "pdf.fonttype": 42, "figure.dpi": 150})
class Paper:
    def __init__(s, name): s.dir = ROOT; s.out = s.dir / "paper"; (s.out / "figs").mkdir(parents=True, exist_ok=True); s.n = {}
    def load(s, f):
        p = s.dir / "results" / f; t = p.read_text()
        return [json.loads(l) for l in t.splitlines() if l.strip()] if f.endswith("jsonl") else json.loads(t)
    def num(s, **k):
        for a, b in k.items():
            assert a.isalpha(), a; assert a not in s.n, f"{a} set twice"; s.n[a] = str(b)
    def save(s, fig, name): fig.savefig(s.out / "figs" / f"{name}.pdf"); fig.savefig(s.out / "figs" / f"{name}.png", dpi=170); plt.close(fig)
    def table(s, name, rows, cols, header):
        (s.out / "figs" / f"{name}.tex").write_text("\\begin{tabular}{" + cols + "}\\toprule\n" + header + "\\\\\\midrule\n" + "\n".join(r if r.startswith("\\") else r + "\\\\" for r in rows) + "\n\\bottomrule\\end{tabular}\n")
    def done(s): (s.out / "numbers.tex").write_text("".join("\\newcommand{\\%s}{%s\\xspace}\n" % (a, b.replace("%", "\\%")) for a, b in s.n.items())); print(s.dir.name, len(s.n), "numbers")
def hbars(ax, names, vals, colors, fmt="{:.1f}", lo=None, hi=None):
    y = range(len(names))[::-1]; ax.barh(list(y), vals, .58, color=colors); ax.set_yticks(list(y), names, color=INK); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False); m = max(hi or vals)
    if lo is not None: ax.hlines(list(y), lo, hi, color=INK, lw=.9)
    for i, (a, v) in enumerate(zip(y, vals)): ax.text((hi[i] if hi is not None else v) + m * .015, a, fmt.format(v), va="center", fontsize=8)
