"""Scatter plots of the paper: x = Δ benchmark accuracy (pp), y = loss reduction (%) vs. the baseline.

    python plot_teaser_v2.py --matrix   # 2x2 matrices (model size x data size), Shuffle-Dyck and In-Domain:
                                        #   teaser_v2_matrix_{dyck,id}_relative            (Δ BLiMP)
                                        #   teaser_v2_matrix_{dyck,id}_multiblimp_relative (Δ MultiBLiMP)
                                        #   teaser_v2_matrix_{dyck,id}_mbwordorder_relative (Δ MultiBLiMP word order)
                                        #   (--metrics mbwo: only the last ones)
    python plot_teaser_v2.py --rows     # 135M / 100MB, one panel per condition:
                                        #   teaser_row_variants_relative: MP-STRUCT, -CORE, Uniform, Zipfian, Log-linear
                                        #   teaser_bcc_relative: MP-STRUCT-BCC alone (appendix)

Each dot is a language: loss reduction = (1 − L_PPT / L_base) × 100 of the lowest validation losses
(mean over seeds); Δ = accuracy PPT − baseline at each run's lowest-loss checkpoint (mean over seeds).
The faint halo spans ±1 std of Δ over seeds. Dashed lines: mean over languages. Basque and Chinese
art-lang values are the mean of both word orders (as compute_loss_ratio.py). Output: results/plots/.
"""

import argparse
import math
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

import compute_efficiency_new as ce
import compute_loss_ratio as clr

OUT_DIR = os.path.join(ce.RESULTS, "plots")

# ── Sizes: change these to resize the figures and their text (font sizes in points) ──────────────
# Figures are drawn at their printed width (1 column = 3.25 in, 2 columns = 6.875 in), so include them
# at that width (\columnwidth / \textwidth) and the font sizes below are the sizes in the PDF.
MATRIX_FIGSIZE = (3.25, 3.0)         # inches (width, height) of one 2x2 matrix: 1 column
MATRIX_FONT = dict(axis_label=8, ticks=7, panel_title=8, means=7, names=7)
ROW_FIGSIZE = (7.0, 1.95)            # the row of five panels (\textwidth)
ROW_FONT = dict(axis_label=9.5, ticks=8.5, panel_title=9, means=8, names=8)
BCC_FIGSIZE = (3.25, 1.75)           # MP-STRUCT vs MP-STRUCT-BCC, two panels side by side: 1 column
BCC_FONT = dict(axis_label=7, ticks=6, panel_title=8, names=6)

# ── Colours ─────────────────────────────────────────────────────────────────────────────────────
INK, INK2, MUTED, GRID = "#1d1d1b", "#55544f", "#94928b", "#ebeae4"
RED, RED_SOFT, GREEN_SOFT = "#d14b4a", "#f6d9d8", "#d6e8d9"
MATRIX_CONDS = {"dyck": "#6fa3e0", "id": "#1a4a94"}                  # Shuffle-Dyck, In-Domain
ROW_CONDS = [("mp", "MP-STRUCT", "#2f72c4"), ("mpc", "MP-STRUCT CORE", "#2a9d6a"),
             ("artu", "Uniform", "#9b1d20"), ("artz", "Zipfian", "#dcae1d"), ("artl", "Log-linear", "#e8771a")]
BCC_COND = ("mpb", "MP-STRUCT BCC", "#7e57c2")
TEXT_COLOR = {"#dcae1d": "#9c7a08"}   # darker text where the dot colour is too light to read

MATRIX_SETUPS = [("10", "10"), ("10", "100"), ("100", "10"), ("100", "100")]   # (model, data): rows x columns
MATRIX_METRICS = [("bench", "Δ BLiMP accuracy (pp)", ""),                  # (metric, x-axis title, file suffix)
                  ("mb", "Δ MultiBLiMP-SVA (pp)", "_multiblimp"),
                  ("mbwo", "Δ MultiBLiMP-WO (pp)", "_mbwordorder")]
PARAMS = {"10": "39M", "100": "135M"}
Y_LABEL = "Loss reduction (%)"

plt.rcParams.update({"font.family": "Lato", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42})


# ── Data ────────────────────────────────────────────────────────────────────────────────────────

def collect(cond, m, d, seeds, metric="bench"):
    """One row per language: {label, r, y (loss reduction %), x (Δ, pp), x_sd}. metric: "bench" = the
    language's own BLiMP, "mb" = MultiBLiMP (languages without it are left out)."""
    rows = []
    for lang in ce.BENCHMARK_FILE:
        if cond.startswith("art") and lang in clr.ART_AVG_ORDERS:      # Basque, Chinese: both word orders
            res, _, _ = clr._collect(lang, m, d, seeds, conds=[cond], both_orders=True)
            parts = [res[k] for k in (f"{cond}:before", f"{cond}:after") if res.get(k, {}).get("main")]
            deltas = [p["delta"][metric] for p in parts if p["delta"][metric]]
            if not parts or not deltas:
                continue
            r = statistics.mean(p["main"]["r"] for p in parts)
            x = statistics.mean(statistics.mean(dl) for dl in deltas)
            pooled = [v for dl in deltas for v in dl]
            rows.append(dict(label=ce.LANG_NAME[lang], r=r, x=x, x_sd=statistics.stdev(pooled)))
            continue
        res, _, _ = clr._collect(lang, m, d, seeds, conds=[cond], include_incomplete=cond == "mpb")
        for v in res.values():
            dl = v["delta"][metric]
            if v["main"] and dl:
                rows.append(dict(label=ce.LANG_NAME[lang], r=v["main"]["r"], x=statistics.mean(dl),
                                 x_sd=statistics.stdev(dl) if len(dl) > 1 else 0.0))
    for row in rows:
        row["y"] = (1 - row["r"]) * 100
    return rows


def axis_ranges(rows, pad_x, pad_top, pad_bottom):
    """x / y limits around all dots (always including 0), with free room at the bottom for the means."""
    xs, ys = [r["x"] for r in rows], [r["y"] for r in rows]
    xlo, xhi = min(min(xs), 0) - pad_x, max(max(xs), 0) + pad_x
    ylo, yhi = min(min(ys), 0), max(max(ys), 0)
    span = yhi - ylo
    return (xlo, xhi), (ylo - span * pad_bottom, yhi + span * pad_top)


# ── Drawing helpers ─────────────────────────────────────────────────────────────────────────────

def setup_axes(ax, xlim, ylim, ticks_fs):
    """Limits, soft zones (green: lower loss and better accuracy; red: both worse), zero lines, grid."""
    (xlo, xhi), (ylo, yhi) = xlim, ylim
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.add_patch(Rectangle((0, 0), xhi, yhi, color=GREEN_SOFT, alpha=0.35, lw=0, zorder=0))
    ax.add_patch(Rectangle((xlo, ylo), -xlo, -ylo, color=RED_SOFT, alpha=0.35, lw=0, zorder=0))
    ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=2, labelsize=ticks_fs)


def draw_dots(fig, ax, rows, color, dot_size, halo_scale, red_if_worse=False):
    """Halos (±1 std of Δ over seeds) and dots; with red_if_worse, languages with higher loss are red."""
    pts_per_x = ax.get_window_extent().width / (ax.get_xlim()[1] - ax.get_xlim()[0]) * 72 / fig.dpi
    col = lambda r: RED if red_if_worse and r["y"] < 0 else color
    for r in sorted(rows, key=lambda r: -r["x_sd"]):
        ax.scatter(r["x"], r["y"], s=(halo_scale * r["x_sd"] * pts_per_x) ** 2, color=col(r), alpha=0.1,
                   edgecolor="none", zorder=2, gid="halo")
    ax.scatter([r["x"] for r in rows], [r["y"] for r in rows], s=dot_size, color=[col(r) for r in rows],
               edgecolor="white", linewidth=0.7, zorder=4)


def draw_means(ax, rows, color, fs):
    """Dashed lines at the mean Δ (value at the bottom) and the mean loss reduction (value at the right)."""
    mx, my = statistics.mean(r["x"] for r in rows), statistics.mean(r["y"] for r in rows)
    box = dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75)
    ax.axvline(mx, color=color, ls=(0, (4, 2.5)), lw=1.1, zorder=3)
    ax.axhline(my, color=color, ls=(0, (4, 2.5)), lw=1.1, zorder=3)
    ax.annotate(f"{mx:+.2f}", (mx, 0), xycoords=("data", "axes fraction"), xytext=(2, 2), textcoords="offset points",
                ha="left", va="bottom", fontsize=fs, fontweight="bold", color=color, zorder=5, bbox=box)
    ax.annotate(f"{my:+.2f}%", (1, my), xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points",
                ha="right", va="bottom", fontsize=fs, fontweight="bold", color=color, zorder=5, bbox=box)


def name_dots(fig, ax, rows, fs, color=INK, dist=(4, 8, 13, 20)):
    """Writes each row's language name next to its dot, joined by a short line: of the 8 directions x
    distances around the dot, the name takes the shortest free spot (inside the panel, not on a dot or
    another name), preferring to point away from the centre of the cloud."""
    fig.canvas.draw()
    ppt = fig.dpi / 72
    bb = ax.get_window_extent()
    dots = [(*ax.transData.transform(o), c.get_sizes()[0] ** 0.5 / 2 * ppt)
            for c in ax.collections if c.get_gid() != "halo" for o in c.get_offsets()]
    taken = [t.get_window_extent() for t in ax.texts if t.get_text()]   # e.g. the mean values
    cx, cy = (sum(d[i] for d in dots) / len(dots) for i in (0, 1))
    h, gap = 1.2 * fs * ppt, 3 * ppt
    boxes = []
    for r in rows:
        px, py = ax.transData.transform((r["x"], r["y"]))
        rad = next((d[2] for d in dots if abs(d[0] - px) < 0.5 and abs(d[1] - py) < 0.5), 4 * ppt)
        w = 0.53 * fs * ppt * len(r["label"])
        norm = math.hypot(px - cx, py - cy) or 1
        best = None
        for k in range(8):
            ux, uy = math.cos(math.radians(45 * k)), math.sin(math.radians(45 * k))
            for dd in dist:
                ex, ey = px + ux * (rad + dd * ppt), py + uy * (rad + dd * ppt)       # end of the line
                x0 = ex if ux > 0.3 else ex - w if ux < -0.3 else ex - w / 2       # name box corner
                y0 = ey if uy > 0.3 else ey - h if uy < -0.3 else ey - h / 2
                inside = bb.x0 + 2 < x0 and x0 + w < bb.x1 - 2 and bb.y0 + 2 < y0 and y0 + h < bb.y1 - 2
                clash = (any(x0 < a + aw + gap and a < x0 + w + gap and y0 < b + h + gap and b < y0 + h + gap
                             for a, b, aw in boxes)
                         or any(t.x0 - gap < x0 + w and x0 < t.x1 + gap and t.y0 - gap < y0 + h and y0 < t.y1 + gap
                                for t in taken)
                         or any(x0 - dr < dx < x0 + w + dr and y0 - dr < dy < y0 + h + dr for dx, dy, dr in dots))
                if inside and not clash:
                    cost = dd - 6 * (ux * (px - cx) + uy * (py - cy)) / norm
                    if best is None or cost < best[0]:
                        best = (cost, x0, y0, (px + ux * rad, py + uy * rad), (ex, ey))
        if best is None:   # nowhere free: just right of the dot, or left if it would leave the panel
            if px + rad + dist[0] * ppt + w < bb.x1 - 2:
                x0, start, end = px + rad + dist[0] * ppt, (px + rad, py), (px + rad + dist[0] * ppt, py)
            else:
                x0, start, end = px - rad - dist[0] * ppt - w, (px - rad, py), (px - rad - dist[0] * ppt, py)
            best = (0, x0, py - h / 2, start, end)
        _, x0, y0, start, end = best
        boxes.append((x0, y0, w))
        inv = ax.transData.inverted()
        (sx, sy), (ex, ey) = inv.transform(start), inv.transform(end)
        ax.plot([sx, ex], [sy, ey], color=color, lw=0.9, alpha=0.85, zorder=5)
        tx, ty = inv.transform((x0, y0 + h * 0.1))
        ax.text(tx, ty, r["label"], ha="left", va="bottom", fontsize=fs, color=color, zorder=6)


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}{'_macro' if ce.MACRO_PARADIGMS else ''}.{ext}"), dpi=220,
                    facecolor="white")
    plt.close(fig)
    print(f"  -> {OUT_DIR}/{name}{'_macro' if ce.MACRO_PARADIGMS else ''}.pdf / .png")


# ── Figure 1: 2x2 matrix for one condition (rows: 39M / 135M model, columns: 10MB / 100MB data) ──

def plot_matrix(data, cond, name, xlabel, xlim, ylim, n_named=3):
    """data: {(model, data): rows}. The n_named languages with the largest loss reduction are named."""
    f, color = MATRIX_FONT, MATRIX_CONDS[cond]
    fig, axes = plt.subplots(2, 2, figsize=MATRIX_FIGSIZE, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.14, right=0.975, top=0.93, bottom=0.12, wspace=0.08, hspace=0.27)
    for ax, (m, d) in zip(axes.flat, MATRIX_SETUPS):
        setup_axes(ax, xlim, ylim, f["ticks"])
        ax.yaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 2.5, 5]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.set_title(f"{PARAMS[m]} model · {d}MB", loc="left", fontsize=f["panel_title"],
                     fontweight="bold", color=INK, pad=5)
    for ax in axes[1]:
        ax.set_xlabel(xlabel, fontsize=f["axis_label"])
    for ax in axes[:, 0]:
        ax.set_ylabel(Y_LABEL, fontsize=f["axis_label"])
    fig.canvas.draw()   # fixes the layout, needed for the halo sizes
    for ax, setup in zip(axes.flat, MATRIX_SETUPS):
        rows = data[setup]
        if not rows:   # benchmark not evaluated yet for this setup
            ax.text(0.5, 0.5, "not evaluated yet", transform=ax.transAxes, ha="center", va="center",
                    fontsize=f["names"], color=MUTED)
            continue
        draw_dots(fig, ax, rows, color, dot_size=12, halo_scale=0.2, red_if_worse=True)
        draw_means(ax, rows, color, f["means"])
        name_dots(fig, ax, sorted(rows, key=lambda r: -r["y"])[:n_named], f["names"], dist=(3, 6, 10, 15, 22, 30, 40))
    save(fig, name)


# ── Figure 2: one panel per condition in a row, 135M / 100MB ──────────────────────────────────────

def plot_row(data, conds, name, xlim, ylim, figsize, n_named=3):
    """One scatter per condition (in its colour), shared axes; the condition's name above each panel (black);
    the n_named languages with the largest loss reduction are named."""
    f = ROW_FONT
    fig, axes = plt.subplots(1, len(conds), figsize=figsize, sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.27 if len(conds) == 1 else 0.065, right=0.99, top=0.88, bottom=0.21, wspace=0.08)
    for ax in axes:
        setup_axes(ax, xlim, ylim, f["ticks"])
        ax.yaxis.set_major_locator(plt.MultipleLocator(1.0))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        ax.xaxis.set_major_locator(plt.MultipleLocator(1.0))
    axes[0].set_ylabel(Y_LABEL, fontsize=f["axis_label"], labelpad=2)
    if len(conds) == 1:
        axes[0].set_xlabel("Δ BLiMP accuracy (pp)", fontsize=f["axis_label"], labelpad=2)
    else:   # one x-axis title, centred under all panels
        fig.supxlabel("Δ BLiMP accuracy (pp)", fontsize=f["axis_label"], color=INK2, y=0.01)
    fig.canvas.draw()
    for ax, (cond, title, color) in zip(axes, conds):
        rows, tcolor = data[cond], TEXT_COLOR.get(color, color)
        draw_dots(fig, ax, rows, color, dot_size=16, halo_scale=0.1)
        draw_means(ax, rows, tcolor, f["means"])
        ax.set_title(title, fontsize=f["panel_title"], fontweight="bold", color="black", pad=3)   # above the panel
        name_dots(fig, ax, sorted(rows, key=lambda r: -r["y"])[:n_named], f["names"], color=tcolor)
    save(fig, name)


# ── Figure 3: MP-STRUCT vs MP-STRUCT-BCC on the three BCC languages, 135M / 100MB ─────────────────

def plot_bcc(data, name, xlim, ylim):
    """Two panels with the same axes: MP-STRUCT and MP-STRUCT-BCC, every language named."""
    f = BCC_FONT
    fig, axes = plt.subplots(1, 2, figsize=BCC_FIGSIZE, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.86, bottom=0.2, wspace=0.08)
    for ax in axes:
        setup_axes(ax, xlim, ylim, f["ticks"])
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 2.5, 5]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0].set_ylabel(Y_LABEL, fontsize=f["axis_label"], labelpad=2)
    fig.supxlabel("Δ BLiMP accuracy (pp)", fontsize=f["axis_label"], color=INK2, y=0.01)
    fig.canvas.draw()
    for ax, (cond, title, color) in zip(axes, [ROW_CONDS[0], BCC_COND]):
        rows = data[cond]
        draw_dots(fig, ax, rows, color, dot_size=12, halo_scale=0.1)
        ax.set_title(title, fontsize=f["panel_title"], fontweight="bold", color="black", pad=3)   # above the panel
        name_dots(fig, ax, rows, f["names"], color=color, dist=(3, 6, 10, 15))
    save(fig, name)


# ── Extra (not for the paper): accuracy over training, to check whether it improves steadily ─────

CURVE_CONDS = [("Baseline", "baseline-{d}mb", "#94928b"), ("Shuffle-Dyck", "after-shuff-dyck-{d}mb", "#6fa3e0"),
               ("In-Domain", "after-in-domain-{d}mb-packed-bfdiso", "#1a4a94")]
CURVE_FILES = {"bench": None, "mb": "multiblimp.json", "mbwo": "mb_wordorder.json"}   # None: the language's BLiMP


def plot_curves(lang, metric, seeds):
    """2x2 grid (model x data size): accuracy at every evaluated checkpoint, thin line per seed, thick line =
    mean of the seeds at the steps all of them have. Missing checkpoints are simply skipped."""
    fname = CURVE_FILES[metric] or ce.BENCHMARK_FILE[lang]
    fig, axes = plt.subplots(2, 2, figsize=(7, 5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.1, wspace=0.08, hspace=0.35)
    for ax, (m, d) in zip(axes.flat, MATRIX_SETUPS):
        ax.set_title(f"{PARAMS[m]} model · {d}MB", fontsize=9, fontweight="bold", loc="left")
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(labelsize=7)
        for name, folder, color in CURVE_CONDS:
            per_seed = []
            for s in seeds:
                run = os.path.join(ce.RESULTS, "new_tokenizers", s, f"{lang}-{m}mb", folder.format(d=d))
                if not os.path.isdir(run):
                    continue
                pts = {int(c.split("-")[1]): ce._load_overall(os.path.join(run, c, fname)) for c in ce._ckpt_names(run)}
                pts = {k: float(v) for k, v in sorted(pts.items())
                       if v is not None and (d != "10" or k >= 1000)}   # 10MB runs: from checkpoint 1000 on
                if pts:
                    per_seed.append(pts)
                    ax.plot(list(pts), list(pts.values()), color=color, lw=0.7, alpha=0.35)
            common = sorted(set.intersection(*(set(p) for p in per_seed))) if per_seed else []
            if len(common) > 1:
                ax.plot(common, [statistics.mean(p[k] for p in per_seed) for k in common], color=color, lw=1.8,
                        label=f"{name} ({len(per_seed)} seeds)")
            elif per_seed:
                ax.plot([], [], color=color, lw=1.8, label=f"{name} (only {sum(map(len, per_seed))} ckpts)")
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    for ax in axes[1]:
        ax.set_xlabel("training step", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel({"bench": "BLiMP", "mb": "MultiBLiMP-SVA", "mbwo": "MultiBLiMP-WO"}[metric] + " accuracy", fontsize=8)
    fig.suptitle(ce.LANG_NAME.get(lang, lang), fontsize=10, fontweight="bold")
    save(fig, f"curves_{metric}_{lang}")


# ── Main ────────────────────────────────────────────────────────────────────────────────────────

def summary(title, rows):
    if not rows:
        print(f"{title}: no results yet")
        return
    print(f"{title}: {len(rows)} languages, mean loss red. {statistics.mean(r['y'] for r in rows):+.2f}%, "
          f"mean Δ {statistics.mean(r['x'] for r in rows):+.2f}; largest loss red.: "
          + ", ".join(f"{r['label']} {r['y']:.2f}%" for r in sorted(rows, key=lambda r: -r["y"])[:3]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", action="store_true", help="2x2 matrices of Shuffle-Dyck and In-Domain")
    ap.add_argument("--rows", action="store_true", help="row of the five other conditions + MP-STRUCT vs MP-STRUCT-BCC")
    ap.add_argument("--metrics", default="bench,mb,mbwo",
                    help="--matrix x-axes: bench (own BLiMP), mb (MultiBLiMP), mbwo (MultiBLiMP word order)")
    ap.add_argument("--curves", default=None, metavar="LANGS",
                    help="accuracy over training for these languages (e.g. eng-latn,tur-latn), metric from --curve-metric")
    ap.add_argument("--curve-metric", default="mbwo", choices=list(CURVE_FILES))
    ap.add_argument("--seeds", default=",".join(ce.ALL_SEEDS))
    ap.add_argument("--macro-paradigm-average", action="store_true",
                    help="accuracy = mean of the paradigm accuracies instead of the json's overall (files get _macro)")
    args = ap.parse_args()
    ce.MACRO_PARADIGMS = args.macro_paradigm_average
    seeds = args.seeds.split(",")
    if not (args.matrix or args.rows or args.curves):
        ap.error("choose --matrix, --rows and/or --curves")
    for lang in (args.curves.split(",") if args.curves else []):
        plot_curves(lang, args.curve_metric, seeds)

    if args.matrix:
        for metric, xlabel, sfx in MATRIX_METRICS:
            if metric not in args.metrics.split(","):
                continue
            data = {c: {s: collect(c, *s, seeds, metric) for s in MATRIX_SETUPS} for c in MATRIX_CONDS}
            # the same axis ranges for Shuffle-Dyck and In-Domain, so the two figures can be compared
            xlim, ylim = axis_ranges([r for c in data for s in data[c] for r in data[c][s]], 0.4, 0.08, 0.13)
            for cond in MATRIX_CONDS:
                for s in MATRIX_SETUPS:
                    summary(f"{cond} {PARAMS[s[0]]}/{s[1]}MB ({metric})", data[cond][s])
                plot_matrix(data[cond], cond, f"teaser_v2_matrix_{cond}{sfx}_relative", xlabel, xlim, ylim)

    if args.rows:
        data = {c: collect(c, "100", "100", seeds) for c, _, _ in ROW_CONDS + [BCC_COND]}
        for c, title, _ in ROW_CONDS + [BCC_COND]:
            summary(title, data[c])
        main_rows = [r for c, _, _ in ROW_CONDS for r in data[c]]
        xlim, ylim = axis_ranges(main_rows, 0.25, 0.08, 0.14)
        plot_row(data, ROW_CONDS, "teaser_row_variants_relative", xlim, ylim, ROW_FIGSIZE)
        # MP-STRUCT on the BCC languages only (English, Chinese, Dutch) next to MP-STRUCT-BCC
        bcc_langs = {r["label"] for r in data["mpb"]}
        pair = {"mp": [r for r in data["mp"] if r["label"] in bcc_langs], "mpb": data["mpb"]}
        summary("MP-STRUCT (BCC languages)", pair["mp"])
        xlim, ylim = axis_ranges(pair["mp"] + pair["mpb"], 0.3, 0.25, 0.25)
        plot_bcc(pair, "teaser_bcc_relative", xlim, ylim)
