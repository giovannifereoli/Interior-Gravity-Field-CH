# Figure Style Guide: the "MCMC journal look" in matplotlib

This file is meant to be given to another repository, or to a coding agent working in one, so that every figure it makes looks like the figures of the MCMC repository and of the Cylindrical-Harmonics dissertation.

It contains everything needed:

- the rules (Sections 1 to 6),
- a tested recipe for each kind of plot (Section 7),
- the workflow for restyling an existing repository (Sections 8 to 10),
- the mistakes already made once (Section 11),
- a final checklist (Section 12),
- the complete `figstyle.py` module (Appendix A).

Every ```` ```python ```` block in Sections 4 to 7 was run, in order and in one namespace, against the Appendix A module (matplotlib 3.10.6). Blocks fenced as ```` ```py ```` are templates that need a real repository around them.

---

## 0. How to use this file (instructions for an agent)

1. **Read the whole file before you change any plot.**
2. **Create `figstyle.py`** at the repository root from Appendix A, verbatim.
   - Every plotting script does `import figstyle as FIG` before it creates a figure.
   - Never use `plt.style.use(...)`.
   - Never change rcParams locally. If something must differ, pass it as a keyword argument at the call site.
3. **Make an inventory.** For every figure the repository produces, write down:
   - the function that draws it;
   - the file it writes;
   - if it goes into a LaTeX document, the `\includegraphics[width=...]` line that includes it and the document's `\textwidth` (Section 3.1).
4. **Restyle one function at a time.**
   - Keep the content exactly the same: data, series, numbers, what each label means, and the file names.
   - Change only the look.
   - If you think a change of content would help, ask first.
5. **Do not re-run slow computations just to see a style change.** Capture the plot inputs once and replay them (Section 9).
6. **Render, look and measure.** Look at every figure at its printed size and check its width (Section 10). Repeat until each figure passes the checklist (Section 12).
7. **If the figures go into a LaTeX document,** update the include widths and any captions that describe the look (for example "inset", "shaded", "left/right").
8. **Do not commit or push** unless the user asks.

---

## 1. The look in twelve rules

1. **Draw at printed size.**
   - The canvas is exactly as wide as the figure prints: the include fraction times `\textwidth`.
   - Then 7 pt text really is 7 pt on paper.
   - LaTeX never rescales a figure by more than about 1 %.
2. **Use Computer Modern text** (CMU Serif, with maths in mathtext Computer Modern):
   - 8 pt axis labels and titles;
   - 7 pt tick labels and legends;
   - 6.5 pt notes;
   - 6 pt for dense text.
3. **Okabe-Ito colours carry meaning.**
   - One series or model has one colour in every figure of the project (Section 3.2).
   - Grey is reserved for uncertainty and context.
4. **Keys go above the data.**
   - Legends have no frame and sit centred just above the axes, or above the whole grid of panels.
   - They never sit on the data.
5. **Areas have a light fill and a crisp outline.**
   - This covers histograms, density regions and bands.
   - The fill is translucent (alpha about 0.28) or an opaque tint of the colour; the outline is the full colour.
6. **Markers have white edges** (`mec="w"`, `mew=0.4`), so overlapping points stay distinct.
7. **Uncertainty is grey.**
   - Use flat grey 1σ, 2σ and 3σ bands, with 1σ the darkest.
   - A single 1σ band is a `0.88` fill.
   - Colour is only for data.
8. **2-D distributions are corner plots.**
   - Fill the 1σ, 2σ and 3σ highest-density regions of the sample cloud in three tints of the series colour.
   - Draw the analytic (predicted) ellipse over them in a darker shade of the same colour.
9. **A fitted curve is a darker shade of its data's colour** (`FIG.shade(c, 0.35)`), with its own dash pattern. Never use black or a new colour for it.
10. **Nothing covers data.**
    - Insets go into an empty corner; if there is none, widen the frame until there is one (Section 7.5).
    - Annotations go outside the axes, or into a white box in an empty corner.
11. **Use minimal frames.**
    - No top or right spines.
    - Ticks point inward.
    - A faint solid grid (`0.9`, 0.4 pt) on the value axis only, drawn below the data.
    - Maps and images have no grid, or only a faint graticule.
12. **Save vector PDFs.**
    - Rasterise only dense meshes, images and 3-D surfaces (600 dpi).
    - Embed fonts as TrueType (`pdf.fonttype 42`).

---

## 2. Setup

**Dependencies**

- matplotlib 3.8 or later (developed on 3.10.6)
- numpy
- scipy, for the density smoothing and `ndimage`
- fontTools, which converts CMU to TrueType once
- TeX Live, which ships the `cm-unicode` OpenType fonts
  - Without it, text falls back to DejaVu Serif. Everything still works; it just looks less like LaTeX.

**What `import figstyle as FIG` does**

- It registers CMU Serif. The font is converted once and cached in `~/.cache/figstyle/v2`.
- It sets the shared rcParams.
- It never imports pyplot, so a script can still choose its backend afterwards.
- `FIGSTYLE_TEX=1` in the environment switches to a real LaTeX engine. Labels must then be valid LaTeX: no bare unicode, and `$\%$` for a percent sign.

```python
import matplotlib

matplotlib.use("Agg")  # scripts that only write files
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import figstyle as FIG  # applies the style on import

rng = np.random.default_rng(1)
```

---

## 3. Design tokens

### 3.1 Printed sizes

| Name | Value | Use |
|---|---|---|
| `FIG.COL_W` | 3.5 in | one column of a two-column journal |
| `FIG.TXT_W` | 7.16 in | full width of a two-column journal |
| `FIG.AIAA_TW` | 469.755 pt = 6.50 in | `\textwidth` of the `new-aiaa` journal class |
| `FIG.SNJNL_TW` | 372 pt = 5.15 in | `\textwidth` of the Springer `sn-jnl` class |
| `FIG.MAX_H` | 9.0 in | tallest figure that still fits a page with its caption |

**Finding `\textwidth` for any other class**

Add the following line after `\begin{document}`, compile, and search the log:

```latex
\typeout{TEXTWIDTH=\the\textwidth}
```

The log then contains, for example, `TEXTWIDTH=469.75502pt`. Inches are pt / 72.27; this is a TeX point, not 1/72 in.

**The rule.** A figure included as `\includegraphics[width=f\textwidth]` is drawn on a canvas `f * TW` inches wide:

- Two side by side: `.49` + `.49`, or `.32` + `.66`.
- Stacked: separate them with `\\[4pt]`.

Heights that worked (TW = text width):

| Figure | Width | Height |
|---|---|---|
| single panel (spectrum, residuals, histogram) | 0.49 TW | 2.3 in |
| narrow histogram (use a two-line x label) | 0.32 TW | 2.3 in |
| wide single panel, map or scatter | 0.62–0.70 TW | 2.75 in |
| row of three maps with a shared colour bar | 1.0 TW | 1.6–1.95 in |
| grid of n rows × 3 panels | 1.0 TW | 0.45 + 1.45 n in |
| 3 × 3 corner grid (equal aspect) | 0.82 TW | W + 0.45 in |
| correlation heatmap, 6 × 6 | 0.32 TW | 2.0 in |
| grouped bars (one row) | 1.0 TW | 2.15 in |
| 3-D scene | 0.62 TW | canvas 1.6 W × 1.2 W, then cropped by `fit_3d` |

### 3.2 Colours

| Token | Hex | Role |
|---|---|---|
| `FIG.BLUE` | `#0072B2` | first series, the baseline model, the estimate |
| `FIG.VERMILLION` | `#D55E00` | second series, "with the new thing", an analytic prediction against Monte Carlo |
| `FIG.GREEN` | `#009E73` | third series, truth draws |
| `FIG.PURPLE` | `#CC79A7` | prior or reference curves |
| `FIG.ORANGE` | `#E69F00` | fourth series, rejected or flagged points |
| `FIG.SKY` | `#56B4E9` | light companion of BLUE |
| `FIG.VIOLET` | `#5D3A9B` | a series that must not read as PURPLE |
| `FIG.OLIVE` | `#999933` | a sixth series |
| `FIG.WINE` | `#882255` | structural accent: sites, instruments, outlines (never data) |
| `FIG.YELLOW` | `#F0E442` | only on dark backgrounds |
| `FIG.TRUTH` | `k` | truth: a black-edged white star |

**Fix the assignments once per project and never change them.** For example, in the dissertation:

- SH = BLUE, CH = VIOLET, SH + CH = VERMILLION.
- Pipeline extras get GREEN and OLIVE.
- Cylinders and sites are WINE.

Write the mapping in one dictionary (`CASE_COLOR`), together with one dash pattern per case (`CASE_LS`, for example `"-"`, `":"`, `"--"`). Every figure reads from those two dictionaries.

Derived colours:

- `FIG.tint(c, a)` is an opaque mix with white: a light fill that stays vector.
- `FIG.shade(c, f)` is darkened toward black: fits and ellipses drawn over their own fills, with f = 0.35.
- `FIG.hpd_fills(c)` gives the three tints of the 3σ, 2σ and 1σ regions (alphas 0.16, 0.38 and 0.68).

Greys:

| Grey | Use |
|---|---|
| `0.15` | axis edges, ticks, dark reference markers |
| `0.2` (`FIG.DARK`) | annotation text |
| `0.35` | reference lines, for example `R = 1` |
| `0.45` | inset frames, zoom rectangles, σ-band labels |
| `0.55` | secondary dotted reference lines |
| `0.6` | silhouette edges, the edge line of the 1σ band |
| `0.7` | hairlines at 1σ, 2σ and 3σ |
| `0.86`, `0.91`, `0.95` | 1σ, 2σ and 3σ bands |
| `0.88` | single 1σ fill, body silhouettes, 3-D grid |
| `0.9` | grid |
| `0.93` (`FIG.SPAN`) | background spans |

Colour maps:

- `viridis` for sequential data, with `LogNorm` when the data span decades.
- `RdBu_r` for diverging data. Always use symmetric limits, so that zero is white.
- `gray` for images.

### 3.3 Text sizes

| Token | pt | Use |
|---|---|---|
| `FIG.FS_LABEL` | 8 | axis labels, titles |
| `FIG.FS_TEXT` | 7 | tick labels, legends, panel titles in grids |
| `FIG.FS_NOTE` | 6.5 | legends of dense figures, annotations, colour-bar labels |
| `FIG.FS_SMALL` | 6 | inset text, numbers in heatmaps, 3-D tick labels, offset texts |

`FIG.BOX` gives a rounded white box with a `0.8` edge 0.5 pt wide, for numbers or labels placed on the data.

### 3.4 Lines and markers

| Element | Style |
|---|---|
| data series with markers | `"-o"`, lw 0.9, ms 4.0 (squares: ms 3.6), `**FIG.marker(color)` (white edge, mew 0.4) |
| scatter clouds of many draws | `scatter`, s 6–7, `ec="w"`, `lw=0.25` |
| fitted curve | lw 1.0–1.1, `FIG.shade(color, 0.35)`, the case's dash pattern |
| analytic ellipse | lw 0.8–0.9, shade of the case colour, the case's dash pattern |
| contour lines over HPD fills | lw 0.3, full case colour |
| reference line | `0.35`, lw 0.6 (`axhline`) |
| secondary reference | `0.55`, lw 0.6, `ls=":"` |
| hairline | lw 0.4 |
| a series that coincides with another | hollow: `mfc="none"`, ms 6, mew 0.9, so the filled marker of the other series shows inside |
| flagged points | `marker="x"`, ms 4.5, `0.15`, mew 0.7 |
| truth | `"*"`, ms 7–8, `mfc="w"`, `mec="k"`, mew 0.5–0.6, high zorder |
| sites and instruments | WINE `"v"` or `"+"`, ms 5–7 |
| bars | `edgecolor="w"`, lw 0.3 |

---

## 4. Printed-size workflow

`bbox_inches="tight"` crops the saved figure to what is drawn. The crop is therefore narrower than the canvas, and LaTeX would scale it up. `FIG.fit_width` rescales the canvas until the tight crop is exactly the target width:

- It keeps text at its point size and scales the axes and the gaps.
- It measures with Agg first.
- It then measures with the PDF backend itself, because the two backends' text metrics differ by about 1 %.
- It stops at 0.2 %.

Every figure is saved through one helper:

```python
OUT = "figs"


def savefig(fig, name, width=None, **kw):
    """Crop to the printed width (default: the canvas width) and write a PDF (OneDrive-safe)."""
    FIG.fit_width(fig, width)
    FIG.save(fig, f"{OUT}/{name}", bbox_inches="tight", **kw)
    plt.close(fig)
```

- **Layout.**
  - Single panels: no layout engine. `fit_width` and the tight crop handle the margins.
  - Grids: `layout="constrained"`, so the figure legend, `supylabel` and colour bars get room. Tighten it with `fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.04)`.
- **3-D.** The tight crop of a 3-D axes keeps the whole, mostly empty, axes rectangle, and it can cut off axis labels. Use `FIG.fit_3d` instead (Section 7.10). It returns a `Bbox` that you pass as `savefig(bbox_inches=crop)`.
- **Check.** `pdfinfo figs/name.pdf | grep "Page size"` should report a width of `W * 72` pt.

---

## 5. Typography and labels

- **Axis labels** are in Title Case: the quantity, two spaces, then the unit in brackets.
  - Examples: `"RMS Coefficient Amplitude  [-]"`, `r"Position 1$\sigma$  [LU]"`, `r"$x$ [LU]"`.
  - A dimensionless quantity takes `[-]`.
- **Legend entries and titles** are in Title Case too: "Other Anomaly Draws", "CH Cylinder", "Analytic 1σ".
- **Numbers** go in mathtext, for example `r"$\mu=1.05\times 10^{-4}$"` (helper `sci_tex` in 7.3). Multiplicative widths are written as `$\sigma=\times 3.07$`.
- **Scientific ticks.** Use `ax.ticklabel_format(style="sci", scilimits=(-2, 2), useMathText=True)`, with the offset text at `FS_SMALL`. The offset text (`×10⁻³`) sits at the top left, so lift a legend above it with `y=1.05`–`1.07`.
- **Panel titles in grids** are at `FS_TEXT` and `loc="left"`. A row heading is the centred title of the middle panel.
- **Long x labels on panels narrower than about 0.35 TW** are split over two lines.
- **Insets have no ticks.** Their magnification is written inside them (7.5).
- **Unicode** is fine in labels, because CMU covers it. The exception is `FIGSTYLE_TEX=1`.

---

## 6. Legends

- **One panel:** `FIG.legend_above(ax, handles, labels, ncol=..., fontsize=FIG.FS_NOTE)`.
  - It places the legend at `loc="lower center"`, anchored at `(0.5, y)` with `y=1.0`, with no frame.
  - Raise `y` to 1.05–1.07 when a sci offset text or a top tick label is in the way.
- **A grid:**
  - `fig.legend(h, l, loc="outside upper center", ncol=len(h), frameon=False, fontsize=FIG.FS_NOTE)`.
  - This needs `layout="constrained"`.
  - Pass `handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}` when there are tuple handles.
- **Composite keys** are tuples of handles drawn side by side:
  - `(histogram patch, fit line)`, with `handlelength=2.4`;
  - `(three tint patches, ellipse line)`, from `FIG.hpd_handle(c) + (line,)`, with `handlelength=3.6`.
  - `legend_above` already installs the tuple handler.
- **The legend title says what a composite means**: "Histogram and Log-Normal Fit", "Monte Carlo 1σ, 2σ, 3σ Regions and Analytic 2σ Ellipse".
- **Fitted statistics go in the legend labels**, not in floating text: `"SH: μ=6.72×10⁻², σ=×1.77"`.
- **Column count:** one entry per column if they fit on one line (`ncol=len(h)`), otherwise 2 to 4.
- **3-D:** `fig.legend(loc="lower center")`, anchored with `transform=fig.transFigure` just above the drawn box (7.10). A custom crop replaces `fig.bbox`, so an axes-anchored legend would drift.

---

## 7. Recipes

### 7.1 A series on a log axis with its 1σ noise floor

The uncertainty is one flat grey fill, carried to the frame so that the axis has no blank strip at either end. The data are a coloured line with white-edged markers.

```python
def spectrum_plot(x, P, E, xlab, ylab, name, label="Measured", pad=0.4):
    x = np.asarray(x, float)
    fig, ax = plt.subplots(figsize=(0.49 * FIG.AIAA_TW, 2.3))
    xe = np.r_[x[0] - pad, x, x[-1] + pad]  # band carried flat to the frame
    ye = np.r_[E[0], E, E[-1]]
    ax.fill_between(xe, 0.0, ye, facecolor="0.88", edgecolor="none", zorder=1,
                    label=r"Uncertainty: $\sum\sigma^2$ (1$\sigma$)")
    ax.plot(xe, ye, color="0.6", lw=0.5, zorder=2)
    ax.plot(x, P, "-o", lw=0.9, ms=4.0, zorder=5, label=label, **FIG.marker(FIG.BLUE))
    ax.set_xlim(xe[0], xe[-1])
    ax.set_xticks(x)
    ax.set_yscale("log")
    ax.set_ylim(0.3 * min(E.min(), P.min()), 3.0 * max(P.max(), E.max()))
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=1, fontsize=FIG.FS_NOTE)
    savefig(fig, name)


deg = np.arange(2, 13)
spectrum_plot(deg, 1e-3 * deg ** -3.0, 2e-8 * deg ** 0.8, r"SH Degree $n$  [-]",
              r"Degree Variance  [-]", "example_spectrum.pdf")
```

### 7.2 Flat grey σ bands under residuals

This is the residual figure of the MCMC repository: three flat grey levels, a hairline at each, and each level named once just outside the right spine.

```python
def sigma_bands(ax, xs, y_sig, pad=0.4):
    """1σ/2σ/3σ noise levels as flat grey bands with hairlines; sets the x-limits."""
    xs, y_sig = np.asarray(xs, float), np.asarray(y_sig, float)
    xe = np.r_[xs[0] - pad, xs, xs[-1] + pad]
    ye = np.r_[y_sig[0], y_sig, y_sig[-1]]
    for k, g in ((3, "0.95"), (2, "0.91"), (1, "0.86")):
        ax.fill_between(xe, 0.0, k * ye, facecolor=g, edgecolor="none", zorder=1)
    for k in (3, 2, 1):
        ax.plot(xe, k * ye, color="0.7", lw=0.4, zorder=1)
        ax.annotate(rf"{k}$\sigma$", xy=(1.0, k * y_sig[-1]),
                    xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", fontsize=FIG.FS_NOTE, color="0.45",
                    ha="left", va="center", annotation_clip=False)
    ax.set_xlim(xe[0], xe[-1])


def residual_panel(xs, y_pre, y_post, y_sig, xlab, name):
    fig, ax = plt.subplots(figsize=(0.49 * FIG.AIAA_TW, 2.3))
    sigma_bands(ax, xs, y_sig)
    ax.plot(xs, y_pre, "-o", lw=0.9, ms=4.0, zorder=5, label="Pre-Fit Residual",
            **FIG.marker(FIG.GREEN))
    ax.plot(xs, y_post, "-s", lw=0.9, ms=3.6, zorder=6, label="Post-Fit Residual",
            **FIG.marker(FIG.VERMILLION))
    ax.set_xticks(xs)
    ax.set_xlabel(xlab)
    ax.set_ylabel("RMS Coefficient Amplitude  [-]")
    ax.set_yscale("log")
    ax.set_ylim(0.5 * min(y_post.min(), y_sig.min()), 2.5 * y_pre.max())
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=1, fontsize=FIG.FS_NOTE)
    savefig(fig, name)


sig = 1e-6 * np.ones(deg.size)
residual_panel(deg, 1e-4 * deg ** -1.5, sig * (0.6 + 0.8 * rng.random(deg.size)), sig,
               r"SH Degree $n$  [-]", "example_residuals.pdf")
```

### 7.3 Overlaid histograms with fitted curves

Each case is drawn with `FIG.hist_step`: a translucent fill plus a step outline in the same colour, with the cases overlapping. Its fit is a darker shade with the case's dash pattern. The legend entry is the tuple (fill, fit), and its label carries the fitted numbers.

Positive errors that span decades are binned in log space and fitted with a log-normal, which is a Gaussian in ln x. The fit is quoted as the median μ and the multiplicative width ×σ.

```python
CASE_COLOR = {"SH": FIG.BLUE, "CH": FIG.VIOLET, "SH + CH": FIG.VERMILLION}
CASE_LS = {"SH": "-", "CH": ":", "SH + CH": "--"}


def sci_tex(v, nd=2):
    """1.05\\times 10^{-4} for 1.05e-4 (inside $...$)."""
    e = int(np.floor(np.log10(abs(v))))
    return rf"{v / 10 ** e:.{nd}f}\times 10^{{{e}}}"


def lognormal_curve(v, bins, npts=400):
    """Log-normal fit of positive v, in counts per log-spaced bin; (x, y, median, factor)."""
    lv = np.log(np.asarray(v, float))
    mu, sd = lv.mean(), lv.std(ddof=1)
    dlog = np.log(bins[1] / bins[0])
    x = np.logspace(np.log10(bins[0]), np.log10(bins[-1]), npts)
    y = len(lv) * dlog / (sd * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((np.log(x) - mu) / sd) ** 2)
    return x, y, np.exp(mu), np.exp(sd)


def histogram_panel(series, xlabel, ylabel, name, width=0.49 * FIG.AIAA_TW):
    fig, ax = plt.subplots(figsize=(width, 2.3))
    allv = np.concatenate(list(series.values()))
    bins = np.logspace(np.log10(allv.min() * 0.8), np.log10(allv.max() * 1.2), 26)
    handles, labels = [], []
    for i, (k, v) in enumerate(series.items()):
        h = FIG.hist_step(ax, v, bins, CASE_COLOR[k], zorder=2 + i)
        x, y, med, fac = lognormal_curve(v, bins)
        (ln,) = ax.plot(x, y, color=FIG.shade(CASE_COLOR[k], 0.35), ls=CASE_LS[k],
                        lw=1.0, zorder=7)
        handles.append((h, ln))
        labels.append(rf"{k}: $\mu={sci_tex(med)}$, $\sigma=\times{fac:.2f}$")
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, handles, labels, ncol=1, fontsize=FIG.FS_NOTE, handlelength=2.4,
                     title="Histogram and Log-Normal Fit", title_fontsize=FIG.FS_NOTE)
    savefig(fig, name)


histogram_panel({"SH": np.exp(rng.normal(np.log(7e-2), 0.5, 500)),
                 "CH": np.exp(rng.normal(np.log(3e-4), 1.4, 500)),
                 "SH + CH": np.exp(rng.normal(np.log(3e-4), 1.4, 500))},
                "Position Error  [LU]", "Truth Interiors  (of 500)  [-]",
                "example_hist.pdf")
```

**One Monte-Carlo histogram against an analytic Gaussian:**

- The histogram is `hist_step` in BLUE.
- The Gaussian is VERMILLION at lw 1.1.
- The ±σ lines are dashed VERMILLION at lw 0.7.
- The y axis uses sci notation.
- The legend goes above, with the Monte Carlo handle first.

```python
def mc_vs_analytic(samples, mu, sigma, xlabel, name):
    fig, ax = plt.subplots(figsize=(0.55 * FIG.AIAA_TW, 2.35))
    bins = np.linspace(samples.min(), samples.max(), 40)
    h = FIG.hist_step(ax, samples, bins, FIG.BLUE, density=True)
    x = np.linspace(bins[0], bins[-1], 400)
    (g,) = ax.plot(x, np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)),
                   color=FIG.VERMILLION, lw=1.1, zorder=5)
    for s in (-1, 1):
        sl = ax.axvline(mu + s * sigma, color=FIG.VERMILLION, lw=0.7, ls="--", zorder=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability Density  [1/kg]")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, [h, g, sl], ["Monte Carlo", "Analytic Gaussian", r"$\pm1\sigma$"],
                     ncol=3, y=1.05, fontsize=FIG.FS_NOTE)
    savefig(fig, name)


mc_vs_analytic(rng.normal(30.0, 2.0, 2000), 30.0, 2.0, r"$\Delta M$  [kg]", "example_mc.pdf")
```

### 7.4 Scatter of many draws, with sites

- Draws use small markers with white edges.
- A highlighted set gets a data colour; context draws are GREY.
- Sites are black stars with white edges.
- An instrument or accent marker is WINE.
- The body outline is a `0.88` silhouette.

```python
def draws_panel(name):
    fig, ax = plt.subplots(figsize=(0.66 * FIG.AIAA_TW, 2.3))
    t = np.linspace(0, 2 * np.pi, 200)
    ax.fill(0.85 * np.cos(t), 0.3 * np.sin(t), color="0.88", ec="0.6", lw=0.5, zorder=0)
    other = np.r_[rng.normal([-0.45, 0], 0.08, (300, 2)), rng.normal([0.42, 0], 0.08, (300, 2))]
    tgt = rng.normal([0.0, 0.17], 0.05, (300, 2))
    ax.scatter(*other.T, s=6, c=FIG.GREY, ec="w", lw=0.25, zorder=2, label="Other Anomaly Draws")
    ax.scatter(*tgt.T, s=7, c=FIG.GREEN, ec="w", lw=0.25, zorder=3, label="Target Draws")
    ax.plot([-0.45, 0.0, 0.42], [0, 0.17, 0], "*", ms=8, mfc="k", mec="w", mew=0.5,
            ls="none", zorder=5, label="Nominal Sites")
    ax.plot(0.0, 0.29, "v", ms=6, color=FIG.WINE, mec="w", mew=0.4, ls="none", zorder=5,
            label="Instrument")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [LU]")
    ax.set_ylabel(r"$z$ [LU]")
    FIG.legend_above(ax, ncol=4, fontsize=FIG.FS_NOTE, handletextpad=0.3, y=1.02)
    savefig(fig, name)


draws_panel("example_draws.pdf")
```

### 7.5 Corner-style 2-D clouds, analytic ellipses, and zoom insets that never cover data

This is the central idiom. Each model's Monte-Carlo cloud is drawn as follows:

- Its **1σ, 2σ and 3σ highest-density regions** (2-D masses 0.393, 0.865 and 0.989) are filled in three tints of its colour.
- Thin contours in the full colour outline those regions.
- Its **analytic 2σ ellipse** is drawn over them in the darker shade, with the case's dash pattern.
- Models are drawn widest first, so the tight ones lie on top.

`FIG.hpd_density` histograms the cloud in whitened coordinates, so a sliver looks as smooth as a disc. It pads the grid before smoothing, so tails close in a round contour. With 1000 samples, use `bins` 26–30 and `smooth=1.6`.

**The zoom.**

- When the tightest model is at least 5× smaller than the widest, an inset re-draws the tight models at their own scale. It has no ticks; its true magnification (the ratio of scales) is written inside it.
- A dashed `0.45` rectangle in the parent marks the zoomed window.
- The inset must not cover any cloud. `zoom_frame` computes the drawn extent: every 3σ region, dilated by one cell so the contour itself is enclosed, plus every ellipse. It then widens the frame toward whichever corner needs the least widening (ties go to the lower right), until that corner is empty.
- The frame always contains every cloud whole, with or without a zoom, so nothing is clipped.
- Use `equal=True` for coordinate planes (square frame, equal aspect). Use `equal=False` when the two axes are different parameters (each axis scaled to its own span, any panel shape).

```python
from scipy.ndimage import binary_dilation

NSIG = 2.0  # the one analytic contour: 2σ outlines the BODY of a cloud (86 %)
ZOOM_HALF = 4.5  # zoom window half-width, in σ of the widest model it shows


def cov_ellipse(ax, mean, cov, color, nsig=NSIG, npts=240, **kw):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0.0, 2.0 * np.pi, npts)
    e = vecs @ (nsig * np.sqrt(np.maximum(vals, 0.0))[:, None] * np.array([np.cos(t), np.sin(t)]))
    return ax.plot(mean[0] + e[0], mean[1] + e[1], color=color, **kw)


def cloud_regions(ax, clouds, covs, order, lw=0.9, bins=30, smooth=1.6, zorder=2):
    """HPD regions of every case (widest first), then every analytic ellipse over them."""
    for i, k in enumerate(order):
        FIG.hpd_regions(ax, clouds[k], CASE_COLOR[k], zorder=zorder + 0.1 * i, lw=0.3,
                        bins=bins, smooth=smooth)
    for k in order:
        cov_ellipse(ax, clouds[k].mean(axis=0), covs[k], FIG.shade(CASE_COLOR[k], 0.35),
                    lw=lw, ls=CASE_LS[k], zorder=zorder + 4)


def cloud_key(cases, truth=True):
    h = [FIG.hpd_handle(CASE_COLOR[k])
         + (Line2D([], [], color=FIG.shade(CASE_COLOR[k], 0.35), lw=0.9, ls=CASE_LS[k]),)
         for k in cases]
    labels = list(cases)
    if truth:
        h.append(Line2D([], [], ls="none", marker="*", ms=7, mfc="w", mec="k", mew=0.6))
        labels.append("Truth")
    title = (rf"Monte Carlo 1$\sigma$, 2$\sigma$, 3$\sigma$ Regions and Analytic "
             rf"{NSIG:.0f}$\sigma$ Ellipse")
    return h, labels, title


CLOUD_LEGEND = dict(fontsize=FIG.FS_NOTE, title_fontsize=FIG.FS_NOTE, handlelength=3.6)


def drawn_extent(clouds, covs, cases, bins=30, smooth=1.6, extra=()):
    """Points bounding what cloud_regions draws (same bins/smooth!) plus `extra` points."""
    Q = [np.asarray(extra, float).reshape(-1, 2)]
    t = np.linspace(0.0, 2.0 * np.pi, 120)
    for k in cases:
        GX, GY, H, lev = FIG.hpd_density(clouds[k], bins=bins, smooth=smooth)
        m = binary_dilation(H >= lev[0])  # the 3σ contour runs between these cells
        Q.append(np.c_[GX[m], GY[m]])
        vals, vecs = np.linalg.eigh(covs[k])
        el = vecs @ (NSIG * np.sqrt(np.maximum(vals, 0.0))[:, None] * np.array([np.cos(t), np.sin(t)]))
        Q.append(clouds[k].mean(axis=0) + el.T)
    return np.vstack(Q)


def zoom_frame(Q, zoom, s=0.38, e=0.03, clear=0.03, pad=0.05, equal=True):
    """
    Limits holding every point of Q, and with `zoom` one corner left EMPTY for an inset of
    `s` (scalar or (sx, sy)) of the axes, `e` from the edges, `clear` of clearance.
    Returns (xlim, ylim, inset_rect in axes fraction or None).
    """
    lo, hi = Q.min(axis=0), Q.max(axis=0)
    c0 = 0.5 * (lo + hi)
    span = np.full(2, np.max(hi - lo)) if equal else np.maximum(hi - lo, 1e-300)
    U = (Q - c0) / span  # every point within ±0.5
    half = 0.5 * (1.0 + pad)
    sx, sy = (s, s) if np.isscalar(s) else s

    def lims(u0, L, a):
        return (c0[a] + span[a] * u0, c0[a] + span[a] * (u0 + L))

    if not zoom:
        return lims(-half, 2 * half, 0), lims(-half, 2 * half, 1), None
    fx, fy = sx + e + clear, sy + e + clear
    best = None
    for kx, ky in ((1, -1), (1, 1), (-1, -1), (-1, 1)):  # lower right first
        for d in np.linspace(0.0, 6.0 * half, 241):
            L = 2.0 * half + d
            x0 = -half - (d if kx < 0 else 0.0)
            y0 = -half - (d if ky < 0 else 0.0)
            ix = (x0 + (1.0 - fx) * L, x0 + L) if kx > 0 else (x0, x0 + fx * L)
            iy = (y0 + (1.0 - fy) * L, y0 + L) if ky > 0 else (y0, y0 + fy * L)
            if not np.any((U[:, 0] > ix[0]) & (U[:, 0] < ix[1])
                          & (U[:, 1] > iy[0]) & (U[:, 1] < iy[1])):
                break
        if best is None or d < best[0] - 1e-12:
            rect = [1.0 - sx - e if kx > 0 else e, 1.0 - sy - e if ky > 0 else e, sx, sy]
            best = (d, lims(x0, L, 0), lims(y0, L, 1), rect)
    return best[1], best[2], best[3]


def zoom_label(ax_in, mx, my=None):
    """True magnification inside the inset's top-left corner (per axis if anisotropic)."""
    if my is None or abs(mx / my - 1.0) < 0.1:
        txt = f"{mx:.0f}" + r"$\times$"
    else:
        txt = (r"$\leftrightarrow$" + f"{mx:.0f}" + r"$\times$  "
               + r"$\updownarrow$" + f"{my:.0f}" + r"$\times$")
    ax_in.text(0.05, 0.95, txt, transform=ax_in.transAxes, ha="left", va="top",
               fontsize=FIG.FS_SMALL, color=FIG.DARK, zorder=12)


def cloud_panel(ax, clouds, covs, truth=None, equal=True, bins=30):
    """One corner-style cell: frame, regions, ellipses, truth and (if > 5x) the zoom."""
    sig = {k: np.sqrt(np.max(np.diag(covs[k]))) for k in clouds}
    order = sorted(clouds, key=lambda k: -sig[k])  # widest first
    big, small = order[0], order[-1]
    zoom = sig[big] / sig[small] >= 5.0
    Q = drawn_extent(clouds, covs, order, bins=bins, extra=[] if truth is None else [truth])
    xl, yl, rect = zoom_frame(Q, zoom, equal=equal)
    cloud_regions(ax, clouds, covs, order, bins=bins)
    if truth is not None:
        ax.plot(*truth, "*", ms=7, mfc="w", mec="k", mew=0.5, zorder=9)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    if equal:
        ax.set_aspect("equal")
    ax.grid(True)
    if rect is None:
        return None
    near = [k for k in order if sig[k] <= 3.0 * sig[small]]  # the models the zoom shows
    cz = clouds[small].mean(axis=0)
    hx, hy = (ZOOM_HALF * max(np.sqrt(covs[k][a, a]) for k in near) for a in (0, 1))
    if equal:
        hx = hy = max(hx, hy)
    axin = ax.inset_axes(rect, facecolor="white")
    axin.set_zorder(10)
    cloud_regions(axin, clouds, covs, near, lw=0.7, bins=26)
    if truth is not None:
        axin.plot(*truth, "*", ms=5, mfc="w", mec="k", mew=0.45, zorder=9)
    axin.set_xlim(cz[0] - hx, cz[0] + hx)
    axin.set_ylim(cz[1] - hy, cz[1] + hy)
    if equal:
        axin.set_aspect("equal")
    axin.set_xticks([])
    axin.set_yticks([])
    for sp in axin.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("0.45")
        sp.set_linewidth(0.5)
    ax.add_patch(Rectangle((cz[0] - hx, cz[1] - hy), 2 * hx, 2 * hy, fill=False, ec="0.45",
                           ls="--", lw=0.5, zorder=9))
    zoom_label(axin, rect[2] * (xl[1] - xl[0]) / (2 * hx), rect[3] * (yl[1] - yl[0]) / (2 * hy))
    return axin


def fake_cloud(mean, sx, sy, rho, n=1000):
    C = np.array([[sx * sx, rho * sx * sy], [rho * sx * sy, sy * sy]])
    return rng.multivariate_normal(mean, C, n), C


truth = np.array([0.1, 0.2])
clouds, covs = {}, {}
for k, (sx, sy, rho) in {"SH": (0.08, 0.06, 0.3), "CH": (6e-4, 4e-4, 0.5),
                         "SH + CH": (5e-4, 3e-4, 0.4)}.items():
    clouds[k], covs[k] = fake_cloud(truth, sx, sy, rho)

# one panel, two different parameters on the axes (no equal aspect)
fig, ax = plt.subplots(figsize=(0.49 * FIG.AIAA_TW, 2.6))
cloud_panel(ax, clouds, covs, truth, equal=False)
ax.set_xlabel(r"$\beta$  Near-Surface  [-]")
ax.set_ylabel(r"$\beta$  Lobe  [-]")
h, l, title = cloud_key(list(CASE_COLOR))
FIG.legend_above(ax, h, l, ncol=len(l), title=title, y=1.07, **CLOUD_LEGEND)
savefig(fig, "example_cloud.pdf")
```

**A grid of corner cells** (rows = objects, columns = coordinate planes), as in the dissertation's 3 × 3 position figure:

- Use `layout="constrained"` and square cells with `equal=True`.
- Give the middle column's centred title as the row heading.
- Put one figure legend at `"outside upper center"`.
- Use `MaxNLocator(nbins=4)` ticks at `FS_SMALL`.

```python
W3 = 0.82 * FIG.AIAA_TW
fig, axs = plt.subplots(2, 3, figsize=(W3, W3 * 2 / 3 + 0.45), layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.04)
planes = ((0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z"))
for r, row_name in enumerate(("Near-Surface Anomaly", "Lobe Excess")):
    p3 = rng.normal(0, 0.3, 3)
    for c, (ia, ib, la, lb) in enumerate(planes):
        cl, cv = {}, {}
        for k, s0 in {"SH": 0.06, "CH": 0.06 / (40 if r == 0 else 3), "SH + CH": 0.06 / (50 if r == 0 else 4)}.items():
            cl[k], cv[k] = fake_cloud(p3[[ia, ib]], s0, 0.8 * s0, 0.3)
        ax = axs[r, c]
        cloud_panel(ax, cl, cv, p3[[ia, ib]], equal=True, bins=28)
        ax.set_xlabel(f"${la}$ [LU]", labelpad=1)
        ax.set_ylabel(f"${lb}$ [LU]", labelpad=1)
        for a_ in (ax.xaxis, ax.yaxis):
            a_.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        ax.tick_params(labelsize=FIG.FS_SMALL)
        if c == 1:
            ax.set_title(row_name, fontsize=FIG.FS_TEXT)
h, l, title = cloud_key(list(CASE_COLOR))
fig.legend(h, l, loc="outside upper center", ncol=len(l), title=title, frameon=False,
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)}, **CLOUD_LEGEND)
savefig(fig, "example_cloud_grid.pdf")
```

### 7.6 Grids of line panels (sweeps)

- `layout="constrained"`, with `sharex` and `sharey`.
- Titles at `loc="left"` and `FS_TEXT`.
- One `fig.supylabel`, x labels only on the bottom row, and unused cells hidden.
- One figure legend at `"outside upper center"`.
- A series that coincides with another is drawn hollow (rule 3.4).
- Flagged points are marked with a dark `x` and added to the key.

```python
def sweep_grid(L, curves, names, name, flag_thr=0.9):
    nrows = int(np.ceil(len(names) / 3))
    fig, axs = plt.subplots(nrows, 3, figsize=(FIG.AIAA_TW, 0.45 + 1.45 * nrows),
                            sharex=True, sharey=True, layout="constrained")
    axs = np.atleast_2d(axs)
    for j, (ax, nm) in enumerate(zip(axs.ravel(), names)):
        for rank, k in enumerate(CASE_COLOR):
            y = curves[k][j]
            if k == "CH":  # hollow: the filled SH + CH marker shows inside it
                ax.plot(L, y, "-", color=CASE_COLOR[k], marker="o", ms=6.0, mfc="none",
                        mec=CASE_COLOR[k], mew=0.9, lw=0.9, label=k, zorder=3 + rank)
            else:
                ax.plot(L, y, "-", marker="o", ms=3.6, lw=0.9, label=k, zorder=3 + rank,
                        **FIG.marker(CASE_COLOR[k]))
            fl = y >= flag_thr
            ax.plot(L[fl], y[fl], ls="none", marker="x", ms=4.5, color="0.15", mew=0.7,
                    zorder=10 + rank)
        ax.axhline(1.0, color="0.35", lw=0.6, zorder=1, label=r"Prior $R = 1$")
        ax.set_title(nm, fontsize=FIG.FS_TEXT, loc="left")
        ax.set_yscale("log")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    for ax in axs.ravel()[len(names):]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel(r"Maximum Degree $L$  [-]")
    fig.supylabel("Posterior / Prior  [-]", fontsize=FIG.FS_LABEL)
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="x", ms=4.5, color="0.15", mew=0.7))
    l.append(rf"Prior-Dominated ($R \geq {flag_thr:.2f}$)")
    fig.legend(h, l, loc="outside upper center", ncol=len(h), fontsize=FIG.FS_NOTE, frameon=False)
    savefig(fig, name)


L = np.arange(2, 13)
names = ["Near-Surface", "+x Lobe", "-x Lobe"]
curves = {k: [np.clip(f * np.exp(-0.2 * L) * (1 + j), 1e-3, 1.0) for j in range(3)]
          for k, f in {"SH": 3.0, "CH": 0.05, "SH + CH": 0.05}.items()}
sweep_grid(L, curves, names, "example_sweep.pdf")
```

### 7.7 Grouped bars with analytic markers

- Bars have white edges, lw 0.3, and no black outline.
- Groups are ordered by their median, largest first.
- The analytic value is a black `"_"` tick on each bar.
- x ticks have length 0 and labels at `FS_NOTE`.
- The legend goes above in one row.

```python
def grouped_bars(vals, pred, labels, ylabel, name):
    fig, ax = plt.subplots(figsize=(FIG.AIAA_TW, 2.15))
    n = len(labels)
    x = np.arange(n) * 1.25
    order = sorted(vals, key=lambda k: -float(np.median(vals[k])))
    w = 1.05 / len(order)
    offs = (np.arange(len(order)) - (len(order) - 1) / 2) * w
    for k, off in zip(order, offs):
        ax.bar(x + off, vals[k], w, color=CASE_COLOR[k], edgecolor="w", lw=0.3, label=k, zorder=2)
        ax.plot(x + off, pred[k], "_", ms=4.2, mew=1.0, color="k", ls="none", zorder=6)
    ax.plot([], [], "_", ms=4.2, mew=1.0, color="k", ls="none", label=r"Analytic 1$\sigma$")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", labelsize=FIG.FS_NOTE, length=0)
    ax.set_xlim(x[0] - 0.7, x[-1] + 0.7)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    FIG.legend_above(ax, ncol=6, fontsize=FIG.FS_NOTE, handlelength=1.2)
    savefig(fig, name)


labs = ["C0 (+x)", "C1 (-x)", "C2 (+y)", "C3 (-y)", "C4 (+z)", "C5 (-z)"]
v = {k: f * (1 + rng.random(6)) for k, f in {"SH": 1e-3, "CH": 2e-4, "SH + CH": 1e-4}.items()}
grouped_bars(v, {k: 1.1 * a for k, a in v.items()}, labs, r"Mass-Fraction 1$\sigma$  [-]",
             "example_bars.pdf")
```

### 7.8 Correlation heatmap

- `RdBu_r` with limits −1 to 1.
- The number is printed in every off-diagonal cell, without the leading zero (`+.76`). It is white on dark cells (|r| > 0.55).
- Cells are separated by white minor-grid lines.
- No spines, and tick length 0.
- x labels are rotated 45° with `ha="right"` and `rotation_mode="anchor"`.
- A slim colour bar.

```python
def corr_heatmap(M, names, xlabel, name):
    fig, ax = plt.subplots(figsize=(0.32 * FIG.AIAA_TW, 2.0))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    for a in range(len(names)):
        for b in range(len(names)):
            if a != b:
                ax.text(b, a, f"{M[a, b]:+.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=FIG.FS_SMALL - 1, color="w" if abs(M[a, b]) > 0.55 else "0.15")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=FIG.FS_SMALL - 0.5, rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.set_yticklabels(names, fontsize=FIG.FS_SMALL - 0.5)
    ax.tick_params(length=0, pad=1.5)
    ax.set_xticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(names) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="w", lw=0.6)
    ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(xlabel, fontsize=FIG.FS_TEXT, labelpad=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, aspect=25)
    cb.set_label("Posterior Correlation  [-]", fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL - 0.5)
    cb.outline.set_linewidth(0.4)
    savefig(fig, name)


A = rng.normal(size=(6, 6))
C = A @ A.T
d = np.sqrt(np.diag(C))
corr_heatmap(C / np.outer(d, d), ["NS", "+x", "-x", "+y", "-y", "+z"], "SH + CH", "example_corr.pdf")
```

### 7.9 Field maps

- `pcolormesh` with `rasterized=True`.
  - Use `LogNorm` for quantities that span decades.
  - Use `RdBu_r` with symmetric limits for signed fields.
- Labelled contour lines at chosen levels, in thin dark grey.
- The body silhouette (`0.88` fill, `0.6` edge) behind the field.
- Sites drawn as white-edged markers (ms 5), and rings (`mfc="none"`, ms 9.5, mew 1.0) around the important ones.
- A faint graticule over the map: `grid(color="0.25", lw=0.3, alpha=0.35)`.
- A thin colour bar.
- The legend above, at most 4 columns.
- A row of maps shares one colour bar: `fig.colorbar(m, ax=axes, pad=0.015, fraction=0.02, shrink=0.9)`.

```python
def field_row(fields, titles, cbar_label, name, levels=(1e-3, 1e-2)):
    fig, axes = plt.subplots(1, len(fields), figsize=(FIG.AIAA_TW, 1.62), sharex=True, sharey=True)
    x = np.linspace(-0.9, 0.9, 120)
    z = np.linspace(-0.4, 0.4, 60)
    X, Z = np.meshgrid(x, z)
    inside = (X / 0.85) ** 2 + (Z / 0.35) ** 2 <= 1
    norm = mpl.colors.LogNorm(vmin=min(f[inside].min() for f in fields),
                              vmax=max(f[inside].max() for f in fields))
    for ax, F, t in zip(axes, fields, titles):
        m = ax.pcolormesh(X, Z, np.where(inside, F, np.nan), norm=norm, cmap="viridis",
                          shading="auto", rasterized=True, zorder=1)
        cs = ax.contour(X, Z, np.where(inside, F, np.nan), levels=list(levels), colors="0.2",
                        linewidths=0.5, zorder=2)
        ax.clabel(cs, fontsize=FIG.FS_SMALL - 0.5, fmt=lambda v: f"{v:.0e}")
        ax.plot(0.0, 0.2, "o", ms=5, zorder=5, **FIG.marker(FIG.VERMILLION))
        ax.plot(0.0, 0.2, "o", ms=9.5, mfc="none", mec=FIG.VERMILLION, mew=1.0, zorder=5)
        ax.plot(0.0, 0.36, "v", ms=5, color=FIG.WINE, mec="w", mew=0.4, zorder=5)
        ax.set_title(t, fontsize=FIG.FS_TEXT)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x$ [LU]")
    axes[0].set_ylabel(r"$z$ [LU]")
    cb = fig.colorbar(m, ax=axes, pad=0.015, fraction=0.02, shrink=0.9)
    cb.set_label(cbar_label, fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.outline.set_linewidth(0.4)
    savefig(fig, name)


Xg, Zg = np.meshgrid(np.linspace(-0.9, 0.9, 120), np.linspace(-0.4, 0.4, 60))
r2 = Xg ** 2 + (Zg - 0.4) ** 2
field_row([1e-3 + 0 * r2, 1e-4 + 1e-2 * r2, 1e-4 + 5e-3 * r2], ["SH", "CH", "SH + CH"],
          r"Mass-Fraction 1$\sigma$  [-]", "example_maps.pdf")
```

### 7.10 3-D scenes

The look:

- an orthographic camera at `FIG.VIEW = (30, -60)`;
- the shape model as a **Lambert-shaded stone mesh** (`FIG.stone_mesh`): front faces only, light from above-left of the camera, base colour `FIG.MESH_BASE`, rasterised;
- transparent panes, a faint grid and 6 pt ticks (`FIG.style_3d`);
- true proportions (`set_axes_true_shape`);
- the crop fitted to the printed width (`FIG.fit_3d`).

Rules:

- `FIG.new_3d` sets `computed_zorder=False`, so **zorder decides what is in front, not depth**. Draw in this order:
  1. objects behind the body;
  2. objects inside the body;
  3. the mesh (translucent, `alpha≈0.55`, when things inside must show through);
  4. objects in front of the body;
  5. labels.
- Point-like 3-D objects are **lit spheres drawn in data units** (`glossy_sphere`), not `scatter`. Scatter markers keep their size at every depth and flatten the scene.
- Labels are `ax.text(..., bbox=FIG.BOX)`.
- The legend is a figure legend anchored above the drawn box by `attach`.
- `fit_3d` measures what is drawn: panes, axis lines, tick and axis labels, plus the decorations you pass, including 3-D texts. It rescales the canvas until the crop is `width` wide.
- Start from an oversized canvas (1.6 W × 1.2 W).
- If labels are moved after a first fit, fit again.

```python
import matplotlib.colors as mcolors
from scipy.spatial import ConvexHull


def glossy_sphere(ax, c, r, color, view=FIG.VIEW, n=(40, 20), zorder=2):
    """A Phong-lit ball in data units (shrinks with distance, occluded correctly)."""
    th, ph = np.linspace(0, 2 * np.pi, n[0]), np.linspace(0, np.pi, n[1])
    TH, PH = np.meshgrid(th, ph)
    N = np.stack([np.sin(PH) * np.cos(TH), np.sin(PH) * np.sin(TH), np.cos(PH)], axis=-1)
    Ld = FIG.view_dir(view[0] + 30.0, view[1] + 35.0)
    Vd = FIG.view_dir(*view)
    Hd = (Ld + Vd) / np.linalg.norm(Ld + Vd)
    dif = np.clip(N @ Ld, 0, None)
    spe = np.clip(N @ Hd, 0, None) ** 32
    rgb = np.clip((0.30 + 0.70 * dif)[..., None] * np.asarray(mcolors.to_rgb(color))
                  + 0.85 * spe[..., None], 0, 1)
    fc = np.concatenate([rgb, np.ones(rgb.shape[:-1] + (1,))], axis=-1)
    return ax.plot_surface(c[0] + r * N[..., 0], c[1] + r * N[..., 1], c[2] + r * N[..., 2],
                           facecolors=fc, rstride=1, cstride=1, linewidth=0,
                           antialiased=False, shade=False, zorder=zorder)


def set_axes_true_shape(ax, pts, pad=0.04):
    """Box aspect = data extents, so an elongated body is not stretched round."""
    lo, hi = pts.min(0), pts.max(0)
    span = np.maximum(hi - lo, 1e-9)
    lo, hi = lo - pad * span, hi + pad * span
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)


def ellipsoid_mesh(a, b, c, n=900):
    """A closed triangle mesh (V, F) with outward winding, for the example."""
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    V = np.c_[a * np.cos(th) * np.sin(phi), b * np.sin(th) * np.sin(phi), c * np.cos(phi)]
    hull = ConvexHull(V)
    F = hull.simplices.copy()
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", nrm, hull.equations[:, :3]) < 0
    F[flip] = F[flip][:, ::-1]
    return V, F


def scene(V, F, balls, name, width=0.62 * FIG.AIAA_TW):
    fig = plt.figure(figsize=(1.6 * width, 1.2 * width))
    ax = FIG.new_3d(fig)
    for q, rad, col in balls:  # inside the body: before the translucent skin
        glossy_sphere(ax, q, rad, col, zorder=2)
    ax.add_collection3d(FIG.stone_mesh(V, F, alpha=0.55, zorder=3))
    labels = [ax.text(*(q + [0, 0, 1.6 * rad]), f"Anomaly {i}", fontsize=FIG.FS_NOTE,
                      ha="center", bbox=FIG.BOX, zorder=10)
              for i, (q, rad, _) in enumerate(balls)]
    set_axes_true_shape(ax, V)
    FIG.style_3d(ax)
    mk = lambda col: Line2D([], [], ls="none", marker="o", ms=5, **FIG.marker(col))
    leg = fig.legend([mk(FIG.VERMILLION), mk(FIG.GREEN)],
                     [r"Anomaly $\beta>0$", r"Anomaly $\beta<0$"], loc="lower center", ncol=2,
                     fontsize=FIG.FS_NOTE, borderaxespad=0.0, handlelength=1.6)

    def attach(bb):  # centred just above the drawn box (figure fraction)
        W, H = fig.get_size_inches()
        leg.set_bbox_to_anchor(((bb.x0 + 0.5 * bb.width) / W, (bb.y1 + 0.03) / H),
                               transform=fig.transFigure)

    crop = FIG.fit_3d(fig, ax, width, attach, decorations=[leg] + labels)
    FIG.save(fig, f"{OUT}/{name}", bbox_inches=crop)
    plt.close(fig)


V, F = ellipsoid_mesh(0.8, 0.36, 0.29)
scene(V, F, [(np.array([0.0, 0.0, 0.15]), 0.05, FIG.VERMILLION),
             (np.array([0.45, 0.0, 0.0]), 0.07, FIG.GREEN)], "example_scene.pdf")
```

For a **wire cylinder** (an instrument footprint), draw:

- the two end circles at lw 0.8–0.9 in WINE;
- 6–8 generatrices at lw 0.45;
- the parts behind the body (centre · view direction < 0) before the mesh, and the rest after it.

### 7.11 Terrain surfaces (DEM patches) with hillshade

The surface is coloured by the field, modulated by a hillshade so that the relief reads, and rasterised. The colour bar sits in its own axes, placed by `attach` next to the drawn box.

```python
from matplotlib.colors import LightSource


def terrain(Xs, Ys, Zs, field, name, width=0.62 * FIG.AIAA_TW, label=r"$\Delta h$  [m]"):
    fig = plt.figure(figsize=(1.6 * width, 1.2 * width))
    ax = FIG.new_3d(fig, view=(28.0, -60.0))
    norm = mpl.colors.TwoSlopeNorm(0.0, field.min(), field.max())
    cmap = plt.get_cmap("RdBu_r")
    step = Xs[0, 1] - Xs[0, 0]
    hs = LightSource(315, 40).hillshade(Zs, vert_exag=2, dx=step, dy=step)
    fc = cmap(norm(field))
    fc[..., :3] *= (0.55 + 0.45 * hs)[..., None]
    surf = ax.plot_surface(Xs, Ys, Zs, facecolors=fc, rstride=1, cstride=1, linewidth=0,
                           antialiased=False, shade=False, zorder=1)
    surf.set_rasterized(True)
    set_axes_true_shape(ax, np.c_[Xs.ravel(), Ys.ravel(), Zs.ravel()])
    FIG.style_3d(ax, labels=("$x$ [m]", "$y$ [m]", "$z$ [m]"))
    cax = fig.add_axes([0, 0, 0.02, 0.3])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
    cb.set_label(label, fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL)
    cb.outline.set_linewidth(0.4)

    def attach(bb):  # colour bar to the right of the drawn box, 60 % of its height
        W, H = fig.get_size_inches()
        cax.set_position([(bb.x1 + 0.08) / W, (bb.y0 + 0.2 * bb.height) / H,
                          0.08 / W, 0.6 * bb.height / H])

    crop = FIG.fit_3d(fig, ax, width, attach, decorations=[cax])
    FIG.save(fig, f"{OUT}/{name}", bbox_inches=crop)
    plt.close(fig)


xs = np.linspace(-5, 5, 60)
Xs, Ys = np.meshgrid(xs, xs)
Zs = 0.6 * np.sin(Xs) * np.cos(0.7 * Ys) + 0.1 * Xs
terrain(Xs, Ys, Zs, Zs - Zs.mean(), "example_terrain.pdf")
```

### 7.12 Numbers on a panel

If a panel must carry numbers that do not belong in the legend, put them in a white box in an empty corner:

```py
ax.text(0.03, 0.95, r"$\sigma = 86.7$ kg", transform=ax.transAxes, va="top", ha="left",
        fontsize=FIG.FS_SMALL, bbox=FIG.BOX)
```

---

## 8. Saving and file hygiene

- Always save through **one** helper: `fit_width`, then `FIG.save`.
  - `FIG.save` renders to memory and writes the file atomically, retrying (as `path.part`, then a rename). This makes it safe on OneDrive and Dropbox folders, where streaming writes time out.
- PDFs:
  - fonts are embedded as TrueType (fonttype 42);
  - `savefig.dpi=600` applies to rasterised artists only.
- **If other scripts already import your save helper**, make any new behaviour, such as width fitting, opt-in (`fit=False` by default). Also keep the module's existing size constants with their old values, and add new constants beside them. Section 11 explains why.
- Keep file names unchanged when restyling, so the LaTeX documents pick up the new figures without edits.
- `plt.close(fig)` after every save. Long scripts otherwise exhaust memory.

---

## 9. Restyling an existing repository: capture once, replay many times

Most research scripts compute for minutes to hours and only then plot. Never re-run that just to see a font change. Instead:

1. Run the script's `__main__` block **once**, with its plot functions replaced by recorders that pickle their arguments.
2. Replay the recorded calls into a scratch directory after every style edit (seconds).

```py
# capture.py  <module> <out.pkl> <plot_func> [<plot_func> ...]
import ast, importlib, os, pickle, sys, time
import matplotlib; matplotlib.use("Agg")
mod_name, out, funcs = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, os.getcwd())
M = importlib.import_module(mod_name)
calls = []

def _clean(o, path="root"):  # drop what cannot be pickled, and say so
    try:
        pickle.dumps(o); return o
    except Exception as e:
        if isinstance(o, dict):
            return {k: _clean(v, f"{path}[{k!r}]") for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return type(o)(_clean(v, f"{path}[{i}]") for i, v in enumerate(o))
        print(f"[capture] dropped {path}: {type(o).__name__} ({e})")
        return None

def make_stub(name):
    def stub(*a, **k):
        calls.append((name, _clean(a, name), _clean(k, name)))
        with open(out, "wb") as f:  # rewritten after every call: survives a crash
            pickle.dump(calls, f, protocol=pickle.HIGHEST_PROTOCOL)
        return None  # adapt if the caller uses a return value
    return stub

for fn in funcs:
    setattr(M, fn, make_stub(fn))
tree = ast.parse(open(M.__file__).read())
main = [n for n in tree.body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)][0]
t0 = time.time()
exec(compile(ast.Module(body=main.body, type_ignores=[]), M.__file__, "exec"), M.__dict__)
print(f"[capture] {len(calls)} calls in {time.time() - t0:.0f} s")
```

```py
# replay.py  <module> <calls.pkl> <outdir> [<plot_func> ...]
import importlib, os, pickle, sys, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
mod_name, pkl, out = sys.argv[1:4]
only = set(sys.argv[4:])
sys.path.insert(0, os.getcwd())
M = importlib.import_module(mod_name)  # imports the EDITED plot code
os.makedirs(out, exist_ok=True)
for name, a, k in pickle.load(open(pkl, "rb")):
    if only and name not in only:
        continue
    k = dict(k)
    if "outdir" in k:
        k["outdir"] = out  # redirect output; adapt to how the function takes its path
    t0 = time.time()
    getattr(M, name)(*a, **k)
    plt.close("all")
    print(f"{name}: {time.time() - t0:.1f} s")
```

Notes:

- Run both scripts from the repository root, with the interpreter the repository uses.
- The plot functions must take their data as arguments. If one reads module globals that the computation sets, record those too, or pass them in.
- Pickles of large results can be hundreds of MB. Keep them in a scratch directory, never in the repository.
- When the style is final, copy only the PDFs that the documents include into the document's figure folder, and leave the others alone.

---

## 10. Verification

1. **Look at every figure.** Render the PDFs to PNG at 150–200 dpi (`pdftoppm -r 170 -png f.pdf out`). Look at each one at that size; a thumbnail hides overlaps.
2. **Contact sheets.** Paste the PNGs onto sheets with PIL, at their relative printed sizes and with the file name above each. Then all figures of one document can be judged together for consistency.
3. **Check every width:** `pdfinfo f.pdf | grep "Page size"` must give `W * 72` pt (±0.5 %).
4. **Check the numbers.** Legends and boxes must show the same numbers as before the restyle. A style change that moves a number is a bug.
5. **Compile the document** and look at the pages:
   - no figure runs into the page number or the caption;
   - no float is pushed to the end of the document;
   - captions still describe what is drawn (left/right versus top/bottom, inset, colours).
6. **Static check:** `python -m pyflakes <files>` reports no new warnings.

---

## 11. Pitfalls (each one happened)

- **The crop is not the canvas.** A tight crop is 1–15 % narrower than the canvas, so LaTeX scales the figure up and the 7 pt text turns into 7.7 pt. Always use `fit_width`.
- **Agg and PDF text metrics differ by about 1 %.** A width measured with Agg alone is off by 1–2 % in the PDF. `fit_width` finishes with PDF-measured iterations.
- **3-D texts have no position until they are drawn.** `Text3D.get_window_extent` uses unprojected data coordinates, so a crop built from it collapses the scene. `FIG._text3d_extent` projects the text first; `fit_3d` uses it.
- **`bbox_inches="tight"` on 3-D axes** keeps the whole empty axes box and can drop axis labels. Use `fit_3d`.
- **A legend anchored to the axes drifts** when a custom crop is used. Anchor it with `transform=fig.transFigure` and position it in `attach`.
- **3-D draw order.** Use `computed_zorder=False` plus an explicit order (Section 7.10). Matplotlib's depth sort fails for objects inside a translucent mesh.
- **A shared save helper is a shared API.** Other scripts called the restyled module's `_savefig`, `FS` and `FS_SQ`. Changing their behaviour silently resized other figures. New behaviour is opt-in, and old constants keep their values.
- **Default arguments are evaluated at definition time.** `def f(width=W_GEOM)` fails if `W_GEOM` is defined later in the file. Use `width=None`, and resolve it inside the function.
- **A ragged HPD contour from few samples:** use `bins` 26–30 and `smooth` 1.6 for 1000 draws.
- **A density cut flat at the edge of its grid:** `hpd_density` pads the histogram before smoothing. Keep that.
- **An inset or its title covering data:** use `zoom_frame`. Never use a fixed `inset_axes([0.6, 0.04, …])`, and never put a boxed title above the inset.
- **Inset tick labels spill onto the parent's data.** Remove the ticks and write the true magnification inside the inset. The true magnification is the ratio of scales: `inset fraction × parent range / inset range`, not the bare ratio of the ranges.
- **The frame was set from σ instead of from what is drawn.** Non-Gaussian clouds then poke out of a 3.9 σ frame and are clipped. Frame from the drawn 3σ regions, dilated by one cell.
- **Heatmap labels overlap.** Rotate them 45° with `rotation_mode="anchor"`, rather than wrapping them over two lines.
- **A long x label on a narrow panel** is clipped by the crop. Split it over two lines.
- **A figure too tall for the page** pushes onto the page number. Narrow the canvas and lower the include fraction by the same amount (for example 0.90 → 0.82).
- **Six-panel grids at half width are unreadable.** Stack them at full width (`\\[4pt]`) and change the caption from "Left/Right" to "Top/Bottom".
- **The LaTeX Workshop extension in VS Code** rebuilds the PDF when a figure changes, and its auto-clean deletes build files (`.fls`, `.fdb_latexmk`, `.blg`). If these are tracked in git, restore them with `git checkout -- <files>` after a figure update.
- **OneDrive or Dropbox folders** time out on streamed writes, which leaves corrupt PDFs. Use `FIG.save`, which writes once and atomically.

---

## 12. Final checklist

For each figure:

- [ ] `import figstyle as FIG`; no local rcParams changes, no `plt.style`.
- [ ] Canvas width = include fraction × `\textwidth`. `pdfinfo` agrees within 0.5 %.
- [ ] Text at 6–8 pt; Title Case labels with `[unit]`.
- [ ] Colours from the project's fixed `CASE_COLOR`; uncertainty in grey; accents in WINE.
- [ ] Legend above (axes or grid), frameless; composite keys as tuples with a legend title.
- [ ] Histograms: translucent fill plus outline; fits in a darker shade with dash patterns.
- [ ] Markers have white edges; the truth is a white star with a black edge.
- [ ] 2-D clouds: HPD 1σ/2σ/3σ tints plus the analytic ellipse; nothing clipped.
- [ ] Insets in an empty corner, without ticks, with the true magnification inside; a dashed window in the parent.
- [ ] Grid on the value axis only, `0.9`, drawn below the data. No top or right spines.
- [ ] Dense content rasterised; everything else vector.
- [ ] 3-D: orthographic, stone mesh, explicit draw order, `fit_3d` crop, legend anchored to the figure.
- [ ] Same numbers as before the restyle; same file name.
- [ ] The document compiles; the page and caption are checked.

---

## Appendix A: `figstyle.py` (complete; copy verbatim to the repository root)

```py
"""
Shared figure style of every script in this repository.

The same journal style as the MCMC repository (MCMCPlots.STYLE): Computer Modern text,
figures drawn at their printed size (single column COL_W, full text width TXT_W) with
7-8 pt text, Okabe-Ito colours, faint solid grids, inward ticks, no top/right spines,
frameless legends and vector PDFs.

    import figstyle as FIG          # applies the style on import
    fig, ax = plt.subplots(figsize=(FIG.COL_W, 2.6))
    ax.plot(x, y, color=FIG.BLUE)
    FIG.save(fig, "Images/name.pdf")

Text is set in Computer Modern without a LaTeX compile per label: plain text in CMU Serif
(Computer Modern Unicode, shipped with TeX Live, so unicode labels such as sigma or mu
render too), maths and tick labels in mathtext's Computer Modern. Glyphs CMU lacks fall
back to DejaVu. FIGSTYLE_TEX=1 in the environment switches to a real LaTeX engine, as
MCMCPlots does; labels must then be valid LaTeX (no bare unicode, percent as $\\%$).

Importing this module only touches matplotlib.rcParams (never pyplot), so a script can
still pick its backend after the import.
"""

import glob
import io
import logging
import os
import shutil
import time
import warnings

import matplotlib as mpl
import matplotlib.colors as mcolors
import numpy as np

# ============================================================
# PRINTED SIZES
# ============================================================
COL_W = 3.5  # single-column width [in]
TXT_W = 7.16  # full text width (double column) [in]
MAX_H = 9.0  # tallest figure that fits a journal page with its caption [in]

# ============================================================
# COLOURS (Okabe-Ito, colour-blind safe; same assignments as MCMCPlots)
# ============================================================
BLUE = "#0072B2"  # first series / estimate / SH baseline
VERMILLION = "#D55E00"  # second series / batch estimate / "with cylinder"
GREEN = "#009E73"  # third series / truth draws / spacecraft
ORANGE = "#E69F00"  # fourth series / occulted or rejected epochs
PURPLE = "#CC79A7"  # reddish purple: prior / reference curves
SKY = "#56B4E9"  # sky blue: light companion of BLUE
YELLOW = "#F0E442"  # only on dark backgrounds
VIOLET = "#5D3A9B"  # deep violet: a fifth series that must not read as PURPLE
WINE = "#882255"  # structural accent (outlines, sites), kept off the data colours
OLIVE = "#999933"  # Paul Tol olive: a sixth series where ORANGE would clash with VERMILLION
GREY = "0.62"  # Monte Carlo clouds, secondary curves
DARK = "0.2"  # annotation text
SPAN = "0.93"  # background spans and bands
TRUTH = "k"

# Property cycle: the MCMCPlots group order (Okabe-Ito minus yellow, then near-black)
CYCLE = (BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY, DARK)

# Colour maps: one sequential, one diverging, one for images
CMAP_SEQ = "viridis"
CMAP_DIV = "RdBu_r"
CMAP_IMG = "gray"

# ============================================================
# TEXT SIZES [pt]
# ============================================================
FS_LABEL = 8  # axis labels, titles (= rcParams)
FS_TEXT = 7  # legends, tick labels, corner boxes (= rcParams)
FS_NOTE = 6.5  # annotations, small legends
FS_SMALL = 6  # inset tick labels, dense annotations

# Number box in a panel corner
BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="0.8", lw=0.5)


def _ensure_tex_on_path():
    """True if latex + dvipng are reachable (GUI-launched processes miss the login PATH)."""
    if shutil.which("latex") and shutil.which("dvipng"):
        return True
    import glob

    extra = ["/Library/TeX/texbin", "/opt/homebrew/bin", "/usr/local/bin", "/usr/texbin"]
    extra += sorted(glob.glob("/usr/local/texlive/*/bin/*"), reverse=True)
    path = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join(path + [d for d in extra if os.path.isdir(d)])
    return bool(shutil.which("latex") and shutil.which("dvipng"))


def _otf_to_ttf(src, dst):
    """
    Rewrite a CFF-flavoured OpenType font with TrueType outlines (fontTools cu2qu).

    matplotlib embeds a CFF font in a PDF under a TrueType font descriptor, which strict
    readers flag as broken; with quadratic outlines it is a regular CID TrueType font.
    """
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    f = TTFont(src)
    gs, order = f.getGlyphSet(), f.getGlyphOrder()
    hmtx = f["hmtx"]
    # matplotlib has no mark positioning: a combining accent (c\u0303 = c-tilde) must
    # have zero advance and sit to the left of the pen to land on its base letter. Some
    # CMU marks (tilde, macron, ...) are spacing glyphs; move them back by their advance.
    marks = {g for cp, g in f.getBestCmap().items()
             if (0x0300 <= cp <= 0x036F or 0x20D0 <= cp <= 0x20FF) and hmtx[g][0] > 0}
    glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, {}
    for name in order:
        pen = TTGlyphPen(gs)
        try:
            out = Cu2QuPen(pen, 1.0, reverse_direction=True)
            if name in marks:
                adv, lsb = hmtx[name]
                out = TransformPen(out, (1, 0, 0, 1, -adv, 0))
                hmtx[name] = (0, lsb - adv)
            gs[name].draw(out)
            glyf.glyphs[name] = pen.glyph()
        except Exception:
            glyf.glyphs[name] = TTGlyphPen(None).glyph()
    f["loca"], f["glyf"] = newTable("loca"), glyf
    for tag in ("CFF ", "VORG"):
        if tag in f:
            del f[tag]
    maxp = f["maxp"]
    maxp.tableVersion = 0x00010000
    for a in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
              "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
        setattr(maxp, a, 0)
    maxp.maxZones = 1
    f["head"].glyphDataFormat = 0
    # LaTeX's bold is bold *extended* (bx); flag it normal width so matplotlib picks it
    # for fontweight="bold" instead of falling back to the regular face
    f["OS/2"].usWidthClass = 5
    for rec in f["name"].names:
        if rec.nameID in (2, 3, 4, 17):
            txt = rec.toUnicode()
            for word in ("Extended", "Extend", "Expanded"):
                txt = txt.replace(word, "")
            rec.string = " ".join(txt.split())
    post = f["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, None
    f.sfntVersion = "\x00\x01\x00\x00"
    tmp = dst + ".part"
    f.save(tmp)
    os.replace(tmp, dst)


def _register_cmu():
    """
    Register Computer Modern Unicode (CMU Serif) with matplotlib; True if found.

    cmr10, matplotlib's own Computer Modern, is TeX-encoded: as a text font it turns
    '<', '|', '{', '_', quotes and every non-ASCII character into wrong glyphs. CMU is
    the same design with a unicode encoding; its OpenType files ship with TeX Live and
    are converted once to TrueType in ~/.cache/figstyle.
    """
    from matplotlib import font_manager

    logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet subsetting chatter
    cache = os.path.join(os.path.expanduser("~"), ".cache", "figstyle", "v2")  # v2: zero-width marks
    roots = sorted(glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/public/cm-unicode"))
    roots = roots[::-1] + [os.path.expanduser("~/Library/Fonts"), "/Library/Fonts", "/usr/share/fonts"]
    faces = ("cmunrm", "cmunbx", "cmunti", "cmunbi")  # regular, bold (= LaTeX bx), italic
    found = False
    for face in faces:
        dst = os.path.join(cache, face + ".ttf")
        if not os.path.exists(dst):
            src = next((f for r in roots for f in glob.glob(os.path.join(r, "**", face + ".otf"), recursive=True)), None)
            if src is None:
                continue
            try:
                os.makedirs(cache, exist_ok=True)
                _otf_to_ttf(src, dst)
            except Exception as err:  # keep going without CMU rather than fail a run
                warnings.warn(f"figstyle: could not convert {src}: {err}")
                continue
        font_manager.fontManager.addfont(dst)
        found = True
    return found


USE_TEX = os.environ.get("FIGSTYLE_TEX", "") == "1" and _ensure_tex_on_path()
HAVE_CMU = _register_cmu()
TEXT_FONTS = (["CMU Serif"] if HAVE_CMU else []) + ["DejaVu Serif", "DejaVu Sans"]

STYLE = {
    "text.usetex": USE_TEX,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{mathrsfs}",
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.family": "serif" if USE_TEX else TEXT_FONTS,
    "font.serif": ["Computer Modern Roman"] + TEXT_FONTS,
    "font.size": FS_LABEL,
    "axes.labelsize": FS_LABEL,
    "axes.titlesize": FS_LABEL,
    "figure.titlesize": FS_LABEL,
    "figure.labelsize": FS_LABEL,
    "legend.fontsize": FS_TEXT,
    "legend.title_fontsize": FS_TEXT,
    "xtick.labelsize": FS_TEXT,
    "ytick.labelsize": FS_TEXT,
    "axes.titleweight": "normal",
    "axes.linewidth": 0.6,
    "axes.edgecolor": "0.15",
    "axes.labelcolor": "0.1",
    "axes.titlepad": 4.0,
    "axes.labelpad": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    # Grids only where a script asks for them (ax.grid(True)): MCMCPlots turns them on
    # globally, but here many panels are maps and images (zorder 0), which a global grid
    # would draw over.
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.prop_cycle": mpl.cycler(color=list(CYCLE)),
    "grid.color": "0.9",
    "grid.linestyle": "-",
    "grid.linewidth": 0.4,
    "grid.alpha": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.color": "0.15",
    "ytick.color": "0.15",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 4.0,
    "lines.markeredgewidth": 0.5,
    "patch.linewidth": 0.6,
    "hatch.linewidth": 0.5,
    "errorbar.capsize": 0.0,
    "legend.frameon": False,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "0.8",
    "legend.fancybox": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.3,
    "image.cmap": CMAP_SEQ,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply():
    """Set the shared rcParams (done once on import; call again after a style reset)."""
    mpl.rcParams.update(STYLE)


def _patch_type1_subset():
    r"""
    Keep encoding slot 0 of the usetex Type-1 fonts embedded in PDFs (matplotlib 3.11).

    matplotlib 3.11 subsets the TeX Type-1 fonts it embeds and overwrites encoding slot 0
    with .notdef, so the minus sign (cmsy slot 0) and \Gamma vanish from usetex PDFs. A
    font that really uses slot 0 is embedded whole. No-op on older matplotlib.
    """
    try:
        from matplotlib._type1font import Type1Font
    except ImportError:
        return
    orig = getattr(Type1Font, "subset", None)
    if orig is None or getattr(orig, "_jf_keeps_slot0", False):
        return

    def subset(self, characters, name_prefix):
        characters = frozenset(characters)
        if 0 in characters and self.prop["Encoding"].get(0, ".notdef") != ".notdef":
            return self
        return orig(self, characters, name_prefix)

    subset._jf_keeps_slot0 = True
    Type1Font.subset = subset


_patch_type1_subset()
apply()


# ============================================================
# HELPERS
# ============================================================
def size(w, h=None, wide=8.0):
    """
    Printed size of a figure designed at (w, h) inches, same aspect ratio.

    Canvases `wide` in or wider become full text width (TXT_W), narrower ones single-column
    width (COL_W); the height follows the aspect ratio and is capped at MAX_H. A canvas
    already at TXT_W or COL_W keeps its width.
    """
    if h is None:
        w, h = w
    if abs(w - TXT_W) < 0.011 or abs(w - COL_W) < 0.011:
        W = w
    else:
        W = TXT_W if w >= wide else COL_W
    H = h * W / w
    if H > MAX_H:
        W, H = W * MAX_H / H, MAX_H
    return (round(W, 2), round(H, 2))


def tint(color, a):
    """Opaque mix of `color` (weight a) with white: a light fill that stays vector."""
    c = np.asarray(mcolors.to_rgb(color))
    return tuple(1.0 - a * (1.0 - c))


def _write_bytes(path, data, retries=6, wait=1.0):
    """Atomic write (path.part, then rename) with retries: OneDrive can time out."""
    path = os.fspath(path)
    tmp = path + ".part"
    for attempt in range(retries):
        try:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
            return True
        except OSError as err:
            if attempt == retries - 1:
                warnings.warn(f"could not save {path}: {err}")
                return False
            time.sleep(wait * 2**attempt)
    return False


def save(fig, path, **kw):
    """
    fig.savefig(path, **kw) rendered in memory and written in one call (OneDrive-safe).

    The format follows the extension (PDF if none); dpi and the tight crop come from the
    rcParams unless given.
    """
    path = os.fspath(path)
    fmt = os.path.splitext(path)[1][1:] or "pdf"
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, **kw)
    return _write_bytes(path, buf.getvalue())


def palette(n):
    """n colours from the property cycle (repeating after len(CYCLE))."""
    return [CYCLE[i % len(CYCLE)] for i in range(n)]


# ============================================================
# MCMC-REPOSITORY IDIOMS (MCMCPlots): shared drawing helpers
# ============================================================
# Text widths of the documents these figures go into: draw every figure at the width
# it is printed (the include fraction times the text width), so 6-8 pt stays 6-8 pt.
AIAA_TW = 469.75502 / 72.27  # new-aiaa journal \textwidth [in] (6.50)
SNJNL_TW = 372.0 / 72.27  # sn-jnl \textwidth [in] (5.15)

HPD_MASSES = np.array([0.393, 0.865, 0.989])  # 2-D 1, 2, 3 sigma probability masses
HPD_ALPHAS = (0.16, 0.38, 0.68)  # tint of the 3, 2, 1 sigma regions
MESH_BASE = (0.74, 0.71, 0.67)  # stone grey of the shape-model scenes
VIEW = (30.0, -60.0)  # (elev, azim) of the 3-D scenes


def hpd_fills(color):
    """Fill colours of the 3, 2 and 1 sigma regions of a density in `color` (light first)."""
    return [tint(color, a) for a in HPD_ALPHAS]


def hpd_density(P2, bins=40, smooth=1.3):
    """
    Smoothed 2-D density of samples P2 (N, 2) and its 1-2-3 sigma highest-density levels.

    Histogrammed in pair-whitened coordinates, so a near-degenerate (sliver) cloud is as
    smooth as a round one. Returns (GX, GY, H, levels) for ax.contourf(GX, GY, H, ...).
    """
    from scipy.ndimage import gaussian_filter

    P2 = np.asarray(P2, float)
    m2 = P2.mean(0)
    C = np.cov(P2, rowvar=False)
    Lc = np.linalg.cholesky(C + 1e-30 * np.trace(C) * np.eye(2))
    U = np.linalg.solve(Lc, (P2 - m2).T).T
    r = 1.15 * max(4.0, float(np.percentile(np.abs(U), 99.95)))
    H, ex, ey = np.histogram2d(U[:, 0], U[:, 1], bins=bins, range=[[-r, r], [-r, r]])
    # zero margin before smoothing, so a tail that reaches the grid edge closes in a
    # round contour instead of being cut flat by the edge
    npad = int(np.ceil(3.0 * smooth)) + 1
    H = gaussian_filter(np.pad(H, npad), smooth)
    db = ex[1] - ex[0]
    cu = 0.5 * (ex[1:] + ex[:-1])
    cu = np.r_[cu[0] - db * np.arange(npad, 0, -1), cu, cu[-1] + db * np.arange(1, npad + 1)]
    cv = cu
    GU, GV = np.meshgrid(cu, cv, indexing="ij")
    GX = m2[0] + Lc[0, 0] * GU
    GY = m2[1] + Lc[1, 0] * GU + Lc[1, 1] * GV
    h = np.sort(H.ravel())[::-1]
    c = np.cumsum(h) / h.sum()
    lev = np.sort([h[min(np.searchsorted(c, m), h.size - 1)] for m in HPD_MASSES])
    return GX, GY, H, np.r_[lev, H.max() * 1.001]


def hpd_regions(ax, P2, color, zorder=2, lines=True, lw=0.5, **kw):
    """Filled 1-2-3 sigma regions of the sample cloud P2 in tints of `color` (corner style)."""
    GX, GY, H, lev = hpd_density(P2, **kw)
    ax.contourf(GX, GY, H, levels=lev, colors=hpd_fills(color), zorder=zorder)
    if lines:
        ax.contour(GX, GY, H, levels=lev[:-1], colors=[color], linewidths=lw, zorder=zorder)


def hpd_handle(color):
    """Legend handle of hpd_regions: the three tints side by side."""
    from matplotlib.patches import Patch

    return tuple(Patch(fc=f, ec=color, lw=0.4) for f in hpd_fills(color))


def shade(color, f):
    """`color` darkened toward black by the fraction f (fit curves over their own fill)."""
    return tuple((1.0 - f) * np.asarray(mcolors.to_rgb(color)))


def hist_step(ax, x, bins, color, label=None, a=0.28, lw=0.7, zorder=2, **kw):
    """
    Histogram in the MCMC look: a light fill of `color` outlined in `color`. The fill is
    translucent (alpha a), so overlapping histograms stay visible through each other.
    Returns a legend handle.
    """
    from matplotlib.patches import Patch

    fc = mcolors.to_rgba(color, a)
    ax.hist(x, bins=bins, histtype="stepfilled", fc=fc, lw=0, zorder=zorder, **kw)
    ax.hist(x, bins=bins, histtype="step", color=color, lw=lw, zorder=zorder + 0.1, **kw)
    return Patch(fc=fc, ec=color, lw=lw, label=label)


def marker(color, mec="w", mew=0.4, **kw):
    """Keyword set of a filled, white-edged marker (the MCMC scatter look)."""
    return dict(color=color, mfc=color, mec=mec, mew=mew, **kw)


def legend_above(ax, handles=None, labels=None, ncol=1, y=1.0, **kw):
    """Frameless legend centred just above `ax` (the MCMC figures keep keys off the data)."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    from matplotlib.legend_handler import HandlerTuple

    opts = dict(
        loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
        borderaxespad=0.2, handlelength=1.6, handletextpad=0.5, columnspacing=1.1,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)},
    )
    opts.update(kw)
    return ax.legend(handles, labels, **opts)


# ---- 3-D scenes -------------------------------------------------------------------
def view_dir(elev, azim):
    """Unit vector from the scene toward the camera of ax.view_init(elev, azim)."""
    e, a = np.deg2rad(elev), np.deg2rad(azim)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def stone_mesh(V, F, view=VIEW, ambient=0.30, alpha=1.0, base=MESH_BASE, zorder=1):
    """
    Lambert-shaded shape model for an orthographic 3-D axes with view_init(*view): only
    the faces turned toward the camera, lit from above-left of it, rasterised.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tri = np.asarray(V, float)[np.asarray(F, int)]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if np.einsum("ij,ij->", tri[:, 0] - tri[:, 0].mean(0), nrm) < 0.0:  # inward winding
        nrm = -nrm
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    front = nrm @ view_dir(*view) > 0.0
    light = view_dir(view[0] + 30.0, view[1] + 35.0)
    shade = ambient + (1.0 - ambient) * np.clip(nrm[front] @ light, 0.0, None)
    fc = np.clip(np.outer(shade, base), 0.0, 1.0)
    fc = np.column_stack([fc, np.full(len(fc), alpha)])
    mesh = Poly3DCollection(
        tri[front], facecolors=fc, edgecolors=fc if alpha >= 1.0 else "none",
        linewidths=0.15, antialiased=False, zorder=zorder,
    )
    mesh.set_rasterized(True)
    return mesh


def new_3d(fig, rect=(0.0, 0.0, 1.0, 1.0), view=VIEW):
    """Orthographic 3-D axes at `view`, drawn in call order (zorder decides, not depth)."""
    ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
    ax.set_proj_type("ortho")
    ax.view_init(*view)
    return ax


def style_3d(ax, labels=("$x$ [LU]", "$y$ [LU]", "$z$ [LU]"), nticks=5):
    """Transparent panes, faint grid, small ticks (the MCMC 3-D look); after set_aspect."""
    from matplotlib.ticker import MaxNLocator

    spans = np.ptp(np.array([ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]), axis=1)
    for axis, span, lab in zip((ax.xaxis, ax.yaxis, ax.zaxis), spans, labels):
        n = int(np.clip(round(nticks * span / spans.max()), 2, nticks))
        axis.set_major_locator(MaxNLocator(n))
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.line.set_color("0.4")
        axis.line.set_linewidth(0.5)
        axis._axinfo["grid"].update(color="0.88", linewidth=0.4)
        axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.25)
        axis.set_tick_params(pad=-1.5, labelsize=FS_SMALL)
        axis.set_label_text(lab, fontsize=FS_TEXT)
        axis.labelpad = 0.0


def _text3d_extent(ax, t, renderer):
    """Display extent of a 3-D text: it is projected only while drawn, so project it here."""
    from matplotlib import cbook
    from mpl_toolkits.mplot3d import proj3d

    x, y, z = t.get_position_3d()
    xs, ys, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
    with cbook._setattr_cm(t, _x=xs, _y=ys):
        return t.get_window_extent(renderer)


def fit_width(fig, width=None, pad=None, tight=False, n_iter=10):
    """
    Rescale `fig` so its tight crop is exactly `width` inches (default: the canvas width
    it was made with), the width it prints at. Text keeps its point size; axes, gaps and
    equal-aspect panels scale. `tight` re-runs tight_layout at each size. Call before
    savefig(bbox_inches="tight").
    """
    if width is None:
        width = fig.get_size_inches()[0]
    if pad is None:
        pad = mpl.rcParams["savefig.pad_inches"]
    def pdf_width():  # the crop the PDF backend itself computes (text metrics differ from Agg)
        import re

        buf = io.BytesIO()
        fig.savefig(buf, format="pdf", bbox_inches="tight", pad_inches=pad)
        m = re.search(rb"/MediaBox \[\s*([-\d.]+) ([-\d.]+) ([-\d.]+)", buf.getvalue())
        return (float(m.group(3)) - float(m.group(1))) / 72.0

    def agg_width():
        fig.canvas.draw()
        return fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad

    for measure, n in ((agg_width, n_iter), (pdf_width, 3)):
        for _ in range(n):
            if tight and fig.get_layout_engine() is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    fig.tight_layout()
            scale = width / measure()
            if abs(scale - 1.0) < 0.002:
                break
            fig.set_size_inches(fig.get_size_inches() * scale)
    return fig


def fit_3d(fig, ax, width, attach=None, decorations=(), n_iter=6, pad=0.02):
    """
    Crop of a 3-D figure printed `width` inches wide, for savefig(bbox_inches=...).

    bbox_inches="tight" keeps the whole 3-D axes rectangle (mostly empty) and can drop
    axis labels, so the crop is built from what is drawn: panes, axis lines, tick and
    axis labels, plus `decorations` (colour-bar axes, legends, texts). `attach(bb)`
    places decorations next to the drawn box bb (figure inches) before each measure;
    the canvas is rescaled until the crop is `width` wide. Anchor legends with
    transform=fig.transFigure: a custom crop replaces fig.bbox when saving.
    """
    from matplotlib.transforms import Bbox

    inv = fig.dpi_scale_trans.inverted()

    def measure():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        parts = []
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            parts += [axis.get_tightbbox(r), axis.pane.get_window_extent(r)]
            parts.append(axis.label.get_window_extent(r))
        bb = Bbox.union(parts).transformed(inv)
        if attach is not None:
            attach(bb)
            fig.canvas.draw()
        ext = [_text3d_extent(ax, d, r) if hasattr(d, "get_position_3d") else d.get_tightbbox(r)
               for d in decorations]
        return Bbox.union([bb] + [e.transformed(inv) for e in ext])

    for _ in range(n_iter):
        scale = width / (measure().width + 2 * pad)
        if abs(scale - 1.0) < 0.002:
            break
        fig.set_size_inches(fig.get_size_inches() * scale)
    return measure().padded(pad)
```
