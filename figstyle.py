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
