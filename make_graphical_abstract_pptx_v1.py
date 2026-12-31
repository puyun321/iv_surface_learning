"""可編輯的 graphical abstract (PowerPoint), 版面與 plot_graphical_abstract.py 相同。
- 原生 PowerPoint 物件 (可直接改): 面板底色、編號圓圈、所有文字、流程箭頭、時間卡片影子、
  MR 箭頭、IV up/down 圖例、"hours used" 長條圖 (原生 chart, 可改數值)。
- 圖片 (matplotlib 匯出, 透明背景): BTC 價格線、曲面卡片堆疊 (3D)、標了 ViT/Mamba 的曲面、
  MR 曲面、預測/實際變化、ViT/Mamba 梯度。
輸出: F:/lab/my_paper/iv curve/graphical_abstract.pptx (圖片素材在 graphical_abstract_assets/)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from matplotlib import colors as mcolors
from matplotlib.patches import FancyArrowPatch
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from scipy.stats import spearmanr

import iv_common as ivc

OUT_DIR = r"F:\lab\my_paper\iv curve"
ASSETS = os.path.join(OUT_DIR, "graphical_abstract_assets")
os.makedirs(ASSETS, exist_ok=True)
W_IN, H_IN = 16.0, 6.4
K = 4
NAVY, ORANGE, RED, BLUE, INK, MUTED = "12355B", "E07B00", "C8102E", "1F6FB2", "1D1D1D", "6B6B6B"
TEAL, GREEN, PANEL, BTC = "3B6E8F", "2E8B3A", "F6F8FB", "B07A00"

# ================= 資料 (同 plot_graphical_abstract.py) =================
data = ivc.load_data(forecast_inputs=True)
X, M = data.X.numpy(), data.M.numpy() > 0
PX, PM = data.PX.numpy(), data.PM.numpy() > 0
tau, xg = data.tau_grid, data.x_grid
start = data.test_starts[K]
t_target = start + ivc.SEQ_LEN


def full_surface(t):
    return np.where(M[t], X[t], np.where(PM[t], PX[t], np.nan))


window = [full_surface(start + i) for i in range(ivc.SEQ_LEN)]
ROWS = np.where(np.isfinite(np.stack(window)).any((0, 2)))[0]
cur = window[-1][ROWS]
mr = data.FX[t_target - 1].numpy()
mr_img = np.where(mr[..., 1] > 0, mr[..., 0], np.nan)[ROWS]
vnorm = mcolors.Normalize(np.nanpercentile(cur, 2), np.nanpercentile(cur, 98))

g = np.load(os.path.join("call_result", "vitmambaae_anchored_fc", "gradient", "mr_vit_mamba_input_gradients.npz"))
dpred = g["pred"][K] - g["last_quote"][K]
dact = g["actual"][K] - g["last_quote"][K]
ok = np.isfinite(dpred) & np.isfinite(dact) & (dact != 0)
ic = spearmanr(dpred[ok], dact[ok]).statistic
crop = np.ix_(np.where(np.isfinite(dact).any(1))[0], np.where(np.isfinite(dact).any(0))[0])
lim = np.nanpercentile(np.abs(np.concatenate([dpred[ok], dact[ok]])), 95)
vit_sp = g["vit"][K].sum(axis=(0, 1))[ROWS]
vit_t = g["vit"][K].sum(axis=(1, 2, 3))
share = vit_t / vit_t.sum()
mamba_sp = g["mamba"][K][ROWS]

spot = pd.read_csv(os.path.join("dataset", "Data", "deribit_btcusdc_1h.csv"), parse_dates=["datetime_utc"])
spot = spot.set_index("datetime_utc")["close"]
times = data.pivot.index
span = spot.loc[times[data.test_starts[0]]:times[min(t_target + 30, len(times) - 1)]]


# ================= 圖片素材 (尺寸 = 投影片上的實際大小, 不會變形) =================
def asset_fig(fw, fh):
    fig = plt.figure(figsize=(fw * W_IN, fh * H_IN))
    fig.patch.set_alpha(0)
    return fig


def save(fig, name):
    path = os.path.join(ASSETS, name)
    fig.savefig(path, dpi=300, transparent=True)
    plt.close(fig)
    return path


def heat_asset(name, img, cmap, fw, fh, vmin=None, vmax=None, norm=None, border="white", bad="#e4e4e4"):
    fig = asset_fig(fw, fh)
    ax = fig.add_axes([0, 0, 1, 1])
    c = plt.get_cmap(cmap).copy()
    c.set_bad(bad)
    ax.imshow(np.ma.masked_invalid(img), origin="lower", aspect="auto", cmap=c, vmin=vmin, vmax=vmax, norm=norm,
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(border)
        s.set_linewidth(2.5)
    return fig, ax


A = {}
# BTC 價格線
fig = asset_fig(0.255, 0.16)
ax = fig.add_axes([0, 0, 1, 1])
ax.plot(span.index, span.values / 1000, color="#f2a900", lw=2.2)
ax.fill_between(span.index, span.values / 1000, span.values.min() / 1000 * 0.995, color="#f2a900", alpha=0.15)
ax.axvline(times[t_target], color="#" + RED, lw=1.5, ls="--")
ax.margins(x=0)
ax.axis("off")
A["btc"] = save(fig, "btc_price.png")

# 曲面卡片堆疊 (3D)
fig = asset_fig(0.31, 0.62)
ax3 = fig.add_axes([0, 0, 1, 1], projection="3d")
ax3.patch.set_alpha(0)
XX, TT = np.meshgrid(xg, tau[ROWS])
FR = [0, 3, 6, 9, 11]
for j, i in enumerate(FR):
    img = window[i][ROWS]
    fc = plt.get_cmap("viridis")(vnorm(np.nan_to_num(img, nan=np.nanmin(cur))))
    fc[~np.isfinite(img)] = mcolors.to_rgba("#dcdcdc")
    fc[..., 3] = 0.55 + 0.45 * j / (len(FR) - 1)
    ax3.plot_surface(XX, np.full_like(XX, j * 1.0), TT, facecolors=fc, rstride=1, cstride=1, shade=False,
                     linewidth=0, antialiased=False)
    lab = f"t−{ivc.SEQ_LEN - 1 - i}" if i < ivc.SEQ_LEN - 1 else "t"
    ax3.text(xg[-1] + 0.12, j * 1.0, tau[ROWS][0], lab, fontsize=11, family="Arial",
             color="#" + (INK if i == FR[-1] else MUTED), fontweight="bold" if i == FR[-1] else "normal")
ax3.view_init(elev=14, azim=-62)
ax3.set_box_aspect((1.0, 1.9, 0.75))
ax3.set_axis_off()
A["stack"] = save(fig, "surface_stack.png")

# 標了 ViT / Mamba 的曲面
fig, axm = heat_asset("x", cur, "viridis", 0.20, 0.50, norm=vnorm, bad="#dcdcdc")
H_, W_ = cur.shape
row = H_ * 0.62
for a, b, rad in [(2, 9, -0.45), (9, 15, -0.45), (4, 13, -0.35), (13, 17, -0.5)]:
    axm.add_patch(FancyArrowPatch((a, row), (b, row), arrowstyle="<|-|>", mutation_scale=11, color="white",
                                  lw=2.2, connectionstyle=f"arc3,rad={rad}"))
for c in (2, 4, 9, 13, 15, 17):
    axm.plot(c, row, "o", ms=7, mfc="#" + BLUE, mec="white", mew=1.6)
col = W_ * 0.74
axm.add_patch(FancyArrowPatch((col, -0.3), (col, H_ - 0.7), arrowstyle="<|-|>", mutation_scale=16,
                              color="#" + RED, lw=3.2))
for r in np.linspace(0.5, H_ - 1.5, 5):
    axm.plot(col, r, "s", ms=6.5, mfc="#" + RED, mec="white", mew=1.4)
axm.set_xlim(-0.5, W_ - 0.5)
axm.set_ylim(-0.5, H_ - 0.5)
A["surface"] = save(fig, "surface_vit_mamba.png")

fig, _ = heat_asset("x", mr_img, "Oranges", 0.055, 0.15, border="#" + ORANGE, bad="#efe6dc")
A["mr"] = save(fig, "mr_surface.png")
for key, img in (("forecast", dpred), ("actual", dact)):
    fig, _ = heat_asset("x", img[crop], "RdBu_r", 0.085, 0.28, vmin=-lim, vmax=lim)
    A[key] = save(fig, f"{key}_change.png")
fig, _ = heat_asset("x", vit_sp, "magma", 0.075, 0.25)
A["vit"] = save(fig, "vit_gradient.png")
fig, _ = heat_asset("x", mamba_sp, "viridis", 0.075, 0.25)
A["mamba"] = save(fig, "mamba_gradient.png")

# ================= PowerPoint =================
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank


def pos(fx, fy, fw, fh):
    """figure 座標 (左下原點, 0~1) -> 投影片 (左上原點, EMU)。"""
    return Inches(fx * W_IN), Inches((1 - fy - fh) * H_IN), Inches(fw * W_IN), Inches(fh * H_IN)


def rgb(h):
    return RGBColor.from_string(h)


def set_alpha(shape, alpha):
    sf = shape.fill._xPr.find(qn("a:solidFill"))
    clr = sf[0]
    a = etree.SubElement(clr, qn("a:alpha"))
    a.set("val", str(int(alpha * 100000)))


def rect(fx, fy, fw, fh, fill, name, shape=MSO_SHAPE.RECTANGLE, line=None, lw=1.0, alpha=None, radius=None):
    s = slide.shapes.add_shape(shape, *pos(fx, fy, fw, fh))
    s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if alpha is not None:
        set_alpha(s, alpha)
    if radius is not None:
        s.adjustments[0] = radius
    return s


def text(x, y, s, size, color=INK, bold=False, italic=False, ha="left", va="center", w=0.2, h=0.06, name=None):
    """(x, y) 是錨點 (同 matplotlib 的 ha / va)。"""
    left = {"left": x, "center": x - w / 2, "right": x - w}[ha]
    bottom = {"bottom": y, "center": y - h / 2, "top": y - h}[va]
    tb = slide.shapes.add_textbox(*pos(left, bottom, w, h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = {"bottom": MSO_ANCHOR.BOTTOM, "center": MSO_ANCHOR.MIDDLE, "top": MSO_ANCHOR.TOP}[va]
    for i, line in enumerate(s.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[ha]
        r = p.add_run()
        r.text = line
        f = r.font
        f.name, f.size, f.bold, f.italic = "Arial", Pt(size), bold, italic
        f.color.rgb = rgb(color)
    return tb


def picture(path, fx, fy, fw, fh, name):
    p = slide.shapes.add_picture(path, *pos(fx, fy, fw, fh))
    p.name = name
    return p


def arrow(p, q, color, lw=2.0, name=None):
    x1, y1 = Inches(p[0] * W_IN), Inches((1 - p[1]) * H_IN)
    x2, y2 = Inches(q[0] * W_IN), Inches((1 - q[1]) * H_IN)
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    if name:
        c.name = name
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(lw)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return c


# ---------- 面板、編號、標題、流程箭頭 ----------
COLS = [(0.008, 0.300), (0.322, 0.330), (0.666, 0.326)]
TITLES = ["Every hour, a new\nvolatility surface", "MR-ViT-Mamba reads\nspace + time", "Forecast  +  explain"]
for k, ((x0, w), title) in enumerate(zip(COLS, TITLES), start=1):
    rect(x0, 0.02, w, 0.96, PANEL, f"Panel {k}", shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.04)
    d = 0.056 * H_IN / W_IN                     # 正圓: 寬高同樣英吋
    circ = rect(x0 + 0.03 - d / 2, 0.905 - 0.028, d, 0.056, NAVY, f"Step {k} badge", shape=MSO_SHAPE.OVAL)
    tf = circ.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(k)
    r.font.name, r.font.size, r.font.bold = "Arial", Pt(20), True
    r.font.color.rgb = rgb("FFFFFF")
    text(x0 + 0.068, 0.905, title, 15.5, bold=True, w=w - 0.075, h=0.1, name=f"Step {k} title")
for k, xa in enumerate((0.309, 0.653), start=1):
    rect(xa - 0.007, 0.48, 0.02, 0.04, NAVY, f"Flow arrow {k}", shape=MSO_SHAPE.RIGHT_ARROW)

# ---------- 1 ----------
picture(A["btc"], 0.035, 0.66, 0.255, 0.16, "BTC price line")
text(0.035, 0.82, "BTC price", 12, color=BTC, bold=True, va="top", w=0.1, h=0.04)
picture(A["stack"], 0.0, 0.04, 0.31, 0.62, "Hourly surface stack")
text(0.155, 0.09, "strike  ×  expiry  ×  time", 12.5, color=MUTED, italic=True, ha="center", w=0.25, h=0.05)

# ---------- 2 ----------
x0m = 0.365
for j, a in enumerate([0.18, 0.3, 0.45]):
    off = (3 - j) * 0.012
    rect(x0m + off, 0.19 + off, 0.20, 0.50, "35608D", f"Memory card {j + 1}",
         line="FFFFFF", lw=1.2, alpha=a)
picture(A["surface"], x0m, 0.19, 0.20, 0.50, "Surface with ViT and Mamba")
text(x0m + 0.118, 0.745, "12-hour memory", 12.5, color=TEAL, bold=True, ha="center", w=0.16, h=0.04)
text(x0m + 0.005, 0.145, "ViT  ↔\nacross strikes", 12.5, color=BLUE, bold=True, w=0.11, h=0.08)
text(x0m + 0.20, 0.145, "Mamba  ↕\nacross expiries", 12.5, color=RED, bold=True, ha="right", w=0.11, h=0.08)
picture(A["mr"], 0.588, 0.33, 0.055, 0.15, "Mean-reverting surface")
text(0.6155, 0.50, "mean-\nreverting\nhint (MR)", 11.5, color=ORANGE, bold=True, ha="center", va="bottom",
     w=0.07, h=0.12)
arrow((0.586, 0.40), (x0m + 0.203, 0.40), ORANGE, lw=2.4, name="MR arrow")

# ---------- 3 ----------
picture(A["forecast"], 0.700, 0.50, 0.085, 0.28, "Forecast change")
picture(A["actual"], 0.800, 0.50, 0.085, 0.28, "Actual change")
text(0.7425, 0.79, "forecast", 12.5, bold=True, ha="center", va="bottom", w=0.09, h=0.04)
text(0.8425, 0.79, "actual", 12.5, bold=True, ha="center", va="bottom", w=0.09, h=0.04)
text(0.938, 0.70, "✓", 34, color=GREEN, bold=True, ha="center", w=0.06, h=0.1)
text(0.938, 0.585, f"IC\n{ic:+.2f}", 13, color=GREEN, bold=True, ha="center", w=0.06, h=0.08)
rect(0.722, 0.452, 0.012, 0.024, "B2182B", "Legend up")
text(0.738, 0.464, "IV up", 11, color=MUTED, w=0.05, h=0.03)
rect(0.800, 0.452, 0.012, 0.024, "2166AC", "Legend down")
text(0.816, 0.464, "IV down", 11, color=MUTED, w=0.06, h=0.03)
text(0.683, 0.385, "why?", 15, bold=True, italic=True, w=0.08, h=0.05)
picture(A["vit"], 0.700, 0.08, 0.075, 0.25, "ViT gradient")
picture(A["mamba"], 0.790, 0.08, 0.075, 0.25, "Mamba gradient")
text(0.7375, 0.34, "ViT looks at", 12.5, color=BLUE, bold=True, ha="center", va="bottom", w=0.09, h=0.04)
text(0.8275, 0.34, "Mamba looks at", 12.5, color=RED, bold=True, ha="center", va="bottom", w=0.10, h=0.04)
text(0.930, 0.34, "hours used", 12.5, color=TEAL, bold=True, ha="center", va="bottom", w=0.09, h=0.04)

# 原生長條圖: 兩個堆疊 series, 讓最後一小時 (t) 用紅色
cd = CategoryChartData()
cats = [f"t-{len(share) - 1 - i}" if i < len(share) - 1 else "t" for i in range(len(share))]
cd.categories = cats
cd.add_series("earlier hours", [float(v) for v in share[:-1]] + [0.0])
cd.add_series("hour t", [0.0] * (len(share) - 1) + [float(share[-1])])
gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_STACKED, *pos(0.880, 0.105, 0.10, 0.225), cd)
gf.name = "Hours used chart"
ch = gf.chart
ch.has_legend = False
ch.has_title = False
plot = ch.plots[0]
plot.gap_width = 25
plot.overlap = 100
for s, colr in zip(plot.series, (TEAL, RED)):
    s.format.fill.solid()
    s.format.fill.fore_color.rgb = rgb(colr)
va_ = ch.value_axis
va_.visible = False
va_.has_major_gridlines = False
ca = ch.category_axis
ca.tick_label_position = XL_TICK_LABEL_POSITION.NONE   # 類別標籤改用下面兩個文字框 (太窄會直排)
ca.format.line.color.rgb = rgb(INK)
ca.has_major_gridlines = False

text(0.888, 0.095, "t−11", 10.5, ha="center", va="top", w=0.04, h=0.03, name="Hours label start")
text(0.973, 0.095, "t", 10.5, ha="center", va="top", w=0.02, h=0.03, name="Hours label end")

out = os.path.join(OUT_DIR, "graphical_abstract.pptx")
prs.save(out)
print(f"saved {out}; assets in {ASSETS}")
