"""可編輯的 graphical abstract v2 (PowerPoint), 版面與 plot_graphical_abstract.py (v2) 相同。
- 原生 PowerPoint 物件 (可直接改): 標題、三段漸層 banner、所有卡片與文字、流動色帶、PALS 虛線箭頭、
  去噪 AE 沙漏、Bi-Mamba 切片、指標卡片、底部重點列、BTC 價格 / 成交量 (原生 chart, 可改數值)。
- 圖片 (matplotlib 匯出, 透明背景): 輸入 / 預測 3D 曲面、MR 3D 曲面、ViT 熱圖堆疊、attention 小矩陣。
舊版留在 make_graphical_abstract_pptx_v1.py。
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
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

import iv_common as ivc

OUT_DIR = r"F:\lab\my_paper\iv curve"
ASSETS = os.path.join(OUT_DIR, "graphical_abstract_assets")
os.makedirs(ASSETS, exist_ok=True)
W_IN, H_IN = 16.0, 7.2
K = 4
NAVY, INK, MUTED = "13294B", "1D1D1D", "5F6B7A"
BLUE, PURPLE, ORANGE, RED, GREEN = "2F6FD6", "7B4FD6", "F08A1C", "E0453A", "2E9A4A"

# ================= 資料 (同 plot_graphical_abstract.py) =================
data = ivc.load_data(forecast_inputs=True)
X, M = data.X.numpy(), data.M.numpy() > 0
PX, PM = data.PX.numpy(), data.PM.numpy() > 0
tau, xg = data.tau_grid, data.x_grid
start = data.test_starts[K]
t_target = start + ivc.SEQ_LEN


def full_surface(t):
    return np.where(M[t], X[t], np.where(PM[t], PX[t], np.nan))


def fill_nan(img):
    """沒報價的格子用同列 / 同欄的最近值補, 只為了畫出平滑的 3D 曲面。"""
    out = img.copy()
    for _ in range(2):
        for r in range(out.shape[0]):
            v = np.isfinite(out[r])
            if v.sum() >= 2:
                out[r] = np.interp(np.arange(out.shape[1]), np.where(v)[0], out[r, v])
        out = out.T
    return np.where(np.isfinite(out), out, np.nanmean(out))


window = [full_surface(start + i) for i in range(ivc.SEQ_LEN)]
ROWS = np.where(np.isfinite(np.stack(window)).any((0, 2)))[0]
cur = window[-1][ROWS]
mr = data.FX[t_target - 1].numpy()
mr_img = np.where(mr[..., 1] > 0, mr[..., 0], np.nan)[ROWS]

g = np.load(os.path.join("call_result", "vitmambaae_anchored_fc", "gradient", "mr_vit_mamba_input_gradients.npz"))
pred = np.where(np.isfinite(g["pred"][K]), g["pred"][K], full_surface(t_target - 1))[ROWS]
S_in, S_out, S_mr = fill_nan(cur), fill_nan(pred), fill_nan(mr_img)
vnorm = mcolors.Normalize(np.percentile(S_in, 2), np.percentile(S_in, 98))

mc = pd.read_csv(os.path.join("call_result", "model_comparison", "mr_comparison.csv"))
test = mc[mc.split == "test"].set_index("model")["MAPE"]
mape_ours = test["MR-ViT-Mamba"]
others = test.drop("MR-ViT-Mamba")
best_other_name, mape_other = others.idxmin(), others.min()

spot = pd.read_csv(os.path.join("dataset", "Data", "deribit_btcusdc_1h.csv"), parse_dates=["datetime_utc"])
spot = spot.set_index("datetime_utc")
times = data.pivot.index
span = spot.loc[times[start] - pd.Timedelta(hours=36):times[t_target - 1]]

IV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "iv", ["#1b3a8a", "#2f6fd6", "#16a3a3", "#7fd17a", "#f6d743", "#f08a1c", "#d63a2f"])


# ================= 圖片素材 (尺寸 = 投影片上的實際大小) =================
def asset_fig(fw, fh):
    fig = plt.figure(figsize=(fw * W_IN, fh * H_IN))
    fig.patch.set_alpha(0)
    return fig


def save(fig, name):
    path = os.path.join(ASSETS, name)
    fig.savefig(path, dpi=300, transparent=True)
    plt.close(fig)
    return path


def surface_asset(name, Z, fw, fh, cmap=IV_CMAP, norm=vnorm, elev=24, azim=-58, labels=True):
    fig = asset_fig(fw, fh)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.patch.set_alpha(0)
    XX, TT = np.meshgrid(xg, tau[ROWS])
    floor = Z.min() - 0.35 * np.ptp(Z)
    ax.plot_surface(XX, TT, Z, facecolors=cmap(norm(Z)), rstride=1, cstride=1, shade=False, linewidth=0.25,
                    edgecolor=(1, 1, 1, 0.35), antialiased=True)
    ax.contourf(XX, TT, Z, zdir="z", offset=floor, cmap=cmap, norm=norm, alpha=0.35, levels=14)
    ax.set_zlim(floor, Z.max())
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.25, 1.0, 0.62))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_ticklabels([])
        a.pane.set_facecolor((0.95, 0.96, 0.98, 0.6))
        a.pane.set_edgecolor("#c9d1dc")
        a._axinfo["grid"]["color"] = (0.8, 0.83, 0.88, 0.6)
        a._axinfo["tick"]["inward_factor"] = 0
        a._axinfo["tick"]["outward_factor"] = 0
    if labels:
        ax.set_xlabel("Moneyness", fontsize=10.5, labelpad=-12, color="#1d1d1d")
        ax.set_ylabel("Time to expiry", fontsize=10.5, labelpad=-12, color="#1d1d1d")
        ax.set_zlabel("IV", fontsize=10.5, labelpad=-14, color="#1d1d1d")
    return save(fig, name)


def heat_asset(name, img, cmap, fw, fh, norm=None, border="white", arrows=False):
    fig = asset_fig(fw, fh)
    ax = fig.add_axes([0, 0, 1, 1])
    c = (plt.get_cmap(cmap) if isinstance(cmap, str) else cmap).copy()
    c.set_bad("#e4e4e4")
    ax.imshow(np.ma.masked_invalid(img), origin="lower", aspect="auto", cmap=c, norm=norm, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(border)
        s.set_linewidth(1.5)
    if arrows:  # ViT: 同一個 expiry 內沿 moneyness 做 attention
        H_, W_ = img.shape
        for yy in (H_ * 0.3, H_ * 0.7):
            ax.add_patch(FancyArrowPatch((1, yy), (W_ - 2, yy), arrowstyle="<|-|>", mutation_scale=9,
                                         color="white", lw=1.8))
    return save(fig, name)


A = {
    "in": surface_asset("surface_input.png", S_in, 0.27, 0.47),
    "out": surface_asset("surface_forecast.png", S_out, 0.25, 0.42),
    "mr": surface_asset("surface_mr.png", S_mr, 0.13, 0.17, cmap=plt.get_cmap("YlOrRd"),
                        norm=mcolors.Normalize(np.percentile(S_mr, 2), np.percentile(S_mr, 98)), elev=26,
                        labels=False),
}
for j in range(3):
    A[f"vit{j}"] = heat_asset(f"vit_patch_{j}.png", window[-3 + j][ROWS], IV_CMAP, 0.080, 0.090, norm=vnorm,
                              arrows=(j == 2))
rng = np.random.default_rng(3)
att = rng.random((6, 6)) ** 3 + np.eye(6) * 1.2   # 示意用的 attention 矩陣
A["att"] = heat_asset("attention.png", att, mcolors.LinearSegmentedColormap.from_list("p", ["#f3eefe", "#7b4fd6"]),
                      0.045, 0.085, border="#b9a3ec")

# ================= PowerPoint =================
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W_IN), Inches(H_IN)
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
SH = slide.shapes


def ex(fx):
    return Emu(int(Inches(fx * W_IN)))


def ey(fy):
    return Emu(int(Inches((1 - fy) * H_IN)))


def pos(fx, fy, fw, fh):
    """figure 座標 (左下原點, 0~1) -> 投影片 (左上原點, EMU)。"""
    return Inches(fx * W_IN), Inches((1 - fy - fh) * H_IN), Inches(fw * W_IN), Inches(fh * H_IN)


def rgb(h):
    return RGBColor.from_string(h)


def add_alpha(clr_el, alpha):
    a = etree.SubElement(clr_el, qn("a:alpha"))
    a.set("val", str(int(alpha * 100000)))


def no_line(s):
    s.line.fill.background()
    s.shadow.inherit = False


def gradient(s, c0, c1, angle=0, alpha=None):
    s.fill.gradient()
    s.fill.gradient_angle = angle
    stops = s.fill.gradient_stops
    stops[0].color.rgb, stops[1].color.rgb = rgb(c0), rgb(c1)
    stops[0].position, stops[1].position = 0.0, 1.0
    if alpha is not None:
        for gs in s.fill._xPr.iter(qn("a:gs")):
            add_alpha(gs[0], alpha)


def shape(kind, fx, fy, fw, fh, name, fill=None, line=None, lw=1.0, radius_in=None, alpha=None):
    s = SH.add_shape(kind, *pos(fx, fy, fw, fh))
    s.name = name
    no_line(s)
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
        if alpha is not None:
            add_alpha(s.fill._xPr.find(qn("a:solidFill"))[0], alpha)
    else:
        s.fill.background()
    if line:
        s.line.fill.solid()
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(lw)
    if radius_in is not None:
        s.adjustments[0] = min(0.5, radius_in / min(fw * W_IN, fh * H_IN))
    return s


def card(fx, fy, fw, fh, name, fill="FFFFFF", line="D9DEE7", lw=1.2, r=0.012):
    return shape(MSO_SHAPE.ROUNDED_RECTANGLE, fx, fy, fw, fh, name, fill=fill, line=line, lw=lw,
                 radius_in=r * W_IN)


def text(x, y, s, size, color=INK, bold=False, italic=False, ha="left", va="center", w=0.2, h=0.04, name=None,
         font="Arial", target=None):
    """(x, y) 是錨點 (同 matplotlib 的 ha / va)。"""
    left = {"left": x, "center": x - w / 2, "right": x - w}[ha]
    bottom = {"bottom": y, "center": y - h / 2, "top": y - h}[va]
    tb = (target or SH).add_textbox(*pos(left, bottom, w, h))
    tb.name = name or f"Text: {s.splitlines()[0][:30]}"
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
        f.name, f.size, f.bold, f.italic = font, Pt(size), bold, italic
        f.color.rgb = rgb(color)
    return tb


def picture(path, fx, fy, fw, fh, name):
    p = SH.add_picture(path, *pos(fx, fy, fw, fh))
    p.name = name
    return p


def freeform(points, name, closed=True):
    pts = [(ex(x), ey(y)) for x, y in points]
    b = SH.build_freeform(pts[0][0], pts[0][1], scale=1.0)
    b.add_line_segments(pts[1:], close=closed)
    s = b.convert_to_shape()
    s.name = name
    no_line(s)
    return s


def bezier(p0, p1, p2, p3, n=40):
    t = np.linspace(0, 1, n)[:, None]
    P = [np.array(p) for p in (p0, p1, p2, p3)]
    return list(map(tuple, (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2]
                    + t ** 3 * P[3]))


def ribbon(p0, p1, w0, w1, c0, c1, name, alpha=0.55, bend=0.5):
    (x0, y0), (x1, y1) = p0, p1
    dx = (x1 - x0) * bend
    top = bezier((x0, y0 + w0 / 2), (x0 + dx, y0 + w0 / 2), (x1 - dx, y1 + w1 / 2), (x1, y1 + w1 / 2))
    bot = bezier((x1, y1 - w1 / 2), (x1 - dx, y1 - w1 / 2), (x0 + dx, y0 - w0 / 2), (x0, y0 - w0 / 2))
    s = freeform(top + bot, name)
    gradient(s, c0, c1, angle=0 if x1 >= x0 else 180, alpha=alpha)
    return s


def line_ends(s, head=True, tail=False):
    ln = s.line._get_or_add_ln()
    for tag, on in (("a:headEnd", tail), ("a:tailEnd", head)):
        if on:
            e = etree.SubElement(ln, qn(tag))
            e.set("type", "triangle")
            e.set("w", "med")
            e.set("len", "med")


def arrow(p, q, color, name, lw=2.0, both=False):
    c = SH.add_connector(MSO_CONNECTOR.STRAIGHT, ex(p[0]), ey(p[1]), ex(q[0]), ey(q[1]))
    c.name = name
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(lw)
    line_ends(c, head=True, tail=both)
    return c


def circle(cx, cy, d_in, fill, name, label=None, size=11):
    fw, fh = d_in / W_IN, d_in / H_IN
    s = shape(MSO_SHAPE.OVAL, cx - fw / 2, cy - fh / 2, fw, fh, name, fill=fill)
    if label:
        tf = s.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = label
        r.font.size, r.font.bold, r.font.name = Pt(size), True, "Segoe UI Symbol"
        r.font.color.rgb = rgb("FFFFFF")
    return s


# ---------- 標題 ----------
text(0.5, 0.955, "Forecasting BTC implied-volatility surfaces", 23, NAVY, bold=True, ha="center", w=0.8, h=0.06,
     name="Title")
pill = shape(MSO_SHAPE.ROUNDED_RECTANGLE, 0.445, 0.887, 0.110, 0.036, "Model name pill", fill="ECE6FB",
             radius_in=0.5)
text(0.5, 0.905, "MR-ViT-Mamba", 14, PURPLE, bold=True, ha="center", w=0.11, h=0.036, name="Model name")

# ---------- 三段 banner ----------
HB_Y, HB_H = 0.815, 0.055
for x, w, c0, c1, num, title, kind in [
        (0.010, 0.235, "1F5FBF", "38A3D9", "01", "Observe the market", MSO_SHAPE.PENTAGON),
        (0.240, 0.525, "4B4FC9", "9B59D9", "02", "Learn from two perspectives", MSO_SHAPE.CHEVRON),
        (0.760, 0.230, "E0453A", "F39A2B", "03", "Forecast the next hour", MSO_SHAPE.CHEVRON)]:
    s = shape(kind, x, HB_Y, w, HB_H, f"Banner {num}")
    s.adjustments[0] = 0.014 * W_IN / (HB_H * H_IN)
    gradient(s, c0, c1)
    first = kind == MSO_SHAPE.PENTAGON
    text(x + (0.012 if first else 0.024), HB_Y + HB_H / 2, num, 17, "FFFFFF", bold=True, italic=True, w=0.04,
         name=f"Banner {num} number")
    text(x + (0.048 if first else 0.060), HB_Y + HB_H / 2, title, 14, "FFFFFF", bold=True, w=w - 0.07,
         name=f"Banner {num} title")

# ---------- 面板底色 ----------
card(0.010, 0.105, 0.225, 0.695, "Panel 01", fill="F7FAFF", line="D6E4F5", r=0.016)
card(0.765, 0.105, 0.225, 0.695, "Panel 03", fill="FFFAF8", line="F6D3CC", r=0.016)

# ---------- 流動色帶 (在卡片下面) ----------
ribbon((0.225, 0.56), (0.305, 0.635), 0.075, 0.075, "7FB2F0", "4F8BE0", "Flow: input -> ViT")
ribbon((0.225, 0.45), (0.305, 0.315), 0.045, 0.060, "F6C27A", ORANGE, "Flow: input -> MR", alpha=0.50)
ribbon((0.425, 0.300), (0.435, 0.300), 0.045, 0.045, ORANGE, ORANGE, "Flow: MR -> AE", alpha=0.50)
ribbon((0.425, 0.635), (0.490, 0.50), 0.070, 0.055, "4F8BE0", "8B6FE0", "Flow: ViT -> fuse", alpha=0.45)
ribbon((0.535, 0.300), (0.565, 0.43), 0.050, 0.045, ORANGE, "B07AD9", "Flow: AE -> fuse", alpha=0.45, bend=0.6)
ribbon((0.635, 0.50), (0.665, 0.50), 0.070, 0.070, "8B6FE0", "E06A6A", "Flow: fuse -> Bi-Mamba", alpha=0.45)
ribbon((0.750, 0.50), (0.790, 0.50), 0.070, 0.090, "E06A6A", "F39A2B", "Flow: Bi-Mamba -> forecast", alpha=0.45)

# ---------- 01 觀察市場 ----------
text(0.022, 0.770, "Observed call / put IV", 13, INK, bold=True, w=0.2, name="Panel 01 title")
text(0.022, 0.738, f"Past {ivc.SEQ_LEN} hours + market activity", 10.5, MUTED, w=0.2, name="Panel 01 subtitle")
picture(A["in"], -0.012, 0.28, 0.27, 0.47, "Input IV surface (3D)")

for k_, (col, lab, color) in enumerate([("close", "Price", "F2A900"), ("volume", "Volume", "5B7DB8")]):
    y0 = 0.225 - k_ * 0.085
    card(0.022, y0 - 0.005, 0.200, 0.075, f"{lab} card", line="E1E7F0", r=0.01)
    text(0.030, y0 + 0.035, lab, 10, INK, bold=True, w=0.05, name=f"{lab} label")
    v = span[col].values
    cd = CategoryChartData()
    cd.categories = [str(i) for i in range(len(v))]
    cd.add_series(lab, [float(a) for a in v])
    kind = XL_CHART_TYPE.AREA if col == "close" else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = SH.add_chart(kind, *pos(0.080, y0 - 0.002, 0.138, 0.070), cd)
    gf.name = f"{lab} chart"
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = False
    ch.font.size = Pt(8)
    ser = ch.plots[0].series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(color)
    if col == "close":
        add_alpha(ser.format.fill._xPr.find(qn("a:solidFill"))[0], 0.25)
        ser.format.line.color.rgb = rgb(color)
        ser.format.line.width = Pt(1.8)
        ch.value_axis.minimum_scale = float(v.min()) * 0.999
        ch.value_axis.maximum_scale = float(v.max()) * 1.001
    else:
        ch.plots[0].gap_width = 25
        for i in range(len(v) - ivc.SEQ_LEN, len(v)):   # 模型看到的 12 小時
            pt = ser.points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(BLUE)
    pa = ch._chartSpace.find(".//" + qn("c:plotArea"))   # plot area 填滿整個圖表框
    lay = pa.find(qn("c:layout"))
    if lay is None:
        lay = etree.SubElement(pa, qn("c:layout"))
        pa.remove(lay)
        pa.insert(0, lay)
    for c_ in list(lay):
        lay.remove(c_)
    ml = etree.SubElement(lay, qn("c:manualLayout"))
    for tag, val in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"), ("x", "0.01"),
                     ("y", "0.04"), ("w", "0.98"), ("h", "0.92")):
        etree.SubElement(ml, qn("c:" + tag)).set("val", val)
    for ax_ in (ch.value_axis, ch.category_axis):
        ax_.visible = False
        ax_.has_major_gridlines = False
        ax_.has_minor_gridlines = False

# ---------- PALS anchor (虛線弧形箭頭) ----------
pals = freeform(bezier((0.215, 0.700), (0.40, 0.775), (0.60, 0.775), (0.790, 0.700)), "PALS anchor arrow",
                closed=False)
pals.fill.background()
pals.line.fill.solid()
pals.line.color.rgb = rgb(GREEN)
pals.line.width = Pt(2.2)
pals.line.dash_style = MSO_LINE_DASH_STYLE.DASH
line_ends(pals)
card(0.448, 0.735, 0.104, 0.038, "PALS anchor label box", line=GREEN, lw=1.5, r=0.012)
text(0.500, 0.754, "PALS anchor", 11.5, GREEN, bold=True, ha="center", w=0.1, name="PALS anchor label")

# ---------- 02 ViT ----------
card(0.305, 0.545, 0.120, 0.170, "ViT card", line="9CC0F0")
text(0.365, 0.690, "ViT: learn the smile", 11, BLUE, bold=True, ha="center", w=0.118, name="ViT title")
for j in range(3):
    off = j * 0.007
    picture(A[f"vit{j}"], 0.318 + off, 0.565 + off, 0.080, 0.090, f"ViT patch {j}")
text(0.365, 0.553, "attention across moneyness", 8.5, MUTED, ha="center", w=0.118, h=0.02, name="ViT caption")

# ---------- 02 MR 模擬曲面 ----------
card(0.305, 0.225, 0.120, 0.185, "MR card", line="F5C48A")
text(0.365, 0.385, "Mean-reverting", 11, ORANGE, bold=True, ha="center", w=0.118, h=0.025, name="MR title")
text(0.365, 0.362, "references (t+1)", 10, ORANGE, ha="center", w=0.118, h=0.025, name="MR subtitle")
picture(A["mr"], 0.300, 0.205, 0.13, 0.17, "MR surface (3D)")

# ---------- 02 去噪 AE ----------
card(0.435, 0.225, 0.100, 0.185, "AE card", fill="FFFAF3", line="F5C48A")
text(0.485, 0.374, "Denoising\nautoencoder", 11, ORANGE, bold=True, ha="center", w=0.098, h=0.05,
     name="AE title")
cx, cy = 0.485, 0.290
enc = freeform([(cx - 0.038, cy - 0.045), (cx - 0.008, cy - 0.013), (cx - 0.008, cy + 0.013),
                (cx - 0.038, cy + 0.045)], "AE encoder")
gradient(enc, "FBD7A6", ORANGE)
dec = freeform([(cx + 0.038, cy - 0.045), (cx + 0.008, cy - 0.013), (cx + 0.008, cy + 0.013),
                (cx + 0.038, cy + 0.045)], "AE decoder")
gradient(dec, ORANGE, "FBD7A6")
shape(MSO_SHAPE.RECTANGLE, cx - 0.006, cy - 0.011, 0.012, 0.022, "AE code", fill="B85C00")
for k_ in range(14):   # 輸入端雜訊點
    r_ = np.random.default_rng(k_)
    circle(cx - 0.046 + r_.uniform(-0.004, 0.004), cy + r_.uniform(-0.04, 0.04), 0.035, "9A6A2A",
           f"AE noise dot {k_}")
text(cx, 0.245, "code", 8.5, MUTED, ha="center", w=0.05, h=0.02, name="AE code label")

# ---------- 02 融合 ----------
card(0.490, 0.420, 0.145, 0.165, "Fuse card", line="B9A3EC", lw=1.5)
text(0.5625, 0.560, "Align + fuse", 12.5, PURPLE, bold=True, ha="center", w=0.14, name="Fuse title")
text(0.5625, 0.533, "InfoNCE · cross-attention", 9.5, MUTED, ha="center", w=0.14, h=0.025, name="Fuse subtitle")
picture(A["att"], 0.540, 0.435, 0.045, 0.085, "Cross-attention matrix (schematic)")
text(0.535, 0.478, "ViT", 8.5, BLUE, bold=True, ha="right", w=0.03, h=0.02, name="Fuse ViT label")
text(0.590, 0.478, "AE", 8.5, ORANGE, bold=True, w=0.03, h=0.02, name="Fuse AE label")

# ---------- 02 Bi-Mamba ----------
card(0.665, 0.300, 0.085, 0.390, "Bi-Mamba card", line="F0A8A2", lw=1.5)
text(0.7075, 0.660, "Bi-Mamba", 12.5, RED, bold=True, ha="center", w=0.083, name="Bi-Mamba title")
text(0.7075, 0.625, "learn the\nterm structure", 9.5, MUTED, ha="center", w=0.083, h=0.04, name="Bi-Mamba subtitle")
for j in range(5):
    s = shape(MSO_SHAPE.ROUNDED_RECTANGLE, 0.680, 0.335 + j * 0.048, 0.040, 0.034, f"Bi-Mamba slice {j}",
              radius_in=0.006 * W_IN)
    gradient(s, "FBD3CF", RED)
arrow((0.735, 0.330), (0.735, 0.580), RED, "Bi-Mamba expiry arrow", lw=2.2, both=True)
text(0.700, 0.315, "expiry", 8.5, MUTED, ha="center", w=0.04, h=0.02, name="Bi-Mamba expiry label")

# ---------- 03 預測 ----------
text(0.777, 0.770, "Next-hour IV surface", 13, INK, bold=True, w=0.2, name="Panel 03 title")
text(0.777, 0.738, "t  →  t + 1 h", 10.5, MUTED, w=0.2, name="Panel 03 subtitle")
picture(A["out"], 0.752, 0.33, 0.25, 0.42, "Forecast IV surface (3D)")
card(0.778, 0.268, 0.200, 0.050, "Formula box", line="F3B6AE")
text(0.878, 0.293, "Forecast = PALS anchor + learned correction", 9, INK, bold=True, ha="center", w=0.195,
     name="Formula")

card(0.778, 0.118, 0.098, 0.135, "Our MAPE card", fill="FDE6E3", line=None)
text(0.827, 0.225, "Test MAPE", 10, RED, bold=True, ha="center", w=0.09, h=0.025, name="Our MAPE label")
text(0.827, 0.180, f"{mape_ours:.2f}%", 19, RED, bold=True, ha="center", w=0.095, h=0.045, name="Our MAPE value")
text(0.827, 0.137, "MR-ViT-Mamba", 8.5, MUTED, ha="center", w=0.09, h=0.02, name="Our MAPE model")
card(0.882, 0.118, 0.096, 0.135, "Next best card", line="E3E3E3")
text(0.930, 0.225, "Next best", 10, MUTED, bold=True, ha="center", w=0.09, h=0.025, name="Next best label")
text(0.930, 0.180, f"{mape_other:.2f}%", 19, "7A8594", bold=True, ha="center", w=0.095, h=0.045,
     name="Next best value")
text(0.930, 0.137, best_other_name, 8.5, MUTED, ha="center", w=0.09, h=0.02, name="Next best model")

# ---------- 底部重點列 ----------
card(0.010, 0.018, 0.980, 0.068, "Bottom strip", fill="EEF2F8", line=None, r=0.014)
bar = shape(MSO_SHAPE.PENTAGON, 0.010, 0.018, 0.430, 0.068, "Bottom message banner")
bar.adjustments[0] = 0.020 * W_IN / (0.068 * H_IN)
gradient(bar, NAVY, "2C4F8A")
text(0.022, 0.052, "From observed smiles and simulated references to a next-hour surface", 11, "FFFFFF",
     bold=True, w=0.40, name="Bottom message")
for xc, txt, c in [(0.475, "ViT across moneyness", BLUE), (0.645, "Bi-Mamba across expiries", RED),
                   (0.835, "Fuse before Bi-Mamba", PURPLE)]:
    circle(xc, 0.052, 0.25, c, f"Check: {txt}", label="✓", size=10)
    text(xc + 0.018, 0.052, txt, 11.5, INK, bold=True, w=0.16, name=f"Takeaway: {txt}")

out = os.path.join(OUT_DIR, "graphical_abstract.pptx")
prs.save(out)
print(f"saved {out}; assets in {ASSETS}; MAPE {mape_ours:.2f}% vs {best_other_name} {mape_other:.2f}%")
