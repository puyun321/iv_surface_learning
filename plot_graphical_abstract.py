"""Graphical abstract v2 (參考 F:/lab/my_paper/iv curve/chatgpt.png 的風格: 標題 + 三段漸層 banner +
流動色帶 + 3D 曲面 + 指標卡片 + 底部重點列)。
  01 Observe the market        -> 實際 call/put IV 3D 曲面 (test sample 4) + BTC 價格 / 成交量
  02 Learn from two perspectives -> ViT (沿 moneyness) / MR 模擬曲面 -> 去噪 AE -> InfoNCE + cross-attn 融合 -> Bi-Mamba (沿 expiry)
  03 Forecast the next hour     -> t+1 預測曲面; Forecast = PALS anchor + learned correction; test MAPE 卡片
指標讀 call_result/model_comparison/mr_comparison.csv。舊版留在 plot_graphical_abstract_v1.py。
輸出: F:/lab/my_paper/iv curve/graphical_abstract.png / .pdf
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.path import Path
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch, Polygon, Rectangle

import iv_common as ivc

OUT = r"F:\lab\my_paper\iv curve\graphical_abstract"
K = 4  # test sample
NAVY, INK, MUTED = "#13294b", "#1d1d1d", "#5f6b7a"
BLUE, TEAL, PURPLE, ORANGE, RED, GREEN = "#2f6fd6", "#16a3a3", "#7b4fd6", "#f08a1c", "#e0453a", "#2e9a4a"

# ================= 資料 =================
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

S_in, S_out = fill_nan(cur), fill_nan(pred)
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

# ================= 畫布 =================
FW, FH = 16, 7.2
fig = plt.figure(figsize=(FW, FH), facecolor="white")
bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)
bg.axis("off")

IV_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "iv", ["#1b3a8a", "#2f6fd6", "#16a3a3", "#7fd17a", "#f6d743", "#f08a1c", "#d63a2f"])


def gradient_fill(patch, c0, c1, ax=bg, alpha=1.0, vertical=False, zorder=1):
    """用 imshow 做漸層, 再用 patch 裁切。"""
    ax.add_patch(patch)
    patch.set_facecolor("none")
    patch.set_edgecolor("none")
    x0, y0 = patch.get_path().vertices.min(0)
    x1, y1 = patch.get_path().vertices.max(0)
    cm = mcolors.LinearSegmentedColormap.from_list("g", [c0, c1])
    grad = np.linspace(0, 1, 256)
    grad = grad[:, None] if vertical else grad[None, :]
    im = ax.imshow(grad, extent=[x0, x1, y0, y1], origin="lower", aspect="auto", cmap=cm, alpha=alpha,
                   zorder=zorder, interpolation="bicubic")
    im.set_clip_path(patch)
    return im


def ribbon(p0, p1, w0, w1, c0, c1, alpha=0.55, zorder=0.5, bend=0.5):
    """從 p0 到 p1 的水平 S 形色帶 (寬度 w0 -> w1), 顏色 c0 -> c1 漸層。"""
    (x0, y0), (x1, y1) = p0, p1
    dx = (x1 - x0) * bend
    top = [(x0, y0 + w0 / 2), (x0 + dx, y0 + w0 / 2), (x1 - dx, y1 + w1 / 2), (x1, y1 + w1 / 2)]
    bot = [(x1, y1 - w1 / 2), (x1 - dx, y1 - w1 / 2), (x0 + dx, y0 - w0 / 2), (x0, y0 - w0 / 2)]
    verts = [top[0], *top[1:], bot[0], *bot[1:], top[0]]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
             Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    patch = PathPatch(Path(verts, codes), transform=bg.transData)
    bg.add_patch(patch)
    patch.set_facecolor("none")
    patch.set_edgecolor("none")
    ys = [v[1] for v in verts]
    cm = mcolors.LinearSegmentedColormap.from_list("r", [c0, c1])
    im = bg.imshow(np.linspace(0, 1, 256)[None, :], extent=[x0, x1, min(ys), max(ys)], origin="lower",
                   aspect="auto", cmap=cm, alpha=alpha, zorder=zorder, interpolation="bicubic")
    im.set_clip_path(patch)


def card(x, y, w, h, ec="#d9dee7", fc="white", lw=1.2, r=0.012, z=2):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, mutation_aspect=FW / FH))


def chevron(x, y, w, h, c0, c1, num, text, first=False):
    tip = 0.014
    pts = [(x, y), (x + w - tip, y), (x + w, y + h / 2), (x + w - tip, y + h), (x, y + h)]
    if not first:
        pts.append((x + tip, y + h / 2))
    gradient_fill(Polygon(pts, closed=True, transform=bg.transData), c0, c1, zorder=3)
    bg.text(x + (0.012 if first else 0.024), y + h / 2, num, color="white", fontsize=17, fontweight="bold",
            va="center", ha="left", zorder=4, style="italic")
    bg.text(x + (0.048 if first else 0.060), y + h / 2, text, color="white", fontsize=14, fontweight="bold",
            va="center", ha="left", zorder=4)


def surface3d(rect, Z, cmap=IV_CMAP, norm=vnorm, elev=24, azim=-58, labels=True, z=5):
    ax = fig.add_axes(rect, projection="3d", zorder=z)
    ax.patch.set_alpha(0)
    XX, TT = np.meshgrid(xg, tau[ROWS])
    ax.plot_surface(XX, TT, Z, facecolors=cmap(norm(Z)), rstride=1, cstride=1, shade=False, linewidth=0.25,
                    edgecolor=(1, 1, 1, 0.35), antialiased=True)
    ax.contourf(XX, TT, Z, zdir="z", offset=Z.min() - 0.35 * np.ptp(Z), cmap=cmap, norm=norm, alpha=0.35,
                levels=14)
    ax.set_zlim(Z.min() - 0.35 * np.ptp(Z), Z.max())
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
        ax.set_xlabel("Moneyness", fontsize=10.5, labelpad=-12, color=INK)
        ax.set_ylabel("Time to expiry", fontsize=10.5, labelpad=-12, color=INK)
        ax.set_zlabel("IV", fontsize=10.5, labelpad=-14, color=INK)
    return ax


# ---------- 標題 ----------
bg.text(0.5, 0.955, "Forecasting BTC implied-volatility surfaces", ha="center", va="center", fontsize=23,
        fontweight="bold", color=NAVY)
bg.add_patch(FancyBboxPatch((0.445, 0.887), 0.110, 0.036, boxstyle="round,pad=0,rounding_size=0.018",
                            fc="#ece6fb", ec="none", zorder=2, mutation_aspect=FH / FW * 2.2))
bg.text(0.5, 0.905, "MR-ViT-Mamba", ha="center", va="center", fontsize=14, fontweight="bold", color=PURPLE,
        zorder=3)

# ---------- 三段 banner ----------
HB_Y, HB_H = 0.815, 0.055
chevron(0.010, HB_Y, 0.235, HB_H, "#1f5fbf", "#38a3d9", "01", "Observe the market", first=True)
chevron(0.240, HB_Y, 0.525, HB_H, "#4b4fc9", "#9b59d9", "02", "Learn from two perspectives")
chevron(0.760, HB_Y, 0.230, HB_H, "#e0453a", "#f39a2b", "03", "Forecast the next hour")

# ---------- 底部重點列 ----------
card(0.010, 0.018, 0.980, 0.068, ec="none", fc="#eef2f8", r=0.014, z=1)
bar = Polygon([(0.010, 0.018), (0.420, 0.018), (0.440, 0.052), (0.420, 0.086), (0.010, 0.086)],
              closed=True, transform=bg.transData)
gradient_fill(bar, NAVY, "#2c4f8a", zorder=2)
bg.text(0.022, 0.052, "From observed smiles and simulated references to a next-hour surface", color="white",
        fontsize=11, fontweight="bold", va="center", zorder=3)
for xc, txt, c in [(0.475, "ViT across moneyness", BLUE), (0.645, "Bi-Mamba across expiries", RED),
                   (0.835, "Fuse before Bi-Mamba", PURPLE)]:
    bg.scatter([xc], [0.052], s=260, color=c, zorder=3)
    bg.text(xc, 0.051, "✓", color="white", fontsize=11, fontweight="bold", ha="center", va="center", zorder=4)
    bg.text(xc + 0.018, 0.052, txt, color=INK, fontsize=11.5, fontweight="bold", va="center", zorder=3)

# ---------- 01 觀察市場 ----------
card(0.010, 0.105, 0.225, 0.695, ec="#d6e4f5", fc="#f7faff", r=0.016, z=0.2)
bg.text(0.022, 0.770, "Observed call / put IV", fontsize=13, fontweight="bold", color=INK, va="center")
bg.text(0.022, 0.738, f"Past {ivc.SEQ_LEN} hours + market activity", fontsize=10.5, color=MUTED, va="center")
surface3d([-0.012, 0.28, 0.27, 0.47], S_in)

for k_, (col, lab, color) in enumerate([("close", "Price", "#f2a900"), ("volume", "Volume", "#5b7db8")]):
    y0 = 0.225 - k_ * 0.085
    card(0.022, y0 - 0.005, 0.200, 0.075, ec="#e1e7f0", fc="white", r=0.01, z=1)
    bg.text(0.030, y0 + 0.035, lab, fontsize=10, fontweight="bold", color=INK, va="center", zorder=3)
    ax_ = fig.add_axes([0.085, y0 + 0.004, 0.130, 0.060], zorder=3)
    v = span[col].values
    if col == "close":
        ax_.plot(np.arange(len(v)), v, color=color, lw=1.8)
        ax_.fill_between(np.arange(len(v)), v, v.min(), color=color, alpha=0.18)
        ax_.axvspan(len(v) - ivc.SEQ_LEN, len(v) - 1, color=BLUE, alpha=0.10, lw=0)
    else:
        ax_.bar(np.arange(len(v)), v, color=color, width=0.8)
        ax_.bar(np.arange(len(v))[-ivc.SEQ_LEN:], v[-ivc.SEQ_LEN:], color=BLUE, width=0.8)
    ax_.set_xlim(0, len(v) - 1)
    ax_.axis("off")

# ---------- 02 雙路學習 ----------
# 色帶: 上路 (ViT) / 下路 (MR -> AE)
ribbon((0.225, 0.56), (0.305, 0.635), 0.075, 0.075, "#7fb2f0", "#4f8be0", alpha=0.55)
ribbon((0.225, 0.45), (0.305, 0.315), 0.045, 0.060, "#f6c27a", ORANGE, alpha=0.50)
ribbon((0.425, 0.635), (0.490, 0.50), 0.070, 0.055, "#4f8be0", "#8b6fe0", alpha=0.45)
ribbon((0.535, 0.300), (0.565, 0.43), 0.050, 0.045, ORANGE, "#b07ad9", alpha=0.45, bend=0.6)
ribbon((0.635, 0.50), (0.665, 0.50), 0.070, 0.070, "#8b6fe0", "#e06a6a", alpha=0.45)
ribbon((0.750, 0.50), (0.790, 0.50), 0.070, 0.090, "#e06a6a", "#f39a2b", alpha=0.45)

# PALS anchor (虛線, 繞過上方)
bg.add_patch(FancyArrowPatch((0.215, 0.700), (0.790, 0.700), connectionstyle="arc3,rad=-0.10",
                             arrowstyle="-|>", mutation_scale=18, color=GREEN, lw=2.2, ls=(0, (5, 3)), zorder=2))
card(0.448, 0.735, 0.104, 0.038, ec=GREEN, fc="white", r=0.012, z=3, lw=1.5)
bg.text(0.500, 0.754, "PALS anchor", ha="center", va="center", fontsize=11.5, fontweight="bold", color=GREEN,
        zorder=4)

# ViT 卡
card(0.305, 0.545, 0.120, 0.170, ec="#9cc0f0", fc="white", z=2)
bg.text(0.365, 0.690, "ViT: learn the smile", ha="center", va="center", fontsize=11, fontweight="bold",
        color=BLUE, zorder=3)
for j in range(3):  # 一疊 patch (同一個 expiry 的 strike token)
    off = j * 0.007
    axv = fig.add_axes([0.318 + off, 0.565 + off, 0.080, 0.090], zorder=3 + j)
    axv.imshow(np.ma.masked_invalid(window[-3 + j][ROWS]), origin="lower", aspect="auto", cmap=IV_CMAP,
               norm=vnorm, interpolation="nearest", alpha=0.95)
    axv.set_xticks([])
    axv.set_yticks([])
    for s in axv.spines.values():
        s.set_color("white")
        s.set_linewidth(1.5)
    if j == 2:
        H_, W_ = cur.shape
        for yy in (H_ * 0.3, H_ * 0.7):
            axv.add_patch(FancyArrowPatch((1, yy), (W_ - 2, yy), arrowstyle="<|-|>", mutation_scale=9,
                                          color="white", lw=1.8))
bg.text(0.365, 0.553, "attention across moneyness", ha="center", va="center", fontsize=8.5, color=MUTED,
        zorder=6)

# MR 模擬曲面 卡
card(0.305, 0.225, 0.120, 0.185, ec="#f5c48a", fc="white", z=2)
bg.text(0.365, 0.385, "Mean-reverting", ha="center", va="center", fontsize=11, fontweight="bold", color=ORANGE,
        zorder=3)
bg.text(0.365, 0.362, "references (t+1)", ha="center", va="center", fontsize=10, color=ORANGE, zorder=3)
mr_fill = fill_nan(mr_img)
surface3d([0.300, 0.205, 0.13, 0.17], mr_fill, cmap=plt.get_cmap("YlOrRd"),
          norm=mcolors.Normalize(np.percentile(mr_fill, 2), np.percentile(mr_fill, 98)), elev=26, labels=False,
          z=6)

# 去噪 AE (沙漏)
card(0.435, 0.225, 0.100, 0.185, ec="#f5c48a", fc="#fffaf3", z=2)
bg.text(0.485, 0.385, "Denoising", ha="center", va="center", fontsize=11, fontweight="bold", color=ORANGE,
        zorder=3)
bg.text(0.485, 0.362, "autoencoder", ha="center", va="center", fontsize=11, fontweight="bold", color=ORANGE,
        zorder=3)
cx, cy = 0.485, 0.290
enc = Polygon([(cx - 0.038, cy - 0.045), (cx - 0.008, cy - 0.013), (cx - 0.008, cy + 0.013),
               (cx - 0.038, cy + 0.045)], closed=True, transform=bg.transData)
dec = Polygon([(cx + 0.038, cy - 0.045), (cx + 0.008, cy - 0.013), (cx + 0.008, cy + 0.013),
               (cx + 0.038, cy + 0.045)], closed=True, transform=bg.transData)
gradient_fill(enc, "#fbd7a6", ORANGE, zorder=3)
gradient_fill(dec, ORANGE, "#fbd7a6", zorder=3)
bg.add_patch(Rectangle((cx - 0.006, cy - 0.011), 0.012, 0.022, fc="#b85c00", ec="none", zorder=4))
for k_ in range(14):  # 輸入端雜訊點
    rng = np.random.default_rng(k_)
    bg.plot(cx - 0.046 + rng.uniform(-0.004, 0.004), cy + rng.uniform(-0.04, 0.04), ".", ms=3, color="#9a6a2a",
            zorder=4)
bg.text(cx, 0.237, "code", ha="center", fontsize=8.5, color=MUTED, zorder=4)
ribbon((0.425, 0.300), (0.435, 0.300), 0.045, 0.045, ORANGE, ORANGE, alpha=0.5)

# 融合
card(0.490, 0.420, 0.145, 0.165, ec="#b9a3ec", fc="white", z=2, lw=1.5)
bg.text(0.5625, 0.560, "Align + fuse", ha="center", va="center", fontsize=12.5, fontweight="bold",
        color=PURPLE, zorder=3)
bg.text(0.5625, 0.533, "InfoNCE · cross-attention", ha="center", va="center", fontsize=9.5, color=MUTED, zorder=3)
# 小小 attention 矩陣
rng = np.random.default_rng(3)
att = rng.random((6, 6)) ** 3 + np.eye(6) * 1.2
axa = fig.add_axes([0.540, 0.435, 0.045, 0.085], zorder=4)
axa.imshow(att, cmap=mcolors.LinearSegmentedColormap.from_list("p", ["#f3eefe", PURPLE]), interpolation="nearest")
axa.set_xticks([])
axa.set_yticks([])
for s in axa.spines.values():
    s.set_color("#b9a3ec")
bg.text(0.535, 0.478, "ViT", ha="right", va="center", fontsize=8.5, color=BLUE, fontweight="bold", zorder=4)
bg.text(0.590, 0.478, "AE", ha="left", va="center", fontsize=8.5, color=ORANGE, fontweight="bold", zorder=4)

# Bi-Mamba
card(0.665, 0.300, 0.085, 0.390, ec="#f0a8a2", fc="white", z=2, lw=1.5)
bg.text(0.7075, 0.660, "Bi-Mamba", ha="center", va="center", fontsize=12.5, fontweight="bold", color=RED,
        zorder=3)
bg.text(0.7075, 0.625, "learn the\nterm structure", ha="center", va="center", fontsize=9.5, color=MUTED,
        zorder=3, linespacing=1.1)
for j in range(5):  # 沿 expiry 的切片
    yy = 0.335 + j * 0.048
    gradient_fill(FancyBboxPatch((0.680, yy), 0.040, 0.034, boxstyle="round,pad=0,rounding_size=0.006",
                                 transform=bg.transData, mutation_aspect=FW / FH),
                  "#fbd3cf", "#e0453a", zorder=3)
bg.add_patch(FancyArrowPatch((0.735, 0.330), (0.735, 0.580), arrowstyle="<|-|>", mutation_scale=14, color=RED,
                             lw=2.2, zorder=4))
bg.text(0.700, 0.307, "expiry", ha="center", fontsize=8.5, color=MUTED, zorder=4)

# ---------- 03 預測 ----------
card(0.765, 0.105, 0.225, 0.695, ec="#f6d3cc", fc="#fffaf8", r=0.016, z=0.2)
bg.text(0.777, 0.770, "Next-hour IV surface", fontsize=13, fontweight="bold", color=INK, va="center")
bg.text(0.777, 0.738, "t  →  t + 1 h", fontsize=10.5, color=MUTED, va="center")
surface3d([0.752, 0.33, 0.25, 0.42], S_out)

card(0.778, 0.268, 0.200, 0.050, ec="#f3b6ae", fc="white", r=0.012, z=3)
bg.text(0.878, 0.293, "Forecast = PALS anchor + learned correction", ha="center", va="center", fontsize=8.8,
        fontweight="bold", color=INK, zorder=4)

card(0.778, 0.118, 0.098, 0.135, ec="none", fc="#fde6e3", r=0.012, z=3)
bg.text(0.827, 0.225, "Test MAPE", ha="center", va="center", fontsize=10, fontweight="bold", color=RED, zorder=4)
bg.text(0.827, 0.180, f"{mape_ours:.2f}%", ha="center", va="center", fontsize=19, fontweight="bold", color=RED,
        zorder=4)
bg.text(0.827, 0.137, "MR-ViT-Mamba", ha="center", va="center", fontsize=8.5, color=MUTED, zorder=4)
card(0.882, 0.118, 0.096, 0.135, ec="#e3e3e3", fc="white", r=0.012, z=3)
bg.text(0.930, 0.225, "Next best", ha="center", va="center", fontsize=10, fontweight="bold", color=MUTED,
        zorder=4)
bg.text(0.930, 0.180, f"{mape_other:.2f}%", ha="center", va="center", fontsize=19, fontweight="bold",
        color="#7a8594", zorder=4)
bg.text(0.930, 0.137, best_other_name, ha="center", va="center", fontsize=8.5, color=MUTED, zorder=4)

for ext, kw in ((".png", dict(dpi=300)), (".pdf", {})):
    for i in range(10):
        try:
            fig.savefig(OUT + ext, **kw)
            break
        except OSError:
            if i == 9:
                raise
            time.sleep(1.5)
plt.close(fig)
print(f"saved {OUT}.png (+ .pdf); MAPE ours {mape_ours:.2f}% vs {best_other_name} {mape_other:.2f}%")
