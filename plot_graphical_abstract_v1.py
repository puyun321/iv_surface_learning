"""Graphical abstract (story line, 少字多圖):
  1 Every hour BTC options draw a new volatility surface  -> BTC 價格 + 一疊逐小時曲面卡片 (時間)
  2 MR-ViT-Mamba reads space + time                         -> 曲面上畫 ViT (沿 strike) / Mamba (沿 expiry) /
                                                               12 h 記憶 / mean-reverting 提示
  3 Forecast + explain                                       -> 預測 vs 實際變化; ViT / Mamba 梯度與逐小時梯度
全部用 test sample 4 的實際資料。輸出: F:/lab/my_paper/iv curve/graphical_abstract.png / .pdf
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from scipy.stats import spearmanr

import iv_common as ivc

OUT = r"F:\lab\my_paper\iv curve\graphical_abstract"
K = 4  # test sample
NAVY, ORANGE, RED, BLUE, INK, MUTED = "#12355b", "#e07b00", "#c8102e", "#1f6fb2", "#1d1d1d", "#6b6b6b"

data = ivc.load_data(forecast_inputs=True)
X, M = data.X.numpy(), data.M.numpy() > 0
PX, PM = data.PX.numpy(), data.PM.numpy() > 0
tau, xg = data.tau_grid, data.x_grid
start = data.test_starts[K]
t_target = start + ivc.SEQ_LEN


def full_surface(t):
    """call (x>=0) + put (x<0) 拼成一張; 沒報價 = NaN。"""
    return np.where(M[t], X[t], np.where(PM[t], PX[t], np.nan))


window = [full_surface(start + i) for i in range(ivc.SEQ_LEN)]
ROWS = np.where(np.isfinite(np.stack(window)).any((0, 2)))[0]       # 窗口內有報價的 tau 列
cur = window[-1][ROWS]
mr = data.FX[t_target - 1].numpy()
mr_img = np.where(mr[..., 1] > 0, mr[..., 0], np.nan)[ROWS]
vnorm = mcolors.Normalize(np.nanpercentile(cur, 2), np.nanpercentile(cur, 98))

g = np.load(os.path.join("call_result", "vitmambaae_anchored_fc", "gradient", "mr_vit_mamba_input_gradients.npz"))
dpred = g["pred"][K] - g["last_quote"][K]
dact = g["actual"][K] - g["last_quote"][K]
ok = np.isfinite(dpred) & np.isfinite(dact) & (dact != 0)
ic = spearmanr(dpred[ok], dact[ok]).statistic
rk = np.where(np.isfinite(dact).any(1))[0]
ck = np.where(np.isfinite(dact).any(0))[0]
lim = np.nanpercentile(np.abs(np.concatenate([dpred[ok], dact[ok]])), 95)
vit_sp = g["vit"][K].sum(axis=(0, 1))[ROWS]          # (H, W) 空間
vit_t = g["vit"][K].sum(axis=(1, 2, 3))               # (T,) 時間
mamba_sp = g["mamba"][K][ROWS]

spot = pd.read_csv(os.path.join("dataset", "Data", "deribit_btcusdc_1h.csv"), parse_dates=["datetime_utc"])
spot = spot.set_index("datetime_utc")["close"]
times = data.pivot.index
span = spot.loc[times[data.test_starts[0]]:times[min(t_target + 30, len(times) - 1)]]

# ================= 版面 =================
fig = plt.figure(figsize=(16, 6.4), facecolor="white")
bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)
bg.axis("off")

COLS = [(0.008, 0.300), (0.322, 0.330), (0.666, 0.326)]
TITLES = ["Every hour, a new\nvolatility surface", "MR-ViT-Mamba reads\nspace + time", "Forecast  +  explain"]
for (x0, w), title, n in zip(COLS, TITLES, "123"):
    bg.add_patch(FancyBboxPatch((x0, 0.02), w, 0.96, boxstyle="round,pad=0,rounding_size=0.02",
                                fc="#f6f8fb", ec="none"))
    bg.add_patch(plt.Circle((x0 + 0.03, 0.905), 0.028, color=NAVY))
    bg.text(x0 + 0.03, 0.905, n, ha="center", va="center", fontsize=20, color="white", fontweight="bold")
    bg.text(x0 + 0.068, 0.905, title, ha="left", va="center", fontsize=15.5, color=INK, fontweight="bold",
            linespacing=1.1)
for xa in (0.309, 0.653):
    bg.add_patch(FancyArrowPatch((xa - 0.006, 0.5), (xa + 0.012, 0.5),
                                 arrowstyle="simple,head_width=16,head_length=11", fc=NAVY, ec="none"))

# ---------- 1. BTC 價格 + 一疊逐小時曲面卡片 ----------
axp = fig.add_axes([0.035, 0.66, 0.255, 0.16])
axp.plot(span.index, span.values / 1000, color="#f2a900", lw=2.2)
axp.fill_between(span.index, span.values / 1000, span.values.min() / 1000 * 0.995, color="#f2a900", alpha=0.15)
axp.axvline(times[t_target], color=RED, lw=1.5, ls="--")
axp.text(span.index[0], span.values.max() / 1000, " BTC price", fontsize=12, fontweight="bold", va="top",
         color="#b07a00")
axp.axis("off")

ax3 = fig.add_axes([0.0, 0.04, 0.31, 0.62], projection="3d")
ax3.patch.set_alpha(0)
XX, TT = np.meshgrid(xg, tau[ROWS])
cmap_iv = plt.get_cmap("viridis").copy()
FR = [0, 3, 6, 9, 11]                                 # 畫幾張卡片 (t-11 ... t)
for j, i in enumerate(FR):
    img = window[i][ROWS]
    fc = cmap_iv(vnorm(np.nan_to_num(img, nan=np.nanmin(cur))))
    fc[~np.isfinite(img)] = mcolors.to_rgba("#dcdcdc")
    fc[..., 3] = 0.55 + 0.45 * j / (len(FR) - 1)
    ax3.plot_surface(XX, np.full_like(XX, j * 1.0), TT, facecolors=fc, rstride=1, cstride=1, shade=False,
                     linewidth=0, antialiased=False)
    lab = f"t−{ivc.SEQ_LEN - 1 - i}" if i < ivc.SEQ_LEN - 1 else "t"
    ax3.text(xg[-1] + 0.12, j * 1.0, tau[ROWS][0], lab, fontsize=11,
             color=INK if i == FR[-1] else MUTED, fontweight="bold" if i == FR[-1] else "normal")
ax3.view_init(elev=14, azim=-62)
ax3.set_box_aspect((1.0, 1.9, 0.75))
ax3.set_axis_off()
bg.text(0.155, 0.075, "strike  ×  expiry  ×  time", ha="center", fontsize=12.5, color=MUTED, style="italic")

# ---------- 2. 讀空間 + 時間 ----------
x0m = 0.365
for j, a in enumerate([0.18, 0.3, 0.45]):             # 後面的時間卡片影子 (12 h 記憶)
    off = (3 - j) * 0.012
    bg.add_patch(Rectangle((x0m + off, 0.19 + off), 0.20, 0.50, fc=plt.get_cmap("viridis")(0.35), ec="white",
                           lw=1.2, alpha=a))
axm = fig.add_axes([x0m, 0.19, 0.20, 0.50])
cm = cmap_iv.copy()
cm.set_bad("#dcdcdc")
axm.imshow(np.ma.masked_invalid(cur), origin="lower", aspect="auto", cmap=cm, norm=vnorm, interpolation="nearest")
axm.set_xticks([])
axm.set_yticks([])
for s in axm.spines.values():
    s.set_color("white")
    s.set_linewidth(2)
H_, W_ = cur.shape
row = H_ * 0.62                                       # ViT: 同一個 expiry 內任兩個 strike 互相 attention
for a, b, rad in [(2, 9, -0.45), (9, 15, -0.45), (4, 13, -0.35), (13, 17, -0.5)]:
    axm.add_patch(FancyArrowPatch((a, row), (b, row), arrowstyle="<|-|>", mutation_scale=11, color="white",
                                  lw=2.2, connectionstyle=f"arc3,rad={rad}"))
for c in (2, 4, 9, 13, 15, 17):
    axm.plot(c, row, "o", ms=7, mfc=BLUE, mec="white", mew=1.6)
col = W_ * 0.74                                       # Mamba: 同一個 strike 沿 expiry 雙向掃描
axm.add_patch(FancyArrowPatch((col, -0.3), (col, H_ - 0.7), arrowstyle="<|-|>", mutation_scale=16,
                              color=RED, lw=3.2))
for r in np.linspace(0.5, H_ - 1.5, 5):
    axm.plot(col, r, "s", ms=6.5, mfc=RED, mec="white", mew=1.4)
axm.set_xlim(-0.5, W_ - 0.5)
axm.set_ylim(-0.5, H_ - 0.5)

bg.text(x0m + 0.005, 0.145, "ViT  ↔\nacross strikes", ha="left", va="center", linespacing=1.15, fontsize=12.5, color=BLUE,
        fontweight="bold")
bg.text(x0m + 0.20, 0.145, "Mamba  ↕\nacross expiries", ha="right", va="center", fontsize=12.5, color=RED,
        fontweight="bold", linespacing=1.15)
bg.text(x0m + 0.118, 0.745, "12-hour memory", ha="center", va="center", fontsize=12.5, color="#3b6e8f",
        fontweight="bold")
axr = fig.add_axes([0.588, 0.33, 0.055, 0.15])        # mean-reverting 提示曲面
cmo = plt.get_cmap("Oranges").copy()
cmo.set_bad("#efe6dc")
axr.imshow(np.ma.masked_invalid(mr_img), origin="lower", aspect="auto", cmap=cmo, interpolation="nearest")
axr.set_xticks([])
axr.set_yticks([])
for s in axr.spines.values():
    s.set_color(ORANGE)
    s.set_linewidth(2)
bg.text(0.6155, 0.50, "mean-\nreverting\nhint (MR)", ha="center", va="bottom", fontsize=11.5, color=ORANGE,
        fontweight="bold", linespacing=1.1)
bg.add_patch(FancyArrowPatch((0.586, 0.40), (x0m + 0.203, 0.40), arrowstyle="-|>", mutation_scale=15,
                             color=ORANGE, lw=2.4))


# ---------- 3. 預測 + 解釋 ----------
def small_map(rect, img, cmap, title, tcol=INK, vmin=None, vmax=None, crop=None):
    ax = fig.add_axes(rect)
    c = plt.get_cmap(cmap).copy()
    c.set_bad("#e4e4e4")
    show = img if crop is None else img[crop]
    ax.imshow(np.ma.masked_invalid(show), origin="lower", aspect="auto", cmap=c, vmin=vmin, vmax=vmax,
              interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("white")
        s.set_linewidth(1.5)
    ax.set_title(title, fontsize=12.5, color=tcol, fontweight="bold", pad=3)
    return ax


crop = np.ix_(rk, ck)
small_map([0.700, 0.50, 0.085, 0.28], dpred, "RdBu_r", "forecast", vmin=-lim, vmax=lim, crop=crop)
small_map([0.800, 0.50, 0.085, 0.28], dact, "RdBu_r", "actual", vmin=-lim, vmax=lim, crop=crop)
bg.text(0.938, 0.70, "✓", ha="center", va="center", fontsize=34, color="#2e8b3a", fontweight="bold")
bg.text(0.938, 0.585, f"IC\n{ic:+.2f}", ha="center", va="center", fontsize=13, color="#2e8b3a",
        fontweight="bold", linespacing=1.1)
bg.add_patch(Rectangle((0.722, 0.452), 0.012, 0.024, fc="#b2182b", ec="none"))
bg.text(0.738, 0.464, "IV up", va="center", fontsize=11, color=MUTED)
bg.add_patch(Rectangle((0.800, 0.452), 0.012, 0.024, fc="#2166ac", ec="none"))
bg.text(0.816, 0.464, "IV down", va="center", fontsize=11, color=MUTED)

bg.text(0.683, 0.385, "why?", ha="left", fontsize=15, color=INK, fontweight="bold", style="italic")
small_map([0.700, 0.08, 0.075, 0.25], vit_sp, "magma", "ViT looks at", tcol=BLUE)
small_map([0.790, 0.08, 0.075, 0.25], mamba_sp, "viridis", "Mamba looks at", tcol=RED)
axt = fig.add_axes([0.885, 0.10, 0.09, 0.22])
share = vit_t / vit_t.sum()
axt.bar(np.arange(len(share)), share, color=["#3b6e8f"] * (len(share) - 1) + [RED], width=0.8)
axt.set_xticks([0, len(share) - 1])
axt.set_xticklabels(["t−11", "t"], fontsize=10.5)
axt.set_yticks([])
for s in ("top", "right", "left"):
    axt.spines[s].set_visible(False)
axt.set_facecolor("none")
axt.set_title("hours used", fontsize=12.5, color="#3b6e8f", fontweight="bold", pad=3)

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
print(f"saved {OUT}.png (+ .pdf); IC {ic:+.3f}; hour share last={share[-1]:.2f}")
