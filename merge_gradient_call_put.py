"""同一個 test sample 的 call 與 put MR-ViT-Mamba 預測 / input gradient 放在同一張圖, 方便論文裡逐一討論同一個小時。
兩邊的 sample 編號對到同一個目標小時 (test_hours 相同, 下面會 assert)。
直接讀 plot_input_gradients.py call / put 存的 npz 重畫。版面 (論文用大字體, 跟 split_metrics / direction_skill 一樣):
  欄 = (i) call / (ii) put; 列 = (a) 預測變化 ŷ − last quote (含 rank IC) (b) 實際變化 (c) ViT input gradient
  (d) Mamba input gradient。同一欄共用 x 軸 (刻度只標在最下排), 同一列共用 y 軸 (刻度只標在左欄)。

色階: (a)(b) 每欄一個 (call 與 put 的變化幅度可差到 7 倍, 共用的話 call 會幾乎全白), colorbar 跨 (a)(b) 兩列;
      (c)(d) call / put 共用 (同一個架構、同一個目標純量, 大小可以直接比), colorbar 在右欄右邊。
      數量級 (×10^e) 標在 colorbar 上方。
輸出: F:/lab/my_paper/iv curve/figure/input_gradient_sample_<k>_call_put.png
用法: python merge_gradient_call_put.py [sample ...]   (預設 4 103)
"""
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")

SAMPLES = [int(a) for a in sys.argv[1:]] or [4, 103]
OUT_DIR = r"F:\lab\my_paper\iv curve\figure"
TARGETS = ("call", "put")
COL_TITLES = {"call": "(i)  Call IV surface", "put": "(ii)  Put IV surface"}
ROW_TITLES = ["Predicted change", "Actual change", "ViT input gradient", "Mamba input gradient"]
FS_TICK, FS_LABEL, FS_TITLE, FS_COL, FS_SUP = 27, 30, 36, 42, 38
INK = "#222222"

# 版面 (英吋)
W = 21.0
LEFT = 1.8                        # y 軸標題 + 刻度
CB_PAD, CB_W = 0.15, 0.3
GAP_MID = CB_PAD + CB_W + 1.45    # call 欄右邊: colorbar + 刻度 + 間隔
RIGHT = CB_PAD + CB_W + 1.15      # put 欄右邊: colorbar + 刻度
PANEL_W = (W - LEFT - GAP_MID - RIGHT) / 2
PANEL_H = 3.6
TOP, ROW_GAP, BOTTOM = 2.45, 0.85, 1.2
H = TOP + 4 * PANEL_H + 3 * ROW_GAP + BOTTOM

D = {t: np.load(os.path.join(f"{t}_result", "vitmambaae_anchored_fc", "gradient", "mr_vit_mamba_input_gradients.npz"))
     for t in TARGETS}
assert np.array_equal(D["call"]["test_hours"], D["put"]["test_hours"]), "call / put 的 test sample 沒有對到同一個小時"
tau, xg = D["call"]["tau"], D["call"]["x"]
EXTENT = [xg[0] - 0.025, xg[-1] + 0.025, tau[0] - 0.005, tau[-1] + 0.005]


def rank_ic(dp, da):
    ok = np.isfinite(dp) & np.isfinite(da) & (da != 0)
    if ok.sum() < 3 or np.std(dp[ok]) == 0 or np.std(da[ok]) == 0:
        return np.nan
    return spearmanr(dp[ok], da[ok]).statistic


def box(x0, y0, w, h):
    """英吋 -> figure 座標 (x0, y0 = 左下角)。"""
    return [x0 / W, y0 / H, w / W, h / H]


def col_x(c):
    return LEFT + c * (PANEL_W + GAP_MID)


def row_y(r):
    """第 r 列 (0 = 最上排) 子圖的下邊界 (英吋)。"""
    return BOTTOM + (3 - r) * (PANEL_H + ROW_GAP)


def heat(ax, img, cmap, vmin, vmax, e):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#d9d9d9")  # 沒有報價的格子 = 淺灰
    im = ax.imshow(np.ma.masked_invalid(img / 10.0 ** e), origin="lower", aspect="auto", cmap=cm,
                   vmin=vmin / 10.0 ** e, vmax=vmax / 10.0 ** e, extent=EXTENT, interpolation="nearest")
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2", "0.4"])
    ax.set_yticks([0.05, 0.10, 0.15, 0.20])
    ax.tick_params(labelsize=FS_TICK, length=7, width=1.3)
    return im


def colorbar(fig, im, cax_box, e):
    cax = fig.add_axes(cax_box)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    cb.ax.tick_params(labelsize=FS_TICK, length=6)
    # 數量級標在 colorbar 右上 (刻度數字的正上方), 不跟子圖標題擠在同一個位置
    cb.ax.text(0.6, 1.0, f"×10$^{{{e}}}$", transform=cb.ax.transAxes, ha="left", va="bottom", fontsize=FS_TICK)
    cb.outline.set_linewidth(0.8)


def exponent(v):
    return int(np.floor(np.log10(v)))


def save(fig, out):
    for i in range(10):  # Windows 上檔案被檢視器鎖住時 savefig 會丟 OSError, 稍等再試
        try:
            fig.savefig(out + ".png", dpi=110)  # 論文資料夾只放 png
            return
        except OSError:
            if i == 9:
                raise
            time.sleep(1.5)


for k in SAMPLES:
    hour = str(D["call"]["test_hours"][k])[:16]
    vit = {t: D[t]["vit"][k].sum(axis=(0, 1)) for t in TARGETS}
    mamba = {t: D[t]["mamba"][k] for t in TARGETS}
    vit_max = max(float(v.max()) for v in vit.values())
    mamba_max = max(float(v.max()) for v in mamba.values())
    e_vit, e_mamba = exponent(vit_max), exponent(mamba_max)

    fig = plt.figure(figsize=(W, H), facecolor="white")
    for c, t in enumerate(TARGETS):
        d = D[t]
        dpred = d["pred"][k] - d["last_quote"][k]
        dact = d["actual"][k] - d["last_quote"][k]
        lim = np.nanpercentile(np.abs(np.concatenate([dpred[np.isfinite(dpred)], dact[np.isfinite(dact)]])), 98)
        lim = max(float(lim), 1e-6)
        e_chg = exponent(lim)
        ic = rank_ic(dpred, dact)
        x0 = col_x(c)
        axes = [fig.add_axes(box(x0, row_y(r), PANEL_W, PANEL_H)) for r in range(4)]
        im_ab = heat(axes[0], dpred, "RdBu_r", -lim, lim, e_chg)
        heat(axes[1], dact, "RdBu_r", -lim, lim, e_chg)
        im_c = heat(axes[2], vit[t], "magma", 0, vit_max, e_vit)
        im_d = heat(axes[3], mamba[t], "viridis", 0, mamba_max, e_mamba)

        # rank IC 標在 (a) 沒有報價的角落 (call 報價在 x >= 0 -> 左上; put 在 x <= 0 -> 右上)
        left_corner = t == "call"
        axes[0].text(0.025 if left_corner else 0.975, 0.95, f"rank IC {ic:+.2f}", transform=axes[0].transAxes,
                     ha="left" if left_corner else "right", va="top", fontsize=FS_TICK - 4, color=INK,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9a9a9a", lw=1))
        cb_x = x0 + PANEL_W + CB_PAD
        colorbar(fig, im_ab, box(cb_x, row_y(1), CB_W, 2 * PANEL_H + ROW_GAP), e_chg)  # (a)(b) 共用, 跨兩列
        if c == 1:  # (c)(d) call / put 共用色階, colorbar 只放右欄
            colorbar(fig, im_c, box(cb_x, row_y(2), CB_W, PANEL_H), e_vit)
            colorbar(fig, im_d, box(cb_x, row_y(3), CB_W, PANEL_H), e_mamba)

        for r, ax in enumerate(axes):
            ax.set_title(f"$\\bf{{({'abcd'[r]})}}$  {ROW_TITLES[r]}", fontsize=FS_TITLE, loc="left", color=INK,
                         pad=14)
            if c == 0:
                ax.set_ylabel("τ (years)", fontsize=FS_LABEL, color=INK)
            else:
                ax.tick_params(labelleft=False)
            if r == 3:
                ax.set_xlabel("x = ln(K/S)", fontsize=FS_LABEL, color=INK)
            else:
                ax.tick_params(labelbottom=False)
        fig.text((x0 + PANEL_W / 2) / W, (row_y(0) + PANEL_H + 0.95) / H, COL_TITLES[t], ha="center", va="bottom",
                 fontsize=FS_COL, fontweight="bold", color=INK)
        print(f"sample {k} {t}: rank IC {ic:+.3f}")
    fig.text(0.5, 1 - 0.15 / H, f"Sample {k}  (target hour {hour})", ha="center", va="top", fontsize=FS_SUP,
             color=INK)
    out = os.path.join(OUT_DIR, f"input_gradient_sample_{k:03d}_call_put")
    save(fig, out)
    plt.close(fig)
    print(f"saved {out}.png  ({W:.0f} x {H:.1f} in)")
