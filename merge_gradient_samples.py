"""把兩個 test sample 的 MR-ViT-Mamba 預測 / input gradient 圖畫在同一張 (左 (I)、右 (II)), 字體放大給論文用。
直接讀 plot_input_gradients.py 存下來的 npz 重畫 (不用重算梯度), 內容跟單張 sample 圖一樣:
(a) 預測變化 ŷ − last quote (含 rank IC) (b) 實際變化 (c) ViT input gradient (d) Mamba input gradient。
輸出: call_result/vitmambaae_anchored_fc/gradient/mr_vit_mamba_input_gradient_sample_004_103.png / .pdf
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # put -> put_result/ (先跑 plot_input_gradients.py put)
assert TARGET in ("call", "put"), TARGET
DIR = os.path.join(f"{TARGET}_result", "vitmambaae_anchored_fc", "gradient")
SAMPLES = [4, 103]
LABELS = ["(I)", "(II)"]  # 子圖內已經有 (a)-(d), 外層用羅馬數字區分
FS_TICK, FS_LABEL, FS_TITLE, FS_SUP, FS_BIG = 20, 24, 25, 30, 40

d = np.load(os.path.join(DIR, "mr_vit_mamba_input_gradients.npz"))
tau, xg = d["tau"], d["x"]
EXTENT = [xg[0] - 0.025, xg[-1] + 0.025, tau[0] - 0.005, tau[-1] + 0.005]


def rank_ic(dp, da):
    ok = np.isfinite(dp) & np.isfinite(da) & (da != 0)
    if ok.sum() < 3 or np.std(dp[ok]) == 0 or np.std(da[ok]) == 0:
        return np.nan
    return spearmanr(dp[ok], da[ok]).statistic


def heat(fig, ax, img, title, cmap, label, vmin=None, vmax=None):
    # 數量級寫進 colorbar 標籤 (不用 colorbar 上方的 1e-4 小字, 那個會跟子圖標題重疊)
    # 有給 vmax 時 (a)(b) 共用色階, 數量級也照 vmax 取, 兩張才會是同一個 ×10^e
    e = int(np.floor(np.log10(vmax if vmax is not None else np.nanmax(np.abs(img)))))
    img = img / 10.0 ** e
    vmin = None if vmin is None else vmin / 10.0 ** e
    vmax = None if vmax is None else vmax / 10.0 ** e
    label = f"{label}  (×10$^{{{e}}}$)"
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#d9d9d9")  # 沒有報價的格子 = 淺灰
    im = ax.imshow(np.ma.masked_invalid(img), origin="lower", aspect="auto", cmap=cm, vmin=vmin, vmax=vmax,
                   extent=EXTENT, interpolation="nearest")
    ax.set_xlabel("x = ln(K/S)", fontsize=FS_LABEL)
    ax.set_ylabel("tau (years)", fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE, loc="left")
    ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
    ax.set_yticks([0.05, 0.10, 0.15, 0.20])
    ax.tick_params(labelsize=FS_TICK)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_label(label, fontsize=FS_LABEL - 2)
    cb.ax.tick_params(labelsize=FS_TICK - 2)


fig = plt.figure(figsize=(32, 15))
subfigs = fig.subfigures(1, 2, wspace=0.03)
for sf, k, lab in zip(subfigs, SAMPLES, LABELS):
    dpred = d["pred"][k] - d["last_quote"][k]
    dact = d["actual"][k] - d["last_quote"][k]
    lim = np.nanpercentile(np.abs(np.concatenate([dpred[np.isfinite(dpred)], dact[np.isfinite(dact)]])), 98)
    lim = max(float(lim), 1e-6)
    ic = rank_ic(dpred, dact)
    axes = sf.subplots(2, 2)
    heat(sf, axes[0, 0], dpred, f"(a) Predicted change (IC {ic:+.2f})", "RdBu_r", "ŷ − last quote", -lim, lim)
    heat(sf, axes[0, 1], dact, "(b) Actual change", "RdBu_r", "y − last quote", -lim, lim)
    heat(sf, axes[1, 0], d["vit"][k].sum(axis=(0, 1)), "(c) ViT input gradient", "magma", "Σ |∂ŷ/∂input|")
    heat(sf, axes[1, 1], d["mamba"][k], "(d) Mamba input gradient", "viridis", "‖∂ŷ/∂z‖")
    sf.subplots_adjust(left=0.11, right=0.95, top=0.88, bottom=0.08, wspace=0.55, hspace=0.42)
    sf.suptitle(f"Sample {k}", fontsize=FS_SUP, y=0.985)
    sf.text(0.01, 0.985, lab, fontsize=FS_BIG, fontweight="bold", va="top", ha="left")

out = os.path.join(DIR, "mr_vit_mamba_input_gradient_sample_004_103")
import time
for ext, kw in ((".png", dict(dpi=100)), (".pdf", {})):
    for i in range(10):  # Windows 上檔案被檢視器鎖住時 savefig 會丟 OSError, 稍等再試
        try:
            fig.savefig(out + ext, **kw)
            break
        except OSError:
            if i == 9:
                raise
            time.sleep(1.5)
plt.close(fig)
print(f"saved {out}.png (+ .pdf)")
