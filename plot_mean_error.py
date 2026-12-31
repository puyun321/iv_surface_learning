"""把 call_result/model_comparison/testing_figure 那 108 張逐 sample 誤差圖 (iv_curve_compare_sample_*.png)
整合成一張「平均誤差曲面」: 對每個 (tau, x) 格子, 取所有 test sample 的平均誤差。

  mean_error_surface.png      平均誤差 mean(predicted - actual): 看系統性偏差 (高估為正 / 低估為負)
  mean_abs_error_surface.png  平均絕對誤差 mean(|predicted - actual|): 看誤差大小

模型與版面跟 compare_models.py 的 PLOT_MODELS 一樣 (2x2)。直接用原始格點平均 (不像逐 sample 圖用
griddata 內插), 有報價次數少於 MIN_COUNT 的格子留白, 避免少數幾筆的平均值誤導。x 範圍同 X_PLOT_RANGE。
同一張圖的 6 個面板共用一個刻度與一條 colorbar (放在下方), 跟逐 sample 圖一致。
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.stdout.reconfigure(encoding="utf-8")

RESULT_DIR = "call_result"
OUT_DIR = os.path.join(RESULT_DIR, "model_comparison", "testing_figure")
PLOT_MODELS = {  # 顯示名稱 -> 結果資料夾 (跟 compare_models.PLOT_MODELS 同順序)
    "MR-ViT-Mamba": "vitmambaae_anchored_fc",
    "MR-ViT": "vit_anchored_fc",
    "ViT-Mamba": "vitmamba_anchored",
    "ViT": "vit_anchored",
}
X_PLOT_RANGE = (-0.4, 0.4)
VIEW_ELEV, VIEW_AZIM = 15, 45
MIN_COUNT = 10  # 一個格子至少要在這麼多個 test sample 裡有報價才畫


def load(model_dir):
    df = pd.read_csv(os.path.join(RESULT_DIR, model_dir, "test_predictions.csv"))
    df["sample"] = (df["tau"].diff() < 0).cumsum()
    df["tau"] = df["tau"].round(4)
    df["x"] = df["x"].round(4)
    df["err"] = df["predicted"] - df["actual"]
    return df


dfs = {name: load(d) for name, d in PLOT_MODELS.items()}
base = next(iter(dfs.values()))
for name, df in dfs.items():  # 各模型 test 列逐列對齊
    assert np.allclose(df[["tau", "x", "actual"]].to_numpy(), base[["tau", "x", "actual"]].to_numpy()), name
n_samples = base["sample"].nunique()

base = base[(base["x"] >= X_PLOT_RANGE[0] - 1e-9) & (base["x"] <= X_PLOT_RANGE[1] + 1e-9)]
taus = np.sort(base["tau"].unique())
xs = np.sort(base["x"].unique())
TAU, X = np.meshgrid(taus, xs)


def cell_surface(df, col):
    df = df[(df["x"] >= X_PLOT_RANGE[0] - 1e-9) & (df["x"] <= X_PLOT_RANGE[1] + 1e-9)]
    g = df.groupby(["tau", "x"])[col].agg(["mean", "count"])
    g.loc[g["count"] < MIN_COUNT, "mean"] = np.nan
    return g["mean"].unstack("tau").reindex(index=xs, columns=taus).to_numpy()  # (len(xs), len(taus))


def plot(kind):
    signed = kind == "mean_error"
    surfaces, overall = {}, {}
    for name, df in dfs.items():
        d = df.assign(v=df["err"] if signed else df["err"].abs())
        surfaces[name] = cell_surface(d, "v")
        overall[name] = float(d["v"].mean())

    # 共用刻度: 跟逐 sample 圖同一個規則 (各模型 98 百分位 |值| 的中位數), 超出的部分截在色條兩端
    p98 = [float(np.nanpercentile(np.abs(s), 98)) for s in surfaces.values()]
    vmax = max(float(np.median(p98)), 1e-6)
    vmin = -vmax if signed else 0.0
    cmap = "coolwarm" if signed else "viridis"

    n_cols = int(np.ceil(len(PLOT_MODELS) / 2))
    fig = plt.figure(figsize=(10 * n_cols, 16))
    FS_TITLE, FS_LABEL, FS_TICK = 24, 20, 16
    for pos, name in enumerate(PLOT_MODELS, start=1):
        ax = fig.add_subplot(2, n_cols, pos, projection="3d")
        z = np.clip(surfaces[name], vmin, vmax)
        surf = ax.plot_surface(TAU, X, z, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="none")
        ax.set_zlim(vmin * 1.1 if signed else 0, vmax * 1.1)
        ax.set_ylim(*X_PLOT_RANGE)
        ax.view_init(elev=VIEW_ELEV, azim=VIEW_AZIM)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.set_xlabel("tau", fontsize=FS_LABEL, labelpad=12)
        ax.set_ylabel("x", fontsize=FS_LABEL, labelpad=12)
        ax.tick_params(axis="both", labelsize=FS_TICK - 2)
        label = "mean error" if signed else "MAE"
        ax.set_title(f"{name}  (overall {label} {overall[name]:+.5f})" if signed
                     else f"{name}  (overall {label} {overall[name]:.5f})", fontsize=FS_TITLE - 4)

    what = "Mean error  mean(Predicted - Actual)" if signed else "Mean absolute error  mean(|Predicted - Actual|)"
    fig.suptitle(f"{what} per (tau, x) cell, averaged over all {n_samples} test samples", fontsize=FS_TITLE + 4)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.13, wspace=0.08, hspace=0.12)
    cax = fig.add_axes([0.3, 0.05, 0.4, 0.022])
    cb = fig.colorbar(surf, cax=cax, orientation="horizontal", extend="both" if signed else "max")
    cb.set_label("Mean (Predicted - Actual)" if signed else "Mean |Predicted - Actual|", fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK)
    out = os.path.join(OUT_DIR, f"{kind}_surface.png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"saved {out}  (shared scale ±{vmax:.4g})" if signed else f"saved {out}  (shared scale 0-{vmax:.4g})")
    for name in PLOT_MODELS:
        print(f"  {name:24s} overall {overall[name]:+.5f}  max|cell| {np.nanmax(np.abs(surfaces[name])):.5f}")


plot("mean_error")
plot("mean_abs_error")
