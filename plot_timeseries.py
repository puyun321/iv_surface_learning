"""Actual vs predicted 的時間序列比較 (test 期間, 逐小時), 補 3D 快照圖看不到的「隨時間怎麼偏離」:

1) call_result/iv_timeseries_cells.png
   挑幾個固定 (tau, x) 格子, 每格一張子圖: 上半是 actual 與各模型預測的 IV 走勢,
   下半是 predicted - actual。沒報價的小時是斷線 (不內插)。
2) call_result/iv_timeseries_summary.png
   (a) 每小時所有有報價格子的平均 IV: actual vs 各模型 (整張曲面的水準有沒有跟上)
   (b) 每小時的 RMSE (log 軸): 哪個時段、哪個模型誤差大
   (c) 每小時的平均誤差 (predicted - actual): 系統性高估/低估

列的順序跟 iv_common.save_predictions_csv 一樣是逐 (t,h,w) 掃過 mask, 所以用 test mask
就能把每一列對回 (小時, tau, x)。
"""
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

RESULT_DIR = "call_result"
MODEL_DIRS = {
    "ViT-Anchored": os.path.join(RESULT_DIR, "vit_anchored"),
    "Mamba-Anchored": os.path.join(RESULT_DIR, "mamba_anchored"),
    "CNN2D-Anchored": os.path.join(RESULT_DIR, "cnn_anchored"),
    "LSTM-Anchored": os.path.join(RESULT_DIR, "lstm_anchored"),
    "ViT-Mamba-Anchored": os.path.join(RESULT_DIR, "vitmamba_anchored"),
    "ViT": os.path.join(RESULT_DIR, "vit"),
    "Mamba": os.path.join(RESULT_DIR, "mamba"),
    "ViT-Mamba": os.path.join(RESULT_DIR, "vitmamba"),
    "ViT-Mamba-Anchored+FC": os.path.join(RESULT_DIR, "vitmamba_anchored_fc"),
    "Mamba-Anchored+FC": os.path.join(RESULT_DIR, "mamba_anchored_fc"),
    "ViT+FC": os.path.join(RESULT_DIR, "vit_fc"),
    "CNN2D+FC": os.path.join(RESULT_DIR, "cnn_fc"),
    "LSTM+FC": os.path.join(RESULT_DIR, "lstm_fc"),
    "ViT-Mamba-AE-Anchored": os.path.join(RESULT_DIR, "vitmambaae_anchored_fc"),
    "ViT-Mamba-AE": os.path.join(RESULT_DIR, "vitmambaae_fc"),
    "MR-ViT": os.path.join(RESULT_DIR, "vit_anchored_fc"),
}
# iv_timeseries_summary.png 只畫最後篩選出的 4 個模型: 顯示名稱 -> (MODEL_DIRS 的鍵, 顏色, 線型)
# 顏色跟 direction_skill.png 一致
SUMMARY_MODELS = {
    "MR-ViT-Mamba": ("ViT-Mamba-AE-Anchored", "#C8102E", "-"),
    "MR-ViT": ("MR-ViT", "#7B4FA0", "--"),
    "ViT-Mamba": ("ViT-Mamba-Anchored", "#E08A00", "-."),
    "ViT": ("ViT-Anchored", "#1F6FB2", ":"),
}
MODEL_COLORS = {
    "ViT-Anchored": "tab:blue", "Mamba-Anchored": "tab:green", "CNN2D-Anchored": "tab:red", "LSTM-Anchored": "tab:brown",
    "ViT-Mamba-Anchored": "tab:cyan", "ViT-Mamba": "tab:pink",
    "ViT": "tab:orange", "Mamba": "tab:purple",
    "ViT-Mamba-Anchored+FC": "navy", "Mamba-Anchored+FC": "tab:olive", "ViT+FC": "gold", "CNN2D+FC": "tab:gray", "LSTM+FC": "peru",
    "ViT-Mamba-AE-Anchored": "darkmagenta", "ViT-Mamba-AE": "crimson", "MR-ViT": "#7B4FA0",
}
# Anchored 幾條幾乎重疊, 用不同線型才看得出來是兩條
MODEL_STYLES = {"ViT-Anchored": "-", "Mamba-Anchored": "--", "CNN2D-Anchored": ":", "LSTM-Anchored": "-.",
                "ViT-Mamba-Anchored": (0, (5, 1, 1, 1)), "ViT": "-", "Mamba": "-", "ViT-Mamba": "-",
                "ViT-Mamba-Anchored+FC": (0, (3, 1)), "Mamba-Anchored+FC": (0, (1, 1)), "ViT+FC": "--", "CNN2D+FC": "--", "LSTM+FC": "--",
                "ViT-Mamba-AE-Anchored": (0, (2, 2)), "ViT-Mamba-AE": "-", "MR-ViT": (0, (4, 2))}
# test 期間 tau 0.02~0.12、x 0~0.35 幾乎每小時都有報價; x=0.4 在 tau 0.11 約 6 成有報價
CELL_TAUS = [0.03, 0.07, 0.11]
CELL_XS = [0.0, 0.2, 0.4]

# ---------- 把 CSV 的每一列對回 (小時, tau, x) ----------
data = ivc.load_data()
M = data.M.numpy() > 0
target_hours = [i + ivc.SEQ_LEN for i in data.test_starts]
times = data.pivot.index[target_hours]
target_mask = M[target_hours]  # (n_hours, H, W)
hour_idx, h_idx, w_idx = np.nonzero(target_mask)  # 跟 CSV 列順序一致

preds = {}
actual = None
for name, d in MODEL_DIRS.items():
    df = pd.read_csv(os.path.join(d, "test_predictions.csv"))
    assert len(df) == len(hour_idx), f"{name}: 列數跟 test mask 對不起來"
    assert np.allclose(df["tau"], data.tau_grid[h_idx]) and np.allclose(df["x"], data.x_grid[w_idx])
    if actual is None:
        actual = df["actual"].to_numpy()
    preds[name] = df["predicted"].to_numpy()


def to_grid(values):
    g = np.full(target_mask.shape, np.nan)
    g[hour_idx, h_idx, w_idx] = values
    return g


actual_grid = to_grid(actual)
pred_grids = {n: to_grid(v) for n, v in preds.items()}

date_fmt = mdates.DateFormatter("%m-%d\n%H:%M")

# ---------- 1) 固定格子的 IV 走勢 ----------
fig = plt.figure(figsize=(7 * len(CELL_XS), 5.5 * len(CELL_TAUS)))
outer = fig.add_gridspec(len(CELL_TAUS), len(CELL_XS), hspace=0.35, wspace=0.22)
for r, tau in enumerate(CELL_TAUS):
    h = int(np.argmin(np.abs(data.tau_grid - tau)))
    for c, x in enumerate(CELL_XS):
        w = int(np.argmin(np.abs(data.x_grid - x)))
        inner = outer[r, c].subgridspec(2, 1, height_ratios=[2.2, 1], hspace=0.05)
        ax = fig.add_subplot(inner[0])
        ax_err = fig.add_subplot(inner[1], sharex=ax)
        ax.plot(times, actual_grid[:, h, w], color="black", lw=2.2, label="Actual", zorder=5)
        for n in MODEL_DIRS:
            ax.plot(times, pred_grids[n][:, h, w], color=MODEL_COLORS[n], ls=MODEL_STYLES[n], lw=1.4, label=n)
            ax_err.plot(times, pred_grids[n][:, h, w] - actual_grid[:, h, w],
                        color=MODEL_COLORS[n], ls=MODEL_STYLES[n], lw=1.2)
        ax_err.axhline(0, color="black", lw=0.8)
        quoted = np.isfinite(actual_grid[:, h, w]).mean()
        ax.set_title(f"tau={data.tau_grid[h]:.2f}, x={data.x_grid[w]:+.2f}  (quoted {quoted:.0%} of hours)",
                     fontsize=13)
        ax.set_ylabel("IV")
        ax_err.set_ylabel("Pred - Actual")
        ax.tick_params(labelbottom=False)
        ax_err.xaxis.set_major_formatter(date_fmt)
        ax.grid(alpha=0.3)
        ax_err.grid(alpha=0.3)
handles, labels = fig.axes[0].get_legend_handles_labels()
fig.subplots_adjust(top=0.92)
fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=13, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("Test period: actual vs predicted IV at fixed (tau, x) cells", fontsize=18, y=0.99)
path = os.path.join(RESULT_DIR, "iv_timeseries_cells.png")
fig.savefig(path, dpi=110, bbox_inches="tight")
plt.close(fig)
print(f"saved {path}")

# ---------- 2) 整體摘要: 平均水準 / 每小時 RMSE / 每小時偏誤 ----------
n_hours = len(target_hours)


def per_hour(values):
    return np.bincount(hour_idx, weights=values, minlength=n_hours) / np.bincount(hour_idx, minlength=n_hours)


fig, axes = plt.subplots(3, 1, figsize=(16, 13), sharex=True)
axes[0].plot(times, per_hour(actual), color="black", lw=2.2, label="Actual", zorder=5)
for n, (key, col, ls) in SUMMARY_MODELS.items():
    err = preds[key] - actual
    axes[0].plot(times, per_hour(preds[key]), color=col, ls=ls, lw=1.6, label=n)
    axes[1].plot(times, np.sqrt(per_hour(err ** 2)), color=col, ls=ls, lw=1.6,
                 label=f"{n} (overall {np.sqrt((err ** 2).mean()):.5f})")
    axes[2].plot(times, per_hour(err), color=col, ls=ls, lw=1.6, label=n)
axes[0].set_ylabel("Mean IV over quoted cells")
axes[0].set_title("(a) Surface level per hour")
axes[1].set_yscale("log")
axes[1].set_ylabel("RMSE (log scale)")
axes[1].set_title("(b) Per-hour RMSE")
axes[2].axhline(0, color="black", lw=0.8)
axes[2].set_ylabel("Mean (Pred - Actual)")
axes[2].set_title("(c) Per-hour bias")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=11, ncol=5 if ax is not axes[1] else 2, loc="upper left")
axes[2].xaxis.set_major_formatter(date_fmt)
fig.suptitle("Test period: actual vs predicted over time", fontsize=18)
fig.tight_layout()
path = os.path.join(RESULT_DIR, "iv_timeseries_summary.png")
fig.savefig(path, dpi=110)
plt.close(fig)
print(f"saved {path}")
