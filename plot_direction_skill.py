"""方向預測能力的組合圖 -> call_result/model_comparison/direction_skill.png

(a) 累積 IC: 每小時的截面 rank IC (同一小時內「預測變化」與「實際變化」的 Spearman 相關) 依時間累加。
    斜率穩定向上 = 持續把「哪些格子漲比較多」排對; 向下 = 持續排反。驗證與測試接在一起, 虛線分界。
(b) 方向能力地圖: x = MCC (漲/跌二元分類的相關係數), y = 平均每小時 IC。空心 = 驗證, 實心 = 測試,
    箭頭由驗證指向測試。右上角 = 方向與排序都有能力; 原點附近 = 沒有方向資訊 (例如永遠猜漲)。
(c) 逐小時條碼: 每列一個模型, 每格一小時的 IC (紅 = 排對, 藍 = 排反), 依測試期平均 IC 由高到低排序。

方向的定義跟 direction_metrics.py 一樣: 變化 = 值 - 窗口內最後一筆報價, 只看實際有變動的格子。
compute() 與 draw_*() 也給 plot_call_put_merged.py 用 (call / put 並排的論文圖)。
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

import iv_common as ivc

# 只比 ViT / ViT-Mamba 與它們加了模擬曲面輸入 (MR) 的版本
MODELS = {"ViT": "vit_anchored", "ViT-Mamba": "vitmamba_anchored",
          "MR-ViT": "vit_anchored_fc", "MR-ViT-Mamba": "vitmambaae_anchored_fc"}
# 線尾與座標軸標籤直接標名稱, 不只靠顏色辨認
COLORS = {"MR-ViT-Mamba": "#C8102E", "ViT-Mamba": "#E08A00", "MR-ViT": "#7B4FA0", "ViT": "#1F6FB2"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e9e9e9"
MIN_CELLS = 10
# 字級 (論文用, 放大); 不放子圖標題, 只在左上角標 (a)(b)(c), 說明寫在 figure caption
FS_TICK, FS_LABEL, FS_ANNOT, FS_NOTE, FS_PANEL = 18, 21, 19, 17, 28
_FS_BASE = (FS_TICK, FS_LABEL, FS_ANNOT, FS_NOTE, FS_PANEL)
MS = 1.0  # 線寬 / 點大小 / 箭頭的倍率


def set_style(font=1.0, mark=1.0):
    """所有字級乘上 font、線與點乘上 mark (plot_call_put_merged.py 的論文圖用大字體)。預設 = 原本大小。"""
    global FS_TICK, FS_LABEL, FS_ANNOT, FS_NOTE, FS_PANEL, MS
    FS_TICK, FS_LABEL, FS_ANNOT, FS_NOTE, FS_PANEL = (f * font for f in _FS_BASE)
    MS = mark


def _mcc(pred_up, true_up):
    tp = np.sum(pred_up & true_up); tn = np.sum(~pred_up & ~true_up)
    fp = np.sum(pred_up & ~true_up); fn = np.sum(~pred_up & true_up)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def compute(target):
    """回傳 (ic, summ, order): ic = 每 (model, split, 小時) 的 rank IC; summ = 每 (model, split) 的 mcc / mean_ic;
    order = 依測試期 mean_ic 由高到低的模型順序。"""
    result_dir = f"{target}_result"
    data = ivc.load_data(target=target)  # put: data.X/M 是 put 曲面
    X, M = data.X.numpy(), data.M.numpy() > 0

    def frame(starts):
        th = np.array([i + ivc.SEQ_LEN for i in starts])
        tm = M[th]
        hi, h, w = np.nonzero(tm)
        last = np.full(tm.shape, np.nan)
        for k, t in enumerate(th):
            for lag in range(1, ivc.SEQ_LEN + 1):
                f = M[t - lag] & np.isnan(last[k])
                last[k][f] = X[t - lag][f]
        return th, hi, last[hi, h, w]

    ic_rows, summary = [], []
    for split, starts in [("val", data.val_starts), ("test", data.test_starts)]:
        th, hi, y_last = frame(starts)
        for name, d in MODELS.items():
            df = pd.read_csv(os.path.join(result_dir, d, f"{split}_predictions.csv"))
            a = df["actual"].to_numpy().astype(np.float32).astype(np.float64)
            p = df["predicted"].to_numpy().astype(np.float32).astype(np.float64)
            ok = np.isfinite(y_last) & (a != y_last)
            da, dp, hrs = (a - y_last)[ok], (p - y_last)[ok], hi[ok]
            for k in range(len(th)):
                m = hrs == k
                ic = np.nan
                if m.sum() >= MIN_CELLS and np.std(dp[m]) > 0 and np.std(da[m]) > 0:
                    ic = spearmanr(dp[m], da[m]).statistic
                ic_rows.append(dict(model=name, split=split, time=data.pivot.index[th[k]], ic=ic))
            summary.append(dict(model=name, split=split, mcc=_mcc(dp > 0, da > 0)))

    ic = pd.DataFrame(ic_rows)
    summ = pd.DataFrame(summary).merge(ic.groupby(["model", "split"])["ic"].mean().rename("mean_ic").reset_index())
    order = summ[summ.split == "test"].set_index("model")["mean_ic"].sort_values(ascending=False).index.tolist()
    return ic, summ, order


def cumulative_ic(ic, name):
    times = sorted(ic["time"].unique())
    return ic[ic.model == name].set_index("time")["ic"].reindex(times).fillna(0).cumsum()


def panel_letter(ax, letter, x=-0.07, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold",
            color=INK, ha="left", va="bottom")


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=FS_TICK)


def draw_cum_ic(ax, ic, order, ylim=None, label_dy=None, label_room=0.24, name_labels=True):
    """累積 IC 線圖。ylim 給定時用它 (call / put 並排時共用刻度)。
    name_labels=False: 線尾只標最終數值 (模型名稱改由整張圖的圖例說明)。"""
    label_dy = {"ViT": 12, "MR-ViT": -12} if label_dy is None else label_dy  # 終點很近的上下錯開
    times = sorted(ic["time"].unique())
    split_time = ic[ic.split == "test"]["time"].min()
    ax.axvspan(split_time, times[-1], color="#f4f4f4", zorder=0)
    for name in order[::-1]:  # 重點模型最後畫, 在最上層
        s = cumulative_ic(ic, name)
        ax.plot(s.index, s.values, color=COLORS[name], lw=4 * MS, solid_capstyle="round")
        text = f"{name}  {s.values[-1]:+.1f}" if name_labels else f"{s.values[-1]:+.1f}"
        ax.annotate(text, (s.index[-1], s.values[-1]), xytext=(10 * MS, label_dy.get(name, 0)),
                    textcoords="offset points", va="center", fontsize=FS_ANNOT, color=COLORS[name],
                    fontweight="bold" if name == "MR-ViT-Mamba" else None)
    ax.axhline(0, color="#9a9a9a", lw=1.2)
    ax.axvline(split_time, color="#9a9a9a", lw=1.2, ls=(0, (4, 3)))
    if ylim is not None:
        ax.set_ylim(*ylim)
    ylim = ax.get_ylim()
    ax.text(times[0], ylim[1], "  validation", va="top", fontsize=FS_LABEL, color=MUTED)
    ax.text(split_time, ylim[1], "  test", va="top", fontsize=FS_LABEL, color=MUTED)
    ax.set_xlim(times[0], times[-1] + (times[-1] - times[0]) * label_room)  # 右邊留位置給線尾標籤
    ax.set_ylabel("cumulative hourly rank IC", fontsize=FS_LABEL, color=INK)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.grid(axis="y", color=GRID)
    _clean(ax)


MAP_LABEL_OFFSETS = {"MR-ViT-Mamba": (0, 24, "center"), "MR-ViT": (-12, -18, "right"),
                     "ViT": (12, 10, "left"), "ViT-Mamba": (14, 6, "left")}


def draw_map(ax, summ, order, xlim=None, ylim=None, label_offsets=None, name_labels=True):
    """方向能力地圖 (x = MCC, y = mean IC)。xlim / ylim 給定時用它 (並排時共用刻度)。
    name_labels=False: 點旁不標模型名稱 (改由整張圖的圖例說明)。"""
    offsets = {**MAP_LABEL_OFFSETS, **(label_offsets or {})}
    ax.axhline(0, color="#9a9a9a", lw=1.2)
    ax.axvline(0, color="#9a9a9a", lw=1.2)
    piv = summ.set_index(["model", "split"])
    for name in order:
        (x0, y0), (x1, y1) = piv.loc[(name, "val"), ["mcc", "mean_ic"]], piv.loc[(name, "test"), ["mcc", "mean_ic"]]
        c = COLORS[name]
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.2 * MS, alpha=0.8,
                                                             shrinkA=9 * MS, shrinkB=9 * MS, mutation_scale=20 * MS))
        ax.scatter(x0, y0, s=200 * MS ** 2, facecolor="white", edgecolor=c, linewidth=2.8 * MS, zorder=3)
        ax.scatter(x1, y1, s=230 * MS ** 2, color=c, edgecolor="white", linewidth=2.2 * MS, zorder=4)
        if name_labels:
            dx, dy, ha = offsets.get(name, (12, 14, "left"))
            ax.annotate(name, (x1, y1), xytext=(dx, dy), textcoords="offset points", fontsize=FS_ANNOT, color=c,
                        ha=ha, va="center", fontweight="bold" if name == "MR-ViT-Mamba" else None)
    ax.text(0.98, 0.5, "direction and\nranking both\ninformative ↗", transform=ax.transAxes, ha="right",
            va="center", fontsize=FS_NOTE, color=MUTED)
    ax.text(0.03, 0.02, "ranking reversed", transform=ax.transAxes, ha="left", va="bottom", fontsize=FS_NOTE,
            color=MUTED)
    ax.scatter([], [], s=200 * MS ** 2, facecolor="white", edgecolor=INK, linewidth=2.8 * MS, label="validation")
    ax.scatter([], [], s=230 * MS ** 2, color=INK, edgecolor="white", label="test")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=FS_NOTE, frameon=False, handletextpad=0.3,
              borderaxespad=0.2)
    ax.set_xlabel("MCC (up / down)", fontsize=FS_LABEL, color=INK)
    ax.set_ylabel("mean hourly rank IC", fontsize=FS_LABEL, color=INK)
    ax.set_xlim(*(xlim or map_limits(summ)[0]))
    ax.set_ylim(*(ylim or map_limits(summ)[1]))
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(color=GRID)
    _clean(ax)


def map_limits(*summs):
    s = pd.concat(summs)
    return ((min(s["mcc"].min(), 0) - 0.035, s["mcc"].max() + 0.05),
            (s["mean_ic"].min() - 0.06, s["mean_ic"].max() + 0.09))


def ic_matrix(ic, order):
    times = sorted(ic["time"].unique())
    return np.vstack([ic[ic.model == n].set_index("time")["ic"].reindex(times).to_numpy() for n in order])


def draw_barcode(ax, ic, order, vmax=None, show_names=True):
    """逐小時 IC 條碼; 回傳 imshow 物件 (給 colorbar)。vmax 給定時用它 (並排時共用色階)。
    show_names=False: 不標 y 軸模型名稱 (並排時右欄跟左欄共用名稱)。"""
    times = sorted(ic["time"].unique())
    split_time = ic[ic.split == "test"]["time"].min()
    mat = ic_matrix(ic, order)
    vmax = np.nanpercentile(np.abs(mat), 95) if vmax is None else vmax
    im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    n_val = int((np.array(times) < split_time).sum())
    ax.axvline(n_val - 0.5, color="white", lw=6 * MS, zorder=5)  # 白色間隔分開驗證 / 測試
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order if show_names else [], fontsize=FS_ANNOT)
    for lab in ax.get_yticklabels():
        if lab.get_text() not in COLORS:  # show_names=False 時標籤是空字串
            continue
        lab.set_color(COLORS[lab.get_text()])
        if lab.get_text() == "MR-ViT-Mamba":
            lab.set_fontweight("bold")
    pos_share = [(ic[(ic.model == n) & (ic.split == "test")]["ic"] > 0).mean() for n in order]
    for r, sh in enumerate(pos_share):
        ax.text(len(times) + 2, r, f"{sh:.0%}", va="center", fontsize=FS_ANNOT, color=INK)
    ax.text(len(times) + 2, -0.6, "test\nIC > 0", va="bottom", fontsize=FS_NOTE, color=MUTED)
    ax.set_xticks([n_val / 2, n_val + (len(times) - n_val) / 2])
    ax.set_xticklabels(["validation hours", "test hours"], fontsize=FS_LABEL, color=MUTED)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    return im


def style_colorbar(cb):
    cb.set_label("hourly rank IC  (red = ordered correctly, blue = reversed)", fontsize=FS_NOTE + 1, color=INK)
    cb.ax.tick_params(labelsize=FS_TICK - 1, colors=MUTED)
    cb.outline.set_visible(False)


def main(target):
    out = os.path.join(f"{target}_result", "model_comparison", "direction_skill.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ic, summ, order = compute(target)

    fig = plt.figure(figsize=(22, 19), facecolor="white")
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.05], width_ratios=[1, 1.3], hspace=0.3, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    draw_cum_ic(ax, ic, order)
    panel_letter(ax, "a", x=-0.06, y=1.02)
    ax = fig.add_subplot(gs[1, 0])
    draw_map(ax, summ, order)
    panel_letter(ax, "b", x=-0.22, y=1.02)
    ax = fig.add_subplot(gs[1, 1])
    im = draw_barcode(ax, ic, order)
    style_colorbar(fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.1, aspect=30))
    panel_letter(ax, "c", x=-0.3, y=1.02)

    fig.subplots_adjust(left=0.08, right=0.93, top=0.96, bottom=0.05)
    fig.savefig(out, dpi=110)
    fig.savefig(out.replace(".png", ".pdf"))  # 向量版, 給 LaTeX 用
    plt.close(fig)
    print(summ.pivot(index="model", columns="split", values=["mcc", "mean_ic"]).loc[order].round(4))
    print(f"saved {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # python plot_direction_skill.py put -> put_result/
    assert TARGET in ("call", "put"), TARGET
    main(TARGET)
