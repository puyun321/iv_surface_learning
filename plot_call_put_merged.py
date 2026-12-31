"""Call / put 並排的論文圖 (左欄 call, 右欄 put), 輸出到 F:/lab/my_paper/iv curve/:

  direction_skill.png  每列一種圖: 累積 IC / 方向能力地圖 / 逐小時 IC 條碼 (同 plot_direction_skill.py)
  split_metrics.png    每列一個指標: MAE / MAPE / WAPE / MedAE 的驗證 vs 測試 dumbbell
                       (同 plot_split_metrics.py, 讀 <target>_result/model_comparison/split_metrics.csv);
                       最下面兩列是 benchmark: MR 模擬曲面本身直接當預測 (sim_benchmark.py), 灰色斜體標籤

同一列 = 同一種圖, call / put 用同一個字母 (a)(b)...; 欄用 (i) call / (ii) put 區分。同一列共用刻度 (y 軸、x 軸、色階), 可以直接比大小。兩欄都只放 put 有訓練的 4 個模型。
先跑過 sim_benchmark.py 與 plot_split_metrics.py (call / put) 產生 split_metrics.csv。
用法: python plot_call_put_merged.py [direction] [split]   (不給參數 = 兩張都畫)
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import dumbbell_plot as dp
import plot_direction_skill as ds

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = r"F:\lab\my_paper\iv curve\figure"
TARGETS = ("call", "put")
COLUMN_TITLES = {"call": "(i)  Call IV surface  (x = ln K/S \u2265 0)", "put": "(ii)  Put IV surface  (x = ln K/S \u2264 0)"}
INK = "#222222"


def column_titles(fig, axes, fs):
    for ax, target in zip(axes, TARGETS):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.985, COLUMN_TITLES[target], ha="center", va="top", fontsize=fs,
                 fontweight="bold", color=INK)


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out + ".png", dpi=110)  # 論文資料夾只放 png
    plt.close(fig)
    print(f"saved {out}.png")


# ---------------- direction skill ----------------
DIR_FONT, DIR_MARK = 1.9, 1.6  # 字級 / 線與點相對 plot_direction_skill.py 預設的倍率 (論文版面縮小後字才夠大)
DIR_ORDER = ["MR-ViT-Mamba", "MR-ViT", "ViT-Mamba", "ViT"]  # 兩欄用同一個順序 (同 split_metrics), 名稱只標一次
DIR_LABEL_DY = {"call": {"ViT": 20, "MR-ViT": -20}, "put": {}}  # (a) 線尾數值太近時上下錯開 (points)
DIR_TITLES = {"call": "(i)  Call IV surface\n(x = ln K/S \u2265 0)", "put": "(ii)  Put IV surface\n(x = ln K/S \u2264 0)"}


def direction_skill():
    ds.set_style(font=DIR_FONT, mark=DIR_MARK)
    res = {t: ds.compute(t) for t in TARGETS}
    for t, (_, summ, _) in res.items():
        print(t, summ.pivot(index="model", columns="split", values=["mcc", "mean_ic"]).loc[DIR_ORDER].round(4),
              sep="\n")

    # 共用刻度
    cum = [ds.cumulative_ic(ic, n).to_numpy() for ic, _, _ in res.values() for n in DIR_ORDER]
    lo, hi = min(c.min() for c in cum), max(c.max() for c in cum)
    pad = (hi - lo) * 0.06
    cum_ylim = (lo - pad, hi + pad * 2.5)  # 上方多留給 validation / test 文字
    map_xlim, map_ylim = ds.map_limits(*(s for _, s, _ in res.values()))
    vmax = np.nanpercentile(np.abs(np.concatenate([ds.ic_matrix(ic, DIR_ORDER).ravel() for ic, _, _ in res.values()])),
                            95)

    fig = plt.figure(figsize=(21, 27), facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1.1, 0.75], hspace=0.5, wspace=0.27)
    grid = [[None, None] for _ in range(3)]
    for row in range(3):
        for col, t in enumerate(TARGETS):
            ic, summ, _ = res[t]
            ax = fig.add_subplot(gs[row, col])
            grid[row][col] = ax
            if row == 0:
                ds.draw_cum_ic(ax, ic, DIR_ORDER, ylim=cum_ylim, label_dy=DIR_LABEL_DY[t], label_room=0.27,
                               name_labels=False)
                ax.set_ylabel("cumulative\nhourly rank IC", fontsize=ds.FS_LABEL, color=INK)
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
                for txt in ax.texts:  # 上方的 validation / test 字小一點, 才不會連在一起
                    if txt.get_text().strip() in ("validation", "test"):
                        txt.set_text(" " + txt.get_text().strip())
                        txt.set_fontsize(ds.FS_NOTE)
            elif row == 1:
                ds.draw_map(ax, summ, DIR_ORDER, xlim=map_xlim, ylim=map_ylim, name_labels=False)
                ax.set_ylabel("mean hourly\nrank IC", fontsize=ds.FS_LABEL, color=INK)
                ax.xaxis.set_major_locator(plt.MaxNLocator(4))
                for txt in list(ax.texts):  # 論文圖不放 "ranking reversed" 註記
                    if txt.get_text() == "ranking reversed":
                        txt.remove()
            else:
                im = ds.draw_barcode(ax, ic, DIR_ORDER, vmax=vmax, show_names=(col == 0))
                ax.set_xticklabels(["validation", "test"], fontsize=ds.FS_LABEL, color=ds.MUTED)
                for txt in ax.texts:
                    if txt.get_text() == "test\nIC > 0":
                        txt.set_text("test\nIC>0")
            if col == 1 and row < 2:  # 同一列共用 y 軸, 右欄不重複刻度與標籤
                ax.tick_params(axis="y", labelleft=False)
                ax.set_ylabel("")
    fig.subplots_adjust(left=0.22, right=0.925, top=0.862, bottom=0.115)
    for row in range(3):
        for col in range(2):
            ds.panel_letter(grid[row][col], "abc"[row], x=-0.02, y=1.05 if row < 2 else 1.1)
    cax = fig.add_axes([0.3, 0.05, 0.4, 0.01])  # 共用色階, 置中放在最下面
    ds.style_colorbar(fig.colorbar(im, cax=cax, orientation="horizontal"))
    # 欄標題 (兩行) + 模型顏色圖例 (取代線尾與點旁的模型名稱)
    for ax, t in zip(grid[0], TARGETS):
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.995, DIR_TITLES[t], ha="center", va="top", fontsize=ds.FS_PANEL * 0.85,
                 fontweight="bold", color=INK, linespacing=1.25)
    handles = [plt.Line2D([], [], color=ds.COLORS[n], lw=5 * DIR_MARK, marker="o", markersize=9 * DIR_MARK)
               for n in DIR_ORDER]
    leg = fig.legend(handles, DIR_ORDER, loc="upper center", ncol=4, fontsize=ds.FS_ANNOT, frameon=False,
                     bbox_to_anchor=(0.565, 0.938), handlelength=1.6, columnspacing=1.6)
    for txt, n in zip(leg.get_texts(), DIR_ORDER):
        txt.set_color(ds.COLORS[n])
        if n == "MR-ViT-Mamba":
            txt.set_fontweight("bold")
    save(fig, "direction_skill")
    ds.set_style()  # 還原預設字級


# ---------------- split metrics ----------------
SPLIT_NAMES = ["MR-ViT-Mamba", "MR-ViT", "ViT-Mamba", "ViT"]
BENCHMARKS = ["MR-Sim", "MR-Sim (κ, τ)"]  # 同 plot_split_metrics.py
# 欄位: (標題, 數值格式, 乘數)。MAE / MedAE 以 10^-3 為單位顯示, 數值標籤變短, 大字體下才放得下
SPLIT_METRICS = {"MAE": ("MAE (×10$^{-3}$)", "{:.3f}", 1e3), "MAPE": ("MAPE (%)", "{:.2f}", 1.0),
                 "WAPE": ("WAPE (%)", "{:.3f}", 1.0), "MedAE": ("MedAE (×10$^{-3}$)", "{:.3f}", 1e3)}
K = 3.5    # 文字放大倍率 (整張圖縮到論文版面寬度後字才夠大; plot_split_metrics.py 自己的圖用 1.45)
MK = 2.3   # 點與連線的放大倍率, 比文字小, 驗證/測試很接近時點才不會整個蓋住
X_PAD = (0.55, 0.5)  # x 軸左 / 右各留資料範圍的幾倍給數值標籤 (左邊多一點, 數值才不會貼到模型名稱)
SPLIT_TITLES = {"call": "(i)  Call IV surface\n(x = ln K/S ≥ 0)", "put": "(ii)  Put IV surface\n(x = ln K/S ≤ 0)"}


def split_metrics():
    longs = {t: pd.read_csv(os.path.join(f"{t}_result", "model_comparison", "split_metrics.csv")) for t in TARGETS}
    names = SPLIT_NAMES + BENCHMARKS
    fig = plt.figure(figsize=(21, 31), facecolor="white")
    gs = GridSpec(len(SPLIT_METRICS), 2, figure=fig, hspace=0.42, wspace=0.1)
    top_axes = []
    for row, (m, (title, fmt, scale)) in enumerate(SPLIT_METRICS.items()):
        axes, tabs = [], []
        for col, t in enumerate(TARGETS):
            ax = fig.add_subplot(gs[row, col])
            tab = longs[t].pivot(index="model", columns="split", values=m).loc[names, ["val", "test"]] * scale
            dp._panel(ax, tab, title, fmt, separators=(1, len(SPLIT_NAMES) - 1), k=K, letter="abcd"[row], mk=MK)
            for lab in ax.get_yticklabels():  # benchmark: 灰色斜體, 跟學習模型區分
                if lab.get_text() in BENCHMARKS:
                    lab.set_color(dp.MUTED)
                    lab.set_fontstyle("italic")
            ax.xaxis.set_major_locator(plt.MaxNLocator(4))
            # 子圖標題比 _panel 預設 (16k) 小一點, 長標題 (MedAE) 才不會超出右欄
            ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=14 * K, color=INK, pad=10 * K)
            if col == 1:  # 兩欄模型順序相同, 模型名稱只標在左欄, 省下的寬度給大字體
                ax.tick_params(axis="y", labelleft=False)
            axes.append(ax)
            tabs.append(tab)
        # 同一列共用 x 軸
        lo = min(float(tb.min().min()) for tb in tabs)
        hi = max(float(tb.max().max()) for tb in tabs)
        for a in axes:
            a.set_xlim(lo - (hi - lo) * X_PAD[0], hi + (hi - lo) * X_PAD[1])
        if row == 0:
            top_axes = axes
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=10 * K, markerfacecolor=dp.SPLIT_COLORS[s],
                          markeredgecolor="white", markeredgewidth=2 * MK) for s in ("val", "test")]
    # 圖例放在左上角 (模型名稱上方的空白處), 不佔子圖上方的空間
    fig.legend(handles, [dp.SPLIT_LABELS[s] for s in ("val", "test")], loc="upper left", ncol=1,
               fontsize=13 * K, frameon=False, bbox_to_anchor=(0.005, 0.995), handletextpad=0.3,
               labelspacing=0.3)
    fig.subplots_adjust(left=0.275, right=0.99, top=0.89, bottom=0.03)
    for ax, t in zip(top_axes, TARGETS):  # 兩行的欄標題, 置中在該欄子圖上方
        box = ax.get_position()
        fig.text((box.x0 + box.x1) / 2, 0.993, SPLIT_TITLES[t], ha="center", va="top", fontsize=13.5 * K,
                 fontweight="bold", color=INK, linespacing=1.25)
    save(fig, "split_metrics")


if __name__ == "__main__":
    which = sys.argv[1:] or ["direction", "split"]
    if "direction" in which:
        direction_skill()
    if "split" in which:
        split_metrics()
