"""驗證 vs 測試的 dumbbell 圖 (plot_split_metrics.py 與 plot_mr_comparison.py 共用)。

版面: 3 個指標是 1x2 + 1 (下排置中), 4 個指標是 2x2。每個模型一列, 驗證 (橘點) 與測試 (綠點) 用一條線連起來:
點的位置看數值大小, 線的長度看驗證與測試差多少。每個點旁標數值 (標在點的外側), 測試表現最好的模型
(higher_is_better=False 時取最低, True 時取最高) 名稱加粗, 並在該列打一條淡色底帶。
reference={metric: (x, label)} 可在該子圖畫一條基準線 (例如 50% 隨機猜)。
font_scale 放大所有文字與點 (論文用); panel_letters=True 時子圖標題前加 (a)(b)(c)(d)。
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SPLIT_COLORS = {"val": "#F58518", "test": "#54A24B"}
SPLIT_LABELS = {"val": "validation", "test": "test"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"
DEFAULT_METRICS = {"MAE": ("MAE", "{:.5f}"), "MAPE": ("MAPE (%)", "{:.2f}"), "WAPE": ("WAPE (%)", "{:.3f}")}


def _panel(ax, t, title, fmt, separators=(), higher_is_better=False, ref=None, k=1.0, letter=None, mk=None):
    # k: 文字大小倍率; mk: 點/線的大小倍率 (預設同 k; 字很大時點可以小一點, 才不會互相蓋住)
    mk = k if mk is None else mk
    names = list(t.index)
    y = np.arange(len(names))[::-1]  # 第一個模型在最上面
    lo, hi = float(t.min().min()), float(t.max().max())
    if ref is not None:
        lo, hi = min(lo, ref[0]), max(hi, ref[0])
    span = hi - lo
    best = t["test"].idxmax() if higher_is_better else t["test"].idxmin()

    for yi, name in zip(y, names):
        if name == best:
            ax.axhspan(yi - 0.42, yi + 0.42, color=SPLIT_COLORS["test"], alpha=0.08, lw=0, zorder=0)
        v, s = t.loc[name, "val"], t.loc[name, "test"]
        ax.plot([v, s], [yi, yi], color="#b9b9b9", lw=3 * mk, solid_capstyle="round", zorder=1)
        for split, x in (("val", v), ("test", s)):
            ax.scatter(x, yi, s=150 * mk ** 2, color=SPLIT_COLORS[split], edgecolor="white", linewidth=2 * mk,
                       zorder=3)
        # 數值標在點的外側 (較小的在左、較大的在右), 不會跟連線重疊
        for split, x, other in (("val", v, s), ("test", s, v)):
            left = x < other or (x == other and split == "val")
            ax.annotate(fmt.format(x), (x, yi), xytext=((-11 if left else 11) * mk, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=10.5 * k,
                        color=INK if split == "test" else MUTED,
                        fontweight="bold" if (split == "test" and name == best) else None)

    if ref is not None:
        ax.axvline(ref[0], color="#9a9a9a", lw=1.2, ls=(0, (2, 2)), zorder=0)
        ax.annotate(ref[1], (ref[0], len(names) - 0.45), xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=10 * k, color=MUTED)
    for sep in separators:  # 在第 sep 個模型 (0 起算) 的下方畫分隔線, 例如分開原本輸入 / MR 兩組
        ax.axhline(y[sep] - 0.5, color="#9a9a9a", lw=0.9, ls=(0, (4, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=13 * k, color=INK)
    for lab in ax.get_yticklabels():
        if lab.get_text() == best:
            lab.set_fontweight("bold")
    ax.set_ylim(-0.7, len(names) - 0.3)
    margin = 0.32 + 0.3 * (k - 1)  # 字變大時數值標籤需要更多左右空間
    ax.set_xlim(lo - span * margin, hi + span * margin)
    if letter:
        ax.set_title(f"$\\bf{{({letter})}}$  {title}", fontsize=16 * k, color=INK, loc="left", pad=10 * k)
    else:
        ax.set_title(title, fontsize=16 * k, color=INK, loc="left", pad=10 * k)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="y", length=0, pad=8 * k)
    ax.tick_params(axis="x", labelsize=10.5 * k, colors=MUTED)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5 if k > 1 else 8))  # 字大時刻度少一點, 避免擠在一起


def draw(long, names, out, title=None, subtitle="", metrics=DEFAULT_METRICS, separators=(),
         higher_is_better=False, reference=None, font_scale=1.0, panel_letters=False):
    """long: DataFrame 欄位 model / split / <metric>; names: 由上而下的模型順序。"""
    # metrics: {欄位: (標題, 數值格式[, 越高越好])}; 沒給第三項就用 higher_is_better
    # 3 個指標: 1x2 + 1 (下排置中); 4 個指標: 2x2
    k = font_scale
    fig = plt.figure(figsize=(17 * (1 + 0.25 * (k - 1)), 10.5 * (1 + 0.3 * (k - 1))), facecolor="white")
    gs = GridSpec(2, 4, figure=fig, hspace=0.42 + 0.1 * (k - 1), wspace=0.55 + 0.6 * (k - 1))
    slots = ([gs[0, 0:2], gs[0, 2:4], gs[1, 0:2], gs[1, 2:4]] if len(metrics) == 4
             else [gs[0, 0:2], gs[0, 2:4], gs[1, 1:3]])
    assert len(metrics) <= len(slots)
    for idx, (slot, (m, spec)) in enumerate(zip(slots, metrics.items())):
        mtitle, fmt = spec[0], spec[1]
        higher = spec[2] if len(spec) > 2 else higher_is_better
        ax = fig.add_subplot(slot)
        t = long.pivot(index="model", columns="split", values=m).loc[names, ["val", "test"]]
        _panel(ax, t, mtitle, fmt, separators, higher, (reference or {}).get(m), k,
               "abcd"[idx] if panel_letters else None)

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=12 * k, markerfacecolor=SPLIT_COLORS[s],
                          markeredgecolor="white", markeredgewidth=2 * k) for s in ("val", "test")]
    top = 0.85 if (title or subtitle) else 0.9  # 沒有標題時圖往上移, 只留圖例
    fig.legend(handles, [SPLIT_LABELS[s] for s in ("val", "test")], loc="upper right", ncol=2,
               fontsize=13 * k, frameon=False, bbox_to_anchor=(0.97, 0.965 if (title or subtitle) else 0.985))
    if title:
        fig.text(0.04, 0.955, title, fontsize=19, color=INK, fontweight="bold", ha="left")
    if subtitle:
        fig.text(0.04, 0.915, subtitle, fontsize=12.5, color=MUTED, ha="left")
    fig.subplots_adjust(left=0.1 + 0.06 * (k - 1), right=0.96, top=top, bottom=0.06)
    fig.savefig(out, dpi=110)
    if out.endswith(".png"):
        fig.savefig(out[:-4] + ".pdf")  # 向量版, 給 LaTeX 用
    plt.close(fig)
