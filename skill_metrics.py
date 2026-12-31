"""能拉開模型差距的 test 指標 (不是把小差距放大, 而是換成「模型到底有沒有預測能力」的角度去量):

RMSE/MAE 幾乎相同, 是因為 IV 每小時幾乎不動, 誤差主要由「沿用上一筆報價」決定, 模型之間真正的差別
(有沒有預測到變化) 只佔總誤差很小一部分。下面的指標把這部分單獨拿出來:

1) 相對 persistence 的 skill score: 1 - MSE / MSE_persistence (以及 MAE 版)。0 = 跟沿用舊值一樣,
   >0 = 比沿用舊值好。把「大家都有的 persistence 部分」扣掉。
2) 變化量 Δ 的指標 (只看窗口內有報價的格子, Δ = 目標值 - 窗口內最後一筆報價):
   - R²_Δ   = 1 - Σ(Δ_pred - Δ)² / Σ(Δ - mean Δ)²   預測的變化量解釋了多少真實變化。persistence ≈ 0。
   - corr_Δ = corr(Δ_pred, Δ)                         方向/形狀對不對, 跟修正幅度大小無關,
                                                       所以就算修正量很小也看得出有沒有訊號。
   - 大幅變動的方向命中率: |Δ| 在前 10% 的格子裡, 預測的變化方向猜對的比例 (沒有預測變化算猜錯)。
     要跟「每次都猜多數方向」的命中率比, 不是跟 0.5 比 (test 期間大幅變動約 59% 是上漲)。
3) 配對比較 (相對 PALS, 以小時為單位):
   - 勝率: 每小時 MSE 比 PALS 低的小時比例。
   - Diebold-Mariano 檢定: 每小時 MSE 差的平均是否顯著不為 0 (Newey-West 變異數, lag 12),
     p 值小代表兩個模型的差距不是運氣。
4) 尾端誤差: |誤差| 的第 99 百分位數, 以及新出現報價的格子的 RMSE。

輸出: call_result/model_comparison/skill_metrics.csv, call_result/model_comparison/skill_metrics.png
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = os.path.join("call_result", "model_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

MODELS = {  # 顯示名稱 -> (結果資料夾, 顏色)
    "ViT-Anchored": ("vit_anchored", "tab:blue"),
    "Mamba-Anchored": ("mamba_anchored", "tab:green"),
    "CNN2D-Anchored": ("cnn_anchored", "tab:red"),
    "LSTM-Anchored": ("lstm_anchored", "tab:brown"),
    "ViT-Mamba-Anchored": ("vitmamba_anchored", "tab:cyan"),
    "ViT": ("vit", "tab:orange"),
    "Mamba": ("mamba", "tab:purple"),
    "ViT-Mamba": ("vitmamba", "tab:pink"),
    "ViT-Mamba-Anchored+FC": ("vitmamba_anchored_fc", "navy"),
    "Mamba-Anchored+FC": ("mamba_anchored_fc", "tab:olive"),
    "ViT+FC": ("vit_fc", "gold"),
    "CNN2D+FC": ("cnn_fc", "tab:gray"),
    "LSTM+FC": ("lstm_fc", "peru"),
    "ViT-Mamba-AE-Anchored": ("vitmambaae_anchored_fc", "darkmagenta"),
    "ViT-Mamba-AE": ("vitmambaae_fc", "crimson"),
    "PALS": ("pals", "black"),
    "Persistence": ("persistence", "0.6"),
}
PAIR_BASELINE = "PALS"
BIG_MOVE_QUANTILE = 0.90
DM_LAG = 12

# ---------- 每一列對回 (小時, tau, x), 並算出窗口內最後一筆報價 ----------
data = ivc.load_data()
X, M = data.X.numpy(), data.M.numpy() > 0
target_hours = np.array([i + ivc.SEQ_LEN for i in data.test_starts])
target_mask = M[target_hours]
hour_idx, h_idx, w_idx = np.nonzero(target_mask)  # 跟 save_predictions_csv 的列順序一致

last_val = np.full(target_mask.shape, np.nan)
for k, t in enumerate(target_hours):
    for lag in range(1, ivc.SEQ_LEN + 1):  # 由近到遠, 只填還沒填到的格子
        fill = M[t - lag] & np.isnan(last_val[k])
        last_val[k][fill] = X[t - lag][fill]
y_last = last_val[hour_idx, h_idx, w_idx]  # 來自 float32 的 X, 跟下面轉回 float32 的預測值同精度
has_prior = np.isfinite(y_last)
is_new = target_mask[hour_idx, h_idx, w_idx] & ~M[target_hours - 1][hour_idx, h_idx, w_idx]

preds, actual = {}, None
for name, (d, _) in MODELS.items():
    df = pd.read_csv(os.path.join("call_result", d, "test_predictions.csv"))
    assert len(df) == len(hour_idx), f"{name}: 列數跟 test mask 對不起來"
    # CSV 存的是 float32 的十進位字串, 直接讀成 float64 會跟資料裡的 float32 原值差 ~1e-9,
    # 讓 persistence 看起來「有預測變化」。先轉回 float32 (可以精確還原) 再升成 float64。
    a = df["actual"].to_numpy().astype(np.float32).astype(np.float64)
    if actual is None:
        actual = a
    assert np.array_equal(a, actual), f"{name}: actual 跟其他模型不一致"
    preds[name] = df["predicted"].to_numpy().astype(np.float32).astype(np.float64)

delta = actual[has_prior] - y_last[has_prior]
big_move = np.abs(delta) >= np.quantile(np.abs(delta), BIG_MOVE_QUANTILE)
# 方向命中率的基準不是 0.5: test 期間大幅變動偏向上漲, 每次都猜多數方向就能拿到這個命中率,
# 一個永遠預測「微幅上漲」的模型會剛好等於它, 但那不是預測能力
up_share = float((delta[big_move] > 0).mean())
MAJORITY_HIT = max(up_share, 1 - up_share)
n_hours = len(target_hours)


# ---------- 方向命中率的誤差 ----------
# 同一小時的格子 (尤其相鄰格子) 會一起漲跌, 1500 多個大幅變動不是獨立樣本, 二項分布的標準誤
# sqrt(p(1-p)/n) 會低估誤差, 只當下限參考。主要用「以小時為單位的 block bootstrap」:
# 每次抽 BOOT_BLOCK_HOURS 小時一段的連續區塊拼回原本的小時數, 保留時間上與格子之間的相關。
BOOT_BLOCK_HOURS = 12
BOOT_RESAMPLES = 5000
big_hour = hour_idx[has_prior][big_move]  # 每個大幅變動屬於哪個小時
_rng = np.random.default_rng(0)
_n_blocks = int(np.ceil(len(target_hours) / BOOT_BLOCK_HOURS))
_starts = _rng.integers(0, len(target_hours) - BOOT_BLOCK_HOURS + 1, size=(BOOT_RESAMPLES, _n_blocks))
boot_hours = (_starts[:, :, None] + np.arange(BOOT_BLOCK_HOURS)).reshape(BOOT_RESAMPLES, -1)[:, :len(target_hours)]
big_count_by_hour = np.bincount(big_hour, minlength=len(target_hours))
boot_count = big_count_by_hour[boot_hours].sum(1)
up_by_hour = np.bincount(big_hour, weights=(delta[big_move] > 0).astype(float), minlength=len(target_hours))
boot_up_rate = up_by_hour[boot_hours].sum(1) / boot_count  # 「每次都猜上漲」的命中率, 每個 resample 重算


def direction_hit_uncertainty(hits):
    """hits: 每個大幅變動是否猜對 (bool)。回傳命中率的二項標準誤、block bootstrap 95% CI,
    以及「命中率 - 每次都猜上漲」的 bootstrap 95% CI (同一組 resample, 是配對比較)。"""
    p, n = hits.mean(), len(hits)
    boot = np.bincount(big_hour, weights=hits.astype(float), minlength=len(target_hours))[boot_hours].sum(1) / boot_count
    diff = boot - boot_up_rate
    return dict(
        big_move_hit_se_binomial=np.sqrt(p * (1 - p) / n),
        big_move_hit_se_bootstrap=boot.std(ddof=1),
        big_move_hit_ci_low=np.percentile(boot, 2.5), big_move_hit_ci_high=np.percentile(boot, 97.5),
        big_move_hit_minus_always_up=p - up_share,
        big_move_hit_minus_always_up_ci_low=np.percentile(diff, 2.5),
        big_move_hit_minus_always_up_ci_high=np.percentile(diff, 97.5),
    )


def hourly_mse(err):
    return np.bincount(hour_idx, weights=err ** 2, minlength=n_hours) / np.bincount(hour_idx, minlength=n_hours)


def diebold_mariano(d, lag):
    """d: 每小時的損失差 (模型 - 基準)。Newey-West 長期變異數, 回傳 (DM 統計量, 雙尾 p 值)。"""
    d = d - 0.0
    n, mean = len(d), d.mean()
    dc = d - mean
    lrv = dc @ dc / n
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    if lrv <= 0:
        return np.nan, np.nan
    dm = mean / np.sqrt(lrv / n)
    return dm, 2 * stats.t.sf(abs(dm), df=n - 1)


mse_persist = ((preds["Persistence"] - actual) ** 2).mean()
mae_persist = np.abs(preds["Persistence"] - actual).mean()
base_hourly = hourly_mse(preds[PAIR_BASELINE] - actual)

rows = []
for name, p in preds.items():
    err = p - actual
    d_pred = p[has_prior] - y_last[has_prior]
    moved = d_pred != 0
    hourly = hourly_mse(err)
    dm, dm_p = diebold_mariano(hourly - base_hourly, DM_LAG) if name != PAIR_BASELINE else (np.nan, np.nan)
    rows.append({
        "model": name,
        "rmse": np.sqrt((err ** 2).mean()),
        "mae": np.abs(err).mean(),
        "skill_mse_vs_persistence": 1 - (err ** 2).mean() / mse_persist,
        "skill_mae_vs_persistence": 1 - np.abs(err).mean() / mae_persist,
        "r2_delta": 1 - ((d_pred - delta) ** 2).sum() / ((delta - delta.mean()) ** 2).sum(),
        "corr_delta": np.corrcoef(d_pred, delta)[0, 1] if d_pred.std() > 0 else np.nan,
        "big_move_direction_hit": float((np.sign(d_pred[big_move]) == np.sign(delta[big_move])).mean()),
        "big_move_share_predicted_up": float((d_pred[big_move] > 0).mean()),
        **direction_hit_uncertainty(np.sign(d_pred[big_move]) == np.sign(delta[big_move])),
        "share_cells_with_predicted_change": float(moved.mean()),
        "win_rate_vs_pals": float((hourly < base_hourly).mean()) if name != PAIR_BASELINE else np.nan,
        "dm_stat_vs_pals": dm,
        "dm_pvalue_vs_pals": dm_p,
        "p99_abs_error": np.quantile(np.abs(err), 0.99),
        "rmse_newly_quoted": np.sqrt((err[is_new] ** 2).mean()),
    })
table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT_DIR, "skill_metrics.csv"), index=False)

print(f"test cells={len(actual)}  with prior quote={has_prior.sum()}  newly quoted={is_new.sum()}  "
      f"big moves (|Δ|>={np.quantile(np.abs(delta), BIG_MOVE_QUANTILE):.4f})={big_move.sum()}  "
      f"up share={up_share:.3f} -> always-guess-majority hit rate={MAJORITY_HIT:.3f}")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# ---------- 圖: 每個指標一欄 (small multiples), 同一模型同一顏色 ----------
panels = [
    ("skill_mse_vs_persistence", "Skill vs persistence (MSE)\n1 - MSE/MSE_persist, higher is better"),
    ("r2_delta", "R² on hourly change Δ\nhigher is better, 0 = predicts no change"),
    ("corr_delta", "corr(predicted Δ, actual Δ)\nhigher is better"),
    ("big_move_direction_hit", f"Direction hit rate on large moves (top {100 - BIG_MOVE_QUANTILE * 100:.0f}% |Δ|)\n"
                               f"dashed = always guess majority ({MAJORITY_HIT:.3f})\n"
                               f"error bars = 95% block-bootstrap CI"),
    ("win_rate_vs_pals", "Hours beating PALS (MSE)\n0.5 = coin flip; p = Diebold-Mariano"),
]
names = list(MODELS)
fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 6), sharey=True)
ypos = np.arange(len(names))[::-1]
for ax, (col, title) in zip(axes, panels):
    vals = table.set_index("model").loc[names, col].to_numpy(dtype=float)
    finite = np.isfinite(vals)
    xerr = None
    if col == "big_move_direction_hit":  # block bootstrap 95% CI 當誤差線
        t = table.set_index("model").loc[names]
        xerr = np.vstack([vals - t["big_move_hit_ci_low"].to_numpy(), t["big_move_hit_ci_high"].to_numpy() - vals])
        xerr = xerr[:, finite]
    ax.barh(ypos[finite], vals[finite], color=[MODELS[n][1] for n, f in zip(names, finite) if f], height=0.6,
            xerr=xerr, error_kw=dict(ecolor="0.15", elinewidth=1.2, capsize=3))
    ref = {"win_rate_vs_pals": 0.5, "big_move_direction_hit": MAJORITY_HIT}.get(col, 0.0)
    lo, hi = min(0.0, ref, vals[finite].min()), max(0.0, ref, vals[finite].max())
    if xerr is not None:
        hi = max(hi, float((vals[finite] + xerr[1]).max()))
    span = hi - lo
    ax.set_xlim(lo - 0.04 * span, hi + 0.55 * span)  # 右邊留空間放數值標籤
    for y, v, f, n in zip(ypos, vals, finite, names):
        label = f" {v:.3f}" if f else " n/a"
        if col == "big_move_direction_hit" and f:  # 誤差線右端之後再放標籤
            v = table.set_index("model").loc[n, "big_move_hit_ci_high"]
        if col == "win_rate_vs_pals":  # 一併標上 DM 檢定的 p 值
            p = table.set_index("model").loc[n, "dm_pvalue_vs_pals"]
            label += f"  (p={p:.2g})" if np.isfinite(p) else ""
        # 負值的標籤放在 0 的右邊, 才不會蓋到左側的模型名稱
        ax.text(max(v, 0.0) if f else 0.0, y, label, va="center", ha="left", fontsize=9, color="0.2")
    ax.axvline(ref, color="0.3", lw=1, ls="--")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels(names, fontsize=11)
fig.suptitle("Test-set forecast skill (what RMSE hides: does the model predict the change?)", fontsize=15)
fig.tight_layout(rect=[0, 0, 0.98, 0.93])
fig.savefig(os.path.join(OUT_DIR, "skill_metrics.png"), dpi=120)
print(f"saved {OUT_DIR}/skill_metrics.csv and skill_metrics.png")
