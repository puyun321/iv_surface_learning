"""趨勢 (漲跌方向) 準確率: ViT, ViT-Mamba, MR-ViT, MR-ViT-Mamba, 驗證與測試。

每個格子的「實際變化」Δ = actual - 窗口內最後一筆報價, 「預測變化」= predicted - 同一筆報價。
只看窗口內有報價、而且實際有變動 (Δ≠0) 的格子。預測變化 = 0 (完全不動) 算猜錯。

  accuracy_all        全部有變動格子的方向命中率
  accuracy_big        大幅變動 (該區間 |Δ| 前 10%) 的方向命中率, 附 12 小時 block bootstrap 95% CI
  majority_big        大幅變動「每次都猜多數方向」的命中率 (基準; 命中率要高過它才算有預測力)
  balanced_big        大幅變動的 balanced accuracy = (上漲猜對率 + 下跌猜對率) / 2;
                      永遠只猜同一個方向的模型會是 0.5, 不受漲跌比例影響
  predicts_change     預測變化 ≠ 0 的格子比例

輸出: call_result/model_comparison/trend_accuracy.csv, trend_accuracy.png (版面同 split_metrics.png)
"""
import os
import sys

import numpy as np
import pandas as pd

import iv_common as ivc
import dumbbell_plot

sys.stdout.reconfigure(encoding="utf-8")

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # python trend_accuracy.py put -> put_result/
assert TARGET in ("call", "put"), TARGET
RESULT_DIR = f"{TARGET}_result"
OUT_DIR = os.path.join(RESULT_DIR, "model_comparison")
os.makedirs(OUT_DIR, exist_ok=True)
MODELS = {
    "ViT": "vit_anchored",
    "ViT-Mamba": "vitmamba_anchored",
    "MR-ViT": "vit_anchored_fc",
    "MR-ViT-Mamba": "vitmambaae_anchored_fc",
}
BIG_MOVE_QUANTILE = 0.90
BOOT_BLOCK_HOURS, BOOT_RESAMPLES = 12, 5000

data = ivc.load_data(target=TARGET)  # put: data.X/M 是 put 曲面, 跟 put_result 的預測同一個順序
X, M = data.X.numpy(), data.M.numpy() > 0


def split_frame(starts):
    """回傳每一列 (跟 save_predictions_csv 同順序) 的小時編號與窗口內最後一筆報價。"""
    target_hours = np.array([i + ivc.SEQ_LEN for i in starts])
    target_mask = M[target_hours]
    hour_idx, h_idx, w_idx = np.nonzero(target_mask)
    last_val = np.full(target_mask.shape, np.nan)
    for k, t in enumerate(target_hours):
        for lag in range(1, ivc.SEQ_LEN + 1):
            fill = M[t - lag] & np.isnan(last_val[k])
            last_val[k][fill] = X[t - lag][fill]
    return hour_idx, last_val[hour_idx, h_idx, w_idx], len(target_hours)


def block_bootstrap_hours(n_hours, rng):
    n_blocks = int(np.ceil(n_hours / BOOT_BLOCK_HOURS))
    starts = rng.integers(0, n_hours - BOOT_BLOCK_HOURS + 1, size=(BOOT_RESAMPLES, n_blocks))
    return (starts[:, :, None] + np.arange(BOOT_BLOCK_HOURS)).reshape(BOOT_RESAMPLES, -1)[:, :n_hours]


rows = []
for split, starts in [("val", data.val_starts), ("test", data.test_starts)]:
    hour_idx, y_last, n_hours = split_frame(starts)
    boot_hours = block_bootstrap_hours(n_hours, np.random.default_rng(0))
    actual = None
    for name, d in MODELS.items():
        df = pd.read_csv(os.path.join(RESULT_DIR, d, f"{split}_predictions.csv"))
        assert len(df) == len(hour_idx), (name, split)
        # CSV 是 float32 的十進位字串, 先轉回 float32 再比, 避免 ~1e-9 的假變化
        a = df["actual"].to_numpy().astype(np.float32).astype(np.float64)
        p = df["predicted"].to_numpy().astype(np.float32).astype(np.float64)
        actual = a if actual is None else actual
        assert np.array_equal(a, actual), (name, split)

        ok = np.isfinite(y_last) & (a != y_last)
        delta, d_pred, hrs = (a - y_last)[ok], (p - y_last)[ok], hour_idx[ok]
        hit = np.sign(d_pred) == np.sign(delta)
        big = np.abs(delta) >= np.quantile(np.abs(delta), BIG_MOVE_QUANTILE)
        up = delta[big] > 0
        hb = hit[big]

        # block bootstrap: 以小時為單位重抽, 保留同小時格子之間的相關
        big_hours = hrs[big]
        cnt = np.bincount(big_hours, minlength=n_hours)[boot_hours].sum(1)
        hits_b = np.bincount(big_hours, weights=hb.astype(float), minlength=n_hours)[boot_hours].sum(1) / cnt
        rows.append(dict(
            model=name, split=split, n_moves=int(ok.sum()), n_big=int(big.sum()),
            accuracy_all=float(hit.mean()),
            accuracy_big=float(hb.mean()),
            accuracy_big_ci_low=float(np.percentile(hits_b, 2.5)),
            accuracy_big_ci_high=float(np.percentile(hits_b, 97.5)),
            majority_big=float(max(up.mean(), 1 - up.mean())),
            balanced_big=float((hb[up].mean() + hb[~up].mean()) / 2),
            up_hit_big=float(hb[up].mean()), down_hit_big=float(hb[~up].mean()),
            predicted_up_share_big=float((d_pred[big] > 0).mean()),
            predicts_change=float((d_pred != 0).mean()),
        ))

table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT_DIR, "trend_accuracy.csv"), index=False)
pd.set_option("display.width", 220)
print(table.round(4).to_string(index=False))

# 圖: 百分比, 越高越好
long = table.assign(**{c: table[c] * 100 for c in ("accuracy_all", "accuracy_big", "balanced_big")})
dumbbell_plot.draw(
    long, list(MODELS), os.path.join(OUT_DIR, "trend_accuracy.png"),
    metrics={"accuracy_all": ("Direction accuracy, all moves (%)", "{:.1f}"),
             "accuracy_big": ("Direction accuracy, largest 10% moves (%)", "{:.1f}"),
             "balanced_big": ("Balanced accuracy, largest 10% moves (%)", "{:.1f}")},
    separators=(1,), higher_is_better=True,
    reference={"balanced_big": (50.0, "50% = always one direction")},
)
print("saved trend_accuracy.png / trend_accuracy.csv")
