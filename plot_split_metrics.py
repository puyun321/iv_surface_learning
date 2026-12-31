"""train / val / test 三個區間的誤差指標比較 (表格 + 圖), 輸出到 call_result/model_comparison/:

  split_metrics.csv        長表: 每個 (model, split) 一列, 全部指標
  split_metrics_wide.csv   寬表: 每個模型一列, 欄位 <metric>_<split>
  split_metrics.png        每個指標一個子圖, 每個模型 train/val/test 三條橫條

指標 (只算有真實報價的格子, 跟 iv_common.evaluate 一致):
  RMSE, MAE, MedAE (中位數絕對誤差), MaxAE (最大絕對誤差), R2
  MAPE      mean(|e| / |y|) * 100, 全部格子。約 11% 的格子 IV < 0.01 (最小到 1e-5), 分母很小,
            MAPE 會被這些格子主導 -- 所以另外提供:
  MAPE≥0.05 只算 actual IV >= 0.05 的格子的 MAPE
  sMAPE     mean(2|e| / (|y| + |ŷ|)) * 100, 有界 (0~200), 不會被小分母撐爆
  WAPE      sum|e| / sum|y| * 100, 用總量當分母, 最穩定
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # python plot_split_metrics.py put -> put_result/
assert TARGET in ("call", "put"), TARGET
RESULT_DIR = f"{TARGET}_result"
OUT_DIR = os.path.join(RESULT_DIR, "model_comparison")
os.makedirs(OUT_DIR, exist_ok=True)
MODELS = {  # 顯示名稱 -> 結果資料夾; 依類別分組 (圖上由上而下)
    "PALS": "pals",
    "Persistence": "persistence",
    # 以下都是 PALS + 殘差 (結果資料夾 *_anchored), 顯示名稱不加 Anchored
    "ViT": "vit_anchored",
    "Mamba": "mamba_anchored",
    "CNN2D": "cnn_anchored",
    "LSTM": "lstm_anchored",
    "ViT-Mamba": "vitmamba_anchored",
    # MR = 加了模擬曲面輸入 (dataset/Output/*_t+1*.csv)
    "MR-ViT": "vit_anchored_fc",               # 模擬曲面直接併進 ViT 的輸入
    "MR-ViT-Mamba": "vitmambaae_anchored_fc",  # 模擬曲面走去噪 autoencoder, 對齊 ViT 特徵後再進 Mamba
    # benchmark: MR 模擬曲面本身直接當預測 (sim_benchmark.py 產生; 沒涵蓋的格子用 PALS base 補)
    "MR-Sim": "mr_sim",                    # <target>_IV_surface_t+1.csv
    "MR-Sim (κ, τ)": "mr_sim_kappa_tau",   # <target>_IV_surface_t+1_kappa_tau.csv
}
# 不放 direct 模型
BENCHMARKS = ["MR-Sim", "MR-Sim (κ, τ)"]
SPLITS = ["train", "val", "test"]
SPLIT_COLORS = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}
MAPE_FLOOR = 0.05


def metrics(df):
    y, p = df["actual"].to_numpy(float), df["predicted"].to_numpy(float)
    e = p - y
    ae = np.abs(e)
    big = np.abs(y) >= MAPE_FLOOR
    ss_tot = ((y - y.mean()) ** 2).sum()
    return {
        "n": len(y),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "MAE": float(ae.mean()),
        "MedAE": float(np.median(ae)),
        "MaxAE": float(ae.max()),
        "MAPE": float((ae / np.abs(y)).mean() * 100),
        f"MAPE≥{MAPE_FLOOR}": float((ae[big] / np.abs(y[big])).mean() * 100),
        "sMAPE": float((2 * ae / (np.abs(y) + np.abs(p)).clip(min=1e-12)).mean() * 100),
        "WAPE": float(ae.sum() / np.abs(y).sum() * 100),
        "R2": float(1 - (e ** 2).sum() / ss_tot),
    }


# put 只訓練了部分模型: 沒有結果資料夾的模型直接略過
MODELS = {k: v for k, v in MODELS.items() if os.path.exists(os.path.join(RESULT_DIR, v, "test_predictions.csv"))}
print(f"target={TARGET}  models={list(MODELS)}")

rows = []
for name, d in MODELS.items():
    for split in SPLITS:
        df = pd.read_csv(os.path.join(RESULT_DIR, d, f"{split}_predictions.csv"))
        rows.append({"model": name, "split": split, **metrics(df)})
long = pd.DataFrame(rows)
METRICS = [c for c in long.columns if c not in ("model", "split", "n")]
long.to_csv(os.path.join(OUT_DIR, "split_metrics.csv"), index=False)

wide = long.pivot(index="model", columns="split", values=METRICS)
wide.columns = [f"{m}_{s}" for m, s in wide.columns]
wide = wide.loc[list(MODELS), [f"{m}_{s}" for m in METRICS for s in SPLITS]]
wide.to_csv(os.path.join(OUT_DIR, "split_metrics_wide.csv"))

pd.set_option("display.width", 250)
for m in ["RMSE", "MAE", "MAPE", f"MAPE≥{MAPE_FLOOR}", "sMAPE", "WAPE", "R2"]:
    t = long.pivot(index="model", columns="split", values=m).loc[list(MODELS), SPLITS]
    print(f"\n=== {m} ===")
    print(t.to_string(float_format=lambda v: f"{v:.5f}" if m in ("RMSE", "MAE", "R2") else f"{v:.3f}"))

# ---------- 圖: 只畫 5 個架構 (不放 PALS / Persistence), 驗證 vs 測試的 dumbbell, MAE / MAPE / WAPE ----------
# 表格 (CSV) 仍保留全部模型、三個區間、全部指標
import dumbbell_plot

PLOT_NAMES = [n for n in ["MR-ViT-Mamba", "MR-ViT", "ViT-Mamba", "ViT", "Mamba", "CNN2D", "LSTM"] if n in MODELS]
n_learned = len(PLOT_NAMES)
PLOT_NAMES += [n for n in BENCHMARKS if n in MODELS]  # benchmark 放最下面, 另用一條虛線隔開
out = os.path.join(OUT_DIR, "split_metrics.png")
dumbbell_plot.draw(long, PLOT_NAMES, out, title=None, separators=(1, n_learned - 1), font_scale=1.45,
                   panel_letters=True,
                   metrics={"MAE": ("MAE", "{:.5f}"), "MAPE": ("MAPE (%)", "{:.2f}"),
                            "WAPE": ("WAPE (%)", "{:.3f}"), "MedAE": ("Median absolute error", "{:.6f}")})  # 虛線: MR | 原本輸入
print(f"\nsaved {out}, split_metrics.csv, split_metrics_wide.csv")
