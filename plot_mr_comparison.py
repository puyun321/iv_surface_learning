"""比較原本的架構與加了模擬曲面輸入 (MR = dataset/Output/*_t+1*.csv 的 8 個 channel) 的版本,
全部都是 PALS + 殘差。輸出到 call_result/model_comparison/:

  mr_comparison.png   驗證 / 測試的 MAE、MAPE、WAPE (版面同 split_metrics.png)
  mr_comparison.csv   上面四個模型 x train/val/test 的全部指標

  ViT            call_result/vit_anchored            原本的 4 個輸入 channel
  ViT-Mamba      call_result/vitmamba_anchored       同上
  MR-ViT         call_result/vit_anchored_fc         模擬曲面直接併進 ViT 的輸入 (12 channel)
  MR-ViT-Mamba   call_result/vitmambaae_anchored_fc  模擬曲面另走去噪 autoencoder, code 對齊 ViT 特徵後再進 Mamba
                                                (iv_common.SurfaceViTMambaAE)
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # python plot_mr_comparison.py put -> put_result/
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
SPLITS = ["train", "val", "test"]
PLOT_SPLITS = ["val", "test"]
SPLIT_COLORS = {"val": "#F58518", "test": "#54A24B"}
SPLIT_LABELS = {"val": "validation", "test": "test"}
MAPE_FLOOR = 0.05


def metrics(df):
    y, p = df["actual"].to_numpy(float), df["predicted"].to_numpy(float)
    ae = np.abs(p - y)
    big = np.abs(y) >= MAPE_FLOOR
    return {
        "RMSE": float(np.sqrt(((p - y) ** 2).mean())),
        "MAE": float(ae.mean()),
        "MAPE": float((ae / np.abs(y)).mean() * 100),
        f"MAPE≥{MAPE_FLOOR}": float((ae[big] / np.abs(y[big])).mean() * 100),
        "WAPE": float(ae.sum() / np.abs(y).sum() * 100),
    }


rows = []
for name, d in MODELS.items():
    for split in SPLITS:
        df = pd.read_csv(os.path.join(RESULT_DIR, d, f"{split}_predictions.csv"))
        rows.append({"model": name, "split": split, **metrics(df)})
long = pd.DataFrame(rows)
long.to_csv(os.path.join(OUT_DIR, "mr_comparison.csv"), index=False)
for m in ["MAE", "MAPE", "WAPE", f"MAPE≥{MAPE_FLOOR}", "RMSE"]:
    print(f"\n=== {m} ===")
    print(long.pivot(index="model", columns="split", values=m).loc[list(MODELS), SPLITS].to_string(
        float_format=lambda v: f"{v:.5f}" if m in ("MAE", "RMSE") else f"{v:.3f}"))

import dumbbell_plot

out = os.path.join(OUT_DIR, "mr_comparison.png")
dumbbell_plot.draw(long, list(MODELS), out, title=None,
                   separators=(1,))
print(f"\nsaved {out} and mr_comparison.csv")
