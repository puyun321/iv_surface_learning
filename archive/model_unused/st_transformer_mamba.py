"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 現貨/選擇權市場特徵預測下一小時 call IV 曲面。
ST-Transformer-Mamba 變體: 跟 st_transformer.py 共用完全一樣的外圍架構 (exo self-attn + exo
cross-attn + spatial self-attn), 唯一差別是 temporal 混合方式從 self-attention 換成簡化版
selective state-space block (iv_common.TemporalMamba, 純 PyTorch 實作, 不依賴官方 mamba-ssm
套件) -- 用來看「時間軸這段換成 Mamba 是否比 attention 好」。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 這個檔案現在在 model/ 子資料夾裡
os.chdir(PROJECT_ROOT)  # 讓 dataset/、checkpoints/、result/ 的相對路徑照舊指向專案根目錄
sys.path.insert(0, str(PROJECT_ROOT))  # 讓 import iv_common 找得到 (它還在根目錄, 沒跟著搬)
sys.stdout.reconfigure(encoding="utf-8")  # Windows console 預設編碼不是 utf-8, 中文會亂碼

import iv_common as ivc

CKPT_PATH = Path("checkpoints/st_mamba.pt")
RESULT_DIR = Path("result/st_mamba")

hp = dict(ivc.DEFAULT_HP_MAMBA)
print(f"hyperparams={hp}")

data = ivc.load_data()
print(f"device={ivc.DEVICE}  extra_features={data.exo_columns}")
print(f"train_samples={len(data.train_starts)}  val_samples={len(data.val_starts)}  test_samples={len(data.test_starts)}")

model, info = ivc.train_model(data, hp, ckpt_path=CKPT_PATH, verbose=True, model_builder=ivc.build_model_mamba)
print(f"best val_mse={info.best_val_mse:.5f}  checkpoint saved to {CKPT_PATH}")

# ---------- train/val/test 評估 + 存預測結果 ----------
RESULT_DIR.mkdir(parents=True, exist_ok=True)
train_ev = ivc.evaluate(model, data, data.train_starts, hp["batch_size"], hp["seq_len"])
val_ev = ivc.evaluate(model, data, data.val_starts, hp["batch_size"], hp["seq_len"])
test_ev = ivc.evaluate(model, data, data.test_starts, hp["batch_size"], hp["seq_len"])

ivc.save_predictions_csv(train_ev.pred, train_ev.yb, train_ev.mb, data.tau_grid, data.x_grid,
                          RESULT_DIR / "train_predictions.csv")
ivc.save_predictions_csv(val_ev.pred, val_ev.yb, val_ev.mb, data.tau_grid, data.x_grid,
                          RESULT_DIR / "val_predictions.csv")
ivc.save_predictions_csv(test_ev.pred, test_ev.yb, test_ev.mb, data.tau_grid, data.x_grid,
                          RESULT_DIR / "test_predictions.csv")

print(f"\ntrain_mse={train_ev.mse:.5f}  train_r2={train_ev.r2:.4f}")
print(f"val_mse={val_ev.mse:.5f}  val_r2={val_ev.r2:.4f}")
print(f"test_mse={test_ev.mse:.5f}  test_rmse={test_ev.mse ** 0.5:.5f}  test_mae={test_ev.mae:.5f}  test_r2={test_ev.r2:.4f}")

# ---------- 用最新 SEQ_LEN 小時預測下一小時的曲面 (真正的未來, 沒有標籤可以對答案) ----------
ut = data.pivot.index[-1] + pd.Timedelta(hours=1)
last_start = data.T - hp["seq_len"]
future_surf = torch.cat([
    data.X[last_start:last_start + hp["seq_len"]].unsqueeze(-1),
    data.M[last_start:last_start + hp["seq_len"]].unsqueeze(-1),
    data.PX[last_start:last_start + hp["seq_len"]].unsqueeze(-1),
    data.PM[last_start:last_start + hp["seq_len"]].unsqueeze(-1),
], dim=-1).unsqueeze(0).to(ivc.DEVICE)
future_exo = data.EXO[last_start:last_start + hp["seq_len"]].unsqueeze(0).to(ivc.DEVICE)

with torch.no_grad():
    pred_iv = model(future_surf, future_exo)[0].cpu().numpy()

print(f"\nforecast for the hour after {ut}:")
print(np.round(pred_iv, 4))
