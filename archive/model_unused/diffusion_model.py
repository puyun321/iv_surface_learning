"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 現貨/選擇權市場特徵預測下一小時 call IV 曲面。
Conditional Diffusion baseline: 用過去 T 小時的曲面+exo 當條件, 對「下一小時曲面」做 conditional
DDPM (denoising diffusion probabilistic model, 見 iv_common.ConditionalDiffusion) --
訓練用標準的 noise-prediction 目標 (iv_common.train_diffusion_model, 不是共用的 train_model),
推論時跑完整 reverse sampling、多次取平均當點估計。若 best_hparams_diffusion.json 存在
(先跑 hpo_diffusion.py) 會優先讀取套用。

注意: evaluate() 對這個模型會比其他模型慢一些 (每個 batch 都要跑 n_diffusion_steps *
n_samples 次 denoiser forward, 不是單次前向傳遞), 但因為模型本身很小、grid 也小, 實測起來
還是很快 (batch=4 一次 forward 大約 0.2 秒)。
"""
import json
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

CKPT_PATH = Path("checkpoints/diffusion.pt")
BEST_HP_PATH = Path("model/best_hparams_diffusion.json")  # 跟著模型程式碼放在 model/
RESULT_DIR = Path("result/diffusion")

hp = dict(ivc.DEFAULT_HP_DIFFUSION)
if BEST_HP_PATH.exists():
    tuned = json.loads(BEST_HP_PATH.read_text(encoding="utf-8"))
    hp.update(tuned.get("hp", tuned))
    print(f"讀到 {BEST_HP_PATH}, 套用 HPO 選出的超參數: {tuned}")
else:
    print(f"找不到 {BEST_HP_PATH}, 用預設超參數 (先跑 hpo_diffusion.py 可以找到更好的設定): {hp}")

data = ivc.load_data()
print(f"device={ivc.DEVICE}  extra_features={data.exo_columns}")
print(f"train_samples={len(data.train_starts)}  val_samples={len(data.val_starts)}  test_samples={len(data.test_starts)}")

model, info = ivc.train_diffusion_model(data, hp, ckpt_path=CKPT_PATH, verbose=True)
print(f"best val_noise_mse={info.best_val_mse:.5f}  checkpoint saved to {CKPT_PATH}")

# ---------- train/val/test 評估 (含完整 reverse sampling) + 存預測結果 ----------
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
