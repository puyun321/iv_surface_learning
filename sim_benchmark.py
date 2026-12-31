"""MR 模擬曲面直接當預測的 benchmark (不訓練任何東西)。

dataset/Output/<target>_IV_surface_t+1.csv 與 <target>_IV_surface_t+1_kappa_tau.csv 是 mean-reverting 數學模型
模擬的下一小時曲面 (時間戳 = 被預測的那一小時)。這裡把它們原封不動當成預測, 跟其他模型在同一組格子上比:
目標小時 t 的預測 = 檔案裡時間戳 t 的值 (= load_data(forecast_inputs=True) 的 FX[t-1], 也就是 MR 模型的輸入)。

模擬曲面沒有涵蓋全部有報價的格子 (call 約 0.9%、put 0.3~2% 沒值, 多半是新出現的格子)。這些格子改用
PALS(predictor="none") 的 base (persistence + 低秩補洞, 零可學參數) 補上 -- 四個 *_anchored 模型的輸出也是
這個 base + 殘差, 所以在沒涵蓋的格子上 benchmark 跟模型的起點相同, 差異只來自模擬曲面本身。

輸出 (格式同 iv_common.save_predictions_csv, 列順序跟其他模型一樣):
  <target>_result/mr_sim/{train,val,test}_predictions.csv            <- <target>_IV_surface_t+1.csv
  <target>_result/mr_sim_kappa_tau/{train,val,test}_predictions.csv  <- <target>_IV_surface_t+1_kappa_tau.csv
用法: python sim_benchmark.py [call|put]   (預設 call)
"""
import os
import sys

import numpy as np
import torch

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"
assert TARGET in ("call", "put"), TARGET
RESULT_DIR = f"{TARGET}_result"
# load_data(target=put) 已把 put 的兩個檔案排到 FX 前面, 所以兩種 target 都是 [值, mask] 在 channel 0/1 與 2/3
SIMS = {"mr_sim": 0, "mr_sim_kappa_tau": 2}

data = ivc.load_data(forecast_inputs=True, target=TARGET)
base_model = ivc.build_model_pals(data, dict(ivc.DEFAULT_HP_PALS, predictor="none", _verbose_basis=False))
FX = data.FX.numpy()

for split, starts in [("train", data.train_starts), ("val", data.val_starts), ("test", data.test_starts)]:
    ev = ivc.evaluate(base_model, data, starts)
    base = ev.pred.cpu().numpy()
    mb = ev.mb.cpu().numpy()
    hours = np.array(starts) + ivc.SEQ_LEN
    y = data.X.numpy()[hours]
    assert np.allclose(ev.yb.cpu().numpy(), y)
    for name, ch in SIMS.items():
        sim, sim_ok = FX[hours - 1, ..., ch], FX[hours - 1, ..., ch + 1] > 0
        pred = np.where(sim_ok, sim, base)
        cov = (sim_ok & mb).sum() / mb.sum()
        mae = np.abs(pred - y)[mb].mean()
        out_dir = os.path.join(RESULT_DIR, name)
        os.makedirs(out_dir, exist_ok=True)
        ivc.save_predictions_csv(torch.tensor(pred), ev.yb, ev.mb, data.tau_grid, data.x_grid,
                                 os.path.join(out_dir, f"{split}_predictions.csv"))
        print(f"{TARGET} {split:5s} {name:17s} coverage {cov:.4f} ({int(mb.sum() - (sim_ok & mb).sum())} cells "
              f"filled by PALS base)  MAE {mae:.6f}")
print(f"saved {RESULT_DIR}/mr_sim/, {RESULT_DIR}/mr_sim_kappa_tau/")
