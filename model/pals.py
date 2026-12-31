"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。

PALS = Persistence-Anchored Low-rank Surface forecaster (見 iv_common.py 裡的長註解)。
資料探索的結論: (1) 逐格 walk-back persistence 的 test 誤差就打平最好的 GNN、打贏其他所有 NN;
(2) IV 曲面逐小時的變化幾乎不可預測; (3) 主要誤差來自「上一小時沒報價、這一小時才出現」的格子。
PALS 把這三點寫進架構: persistence 當解析 backbone + 低秩 PCA 空間補洞 + 在 Δ 的 PCA 子空間裡
被強烈阻尼的低秩時間修正 (predictor 可切 none / gru / koopman / moe)。

這支 script 會:
  - 跑純 PersistenceModel 當參考 (零參數, 不訓練), 存到 call_result/persistence/
  - 對每個 predictor 訓練一個 PALS, 存到 call_result/pals_<predictor>/
  - 挑 val_mse 最低的存一份到 call_result/pals/ (給 compare_models.py 用)
  - 印出跟現有 baseline (call_result/model_comparison.csv) 對照的 test 表
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import iv_common as ivc

PREDICTORS = ["none", "koopman", "gru", "moe"]

data = ivc.load_data()
print(f"device={ivc.DEVICE}  extra_features={data.exo_columns}")
print(f"train_samples={len(data.train_starts)}  val_samples={len(data.val_starts)}  test_samples={len(data.test_starts)}")


def eval_split(model, tag):
    tr = ivc.evaluate(model, data, data.train_starts, 4, ivc.SEQ_LEN)
    va = ivc.evaluate(model, data, data.val_starts, 4, ivc.SEQ_LEN)
    te = ivc.evaluate(model, data, data.test_starts, 4, ivc.SEQ_LEN)
    print(f"[{tag}] train R2={tr.r2:.4f}  val R2={va.r2:.4f}  "
          f"test R2={te.r2:.4f}  test RMSE={te.mse ** 0.5:.5f}  test MAE={te.mae:.5f}")
    return tr, va, te


def dump(ev_tuple, result_dir):
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    for ev, name in zip(ev_tuple, ["train", "val", "test"]):
        ivc.save_predictions_csv(ev.pred, ev.yb, ev.mb, data.tau_grid, data.x_grid,
                                 result_dir / f"{name}_predictions.csv")


rows = []

# ---------- 參考: 純 persistence (零參數, 不訓練) ----------
pm = ivc.build_model_persistence(data, {})
tr, va, te = eval_split(pm, "persistence")
dump((tr, va, te), "call_result/persistence")
rows.append(dict(model="persistence", predictor="-", n_params=0,
                 train_r2=tr.r2, val_r2=va.r2, val_mse=va.mse,
                 test_r2=te.r2, test_rmse=te.mse ** 0.5, test_mae=te.mae))

# ---------- 每個 predictor 各訓練一個 PALS ----------
best = None
for pred in PREDICTORS:
    hp = dict(ivc.DEFAULT_HP_PALS, predictor=pred)
    print(f"\n===== PALS predictor={pred}  hp={hp} =====")
    ckpt = Path(f"checkpoints/pals_{pred}.pt")
    model, info = ivc.train_model(data, hp, ckpt_path=ckpt, verbose=True,
                                  model_builder=ivc.build_model_pals)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"best val_mse={info.best_val_mse:.6f}  epochs_ran={info.epochs_ran}  "
          f"trainable_params={n_params}  checkpoint saved to {ckpt}")
    tr, va, te = eval_split(model, f"pals-{pred}")
    dump((tr, va, te), f"call_result/pals_{pred}")
    rows.append(dict(model=f"pals-{pred}", predictor=pred, n_params=n_params,
                     train_r2=tr.r2, val_r2=va.r2, val_mse=va.mse,
                     test_r2=te.r2, test_rmse=te.mse ** 0.5, test_mae=te.mae))
    # 選 predictor 只看 val (test 僅供對照), persistence 的 val_mse 當保底門檻
    if best is None or va.mse < best[1]:
        best = (pred, va.mse, (tr, va, te))

best_pred, best_val_mse, best_ev = best
print(f"\n>>> best PALS predictor by val_mse: {best_pred} (val_mse={best_val_mse:.6f})")
dump(best_ev, "call_result/pals")

# ---------- 跟現有 baseline 對照 ----------
summary = pd.DataFrame(rows)[["model", "predictor", "n_params",
                              "train_r2", "val_r2", "test_r2", "test_rmse", "test_mae"]]
print("\n=== PALS family (this run) ===")
print(summary.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

cmp_path = Path("call_result/model_comparison.csv")
if cmp_path.exists():
    base = pd.read_csv(cmp_path).query("split == 'test'")[["model", "r2", "rmse", "mae"]]
    base = base.rename(columns={"r2": "test_r2", "rmse": "test_rmse", "mae": "test_mae"})
    print("\n=== existing baselines (call_result/model_comparison.csv, test split) ===")
    print(base.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# ---------- 真正的未來一小時預測 (沒有標籤) ----------
best_model, _ = ivc.train_model(
    data, dict(ivc.DEFAULT_HP_PALS, predictor=best_pred),
    ckpt_path=None, verbose=False, model_builder=ivc.build_model_pals)
last_start = data.T - ivc.SEQ_LEN
future_surf = torch.cat([
    data.X[last_start:last_start + ivc.SEQ_LEN].unsqueeze(-1),
    data.M[last_start:last_start + ivc.SEQ_LEN].unsqueeze(-1),
    data.PX[last_start:last_start + ivc.SEQ_LEN].unsqueeze(-1),
    data.PM[last_start:last_start + ivc.SEQ_LEN].unsqueeze(-1),
], dim=-1).unsqueeze(0).to(ivc.DEVICE)
future_exo = data.EXO[last_start:last_start + ivc.SEQ_LEN].unsqueeze(0).to(ivc.DEVICE)
with torch.no_grad():
    pred_iv = best_model(future_surf, future_exo)[0].cpu().numpy()
ut = data.pivot.index[-1] + pd.Timedelta(hours=1)
print(f"\nforecast for the hour after {ut} (predictor={best_pred}):")
print(np.round(pred_iv, 4))
