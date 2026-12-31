"""把最佳模型 MR-ViT-Mamba (vitmambaae_anchored_fc) 的下一小時 (T+1) 預測與 T+1 實際觀測值整理到 best_result/。

格式跟 dataset/Output/*_IV_surface_t+1.csv 一樣 (datetime = 被預測的那一小時), 最後多一欄 split:
  best_result/MR-ViT-Mamba_call_forecast_t+1.csv   預測 IV
  best_result/call_observation_t+1.csv             同一小時、同一格的實際 IV
  best_result/MR-ViT-Mamba_put_forecast_t+1.csv
  best_result/put_observation_t+1.csv
預測檔與觀測檔逐列對齊 (同樣的 datetime / tau / x 順序), 只含目標小時有報價的格子 (評估用的那些格子)。
split: train (訓練期, in-sample) / val / test。
資料來源: <target>_result/vitmambaae_anchored_fc/{train,val,test}_predictions.csv (沒有時間欄, 這裡依
save_predictions_csv 的列順序把目標小時補回去, 並檢查 actual 跟原始曲面一致)。
用法: python export_best_result.py
"""
import os
import sys

import numpy as np
import pandas as pd

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

MODEL_DIR = "vitmambaae_anchored_fc"
OUT_DIR = "best_result"
COLS = ["datetime", "year_to_expiry (tau)", "ln_K_over_S (x)", "implied_volatility (y)", "split"]
os.makedirs(OUT_DIR, exist_ok=True)

for target in ("call", "put"):
    data = ivc.load_data(target=target)
    M = data.M.numpy() > 0
    X = data.X.numpy()
    fc, obs = [], []
    for split, starts in [("train", data.train_starts), ("val", data.val_starts), ("test", data.test_starts)]:
        df = pd.read_csv(os.path.join(f"{target}_result", MODEL_DIR, f"{split}_predictions.csv"))
        hours = np.array(starts) + ivc.SEQ_LEN
        k, h, w = np.nonzero(M[hours])  # 同 save_predictions_csv 的順序: 小時 -> tau -> x
        assert len(df) == len(k), (target, split, len(df), len(k))
        assert np.allclose(df["tau"], data.tau_grid[h]) and np.allclose(df["x"], data.x_grid[w]), (target, split)
        assert np.allclose(df["actual"], X[hours[k], h, w], atol=1e-6), (target, split)
        base = pd.DataFrame({
            "datetime": data.pivot.index[hours[k]].strftime("%Y-%m-%d %H:%M:%S"),
            "year_to_expiry (tau)": data.tau_grid[h], "ln_K_over_S (x)": data.x_grid[w] + 0.0,  # +0.0: -0.0 -> 0.0
            "split": split})
        fc.append(base.assign(**{"implied_volatility (y)": df["predicted"].to_numpy()}))
        obs.append(base.assign(**{"implied_volatility (y)": df["actual"].to_numpy()}))
    fc, obs = pd.concat(fc)[COLS], pd.concat(obs)[COLS]
    f_path = os.path.join(OUT_DIR, f"MR-ViT-Mamba_{target}_forecast_t+1.csv")
    o_path = os.path.join(OUT_DIR, f"{target}_observation_t+1.csv")
    fc.to_csv(f_path, index=False)
    obs.to_csv(o_path, index=False)
    for split in ("train", "val", "test"):
        s = fc["split"] == split
        e = np.abs(fc.loc[s, "implied_volatility (y)"] - obs.loc[s, "implied_volatility (y)"])
        print(f"{target} {split:5s} rows {s.sum():6d}  hours {fc.loc[s, 'datetime'].nunique():3d}  "
              f"{fc.loc[s, 'datetime'].iloc[0]} .. {fc.loc[s, 'datetime'].iloc[-1]}  MAE {e.mean():.6f}")
    print(f"saved {f_path}, {o_path}")
