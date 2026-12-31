"""ViT / 純 Mamba / CNN / LSTM (direct 與 anchored) 共用的訓練與評估流程, 模型定義見 iv_common.py 的
SurfaceViT / SurfaceMamba / SurfaceCNN / SurfaceLSTM。

各模型有自己的執行檔 (直接 python model/<檔名>.py):
    model/vit.py             ViT
    model/vit_anchored.py    ViT-Anchored    (PALS + ViT 預測殘差)
    model/mamba.py           純 Mamba        (完全沒有 attention; 舊的 ST-Mamba 在 archive/model_unused/)
    model/mamba_anchored.py  Mamba-Anchored
    model/cnn2d_anchored.py  CNN2D-Anchored
    model/lstm_anchored.py   LSTM-Anchored
    model/vit_mamba.py           ViT-Mamba 混合   (x 軸 attention + tau 軸 Mamba)
    model/vit_mamba_anchored.py  ViT-Mamba-Anchored
加了預測曲面輸入 (dataset/Output/*_t+1*.csv, 名稱加 _fc) 的版本:
    model/vit_mamba_anchored_fc.py, model/mamba_anchored_fc.py, model/vit_fc.py, model/cnn2d_fc.py
    model/vit_mamba_ae.py, model/vit_mamba_ae_anchored.py   ViT-Mamba-AE: 模擬曲面另走去噪 autoencoder,
        code 與 ViT 特徵對齊後再進 Mamba (一定要 --forecast-inputs)
這支也可以直接跑: python model/patch_forecasters.py --arch vit --mode direct

讀 model/best_hparams_<name>.json (先跑 hpo/hpo_patch.py), 用多個 seed 重訓。val_mse 最低的
seed 存成 checkpoints/<name>.pt + call_result/<name>/*_predictions.csv (給 compare_models.py 用),
每個 seed 的 val/test 都記到 call_result/<name>/seed_runs.csv, 用來看結果對 seed 有多敏感。
最後跟其他模型的執行檔一樣, 用最新 SEQ_LEN 小時預測下一小時的曲面 (真正的未來, 沒有標籤)。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import iv_common as ivc

BUILDERS = {"vit": ivc.build_model_vit, "mamba": ivc.build_model_pure_mamba, "cnn": ivc.build_model_cnn_patch,
            "lstm": ivc.build_model_lstm_patch, "vitmamba": ivc.build_model_vit_mamba,
            "vitmambaae": ivc.build_model_vit_mamba_ae}
SEEDS = [42, 43, 44, 45, 46]


def model_name(arch, mode, forecast_inputs=False):
    """結果/超參數/checkpoint 用的名稱, 例如 vitmamba_anchored, 加了預測曲面輸入的再接 _fc。"""
    return (f"{arch}_anchored" if mode == "anchored" else arch) + ("_fc" if forecast_inputs else "")


def run(arch, mode, forecast_inputs=False, target="call"):
    """forecast_inputs=True: 輸入多加 dataset/Output/*_t+1*.csv 的預測曲面 (見 iv_common.FORECAST_CSVS)。
    target="put": 預測 t+1 的 put IV 曲面 (見 iv_common.load_data)。超參數沿用 call 調出來的
    best_hparams_<name>.json (不重新調參), 結果存 put_result/<name>/, checkpoint 存 checkpoints/put/<name>.pt。"""
    name = model_name(arch, mode, forecast_inputs)
    hp_base = json.loads(Path(f"model/best_hparams_{name}.json").read_text(encoding="utf-8"))["hp"]
    result_dir = Path(f"{target}_result/{name}")
    result_dir.mkdir(parents=True, exist_ok=True)
    print(f"{name} target={target} hyperparams={hp_base}")

    data = ivc.load_data(forecast_inputs=forecast_inputs, target=target)
    print(f"surface input channels={data.surf_dim}")
    print(f"device={ivc.DEVICE}  extra_features={data.exo_columns}")
    print(f"train_samples={len(data.train_starts)}  val_samples={len(data.val_starts)}  "
          f"test_samples={len(data.test_starts)}")
    bs, seq_len = hp_base["batch_size"], hp_base["seq_len"]

    rows, best = [], None
    for seed in SEEDS:
        hp = dict(hp_base, seed=seed)
        model, info = ivc.train_model(data, hp, verbose=False, model_builder=BUILDERS[arch])
        val_ev = ivc.evaluate(model, data, data.val_starts, bs, seq_len)
        test_ev = ivc.evaluate(model, data, data.test_starts, bs, seq_len)
        rows.append(dict(seed=seed, epochs_ran=info.epochs_ran,
                         n_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                         val_mse=val_ev.mse, val_mae=val_ev.mae, val_r2=val_ev.r2,
                         test_rmse=test_ev.mse ** 0.5, test_mae=test_ev.mae, test_r2=test_ev.r2))
        print(rows[-1], flush=True)
        if best is None or val_ev.mse < best[0]:  # 只用 val 選 seed, test 僅記錄
            best = (val_ev.mse, seed, {k: v.detach().cpu() for k, v in model.state_dict().items()})

    _, best_seed, best_state = best
    ckpt = Path(f"checkpoints/{name}.pt") if target == "call" else Path(f"checkpoints/{target}/{name}.pt")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt)
    pd.DataFrame(rows).to_csv(result_dir / "seed_runs.csv", index=False)

    model = BUILDERS[arch](data, dict(hp_base, seed=best_seed))
    model.load_state_dict(best_state)
    model.eval()
    for split, starts in [("train", data.train_starts), ("val", data.val_starts), ("test", data.test_starts)]:
        ev = ivc.evaluate(model, data, starts, bs, seq_len)
        ivc.save_predictions_csv(ev.pred, ev.yb, ev.mb, data.tau_grid, data.x_grid,
                                 result_dir / f"{split}_predictions.csv")
        print(f"[seed {best_seed}] {split}: rmse={ev.mse ** 0.5:.5f} mae={ev.mae:.5f} r2={ev.r2:.4f}", flush=True)
    print(f"checkpoint saved to {ckpt}")

    # ---------- 用最新 SEQ_LEN 小時預測下一小時的曲面 (真正的未來, 沒有標籤可以對答案) ----------
    ut = data.pivot.index[-1] + pd.Timedelta(hours=1)
    last_start = data.T - seq_len
    # 有預測曲面輸入時, 最後一小時對應的預測檔沒有這一列 (mask=0), 模型會當成缺值處理
    future_surf = ivc.window_surface(data, last_start, seq_len).unsqueeze(0).to(ivc.DEVICE)
    future_exo = data.EXO[last_start:last_start + seq_len].unsqueeze(0).to(ivc.DEVICE)
    with torch.no_grad():
        pred_iv = model(future_surf, future_exo)[0].cpu().numpy()
    print(f"\nforecast for the hour after {ut}:")
    print(np.round(pred_iv, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=list(BUILDERS), required=True)
    parser.add_argument("--mode", choices=["direct", "anchored"], required=True)
    parser.add_argument("--forecast-inputs", action="store_true",
                        help="輸入多加 dataset/Output/*_t+1*.csv 的預測曲面, 結果名稱加 _fc")
    parser.add_argument("--target", choices=["call", "put"], default="call",
                        help="預測目標: call (預設, 結果在 call_result/) 或 put (結果在 put_result/)")
    args = parser.parse_args()
    run(args.arch, args.mode, args.forecast_inputs, args.target)
