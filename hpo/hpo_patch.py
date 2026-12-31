"""ViT / 純 Mamba / CNN / LSTM 的 hyperparameter optimization (Optuna TPE), 用法:
    python hpo/hpo_patch.py --arch vit --mode direct
    python hpo/hpo_patch.py --arch cnn --mode anchored

只看 train/val, 完全不計算 test。目標就是 val_mse, 沒有 hpo_gnn.py 的 gap 項 (那一項曾被
train_r2<val_r2 的 trial 鑽漏洞)。seed 固定不搜尋, seed 的影響由 model/patch_forecasters.py
用多個 seed 重訓來量。結果存到 model/best_hparams_<arch>[_anchored].json。

anchored 模式 (PALS + 殘差) 用比較寬的搜尋空間: 殘差從 0 起步、訊號很小, 第一輪搜尋 (lr<=1e-3,
batch 固定) 的最佳 val_mse 只比 PALS 低 0.15%, 所以這裡把 lr 放寬到 1e-5~3e-3、batch size 也一起搜。
anchored 的 study 存在 hpo/optuna_<name>.db, 中斷後重跑同一個指令會接著跑到 n_trials 為止;
已經跑超過 n_trials 的話, 只用編號最前面的 n_trials 個完成的 trial 選最佳 (各模型比較條件一致)。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import optuna

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

import iv_common as ivc

# 每個模型一個 sqlite 檔: 多個 process 同時建立同一個新 db 的 schema 會互相衝突

# Mamba 一個 epoch 比 ViT 慢約 10 倍, 所以 trial 少一點、batch 大一點
CONFIG = {
    "vit": dict(default=ivc.DEFAULT_HP_VIT, builder=ivc.build_model_vit,
                n_trials=30, epochs=80, patience=10, batch_size=4,
                anchored_trials=10, anchored_batch_sizes=[4, 8, 16]),
    "mamba": dict(default=ivc.DEFAULT_HP_PURE_MAMBA, builder=ivc.build_model_pure_mamba,
                  n_trials=15, epochs=50, patience=8, batch_size=8,
                  anchored_trials=10, anchored_batch_sizes=[8, 16]),
    "cnn": dict(default=ivc.DEFAULT_HP_CNN_PATCH, builder=ivc.build_model_cnn_patch,
                n_trials=40, epochs=80, patience=10, batch_size=4,
                anchored_trials=10, anchored_batch_sizes=[4, 8, 16]),
    "lstm": dict(default=ivc.DEFAULT_HP_LSTM_PATCH, builder=ivc.build_model_lstm_patch,
                 n_trials=40, epochs=80, patience=10, batch_size=4,
                 anchored_trials=10, anchored_batch_sizes=[4, 8, 16]),
    # ViT-Mamba 混合: x 軸 attention + tau 軸 Mamba。direct 也只跑 10 組, 而且存進 db (persist_direct),
    # 中斷可以接著跑, plot_hpo_comparison.py 也直接讀 db
    "vitmamba": dict(default=ivc.DEFAULT_HP_VIT_MAMBA, builder=ivc.build_model_vit_mamba,
                     n_trials=10, epochs=80, patience=10, batch_size=8, persist_direct=True,
                     anchored_trials=10, anchored_batch_sizes=[4, 8, 16]),
    # ViT-Mamba-AE: 模擬曲面走去噪 autoencoder 分支, 只能跟 --forecast-inputs 一起用
    "vitmambaae": dict(default=ivc.DEFAULT_HP_VIT_MAMBA_AE, builder=ivc.build_model_vit_mamba_ae,
                       n_trials=10, epochs=80, patience=10, batch_size=8, persist_direct=True,
                       anchored_trials=10, anchored_batch_sizes=[4, 8, 16]),
}


FC_TRIALS = 10  # --forecast-inputs 的版本 (direct / anchored 都是) 一律跑 10 組


def suggest(trial, arch, anchored):
    cfg = CONFIG[arch]
    lr_range = (1e-5, 3e-3) if anchored else (3e-5, 1e-3)
    hp = dict(
        lr=trial.suggest_float("lr", *lr_range, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 3e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
    )
    if arch == "vit":
        hp.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                  n_layers=trial.suggest_int("n_layers", 2, 6),
                  patch_size=trial.suggest_categorical("patch_size", [2, 4]))
    elif arch == "mamba":
        hp.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                  n_layers=trial.suggest_int("n_layers", 1, 3),
                  state_dim=trial.suggest_categorical("state_dim", [8, 16, 32]))
    elif arch == "vitmamba":
        hp.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                  n_layers=trial.suggest_int("n_layers", 1, 4),
                  state_dim=trial.suggest_categorical("state_dim", [8, 16, 32]))
    elif arch == "vitmambaae":
        hp.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                  n_layers=trial.suggest_int("n_layers", 1, 4),
                  state_dim=trial.suggest_categorical("state_dim", [8, 16, 32]),
                  code_dim=trial.suggest_categorical("code_dim", [8, 16, 32]),
                  noise_std=trial.suggest_float("noise_std", 0.005, 0.05, log=True),
                  drop_prob=trial.suggest_float("drop_prob", 0.0, 0.4),
                  recon_weight=trial.suggest_float("recon_weight", 1e-4, 1.0, log=True),
                  align_weight=trial.suggest_float("align_weight", 1e-5, 1e-1, log=True))
    elif arch == "lstm":
        hp.update(d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
                  n_layers=trial.suggest_int("n_layers", 1, 3),
                  patch_size=trial.suggest_categorical("patch_size", [1, 2]))
    else:
        hp.update(d_model=trial.suggest_categorical("d_model", [16, 32, 64, 128]),
                  n_layers=trial.suggest_int("n_layers", 1, 5),
                  kernel_size=trial.suggest_categorical("kernel_size", [3, 5]))
    if anchored:
        hp.update(batch_size=trial.suggest_categorical("batch_size", cfg["anchored_batch_sizes"]))
    return hp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=list(CONFIG), required=True)
    parser.add_argument("--mode", choices=["direct", "anchored"], required=True)
    parser.add_argument("--forecast-inputs", action="store_true",
                        help="輸入多加 dataset/Output/*_t+1*.csv 的預測曲面; 名稱加 _fc, 一律 10 組並存進 db")
    args = parser.parse_args()

    cfg = CONFIG[args.arch]
    anchored = args.mode == "anchored"
    fc = args.forecast_inputs
    name = (f"{args.arch}_anchored" if anchored else args.arch) + ("_fc" if fc else "")
    n_trials = FC_TRIALS if fc else (cfg["anchored_trials"] if anchored else cfg["n_trials"])
    if args.arch == "vitmambaae" and not fc:
        parser.error("vitmambaae 需要 --forecast-inputs")
    data = ivc.load_data(forecast_inputs=fc)
    print(f"{name}: surface input channels={data.surf_dim}", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        hp = dict(cfg["default"], anchored=anchored, seed=42, epochs=cfg["epochs"],
                  patience=cfg["patience"], batch_size=cfg["batch_size"])
        hp.update(suggest(trial, args.arch, anchored))
        _, info = ivc.train_model(data, hp, verbose=False, model_builder=cfg["builder"])
        trial.set_user_attr("epochs_ran", info.epochs_ran)
        print(f"trial {trial.number:02d} val_mse={info.best_val_mse:.5e} epochs={info.epochs_ran} "
              f"{trial.params}", flush=True)
        return info.best_val_mse

    sampler = optuna.samplers.TPESampler(seed=2024)
    if anchored or fc or cfg.get("persist_direct", False):
        study = optuna.create_study(direction="minimize", sampler=sampler, storage=f"sqlite:///hpo/optuna_{name}.db",
                                    study_name=name, load_if_exists=True)
        done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        print(f"study {name}: {done} trials already done, running {max(0, n_trials - done)} more", flush=True)
        study.optimize(objective, n_trials=max(0, n_trials - done))
    else:
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

    completed = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
                       key=lambda t: t.number)[:n_trials]
    best = min(completed, key=lambda t: t.value)
    best_hp = dict(cfg["default"], anchored=anchored, batch_size=cfg["batch_size"])
    best_hp.update(best.params)  # anchored 的 batch_size 也在 params 裡, 會覆蓋預設值
    out = Path(f"model/best_hparams_{name}.json")
    out.write_text(json.dumps({
        "hp": best_hp,
        "search_info": {"trial_number": best.number, "val_mse": best.value,
                        "epochs_ran": best.user_attrs["epochs_ran"], "n_trials": len(completed)},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"best trial {best.number}: val_mse={best.value:.5e}  saved to {out}")


if __name__ == "__main__":
    main()
