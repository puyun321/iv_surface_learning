"""diffusion_model.py 模型 (ConditionalDiffusion) 的 hyperparameter optimization。

跟 hpo.py/hpo_cnn_transformer.py/hpo_gnn.py 不一樣的地方: objective 不是「訓練完用
evaluate() 算 val R2/MSE」, 而是直接用 DDPM 的 noise-prediction val loss
(train_diffusion_model() 回傳的 info.best_val_mse) 當 score -- 原因是 evaluate() 對
diffusion 模型會觸發完整的 n_diffusion_steps 步 reverse sampling, 每個 trial 都跑一次
train+val+test 的完整 sampling evaluate 太貴 (25 個 trial 乘上去很可觀); 而且 diffusion 的
訓練目標本來就是 noise-prediction, 用它來調參跟其他 generative model 的慣例一致。也因此這裡
不用另外加 train_r2 vs val_r2 的 gap penalty (那是點估計 R2 的漏洞, 這裡的訓練損失沒有那種
邊界情況), 直接 minimize val noise loss。

test 集的真正 R2 (拿去跟其他模型比較) 不在這裡算, 是等 HPO 選完參數後, diffusion_model.py
用完整 epochs/patience 重新訓練、跑一次真正的 evaluate() (含 reverse sampling) 才算出來。
"""
import json
import sys
from pathlib import Path

import optuna
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # 這個檔案現在在 hpo/ 子資料夾裡
os.chdir(PROJECT_ROOT)  # 讓 dataset/、checkpoints/、best_hparams*.json 的相對路徑照舊指向專案根目錄
sys.path.insert(0, str(PROJECT_ROOT))  # 讓 import iv_common 找得到 (它還在根目錄, 沒跟著搬)
sys.stdout.reconfigure(encoding="utf-8")

import iv_common as ivc

BEST_HP_PATH = Path("model/best_hparams_diffusion.json")  # 模型程式碼跟最佳 hyperparameter 都放在 model/

N_TRIALS = 25
SEARCH_SEED = 2024
SEARCH_EPOCHS = 80
SEARCH_PATIENCE = 10

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial, data):
    hp = dict(ivc.DEFAULT_HP_DIFFUSION)
    hp.update(
        seed=trial.suggest_int("seed", 0, 100_000),
        lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 3e-2, log=True),
        hidden=trial.suggest_categorical("hidden", [16, 32, 64]),
        ctx_channels=trial.suggest_categorical("ctx_channels", [16, 32, 64]),
        n_layers=trial.suggest_int("n_layers", 2, 5),
        epochs=SEARCH_EPOCHS,
        patience=SEARCH_PATIENCE,
    )

    model, info = ivc.train_diffusion_model(data, hp, ckpt_path=None, verbose=False)
    score = info.best_val_mse  # DDPM noise-prediction val loss, 越小越好

    trial.set_user_attr("epochs_ran", info.epochs_ran)
    print(f"trial {trial.number:03d}  seed={hp['seed']:6d}  lr={hp['lr']:.2e}  wd={hp['weight_decay']:.2e}  "
          f"hidden={hp['hidden']:3d}  ctx_channels={hp['ctx_channels']:3d}  n_layers={hp['n_layers']}  "
          f"epochs_ran={info.epochs_ran:3d}  val_noise_mse={score:.5f}")
    return score


def main():
    print(f"device={ivc.DEVICE}")
    data = ivc.load_data()
    print(f"train_samples={len(data.train_starts)}  val_samples={len(data.val_starts)}  test_samples={len(data.test_starts)}")
    print(f"n_trials={N_TRIALS}  search_epochs<={SEARCH_EPOCHS}  search_patience={SEARCH_PATIENCE}\n")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEARCH_SEED))
    study.optimize(lambda trial: objective(trial, data), n_trials=N_TRIALS)

    ranked = sorted(study.trials, key=lambda t: t.value)
    print("\n===== leaderboard (前 10 名, 依 val_noise_mse 由小到大) =====")
    print(f"{'trial':>5} {'seed':>7} {'lr':>10} {'weight_decay':>12} {'hidden':>6} {'ctx_channels':>12} "
          f"{'n_layers':>8} {'epochs_ran':>10} {'val_noise_mse':>13}")
    for t in ranked[:10]:
        p = t.params
        a = t.user_attrs
        print(f"{t.number:5d} {p['seed']:7d} {p['lr']:10.2e} {p['weight_decay']:12.2e} {p['hidden']:6d} "
              f"{p['ctx_channels']:12d} {p['n_layers']:8d} {a['epochs_ran']:10d} {t.value:13.5f}")

    best = study.best_trial
    best_hp = dict(ivc.DEFAULT_HP_DIFFUSION)
    best_hp.update(
        seed=best.params["seed"], lr=best.params["lr"], weight_decay=best.params["weight_decay"],
        hidden=best.params["hidden"], ctx_channels=best.params["ctx_channels"], n_layers=best.params["n_layers"],
    )

    BEST_HP_PATH.write_text(
        json.dumps({
            "hp": best_hp,
            "search_info": {
                "trial_number": best.number, "val_noise_mse": best.value,
                "epochs_ran": best.user_attrs["epochs_ran"],
                "note": "score 是 DDPM noise-prediction 的 val loss, 不是 test R2 -- 真正的 test "
                        "R2 要等 diffusion_model.py 用完整 epochs/patience 重新訓練、跑一次含 "
                        "reverse sampling 的 evaluate() 才知道。",
            },
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n最佳 trial #{best.number}: {best_hp}")
    print(f"已存到 {BEST_HP_PATH}。執行 diffusion_model.py 會自動讀取這個檔案並用完整 epochs/patience "
          f"重新訓練、在 test 集上做最終評估 (含真正的 reverse sampling, 才會得到能跟其他模型比較的 test R2)。")


if __name__ == "__main__":
    main()
