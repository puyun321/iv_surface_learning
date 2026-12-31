"""st_transformer.py 模型的 hyperparameter optimization。

只用 train/val 資料選超參數 (train 拿來訓練, val 拿來當 objective), test 集完全不參與挑選
只在每個 trial 訓練完後順便算出來記錄, 給人看有沒有跟 train/val 差太遠, 不會回饋給 optuna。

search 的超參數:
  - seed          : 權重初始化 + shuffle 順序, 不同 seed 訓練結果會不一樣, 一併當作超參數搜
  - lr            : AdamW learning rate
  - weight_decay  : AdamW 的 L2 penalty term, 越大越壓權重, 是主要的正則化手段
  - dropout       : attention/MLP 內部的 dropout, 也是正則化手段

目標 (objective, 越小越好):
  score = val_mse + GAP_WEIGHT * max(0, train_r2 - val_r2)
用 val_mse 選最準的模型, 同時對「train 遠比 val 準」的組合加一點懲罰, 逼搜尋往不容易 overfit
的方向走, 讓最後 test R² 比較不會掉太多。

跑完會把最佳超參數存到 best_hparams.json, st_transformer.py 下次執行會自動讀取套用
(裡面的 epochs/patience 會還原成正式訓練的完整預算, search 階段用比較短的預算加快搜尋)。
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

BEST_HP_PATH = Path("model/best_hparams.json")  # 模型程式碼跟最佳 hyperparameter 都放在 model/

N_TRIALS = 25
SEARCH_SEED = 2024  # 控制 TPE sampler 挑 trial 的順序, 跟模型訓練用的 seed 是兩回事
SEARCH_EPOCHS = 80  # search 階段用比正式訓練 (150) 短的 epoch 上限, 加快搜尋
SEARCH_PATIENCE = 10  # 同上, 比正式訓練 (15) 短
GAP_WEIGHT = 0.01  # train_r2 - val_r2 每差 0.1, 加大約 0.001 的懲罰 (跟 val_mse 同量級)

optuna.logging.set_verbosity(optuna.logging.WARNING)  # 自己印, 不要 optuna 內建的每行 log


def objective(trial, data):
    hp = dict(ivc.DEFAULT_HP)
    hp.update(
        seed=trial.suggest_int("seed", 0, 100_000),
        lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 3e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        epochs=SEARCH_EPOCHS,
        patience=SEARCH_PATIENCE,
    )

    model, info = ivc.train_model(data, hp, ckpt_path=None, verbose=False)
    train_ev = ivc.evaluate(model, data, data.train_starts, hp["batch_size"], hp["seq_len"])
    val_ev = ivc.evaluate(model, data, data.val_starts, hp["batch_size"], hp["seq_len"])
    gap = max(0.0, train_ev.r2 - val_ev.r2)
    score = val_ev.mse + GAP_WEIGHT * gap

    # test 只用來記錄/觀察, 不影響 score, 也不會被 optuna 拿去選下一組超參數
    test_ev = ivc.evaluate(model, data, data.test_starts, hp["batch_size"], hp["seq_len"])
    trial.set_user_attr("train_r2", train_ev.r2)
    trial.set_user_attr("val_r2", val_ev.r2)
    trial.set_user_attr("val_mse", val_ev.mse)
    trial.set_user_attr("gap", gap)
    trial.set_user_attr("test_r2", test_ev.r2)
    trial.set_user_attr("test_mse", test_ev.mse)
    trial.set_user_attr("epochs_ran", info.epochs_ran)

    print(f"trial {trial.number:03d}  seed={hp['seed']:6d}  lr={hp['lr']:.2e}  wd={hp['weight_decay']:.2e}  "
          f"dropout={hp['dropout']:.2f}  epochs_ran={info.epochs_ran:3d}  "
          f"train_r2={train_ev.r2:.4f}  val_r2={val_ev.r2:.4f}  gap={gap:.4f}  val_mse={val_ev.mse:.5f}  "
          f"score={score:.5f}   (test_r2={test_ev.r2:.4f}, 僅供參考不影響挑選)")
    return score


def main():
    print(f"device={ivc.DEVICE}")
    data = ivc.load_data()
    print(f"train_samples={len(data.train_starts)}  val_samples={len(data.val_starts)}  test_samples={len(data.test_starts)}")
    print(f"n_trials={N_TRIALS}  search_epochs<={SEARCH_EPOCHS}  search_patience={SEARCH_PATIENCE}  gap_weight={GAP_WEIGHT}\n")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEARCH_SEED))
    study.optimize(lambda trial: objective(trial, data), n_trials=N_TRIALS)

    ranked = sorted(study.trials, key=lambda t: t.value)
    print("\n===== leaderboard (前 10 名, 依 score 由小到大) =====")
    print(f"{'trial':>5} {'seed':>7} {'lr':>10} {'weight_decay':>12} {'dropout':>7} "
          f"{'train_r2':>9} {'val_r2':>7} {'gap':>7} {'val_mse':>9} {'score':>9} {'test_r2':>8}")
    for t in ranked[:10]:
        p = t.params
        a = t.user_attrs
        print(f"{t.number:5d} {p['seed']:7d} {p['lr']:10.2e} {p['weight_decay']:12.2e} {p['dropout']:7.2f} "
              f"{a['train_r2']:9.4f} {a['val_r2']:7.4f} {a['gap']:7.4f} {a['val_mse']:9.5f} {t.value:9.5f} {a['test_r2']:8.4f}")

    best = study.best_trial
    best_hp = dict(ivc.DEFAULT_HP)
    best_hp.update(
        seed=best.params["seed"], lr=best.params["lr"],
        weight_decay=best.params["weight_decay"], dropout=best.params["dropout"],
    )  # epochs/patience 用 DEFAULT_HP 裡正式訓練的完整預算, 不是 search 階段縮短過的

    BEST_HP_PATH.write_text(
        json.dumps({
            "hp": best_hp,
            "search_info": {
                "trial_number": best.number, "score": best.value,
                "train_r2": best.user_attrs["train_r2"], "val_r2": best.user_attrs["val_r2"],
                "gap": best.user_attrs["gap"], "val_mse": best.user_attrs["val_mse"],
                "test_r2_for_reference_only": best.user_attrs["test_r2"],
            },
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n最佳 trial #{best.number}: {best_hp}")
    print(f"已存到 {BEST_HP_PATH}, 執行 st_transformer.py 會自動套用並用完整 epochs/patience 重新訓練、"
          f"在 test 集上做最終評估。")


if __name__ == "__main__":
    main()
