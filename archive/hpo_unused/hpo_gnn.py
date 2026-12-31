"""gnn.py 模型 (把 (tau,x) 格子當圖節點、用座標距離算鄰接矩陣的 GNN) 的 hyperparameter
optimization。跟 hpo.py / hpo_cnn_transformer.py 結構一樣, 只是 model_builder 換成
ivc.build_model_gnn, 多搜圖結構本身的兩個超參數 (knn_k: 每個節點留幾個最近鄰, sigma: 高斯核
寬度), 存到獨立的 best_hparams_gnn.json。

只用 train/val 資料選超參數, test 集只在每個 trial 訓練完後順便算出來記錄, 不影響挑選。
目標: score = val_mse + GAP_WEIGHT * max(0, train_r2 - val_r2)。

注意: study.best_trial 是機械式選 score 最小的 trial, 曾經在 ST-Transformer 的搜尋裡選到一個
train_r2 < val_r2 (gap 被鑽漏洞變成 0) 但 test_r2 很差的 trial -- 跑完務必看過 leaderboard 的
epochs_ran/gap/test_r2, 不要盲目相信自動選出來的 best_trial。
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

BEST_HP_PATH = Path("model/best_hparams_gnn.json")  # 模型程式碼跟最佳 hyperparameter 都放在 model/

N_TRIALS = 25
SEARCH_SEED = 2024
SEARCH_EPOCHS = 80
SEARCH_PATIENCE = 10
GAP_WEIGHT = 0.01

optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial, data):
    hp = dict(ivc.DEFAULT_HP_GNN)
    hp.update(
        seed=trial.suggest_int("seed", 0, 100_000),
        lr=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 3e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        hidden=trial.suggest_categorical("hidden", [32, 64, 128]),
        n_layers=trial.suggest_int("n_layers", 2, 5),
        knn_k=trial.suggest_int("knn_k", 4, 16),
        sigma=trial.suggest_float("sigma", 0.3, 3.0, log=True),
        epochs=SEARCH_EPOCHS,
        patience=SEARCH_PATIENCE,
    )

    model, info = ivc.train_model(data, hp, ckpt_path=None, verbose=False, model_builder=ivc.build_model_gnn)
    train_ev = ivc.evaluate(model, data, data.train_starts, hp["batch_size"], hp["seq_len"])
    val_ev = ivc.evaluate(model, data, data.val_starts, hp["batch_size"], hp["seq_len"])
    gap = max(0.0, train_ev.r2 - val_ev.r2)
    score = val_ev.mse + GAP_WEIGHT * gap

    test_ev = ivc.evaluate(model, data, data.test_starts, hp["batch_size"], hp["seq_len"])
    trial.set_user_attr("train_r2", train_ev.r2)
    trial.set_user_attr("val_r2", val_ev.r2)
    trial.set_user_attr("val_mse", val_ev.mse)
    trial.set_user_attr("gap", gap)
    trial.set_user_attr("test_r2", test_ev.r2)
    trial.set_user_attr("test_mse", test_ev.mse)
    trial.set_user_attr("epochs_ran", info.epochs_ran)

    print(f"trial {trial.number:03d}  seed={hp['seed']:6d}  lr={hp['lr']:.2e}  wd={hp['weight_decay']:.2e}  "
          f"dropout={hp['dropout']:.2f}  hidden={hp['hidden']:3d}  n_layers={hp['n_layers']}  "
          f"knn_k={hp['knn_k']:2d}  sigma={hp['sigma']:.2f}  epochs_ran={info.epochs_ran:3d}  "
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
    print(f"{'trial':>5} {'seed':>7} {'lr':>10} {'weight_decay':>12} {'dropout':>7} {'hidden':>6} "
          f"{'n_layers':>8} {'knn_k':>5} {'sigma':>6} {'epochs_ran':>10} "
          f"{'train_r2':>9} {'val_r2':>7} {'gap':>7} {'val_mse':>9} {'score':>9} {'test_r2':>8}")
    for t in ranked[:10]:
        p = t.params
        a = t.user_attrs
        print(f"{t.number:5d} {p['seed']:7d} {p['lr']:10.2e} {p['weight_decay']:12.2e} {p['dropout']:7.2f} "
              f"{p['hidden']:6d} {p['n_layers']:8d} {p['knn_k']:5d} {p['sigma']:6.2f} {a['epochs_ran']:10d} "
              f"{a['train_r2']:9.4f} {a['val_r2']:7.4f} {a['gap']:7.4f} {a['val_mse']:9.5f} {t.value:9.5f} {a['test_r2']:8.4f}")

    best = study.best_trial
    best_hp = dict(ivc.DEFAULT_HP_GNN)
    best_hp.update(
        seed=best.params["seed"], lr=best.params["lr"], weight_decay=best.params["weight_decay"],
        dropout=best.params["dropout"], hidden=best.params["hidden"], n_layers=best.params["n_layers"],
        knn_k=best.params["knn_k"], sigma=best.params["sigma"],
    )

    BEST_HP_PATH.write_text(
        json.dumps({
            "hp": best_hp,
            "search_info": {
                "trial_number": best.number, "score": best.value,
                "train_r2": best.user_attrs["train_r2"], "val_r2": best.user_attrs["val_r2"],
                "gap": best.user_attrs["gap"], "val_mse": best.user_attrs["val_mse"],
                "test_r2_for_reference_only": best.user_attrs["test_r2"],
                "epochs_ran": best.user_attrs["epochs_ran"],
                "warning": "study.best_trial 是機械式選 score 最小, 沒有排除 train_r2<val_r2 的 "
                           "gap-exploit 邊界情況 -- 套用這份設定前請對照上面印出的 leaderboard, "
                           "確認這個 trial 不是靠早停 (epochs_ran 很小) + gap=0 僥倖贏的。",
            },
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n最佳 trial #{best.number}: {best_hp}")
    print(f"已存到 {BEST_HP_PATH} -- 套用前請先檢查上面的 leaderboard 有沒有 gap-exploit 的邊界情況。")
    print("執行 gnn.py 會自動讀取這個檔案並用完整 epochs/patience 重新訓練、在 test 集上做最終評估。")


if __name__ == "__main__":
    main()
