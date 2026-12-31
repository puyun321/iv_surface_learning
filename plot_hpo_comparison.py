"""各模型 Optuna 調參結果的比較圖, 輸出到 call_result/model_comparison/:

1) hpo_optimization_history.png  每個模型一張: 每個 trial 的 val MSE (點) + 目前為止最佳 (線)。
   anchored 模型畫上 PALS 的 val MSE (虛線) 當參考 -- anchored 是在 PALS 上學殘差, 低於虛線才算有學到東西。
2) hpo_anchored_params.png       四個 anchored 模型共有的超參數 (lr / weight_decay / dropout / d_model /
   batch_size) 對 val MSE 的散佈圖, y 軸是「相對 PALS 的 val MSE 變化 (%)」。
3) hpo_best_val_mse.png          每個模型調參後最佳的 val MSE, 跟 PALS 對照。
4) hpo_best_hparams.csv          每個模型選出的超參數。

資料來源: anchored 模型讀 hpo/optuna_<name>.db (只取編號最前面的 10 個完成的 trial, 跟
hpo/hpo_patch.py 選最佳時的規則一致); ViT / Mamba (direct) 當時沒有存 db, 從 logs/hpo_<name>_run.log 解析。
只用 train/val, 不碰 test。
"""
import ast
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = os.path.join("call_result", "model_comparison")
os.makedirs(OUT_DIR, exist_ok=True)

ANCHORED = {  # 顯示名稱 -> (study 名稱, 顏色)
    "ViT-Anchored": ("vit_anchored", "tab:blue"),
    "Mamba-Anchored": ("mamba_anchored", "tab:green"),
    "CNN2D-Anchored": ("cnn_anchored", "tab:red"),
    "LSTM-Anchored": ("lstm_anchored", "tab:brown"),
    "ViT-Mamba-Anchored": ("vitmamba_anchored", "tab:cyan"),
    "ViT-Mamba-Anchored+FC": ("vitmamba_anchored_fc", "navy"),
    "Mamba-Anchored+FC": ("mamba_anchored_fc", "tab:olive"),
    "ViT-Mamba-AE-Anchored": ("vitmambaae_anchored_fc", "darkmagenta"),
}
DIRECT = {
    "ViT": ("vit", "tab:orange"),
    "Mamba": ("mamba", "tab:purple"),
    "ViT-Mamba": ("vitmamba", "tab:pink"),  # 這個有存 db, 但 log 格式相同, 一樣從 log 讀
    "ViT+FC": ("vit_fc", "gold"),
    "CNN2D+FC": ("cnn_fc", "tab:gray"),
    "LSTM+FC": ("lstm_fc", "peru"),
    "ViT-Mamba-AE": ("vitmambaae_fc", "crimson"),
}
N_TRIALS_ANCHORED = 10
SHARED_PARAMS = ["lr", "weight_decay", "dropout", "d_model", "batch_size"]
LOG_PARAMS = {"lr", "weight_decay"}

optuna.logging.set_verbosity(optuna.logging.WARNING)

# PALS 的 val MSE (只看有報價的格子, 跟 iv_common.evaluate 一樣)
pals_val = pd.read_csv(os.path.join("call_result", "pals", "val_predictions.csv"))
PALS_VAL_MSE = float(((pals_val["predicted"] - pals_val["actual"]) ** 2).mean())

trials = {}  # 顯示名稱 -> DataFrame(trial, val_mse, <params>)
for name, (study_name, _) in ANCHORED.items():
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///hpo/optuna_{study_name}.db")
    done = sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE),
                  key=lambda t: t.number)[:N_TRIALS_ANCHORED]
    trials[name] = pd.DataFrame([dict(trial=t.number, val_mse=t.value, **t.params) for t in done])

line_re = re.compile(r"^trial (\d+) val_mse=([0-9.eE+-]+) epochs=\d+ (\{.*\})\s*$")
for name, (log_name, _) in DIRECT.items():
    rows = []
    with open(os.path.join("logs", f"hpo_{log_name}_run.log"), encoding="utf-8") as f:
        for line in f:
            m = line_re.match(line)
            if m:
                rows.append(dict(trial=int(m.group(1)), val_mse=float(m.group(2)), **ast.literal_eval(m.group(3))))
    trials[name] = pd.DataFrame(rows)

colors = {n: c for n, (_, c) in {**ANCHORED, **DIRECT}.items()}
order = list(ANCHORED) + list(DIRECT)

# ---------- 1) optimization history ----------
n_cols = 4
n_rows = int(np.ceil(len(order) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.7 * n_cols, 5.5 * n_rows))
for ax in axes.flat[len(order):]:
    ax.set_visible(False)
for ax, name in zip(axes.flat, order):
    df = trials[name]
    ax.scatter(df["trial"], df["val_mse"], color=colors[name], s=45, zorder=3, label="trial")
    ax.plot(df["trial"], df["val_mse"].cummin(), color=colors[name], lw=2, label="best so far")
    if name in ANCHORED:
        ax.axhline(PALS_VAL_MSE, color="black", ls="--", lw=1.2, label=f"PALS ({PALS_VAL_MSE:.4e})")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    else:
        ax.set_yscale("log")
    best = df["val_mse"].min()
    ax.set_title(f"{name}  ({len(df)} trials, best {best:.4e})", fontsize=14)
    ax.set_xlabel("trial")
    ax.set_ylabel("val MSE")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
fig.suptitle("Optuna optimization history (validation MSE, lower is better)", fontsize=18)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT_DIR, "hpo_optimization_history.png"), dpi=110)
plt.close(fig)

# ---------- 2) anchored: 超參數 vs 相對 PALS 的 val MSE ----------
fig, axes = plt.subplots(1, len(SHARED_PARAMS), figsize=(5 * len(SHARED_PARAMS), 5.5), sharey=True)
for ax, param in zip(axes, SHARED_PARAMS):
    for name in ANCHORED:
        df = trials[name]
        rel = (df["val_mse"] / PALS_VAL_MSE - 1) * 100
        ax.scatter(df[param], rel, color=colors[name], s=50, alpha=0.8, label=name)
    if param in LOG_PARAMS:
        ax.set_xscale("log")
    if param in ("d_model", "batch_size"):
        ax.set_xscale("log", base=2)
        vals = sorted({v for n in ANCHORED for v in trials[n][param]})
        ax.set_xticks(vals)
        ax.set_xticklabels([str(int(v)) for v in vals])
        ax.minorticks_off()
    ax.axhline(0, color="black", ls="--", lw=1.2)
    ax.set_xlabel(param, fontsize=13)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("val MSE vs PALS (%)\n(below 0 = better than PALS)", fontsize=12)
axes[0].legend(fontsize=10)
fig.suptitle("Anchored models: hyperparameter vs validation MSE (each point = one Optuna trial)", fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT_DIR, "hpo_anchored_params.png"), dpi=110)
plt.close(fig)

# ---------- 3) 最佳 val MSE ----------
best_vals = [trials[n]["val_mse"].min() for n in order]
fig, axes = plt.subplots(1, 2, figsize=(17, 6), gridspec_kw=dict(width_ratios=[3, 2]))
ax = axes[0]
bars = ax.bar(order, best_vals, color=[colors[n] for n in order])
ax.axhline(PALS_VAL_MSE, color="black", ls="--", lw=1.2, label=f"PALS ({PALS_VAL_MSE:.4e})")
for b, v in zip(bars, best_vals):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3e}", ha="center", va="bottom", fontsize=9, rotation=90)
ax.set_ylabel("best val MSE")
ax.set_ylim(0, max(best_vals) * 1.3)
ax.set_title("All models (best trial)", fontsize=14)
ax.tick_params(axis="x", rotation=35)
plt.setp(ax.get_xticklabels(), ha="right")
ax.legend()
ax.grid(alpha=0.3, axis="y")
# anchored 彼此差異太小, 在同一張 bar 上看不出來 -> 另外畫相對 PALS 的變化
ax = axes[1]
rel = [(trials[n]["val_mse"].min() / PALS_VAL_MSE - 1) * 100 for n in ANCHORED]
bars = ax.bar(list(ANCHORED), rel, color=[colors[n] for n in ANCHORED])
for b, v in zip(bars, rel):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}%", ha="center", va="top", fontsize=10)
ax.axhline(0, color="black", lw=1)
ax.set_ylabel("best val MSE vs PALS (%)")
ax.set_title("Anchored models only (relative to PALS)", fontsize=14)
ax.tick_params(axis="x", rotation=35)
plt.setp(ax.get_xticklabels(), ha="right")
ax.grid(alpha=0.3, axis="y")
fig.suptitle("Best validation MSE after Optuna tuning", fontsize=17)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(OUT_DIR, "hpo_best_val_mse.png"), dpi=110)
plt.close(fig)

# ---------- 4) 選出的超參數 ----------
rows = []
for name in order:
    df = trials[name]
    best = df.loc[df["val_mse"].idxmin()].dropna().to_dict()
    rows.append(dict(model=name, n_trials=len(df), best_trial=int(best.pop("trial")),
                     best_val_mse=best.pop("val_mse"),
                     val_mse_vs_pals_pct=(df["val_mse"].min() / PALS_VAL_MSE - 1) * 100, **best))
table = pd.DataFrame(rows)
table.to_csv(os.path.join(OUT_DIR, "hpo_best_hparams.csv"), index=False)
print(f"PALS val MSE = {PALS_VAL_MSE:.6e}")
print(table.to_string(index=False))
print(f"saved figures to {OUT_DIR}")
