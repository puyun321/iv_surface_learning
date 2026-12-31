"""MR-ViT-Mamba 的因子重要性分析 (全部 108 個 test sample), 目的是檢查模擬曲面輸入
(dataset/Output 的 call/put_IV_surface_t+1 與 *_kappa_tau 四個檔案) 有沒有貢獻。兩種方法:

1) Input contribution (gradient x input attribution)
   目標 = 模型在 PALS base 之上學到的殘差 r = ŷ - PALS, 取「有報價格子的 |r| 平均」。
   對原始輸入 (12 小時 x 12 surface channel + 6 個外生變數) 算 |∂target/∂input x input|,
   依因子加總 (值與 mask 算同一個因子), 每個 sample 正規化成比例後對 108 個 sample 取平均。
   PALS base 本身沒有可學參數, 它對預測的影響不算在這裡 (這裡問的是「神經網路的修正量靠哪些輸入」)。

2) Permutation importance (對預測表現的實際影響)
   把某個因子的輸入在 test sample 之間打亂 (換成別的小時的同一個因子, 其他輸入不動),
   重新預測, 看 test MAE、RMSE、平均每小時 rank IC、MCC 變多少。重複 REPEATS 次取平均與標準差。
   打亂後表現變差越多 = 模型越依賴這個因子。

輸出: call_result/vitmambaae_anchored_fc/gradient/ (加參數 put -> put_result/...)
  mr_vit_mamba_factor_importance.png / .pdf  (a) input contribution 比例 (b) ΔMAE (c) Δ rank IC (d) ΔMCC
  mr_vit_mamba_factor_importance.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # put -> put_result/, checkpoints/put/
assert TARGET in ("call", "put"), TARGET
CKPT = "checkpoints/vitmambaae_anchored_fc.pt" if TARGET == "call" else "checkpoints/put/vitmambaae_anchored_fc.pt"
OUT_DIR = os.path.join(f"{TARGET}_result", "vitmambaae_anchored_fc", "gradient")
PREFIX = "mr_vit_mamba_factor_importance"
REPEATS = 10
CHUNK = 12
os.makedirs(OUT_DIR, exist_ok=True)

# 因子 -> surface channel (值, mask); 順序見 iv_common.window_surface 與 FORECAST_CSVS
# put: load_data(target="put") 把 call/put 對調 (put 曲面在 channel 0-1, put 的兩個模擬曲面在 4-7);
# 圖上的因子順序維持跟 call 版一樣, 只換 channel 編號
if TARGET == "call":
    FACTORS = {
        "call IV surface": [0, 1],
        "put IV surface": [2, 3],
        "call_IV_surface_t+1": [4, 5],
        "call_IV_surface_t+1_kappa_tau": [6, 7],
        "put_IV_surface_t+1": [8, 9],
        "put_IV_surface_t+1_kappa_tau": [10, 11],
        "exogenous features": "exo",
    }
else:
    FACTORS = {
        "call IV surface": [2, 3],
        "put IV surface": [0, 1],
        "call_IV_surface_t+1": [8, 9],
        "call_IV_surface_t+1_kappa_tau": [10, 11],
        "put_IV_surface_t+1": [4, 5],
        "put_IV_surface_t+1_kappa_tau": [6, 7],
        "exogenous features": "exo",
    }
MR_FACTORS = [k for k in FACTORS if "t+1" in k]
PERM_GROUPS = {**FACTORS, "all four MR inputs": [4, 5, 6, 7, 8, 9, 10, 11]}
MR_COLOR, MR_ALL_COLOR, BASE_COLOR = "#C8102E", "#7a0019", "#9a9a9a"

data = ivc.load_data(forecast_inputs=True, target=TARGET)
hp = json.loads(open("model/best_hparams_vitmambaae_anchored_fc.json", encoding="utf-8").read())["hp"]
model = ivc.build_model_vit_mamba_ae(data, hp)
model.load_state_dict(torch.load(CKPT, map_location=ivc.DEVICE))
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

surf_all, exo_all, y_all, m_all = ivc.make_batch(data, data.test_starts)
N = surf_all.shape[0]

# ---------- 評估用: 實際值、窗口內最後一筆報價 ----------
X_np, M_np = data.X.numpy(), data.M.numpy() > 0
th = np.array([s + ivc.SEQ_LEN for s in data.test_starts])
quoted = M_np[th]                                   # (N, H, W)
actual = np.where(quoted, X_np[th], np.nan)
last = np.full(quoted.shape, np.nan)
for lag in range(1, ivc.SEQ_LEN + 1):
    f = M_np[th - lag] & np.isnan(last)
    last[f] = X_np[th - lag][f]


def predict(surf, exo):
    out = []
    with torch.no_grad():
        for i in range(0, N, CHUNK):
            out.append(model(surf[i:i + CHUNK], exo[i:i + CHUNK]).cpu().numpy())
    return np.concatenate(out).astype(np.float32).astype(np.float64)


def scores(pred):
    p = np.where(quoted, pred, np.nan)
    e = (p - actual)[quoted]
    da, dp = actual - last, p - last
    ok = np.isfinite(last) & quoted & (actual != last)
    ics = []
    for k in range(N):
        o = ok[k]
        if o.sum() >= 10 and np.std(dp[k][o]) > 0 and np.std(da[k][o]) > 0:
            ics.append(spearmanr(dp[k][o], da[k][o]).statistic)
    pu, tu = dp[ok] > 0, da[ok] > 0
    tp, tn = np.sum(pu & tu), np.sum(~pu & ~tu)
    fp, fn = np.sum(pu & ~tu), np.sum(~pu & tu)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())),
                rank_IC=float(np.mean(ics)), MCC=0.0 if den == 0 else float((tp * tn - fp * fn) / den))


# ---------- 1) Input contribution (gradient x input) ----------
contrib = np.zeros((N, len(FACTORS)))
for k in range(N):
    surf = surf_all[k:k + 1].clone().requires_grad_(True)
    exo = exo_all[k:k + 1].clone().requires_grad_(True)
    pred = model(surf, exo)
    base = model.anchor(surf, (exo - model.exo_mean) / model.exo_std)
    q = m_all[k:k + 1]
    target = ((pred - base).abs() * q).sum() / q.sum()  # 殘差 (神經網路修正量) 的平均大小
    g_s, g_e = torch.autograd.grad(target, [surf, exo])
    a_s = (g_s * surf).abs()[0].sum(dim=(0, 1, 2)).detach().cpu().numpy()  # 每個 surface channel
    a_e = float((g_e * exo).abs().sum())
    row = [a_s[ch].sum() if ch != "exo" else a_e for ch in FACTORS.values()]
    contrib[k] = np.array(row) / np.sum(row)
contrib_mean, contrib_std = contrib.mean(0) * 100, contrib.std(0) * 100
print("input contribution share (%):", dict(zip(FACTORS, np.round(contrib_mean, 2))))
print(f"all four MR inputs: {contrib_mean[[list(FACTORS).index(f) for f in MR_FACTORS]].sum():.2f}%")

# ---------- 2) Permutation importance ----------
base_scores = scores(predict(surf_all, exo_all))
print("baseline:", base_scores)
rng = np.random.default_rng(0)
perm_rows = []
for name, chans in PERM_GROUPS.items():
    for r in range(REPEATS):
        perm = rng.permutation(N)
        while np.any(perm == np.arange(N)):  # 每個 sample 都換成別的小時
            perm = rng.permutation(N)
        surf, exo = surf_all.clone(), exo_all.clone()
        if chans == "exo":
            exo = exo_all[perm]
        else:
            surf[..., chans] = surf_all[perm][..., chans]
        sc = scores(predict(surf, exo))
        perm_rows.append(dict(factor=name, repeat=r, **sc))
    print(f"permuted {name}: done")
perm = pd.DataFrame(perm_rows)
for m in ["MAE", "RMSE", "rank_IC", "MCC"]:
    perm[f"d_{m}"] = perm[m] - base_scores[m]
perm["d_MAE_pct"] = perm["d_MAE"] / base_scores["MAE"] * 100
perm["d_RMSE_pct"] = perm["d_RMSE"] / base_scores["RMSE"] * 100
summary = perm.groupby("factor", sort=False)[["d_MAE_pct", "d_RMSE_pct", "d_rank_IC", "d_MCC"]].agg(["mean", "std"])
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
contrib_df = pd.DataFrame({"contribution_pct_mean": contrib_mean, "contribution_pct_std": contrib_std},
                          index=list(FACTORS))
table = summary.join(contrib_df, how="left")
table.index.name = "factor"
table.to_csv(os.path.join(OUT_DIR, f"{PREFIX}.csv"))
pd.set_option("display.width", 220)
print(table.round(4).to_string())

# ---------- 圖 ----------
FS_TICK, FS_LABEL, FS_TITLE = 15, 17, 18


def color(name):
    return MR_ALL_COLOR if name == "all four MR inputs" else (MR_COLOR if "t+1" in name else BASE_COLOR)


def bars(ax, names, vals, errs, title, xlabel, fmt):
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, xerr=errs, color=[color(n) for n in names], height=0.62, edgecolor="white",
            error_kw=dict(ecolor="#444444", lw=1.2, capsize=4))
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=FS_TICK)
    for lab in ax.get_yticklabels():
        if "t+1" in lab.get_text() or lab.get_text().startswith("all four"):
            lab.set_color(MR_COLOR)
    span = np.nanmax(np.abs(np.asarray(vals) + np.nan_to_num(errs))) or 1
    for yi, v, e in zip(y, vals, errs):
        x = v + (e if v >= 0 else -e)
        ax.text(x + (0.02 * span if v >= 0 else -0.02 * span), yi, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=FS_TICK - 1)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 0.3 * span if lo < 0 else lo, hi + 0.18 * span)  # 負值標籤不撞到因子名稱
    ax.set_title(title, fontsize=FS_TITLE, loc="left")
    ax.set_xlabel(xlabel, fontsize=FS_LABEL)
    ax.tick_params(axis="x", labelsize=FS_TICK - 1)
    ax.grid(axis="x", alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


names_c = list(FACTORS)
names_p = list(PERM_GROUPS)
fig, axes = plt.subplots(2, 2, figsize=(22, 15))
bars(axes[0, 0], names_c, contrib_mean, contrib_std, "(a) Input contribution (gradient × input)",
     "share of |∂r/∂x · x| (%)", "{:.1f}%")
bars(axes[0, 1], names_p, summary["d_MAE_pct_mean"], summary["d_MAE_pct_std"],
     "(b) Permutation: test MAE increase", "ΔMAE (%)   (> 0 = factor helps)", "{:+.2f}%")
bars(axes[1, 0], names_p, -summary["d_rank_IC_mean"], summary["d_rank_IC_std"],
     "(c) Permutation: drop in rank IC", "−Δ rank IC   (> 0 = factor helps)", "{:+.3f}")
bars(axes[1, 1], names_p, -summary["d_MCC_mean"], summary["d_MCC_std"],
     "(d) Permutation: drop in MCC", "−Δ MCC   (> 0 = factor helps)", "{:+.3f}")
fig.subplots_adjust(left=0.17, right=0.97, top=0.95, bottom=0.07, wspace=0.75, hspace=0.3)
out = os.path.join(OUT_DIR, f"{PREFIX}.png")
fig.savefig(out, dpi=100)
fig.savefig(out[:-4] + ".pdf")
plt.close(fig)
print(f"saved {out} (+ .pdf, .csv)")
