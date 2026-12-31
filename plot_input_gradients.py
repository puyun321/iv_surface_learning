"""MR-ViT-Mamba (iv_common.SurfaceViTMambaAE, anchored, checkpoints/vitmambaae_anchored_fc.pt) 每個 test sample
的 input gradient (saliency): 目標純量 = 該小時「有報價格子」的平均預測 IV, 對兩個位置的輸入取梯度:

  ViT 輸入   模型內 ViT 分支吃的張量 (12 小時 x 5 channel x tau x x):
             call IV、call mask、put IV、put mask, 加上 PALS base。只算經過 ViT 分支的梯度
             (把這個張量當成葉節點, PALS base 本身對原始輸入的梯度不算在內)。
  Mamba 輸入 ViT 特徵與 autoencoder code 對齊融合後、進入 tau 軸 Mamba 前的特徵 (tau x x x d_model),
             每格取梯度向量的 L2 norm。

輸出 (call_result/vitmambaae_anchored_fc/gradient/; 加參數 put -> put_result/...):
  mr_vit_mamba_input_gradient_sample_XXX.png  每個 sample 一張 (2x3, 全部 2D, 方便上下對照):
      上排 = MR-ViT-Mamba 預測: (a) 預測 IV, (b) 預測變化 ŷ - 最後報價, (c) 實際變化 y - 最後報價
             (b)(c) 同一個色階; 沒有報價或窗口內沒有前一筆報價的格子是淺灰
      下排 = input gradient:
      (d) ViT 輸入梯度 |∂ŷ/∂input| 對 12 小時與 5 個 channel 加總, 畫在 (tau, x) 上
      (e) Mamba 輸入梯度 ||∂ŷ/∂z||, 畫在 (tau, x) 上
      (f) ViT 輸入梯度依「往前第幾小時 x channel」加總 (哪些小時、哪些輸入最重要)
  mr_vit_mamba_gradient_vs_prediction.csv     每個 sample: 梯度大小 vs |預測變化|、|實際變化| 的 Spearman
  mr_vit_mamba_input_gradient_mean.png        108 個 sample 的平均
  mr_vit_mamba_input_gradients.npz            全部原始梯度 (vit: [N,T,C,H,W], mamba: [N,H,W])
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import iv_common as ivc

sys.stdout.reconfigure(encoding="utf-8")

TARGET = sys.argv[1] if len(sys.argv) > 1 else "call"   # put -> put_result/, checkpoints/put/
assert TARGET in ("call", "put"), TARGET
CKPT = "checkpoints/vitmambaae_anchored_fc.pt" if TARGET == "call" else "checkpoints/put/vitmambaae_anchored_fc.pt"
OUT_DIR = os.path.join(f"{TARGET}_result", "vitmambaae_anchored_fc", "gradient")
PREFIX = "mr_vit_mamba_input_gradient"
# put: load_data(target="put") 把主曲面換成 put, 所以前兩個 channel 是 put
CHANNELS = ((["call IV", "call mask", "put IV", "put mask"] if TARGET == "call"
             else ["put IV", "put mask", "call IV", "call mask"]) + ["PALS base"])
FS_TICK, FS_LABEL, FS_TITLE, FS_SUP = 14, 17, 18, 24
os.makedirs(OUT_DIR, exist_ok=True)

data = ivc.load_data(forecast_inputs=True, target=TARGET)
hp = json.loads(open("model/best_hparams_vitmambaae_anchored_fc.json", encoding="utf-8").read())["hp"]
model = ivc.build_model_vit_mamba_ae(data, hp)
model.load_state_dict(torch.load(CKPT, map_location=ivc.DEVICE))
model.eval()
for p in model.parameters():
    p.requires_grad_(False)


def forward_with_taps(surf, exo):
    """跟 _PatchForecaster.forward + SurfaceViTMambaAE.encode 完全相同的計算, 但把 ViT 輸入與 Mamba 輸入
    設成葉節點, 回傳 (預測曲面, ViT 輸入, Mamba 輸入)。eval 模式: 沒有 dropout, autoencoder 不加雜訊。"""
    m = model
    B, T, H, W, _ = surf.shape
    exo_n = (exo - m.exo_mean) / m.exo_std
    base = m.anchor(surf, exo_n)
    surf_c = torch.cat([surf, base[:, None, :, :, None].expand(B, T, H, W, 1)], dim=-1)
    x = surf_c.permute(0, 1, 4, 2, 3)  # (B, T, C, H, W), patch_size=1 不用 padding

    main = torch.cat([x[:, :, :m.base_dim], x[:, :, -1:]], dim=2).detach().requires_grad_(True)
    fc = x[:, :, m.base_dim:m.base_dim + m.fc_dim]
    val, msk = fc[:, :, 0::2], fc[:, :, 1::2]
    code = m.ae_enc(torch.stack([val, msk], dim=3).reshape(B, T * m.fc_dim, H, W))

    z = m.in_proj(main.reshape(B, T * main.shape[2], H, W).permute(0, 2, 3, 1))
    z = z + m.tau_pos[None, :, None] + m.x_pos[None, None] + m.exo_proj(exo_n.reshape(B, -1))[:, None, None]
    D = z.shape[-1]
    for attn in m.x_attn:
        z = attn(z.reshape(B * H, W, D)).reshape(B, H, W, D)
    c = m.code_proj(code.permute(0, 2, 3, 1))
    q = m.cross_q_norm(z).reshape(B, H * W, D)
    kv = m.cross_kv_norm(c).reshape(B, H * W, D)
    fused, _ = m.cross(q, kv, kv, need_weights=False)
    z = z + fused.reshape(B, H, W, D)

    z_m = z  # Mamba 的輸入 (不 detach, 這樣 ViT 輸入的梯度也能一路傳回去; autograd.grad 可對非葉節點取梯度)
    for fwd, bwd, norm in zip(m.tau_fwd, m.tau_bwd, m.tau_norms):
        s = norm(z.permute(0, 2, 1, 3).reshape(B * W, H, D))
        s = fwd(s) + bwd(s.flip(1)).flip(1)
        z = z + s.reshape(B, W, H, D).permute(0, 2, 1, 3)
    tokens = m.norm(z).reshape(B, H * W, D)
    out = m.head(tokens).reshape(B, H, W)
    return base + out, main, z_m


tau, xg = data.tau_grid, data.x_grid
from scipy.stats import spearmanr

X_np, M_np = data.X.numpy(), data.M.numpy() > 0


def last_quote(t):
    """窗口 (t-12 ~ t-1) 內每格最後一筆報價, 沒有就是 NaN。"""
    last = np.full(M_np[t].shape, np.nan)
    for lag in range(1, ivc.SEQ_LEN + 1):
        f = M_np[t - lag] & np.isnan(last)
        last[f] = X_np[t - lag][f]
    return last


vit_all, mamba_all, pred_all, act_all, last_all = [], [], [], [], []
for k, start in enumerate(data.test_starts):
    surf, exo, y, mk = ivc.make_batch(data, [start])
    pred, main, z_m = forward_with_taps(surf, exo)
    if k == 0:  # 確認複製的 forward 跟模型本身一模一樣
        with torch.no_grad():
            assert torch.allclose(pred, model(surf, exo), atol=1e-6), "forward_with_taps 跟 model() 不一致"
    target = (pred * mk).sum() / mk.sum()  # 該小時有報價格子的平均預測 IV
    g_main, g_z = torch.autograd.grad(target, [main, z_m])
    vit_all.append(g_main[0].abs().cpu().numpy())          # (T, C, H, W)
    mamba_all.append(g_z[0].norm(dim=-1).cpu().numpy())    # (H, W)
    t = start + ivc.SEQ_LEN
    q = M_np[t]
    # 預測 / 實際都只留目標小時有報價的格子 (其他格子沒有答案可比), float32 精度跟資料一致
    pred_all.append(np.where(q, pred[0].detach().cpu().numpy().astype(np.float32), np.nan))
    act_all.append(np.where(q, X_np[t], np.nan))
    last_all.append(last_quote(t))
vit_all, mamba_all = np.stack(vit_all), np.stack(mamba_all)
pred_all, act_all, last_all = np.stack(pred_all), np.stack(act_all), np.stack(last_all)
dpred_all, dact_all = pred_all - last_all, act_all - last_all
np.savez_compressed(os.path.join(OUT_DIR, "mr_vit_mamba_input_gradients.npz"), vit=vit_all, mamba=mamba_all,
                    pred=pred_all, actual=act_all, last_quote=last_all,
                    tau=tau, x=xg, channels=np.array(CHANNELS), test_hours=np.array(
                        [str(data.pivot.index[s + ivc.SEQ_LEN]) for s in data.test_starts]))
print("gradients:", vit_all.shape, mamba_all.shape)

T = vit_all.shape[1]
lag_labels = [f"t-{T - i - 1}" if i < T - 1 else "t" for i in range(T)]  # 窗口最後一小時 = t
EXTENT = [xg[0] - 0.025, xg[-1] + 0.025, tau[0] - 0.005, tau[-1] + 0.005]


def colorbar(im, ax, label, sci=True):
    cb = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(label, fontsize=FS_TICK)
    cb.ax.tick_params(labelsize=FS_TICK - 2)
    if sci:
        cb.formatter.set_powerlimits((-2, 2))
        cb.update_ticks()


def heat(ax, img, title, cmap, label, vmin=None, vmax=None, sci=True):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#d9d9d9")  # 沒有報價 / 沒有前一筆報價的格子 = 淺灰
    im = ax.imshow(np.ma.masked_invalid(img), origin="lower", aspect="auto", cmap=cm, vmin=vmin, vmax=vmax,
                   extent=EXTENT, interpolation="nearest")
    ax.set_xlabel("x = ln(K/S)", fontsize=FS_LABEL)
    ax.set_ylabel("tau (years)", fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE, loc="left")
    ax.tick_params(labelsize=FS_TICK)
    colorbar(im, ax, label, sci)


def save(fig, path, tries=10):
    """Windows 上圖檔被檢視器 / 同步程式短暫鎖住時 savefig 會丟 OSError, 稍等再試。"""
    import time
    for i in range(tries):
        try:
            fig.savefig(path, dpi=100)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(1.5)


def rank_ic(dp, da):
    ok = np.isfinite(dp) & np.isfinite(da) & (da != 0)
    if ok.sum() < 3 or np.std(dp[ok]) == 0 or np.std(da[ok]) == 0:
        return np.nan
    return spearmanr(dp[ok], da[ok]).statistic


def draw(vit, mamba, pred, dpred, dact, suptitle, path, ic=None):
    """2x2: 上排 = 預測變化 / 實際變化 (同色階), 下排 = ViT / Mamba 輸入梯度, 全部在同一個 (tau, x) 座標。
    vit: (T, C, H, W) |grad|; mamba, dpred, dact: (H, W)。pred 目前沒畫 (保留參數, 之後要加回來比較方便)。"""
    fig, axes = plt.subplots(2, 2, figsize=(17, 14))
    lim = np.nanpercentile(np.abs(np.concatenate([dpred[np.isfinite(dpred)], dact[np.isfinite(dact)]])), 98)
    lim = max(float(lim), 1e-6)
    ic_txt = f"   (rank IC {ic:+.3f})" if ic is not None and np.isfinite(ic) else ""
    heat(axes[0, 0], dpred, "(a) Predicted change" + ic_txt, "RdBu_r", "ŷ − last quote", -lim, lim)
    heat(axes[0, 1], dact, "(b) Actual change", "RdBu_r", "y − last quote", -lim, lim)
    heat(axes[1, 0], vit.sum(axis=(0, 1)), "(c) ViT input gradient", "magma", "Σ |∂ŷ/∂input|")
    heat(axes[1, 1], mamba, "(d) Mamba input gradient", "viridis", "‖∂ŷ/∂z‖")
    fig.suptitle(suptitle, fontsize=FS_SUP)
    fig.subplots_adjust(left=0.07, right=0.95, top=0.92, bottom=0.07, wspace=0.32, hspace=0.32)
    save(fig, path)
    plt.close(fig)


for k in range(len(vit_all)):
    draw(vit_all[k], mamba_all[k], pred_all[k], dpred_all[k], dact_all[k], f"Sample {k}",
         os.path.join(OUT_DIR, f"{PREFIX}_sample_{k:03d}.png"), ic=rank_ic(dpred_all[k], dact_all[k]))
MIN_COUNT = 10  # 平均圖: 至少在 10 個 sample 有值的格子才畫, 只出現幾次的格子平均值不可靠


def cell_mean(a):
    with np.errstate(all="ignore"):
        m = np.nanmean(a, 0)
    m[np.isfinite(a).sum(0) < MIN_COUNT] = np.nan
    return m


draw(vit_all.mean(0), mamba_all.mean(0), cell_mean(pred_all), cell_mean(dpred_all), cell_mean(dact_all),
     f"Mean over all {len(vit_all)} test samples", os.path.join(OUT_DIR, f"{PREFIX}_mean.png"))

share = vit_all.sum(axis=(0, 3, 4)).sum(0)
print("ViT input gradient share by channel:", dict(zip(CHANNELS, np.round(share / share.sum(), 3).tolist())))
lag_share = vit_all.sum(axis=(0, 2, 3, 4))
print("ViT input gradient share by hour:", dict(zip(lag_labels, np.round(lag_share / lag_share.sum(), 3).tolist())))

# 關聯性: 每個 sample 內, 梯度大的格子是不是預測變化也大 (Spearman, 只看有報價且有前一筆報價的格子)
rows = []
for k in range(len(vit_all)):
    ok = np.isfinite(dpred_all[k])
    g_vit, g_mb = vit_all[k].sum(axis=(0, 1))[ok], mamba_all[k][ok]
    a_dp, a_da = np.abs(dpred_all[k][ok]), np.abs(dact_all[k][ok])
    rows.append(dict(vit_vs_abs_pred_change=spearmanr(g_vit, a_dp).statistic,
                     mamba_vs_abs_pred_change=spearmanr(g_mb, a_dp).statistic,
                     vit_vs_abs_actual_change=spearmanr(g_vit, a_da).statistic,
                     mamba_vs_abs_actual_change=spearmanr(g_mb, a_da).statistic,
                     rank_ic=rank_ic(dpred_all[k], dact_all[k])))
import pandas as pd
rel = pd.DataFrame(rows)
rel.to_csv(os.path.join(OUT_DIR, "mr_vit_mamba_gradient_vs_prediction.csv"), index_label="sample")
print("mean Spearman over samples:\n", rel.mean().round(3).to_string())
print(f"saved {len(vit_all)} sample figures + mean figure + npz/csv to {OUT_DIR}")
