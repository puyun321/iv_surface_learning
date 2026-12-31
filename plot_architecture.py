"""MR-ViT-Mamba (iv_common.SurfaceViTMambaAE, anchored) 架構圖。
輸出: call_result/vitmambaae_anchored_fc/architecture/mr_vit_mamba_architecture.png / .pdf
方塊內容依照 SurfaceViTMambaAE.encode 與 _PatchForecaster.forward; 超參數取最佳值
(model/best_hparams_vitmambaae_anchored_fc.json)。虛線框 = 只在訓練時作用。
"""
import json
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

OUT_DIR = os.path.join("call_result", "vitmambaae_anchored_fc", "architecture")
os.makedirs(OUT_DIR, exist_ok=True)
hp = json.load(open("model/best_hparams_vitmambaae_anchored_fc.json", encoding="utf-8"))["hp"]
D, L, S, CODE = hp["d_model"], hp["n_layers"], hp["state_dim"], hp["code_dim"]

C = dict(inp=("#f2f2f2", "#7a7a7a"), pals=("#e3f1e3", "#3c8a3c"), vit=("#dce9f7", "#1f6fb2"),
         ae=("#fdebd3", "#d07a00"), align=("#ece3f4", "#7b4fa0"), mamba=("#f9dcdf", "#c8102e"),
         loss=("#ffffff", "#555555"))
FS_T, FS_S = 14, 11
PALS_C = C["pals"][1]

fig, ax = plt.subplots(figsize=(20, 10.5))
ax.set_xlim(0, 100)
ax.set_ylim(-4, 62)
ax.axis("off")


def box(x0, y0, w, h, title, sub="", kind="inp", dashed=False):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc=fc, ec=ec,
                                lw=2.2, ls=(0, (4, 2.5)) if dashed else "-"))
    cy = y0 + h / 2
    if sub:
        n = sub.count("\n") + 1
        ax.text(x0 + w / 2, y0 + h - 2.2, title, ha="center", va="center", fontsize=FS_T, fontweight="bold")
        ax.text(x0 + w / 2, y0 + (h - 3.6) / 2, sub, ha="center", va="center", fontsize=FS_S,
                color="#333333", linespacing=1.3)
    else:
        ax.text(x0 + w / 2, cy, title, ha="center", va="center", fontsize=FS_T + 2, fontweight="bold")


def arrow(p, q, color="#444444", ls="-"):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, ls=ls,
                                                    shrinkA=0, shrinkB=0, mutation_scale=18))


def poly(points, color="#444444", ls="-"):
    """折線箭頭 (最後一段帶箭頭)。"""
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.8, ls=ls, solid_capstyle="butt")
    arrow(points[-2], points[-1], color, ls)


# 欄位 (x0, 寬)
X_IN, W_IN = 0.5, 15
COLS = [(19.5, 14), (36.5, 14), (53.5, 14), (70.5, 14)]
X_HD, W_HD = 87.5, 7
G = 0.35  # 箭頭跟方框邊緣的間距 (方框有 pad=0.3)
Y_TOP, H_TOP = 35, 12      # 主幹
Y_BOT, H_BOT = 3, 12       # MR 分支
ym, yb = Y_TOP + H_TOP / 2, Y_BOT + H_BOT / 2


def right(c):
    return COLS[c][0] + COLS[c][1] + G


def left(c):
    return COLS[c][0] - G


def mid(c):
    return COLS[c][0] + COLS[c][1] / 2


# ---------- 輸入 ----------
box(X_IN, 37, W_IN, 11, "Observed surfaces", "call / put IV + masks\n12 h × 4 ch × 20 τ × 19 x")
box(X_IN, 21, W_IN, 10, "Exogenous inputs", "return, RV, volume,\nput–call ratio\n(12 h × 6)")
box(X_IN, Y_BOT, W_IN, H_BOT, "MR surfaces", "4 simulated $t{+}1$ IV surfaces\n+ masks\n12 h × 8 ch × 20 τ × 19 x")

# ---------- PALS anchor ----------
Y_P = 50.5
box(COLS[0][0], Y_P, COLS[0][1], 9, "PALS anchor", "persistence + low-rank\nspatial completion", "pals")
poly([(X_IN + 9, 48 + G), (X_IN + 9, Y_P + 4.5), (left(0), Y_P + 4.5)])

# ---------- 主幹 ----------
box(COLS[0][0], Y_TOP, COLS[0][1], H_TOP, "Token embedding",
    f"1 token per (τ, x) cell\n+ τ, x positions\n+ exogenous → {D}-d", "vit")
arrow((X_IN + W_IN + G, 41.5), (left(0), 41.5))
poly([(X_IN + W_IN + G, 26), (17.5, 26), (17.5, 37.5), (left(0), 37.5)])
arrow((mid(0), Y_P - G), (mid(0), Y_TOP + H_TOP + G), color=PALS_C)
ax.text(mid(0) + 0.8, 48.8, "base as extra channel", fontsize=FS_S - 1, va="center", color=PALS_C)

box(COLS[1][0], Y_TOP, COLS[1][1], H_TOP, f"ViT encoder × {L}", "self-attention along x\nwithin each τ row\n(volatility smile)", "vit")
arrow((right(0), ym), (left(1), ym))

box(COLS[2][0], Y_TOP, COLS[2][1], H_TOP, "Cross-attention", "query: ViT features\nkey / value: MR code\n+ residual", "align")
arrow((right(1), ym), (left(2), ym))

box(COLS[3][0], Y_TOP, COLS[3][1], H_TOP, f"Bi-Mamba × {L}",
    f"forward + backward scan\nalong τ in each x column\n(state dim {S})", "mamba")
arrow((right(2), ym), (left(3), ym))

box(X_HD, Y_TOP, W_HD, H_TOP, "Head", "linear\n(zero-init)\nresidual", "mamba")
arrow((right(3), ym), (X_HD - G, ym))

XP = 98
ax.add_patch(Circle((XP, ym), 1.3, fc="white", ec="#333333", lw=2))
ax.text(XP, ym, "+", ha="center", va="center", fontsize=20, fontweight="bold")
arrow((X_HD + W_HD + G, ym), (XP - 1.3, ym))
poly([(right(0), Y_P + 4.5), (XP, Y_P + 4.5), (XP, ym + 1.3)], color=PALS_C)
ax.text(62, Y_P + 5.6, "PALS forecast", ha="center", fontsize=FS_S, color=PALS_C)
arrow((XP, ym - 1.3), (XP, 29))
ax.text(XP, 26.8, "$\\hat{y}_{t+1}$", ha="center", va="center", fontsize=21)
ax.text(XP, 24.0, "IV surface", ha="center", va="center", fontsize=FS_S)

# ---------- MR 分支: 去噪 autoencoder ----------
box(COLS[0][0], Y_BOT, COLS[0][1], H_BOT, "Corruption", "Gaussian noise\n+ random cell drop", "ae", dashed=True)
arrow((X_IN + W_IN + G, yb), (left(0), yb))
box(COLS[1][0], Y_BOT, COLS[1][1], H_BOT, "Conv encoder", "3×3 conv → GELU\n→ 3×3 conv\n(hidden 64)", "ae")
arrow((right(0), yb), (left(1), yb))
box(COLS[2][0], Y_BOT, COLS[2][1], H_BOT, "MR code", f"{CODE}-d per cell\n→ linear to {D}-d", "ae")
arrow((right(1), yb), (left(2), yb))
box(COLS[3][0], Y_BOT, COLS[3][1], H_BOT, "Conv decoder", "reconstruct clean\nMR IV values", "ae", dashed=True)
arrow((right(2), yb), (left(3), yb))
box(X_HD, Y_BOT + 2.5, W_HD + 3, 7, "$\\mathcal{L}_{\\mathrm{rec}}$", "", "loss", dashed=True)
arrow((right(3), yb), (X_HD - G, yb), ls=(0, (4, 2.5)))

# ---------- 對齊 ----------
box(38, 19.5, 20, 9.5, "InfoNCE alignment", "positive: same cell, negative: other cells\n→ $\\mathcal{L}_{\\mathrm{align}}$",
    "align", dashed=True)
arrow((mid(1) - 2, Y_TOP - G), (mid(1) - 2, 29 + G))           # ViT 特徵 -> InfoNCE
arrow((COLS[2][0] + 2.5, Y_BOT + H_BOT + G), (COLS[2][0] + 2.5, 19.5 - G))   # code -> InfoNCE
arrow((COLS[2][0] + 10, Y_BOT + H_BOT + G), (COLS[2][0] + 10, Y_TOP - G))    # code -> cross-attention
# ---------- 標註 ----------
ax.text(0.5, 60.5, "Main branch (observed surfaces)", fontsize=FS_T, color=C["vit"][1], fontweight="bold")
ax.text(0.5, -2.2, "MR branch (denoising autoencoder)", fontsize=FS_T, color=C["ae"][1], fontweight="bold")
ax.text(99.5, -2.2,
        "Training loss:  $\\mathcal{L} = \\mathrm{MSE}_{\\mathrm{quoted}}(\\hat{y}, y)"
        " + \\lambda_{\\mathrm{rec}}\\mathcal{L}_{\\mathrm{rec}} + \\lambda_{\\mathrm{align}}\\mathcal{L}_{\\mathrm{align}}$"
        "      dashed = training only",
        ha="right", fontsize=FS_T - 1)

out = os.path.join(OUT_DIR, "mr_vit_mamba_architecture")
fig.savefig(out + ".png", dpi=130, bbox_inches="tight")
fig.savefig(out + ".pdf", bbox_inches="tight")
plt.close(fig)
print(f"saved {out}.png (+ .pdf)")

