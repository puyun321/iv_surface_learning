"""u_t -> u_{t+1}: ViT-Mamba-AE-Anchored (模擬曲面另走去噪 autoencoder, code 與 ViT 特徵對齊後再進 Mamba)。
模型定義見 iv_common.SurfaceViTMambaAE。原本的 4 個 channel 進 ViT (x 軸 attention), dataset/Output 內
call/put_IV_surface_t+1(_kappa_tau).csv 的 8 個 channel 只進去噪 autoencoder; code 用 InfoNCE 與
cross-attention 跟 ViT 特徵對齊融合後, 沿 tau 軸做雙向 Mamba。

超參數讀 model/best_hparams_vitmambaae_anchored_fc.json (先跑 python hpo/hpo_patch.py --arch vitmambaae --mode anchored --forecast-inputs),
用 5 個 seed 重訓, val 最好的存到 checkpoints/vitmambaae_anchored_fc.pt 與 call_result/vitmambaae_anchored_fc/。
"""
from patch_forecasters import run

run("vitmambaae", "anchored", forecast_inputs=True)
