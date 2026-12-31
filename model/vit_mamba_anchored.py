"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
ViT-Mamba-Anchored: PALS(predictor="none") 當 backbone, ViT-Mamba 混合模型 (x 軸 attention +
tau 軸 Mamba) 只預測殘差 (輸出層零初始化, 起點就是 PALS)。
模型定義: iv_common.SurfaceViTMamba (anchored=True)。

超參數讀 model/best_hparams_vitmamba_anchored.json (先跑 python hpo/hpo_patch.py --arch vitmamba --mode anchored),
用 5 個 seed 重訓, val 最好的存到 checkpoints/vitmamba_anchored.pt 與 call_result/vitmamba_anchored/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("vitmamba", "anchored")
