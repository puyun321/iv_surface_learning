"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
Mamba-Anchored: PALS(predictor="none") 當 backbone, 純 Mamba 只預測殘差。
模型定義: iv_common.SurfaceMamba (anchored=True)。

超參數讀 model/best_hparams_mamba_anchored.json (先跑 python hpo/hpo_patch.py --arch mamba --mode anchored),
用 5 個 seed 重訓, val 最好的存到 checkpoints/mamba_anchored.pt 與 call_result/mamba_anchored/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("mamba", "anchored")
