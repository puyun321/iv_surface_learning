"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
ViT-Anchored: PALS(predictor="none") 當 backbone, ViT 只預測殘差 (輸出層零初始化, 起點就是 PALS)。
模型定義: iv_common.SurfaceViT (anchored=True)。

超參數讀 model/best_hparams_vit_anchored.json (先跑 python hpo/hpo_patch.py --arch vit --mode anchored),
用 5 個 seed 重訓, val 最好的存到 checkpoints/vit_anchored.pt 與 call_result/vit_anchored/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("vit", "anchored")
