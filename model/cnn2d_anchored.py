"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
CNN2D-Anchored: PALS(predictor="none") 當 backbone, CNN2D 同款架構 (時間攤平成 channel + 2D conv)
只預測殘差。模型定義: iv_common.SurfaceCNN (anchored=True)。

超參數讀 model/best_hparams_cnn_anchored.json (先跑 python hpo/hpo_patch.py --arch cnn --mode anchored),
用 5 個 seed 重訓, val 最好的存到 checkpoints/cnn_anchored.pt 與 call_result/cnn_anchored/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("cnn", "anchored")
