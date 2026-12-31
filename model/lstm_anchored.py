"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
LSTM-Anchored: PALS(predictor="none") 當 backbone, 每個 patch 用 LSTM 沿時間軸掃 12 小時, 只預測殘差。
模型定義: iv_common.SurfaceLSTM (anchored=True)。

超參數讀 model/best_hparams_lstm_anchored.json (先跑 python hpo/hpo_patch.py --arch lstm --mode anchored),
用 5 個 seed 重訓, val 最好的存到 checkpoints/lstm_anchored.pt 與 call_result/lstm_anchored/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("lstm", "anchored")
