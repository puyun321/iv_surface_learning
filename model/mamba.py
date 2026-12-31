"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
純 Mamba: 完全沒有 attention 的 Mamba: 每個 patch 沿時間軸掃描, 同一小時內沿 x / tau 軸雙向掃描。
跟 archive/model_unused/st_transformer_mamba.py 不同 -- 那個只把 ST-Transformer 的時間軸換成 Mamba。
模型定義: iv_common.SurfaceMamba。

超參數讀 model/best_hparams_mamba.json (先跑 python hpo/hpo_patch.py --arch mamba --mode direct),
用 5 個 seed 重訓, val 最好的存到 checkpoints/mamba.pt 與 call_result/mamba/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("mamba", "direct")
