"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
ViT: Vision Transformer: 整個 12 小時窗口攤平成 channel 當一張圖切 patch, 加一個 exo token,
過標準 Transformer encoder, 直接回歸整張曲面。模型定義: iv_common.SurfaceViT。

超參數讀 model/best_hparams_vit.json (先跑 python hpo/hpo_patch.py --arch vit --mode direct),
用 5 個 seed 重訓, val 最好的存到 checkpoints/vit.pt 與 call_result/vit/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("vit", "direct")
