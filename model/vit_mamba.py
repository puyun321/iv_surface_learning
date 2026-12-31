"""u_t -> u_{t+1}: 用過去 SEQ_LEN 小時的 call/put IV 曲面 + 市場特徵預測下一小時 call IV 曲面。
ViT-Mamba 混合模型: 每個 (tau, x) 格子是一個 token, 每層先在同一個 tau 內沿 x 軸 (微笑曲線) 做
Transformer self-attention, 再在同一個 x 上沿 tau 軸 (期限結構) 做 Mamba 雙向掃描。
過去 12 小時的歷史攤平成每個 token 的輸入 channel。直接回歸整張曲面。
模型定義: iv_common.SurfaceViTMamba。

超參數讀 model/best_hparams_vitmamba.json (先跑 python hpo/hpo_patch.py --arch vitmamba --mode direct),
用 5 個 seed 重訓, val 最好的存到 checkpoints/vitmamba.pt 與 call_result/vitmamba/。
訓練/評估流程跟其他 ViT/Mamba/CNN/LSTM 變體共用, 在 patch_forecasters.py。
"""
from patch_forecasters import run

run("vitmamba", "direct")
