"""u_t -> u_{t+1}: MR-ViT = ViT (PALS + 殘差) + 預測曲面輸入。
跟 vit_anchored.py 同一個模型, 但每個格子的輸入多 8 個 channel: dataset/Output 內
call/put_IV_surface_t+1.csv 與 call/put_IV_surface_t+1_kappa_tau.csv 的模擬值與 mask
(見 iv_common.FORECAST_CSVS / load_data(forecast_inputs=True))。

超參數讀 model/best_hparams_vit_anchored_fc.json (先跑 python hpo/hpo_patch.py --arch vit --mode anchored --forecast-inputs),
用 5 個 seed 重訓, val 最好的存到 checkpoints/vit_anchored_fc.pt 與 call_result/vit_anchored_fc/。
"""
from patch_forecasters import run

run("vit", "anchored", forecast_inputs=True)
