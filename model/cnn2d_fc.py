"""u_t -> u_{t+1}: CNN2D (iv_common.SurfaceCNN, 跟原本 CNN2D 同款架構) + 預測曲面輸入。
跟 cnn2d.py 同一個模型, 但每個格子的輸入多 8 個 channel: dataset/Output 內
call/put_IV_surface_t+1.csv 與 call/put_IV_surface_t+1_kappa_tau.csv 的預測值與 mask
(第 h 小時放「在 h 時點對 h+1 的預測」, 見 iv_common.FORECAST_CSVS / load_data(forecast_inputs=True))。

超參數讀 model/best_hparams_cnn_fc.json (先跑 python hpo/hpo_patch.py --arch cnn --mode direct --forecast-inputs),
用 5 個 seed 重訓, val 最好的存到 checkpoints/cnn_fc.pt 與 call_result/cnn_fc/。
"""
from patch_forecasters import run

run("cnn", "direct", forecast_inputs=True)
