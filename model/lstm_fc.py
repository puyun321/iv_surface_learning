"""u_t -> u_{t+1}: LSTM (direct) + 預測曲面輸入。
跟 iv_common.SurfaceLSTM 同一個模型 (direct 模式), 但每個格子的輸入多 8 個 channel: dataset/Output 內
call/put_IV_surface_t+1.csv 與 call/put_IV_surface_t+1_kappa_tau.csv 的預測值與 mask
(第 h 小時放「在 h 時點對 h+1 的預測」, 見 iv_common.FORECAST_CSVS / load_data(forecast_inputs=True))。

超參數讀 model/best_hparams_lstm_fc.json (先跑 python hpo/hpo_patch.py --arch lstm --mode direct --forecast-inputs),
用 5 個 seed 重訓, val 最好的存到 checkpoints/lstm_fc.pt 與 call_result/lstm_fc/。
"""
from patch_forecasters import run

run("lstm", "direct", forecast_inputs=True)
