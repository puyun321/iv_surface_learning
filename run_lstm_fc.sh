#!/usr/bin/env bash
# LSTM+FC (direct, 輸入多加模擬曲面): Optuna 調參 10 組 -> 5 個 seed 重訓。
cd "$(dirname "$0")" || exit 1
mkdir -p logs
name=lstm_fc
echo "=== $(date '+%F %T') start ===" >> "logs/hpo_${name}_run.log"
python hpo/hpo_patch.py --arch lstm --mode direct --forecast-inputs >> "logs/hpo_${name}_run.log" 2>&1
# Windows 上 LSTM 的 process 結束時偶爾回傳非 0, 用 log / 輸出檔判斷
tail -n 1 "logs/hpo_${name}_run.log" | grep -q '^best trial' || exit 1
python model/lstm_fc.py > "logs/${name}_run.log" 2>&1 ||
    [ "call_result/${name}/test_predictions.csv" -nt "logs/hpo_${name}_run.log" ] || exit 1
echo "$(date '+%F %T') done"
