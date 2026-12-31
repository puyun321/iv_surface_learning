#!/usr/bin/env bash
# MR-ViT (ViT + PALS 殘差 + 模擬曲面輸入): Optuna 調參 10 組 -> 5 個 seed 重訓。
cd "$(dirname "$0")" || exit 1
mkdir -p logs
name=vit_anchored_fc
echo "=== $(date '+%F %T') start ===" >> "logs/hpo_${name}_run.log"
python hpo/hpo_patch.py --arch vit --mode anchored --forecast-inputs >> "logs/hpo_${name}_run.log" 2>&1
tail -n 1 "logs/hpo_${name}_run.log" | grep -q '^best trial' || exit 1
python model/vit_anchored_fc.py > "logs/${name}_run.log" 2>&1 ||
    [ "call_result/${name}/test_predictions.csv" -nt "logs/hpo_${name}_run.log" ] || exit 1
echo "$(date '+%F %T') done"
