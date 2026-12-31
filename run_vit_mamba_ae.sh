#!/usr/bin/env bash
# ViT-Mamba-AE (模擬曲面走去噪 autoencoder, code 對齊 ViT 特徵後再進 Mamba): direct 與 anchored 同時跑,
# 各自 Optuna 調參 10 組 -> 5 個 seed 重訓。study 存在 hpo/optuna_<name>.db, 中斷後重跑會接著跑。
cd "$(dirname "$0")" || exit 1
mkdir -p logs
run() {
    local mode=$1 runner=$2 name
    name=vitmambaae; [ "$mode" = anchored ] && name="${name}_anchored"; name="${name}_fc"
    echo "=== $(date '+%F %T') start ===" >> "logs/hpo_${name}_run.log"
    python hpo/hpo_patch.py --arch vitmambaae --mode "$mode" --forecast-inputs >> "logs/hpo_${name}_run.log" 2>&1
    tail -n 1 "logs/hpo_${name}_run.log" | grep -q '^best trial' || return 1
    python "model/${runner}.py" > "logs/${name}_run.log" 2>&1 ||
        [ "call_result/${name}/test_predictions.csv" -nt "logs/hpo_${name}_run.log" ]
}
pids=()
run direct vit_mamba_ae & pids+=($!)
run anchored vit_mamba_ae_anchored & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date '+%F %T') all done, status=$status"
exit $status
