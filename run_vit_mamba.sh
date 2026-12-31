#!/usr/bin/env bash
# ViT-Mamba 混合模型 (direct + anchored): Optuna 調參 (各 10 組) -> 5 個 seed 重訓, 兩組同時跑。
# 任一組失敗整支回傳非 0。study 存在 hpo/optuna_<name>.db, 中斷後重跑這支會接著跑。
cd "$(dirname "$0")" || exit 1
mkdir -p logs

run() {
    local mode=$1 name=vitmamba runner=vit_mamba
    [ "$mode" = anchored ] && name=vitmamba_anchored && runner=vit_mamba_anchored
    echo "=== $(date '+%F %T') start ===" >> "logs/hpo_${name}_run.log"
    python hpo/hpo_patch.py --arch vitmamba --mode "$mode" >> "logs/hpo_${name}_run.log" 2>&1
    # 用 log 最後一行判斷調參是否完成, 不只看 exit code (Windows 上 process 結束時偶爾回傳非 0)
    tail -n 1 "logs/hpo_${name}_run.log" | grep -q '^best trial' || return 1
    python "model/${runner}.py" > "logs/${name}_run.log" 2>&1 ||
        [ "call_result/${name}/test_predictions.csv" -nt "logs/hpo_${name}_run.log" ]
}

pids=()
for mode in direct anchored; do
    run "$mode" &
    pids+=($!)
done

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
