#!/usr/bin/env bash
# 加了預測曲面輸入 (dataset/Output/*_t+1*.csv) 的四個模型: Optuna 調參 (各 10 組) -> 5 個 seed 重訓, 同時跑。
#   ViT-Mamba-Anchored, Mamba-Anchored, ViT (direct), CNN2D (direct)
# 可選參數: 一個檔案路徑, 先等那個檔案裡出現 "exit=" (= 前一個背景工作結束) 再開始。
# 任一組失敗整支回傳非 0。study 存在 hpo/optuna_<name>.db, 中斷後重跑這支會接著跑。
cd "$(dirname "$0")" || exit 1
mkdir -p logs

if [ -n "$1" ]; then
    echo "$(date '+%F %T') waiting for previous job ($1) to finish..."
    until grep -q '^exit=' "$1" 2>/dev/null; do sleep 60; done
    echo "$(date '+%F %T') previous job finished: $(grep '^exit=' "$1")"
fi

run() {
    local arch=$1 mode=$2 runner=$3 name
    name=$arch; [ "$mode" = anchored ] && name="${arch}_anchored"; name="${name}_fc"
    echo "=== $(date '+%F %T') start ===" >> "logs/hpo_${name}_run.log"
    python hpo/hpo_patch.py --arch "$arch" --mode "$mode" --forecast-inputs >> "logs/hpo_${name}_run.log" 2>&1
    # 用 log 最後一行判斷調參是否完成, 不只看 exit code (Windows 上 process 結束時偶爾回傳非 0)
    tail -n 1 "logs/hpo_${name}_run.log" | grep -q '^best trial' || return 1
    python "model/${runner}.py" > "logs/${name}_run.log" 2>&1 ||
        [ "call_result/${name}/test_predictions.csv" -nt "logs/hpo_${name}_run.log" ]
}

pids=()
run vitmamba anchored vit_mamba_anchored_fc & pids+=($!)
run mamba anchored mamba_anchored_fc & pids+=($!)
run vit direct vit_fc & pids+=($!)
run cnn direct cnn2d_fc & pids+=($!)

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date '+%F %T') all done, status=$status"
exit $status
