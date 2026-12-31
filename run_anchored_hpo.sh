#!/usr/bin/env bash
# ViT / Mamba / CNN / LSTM 四個 anchored 模型: Optuna 調參 (各 10 組) -> 5 個 seed 重訓, 四組同時跑。
# 任一組失敗整支回傳非 0。study 存在 hpo/optuna_<name>.db, 中斷後重跑這支會接著跑, 已完成的不會重跑。
cd "$(dirname "$0")" || exit 1
mkdir -p logs

run() {
    local arch=$1 name="${1}_anchored"
    echo "=== $(date '+%F %T') start ===" >> "logs/hpo_${name}_run.log"
    python hpo/hpo_patch.py --arch "$arch" --mode anchored >> "logs/hpo_${name}_run.log" 2>&1
    # 含 nn.LSTM 的 process 在 Windows 上偶爾會在結束時以非 0 退出 (結果已經寫完),
    # 所以用 log 最後一行有沒有 "best trial" 判斷調參是否完成, 而不是只看 exit code
    tail -n 1 "logs/hpo_${name}_run.log" | grep -q '^best trial' || return 1
    python model/patch_forecasters.py --arch "$arch" --mode anchored > "logs/${name}_run.log" 2>&1 ||
        [ -f "call_result/${name}/test_predictions.csv" ] && [ "call_result/${name}/test_predictions.csv" -nt "logs/hpo_${name}_run.log" ]
}

pids=()
for arch in vit mamba cnn lstm; do
    run "$arch" &
    pids+=($!)
done

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
