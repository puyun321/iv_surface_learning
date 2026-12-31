#!/usr/bin/env bash
# 預測 t+1 put IV 曲面: 4 個模型 (超參數沿用 call 的 best_hparams_*.json, 不重新調參), 各 5 個 seed 重訓,
# 平行跑。結果在 put_result/<name>/, checkpoint 在 checkpoints/put/<name>.pt, log 在 logs/put_<name>_run.log。
cd "$(dirname "$0")" || exit 1
mkdir -p logs
run() {
    local arch=$1 name=$2 fc=$3
    python model/patch_forecasters.py --arch "$arch" --mode anchored $fc --target put > "logs/put_${name}_run.log" 2>&1
}
pids=()
run vitmambaae vitmambaae_anchored_fc --forecast-inputs & pids+=($!)
run vit        vit_anchored_fc        --forecast-inputs & pids+=($!)
run vitmamba   vitmamba_anchored      ""                & pids+=($!)
run vit        vit_anchored           ""                & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$(date '+%F %T') all done, status=$status"
exit $status
