#!/usr/bin/env bash
# 跑 ViT / 純 Mamba (direct + anchored) 的 HPO 再多 seed 重訓, 四組同時跑。任一組失敗整支回傳非 0。
cd "$(dirname "$0")" || exit 1
mkdir -p logs

run() {
    local arch=$1 mode=$2 name
    name=$arch; [ "$mode" = anchored ] && name="${arch}_anchored"
    python hpo/hpo_patch.py --arch "$arch" --mode "$mode" > "logs/hpo_${name}_run.log" 2>&1 &&
        python model/patch_forecasters.py --arch "$arch" --mode "$mode" > "logs/${name}_run.log" 2>&1
}

pids=()
for arch in vit mamba; do
    for mode in direct anchored; do
        run "$arch" "$mode" &
        pids+=($!)
    done
done

status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
