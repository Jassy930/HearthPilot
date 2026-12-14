#!/usr/bin/env bash
set -euo pipefail
if (( $# < 5 || $# > 7 )); then
    echo "用法：bash native/sample.sh POLICY.pt 新目录 TOP 起始种子 种子数 [进程数] [每进程并发]" >&2
    exit 2
fi
policy=$(realpath -e -- "$1")
run=$(realpath -m -- "$2")
top=$3 first=$4 seeds=$5 shards=${6:-8} workers=${7:-6}
for n in "$shards" "$workers"; do
    [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "进程数和并发数必须为正整数" >&2; exit 2; }
done
cd "$(dirname "$0")/.."
bin=$PWD/native/build
engine=$bin/cpp/Experiment
mkdir -- "$run"
"$bin/matchups" native/hsguru-37.2.2-20261214.tsv "$top" "$first" "$seeds" > "$run/plan.json"
first=$((10#$first))
seeds=$((10#$seeds))
if (( shards > seeds )); then shards=$seeds; fi

cleanup() {
    local pid
    for pid in $(jobs -pr); do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
export OMP_NUM_THREADS=1 AUTOSTONE_BENCH_CLIENT_CACHE=1
"$bin/policy_server" "$policy" > "$run/server.log" 2>&1 &
server=$!
while [[ ! -s "$run/server.log" ]] || ! grep -q '^READY ' "$run/server.log"; do
    kill -0 "$server" 2>/dev/null || { cat "$run/server.log" >&2; exit 1; }
    sleep 0.1
done
port=$(awk '/^READY / {print $2; exit}' "$run/server.log")
rollout=("$engine" autostone-rollout model="gpu:127.0.0.1:$port/0" opp_model=self
         search_mode=gumbel rollout_k=16 group_k=1)
"${rollout[@]}" decks=exp/standard-decks-v3722.json first=6809998 seeds=1 workers=2 \
    out="$run/warm.jsonl" > "$run/warm.log" 2>&1 || { tail "$run/warm.log" >&2; exit 1; }

sample() {
    local i start end pids=()
    for ((i=0; i<shards; i++)); do
        # 按种子切片，交换座次的两局始终放在同一个文件。
        start=$((i * seeds / shards))
        end=$(((i + 1) * seeds / shards))
        "${rollout[@]}" matchups="$run/plan.json" first="$((first + start))" seeds="$((end - start))" \
            workers="$workers" out="$run/rollout-$i.jsonl" > "$run/rollout-$i.log" 2>&1 &
        pids+=("$!")
    done
    for i in "${!pids[@]}"; do
        wait "${pids[i]}" || { tail "$run/rollout-$i.log" >&2; return 1; }
    done
}
TIMEFORMAT=%3R
{ time sample; } 2> "$run/elapsed" || { cat "$run/elapsed" >&2; exit 1; }
"$bin/check_matchups" "$run/plan.json" "$run"/rollout-*.jsonl | tee "$run/checked.json"
echo "采样耗时 $(cat "$run/elapsed") 秒，结果保存在 $run"
