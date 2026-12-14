# HSGuru 自博弈与 C++ 推理

本目录包含 C++20 配对器和 Linux CUDA 推理服务。现阶段一局完整自博弈仍由 .NET 10 的 FasterStone 推演局面、执行搜索并写轨迹。模型导出、对照测试和 ExIt 训练需要 Python。导出之后，运行 `matchups` 和 `policy_server` 均无需 Python 解释器。

实测吞吐、搜索预算、独立评测与已知限制见[实验记录](RESULTS.md)。

## 生成配对

在仓库根目录执行。配对器本身只依赖 C++20。

```sh
make -C native build/matchups
uv run native/test_matchups.py
native/build/matchups native/hsguru-37.2.2-20261214.tsv 100 7010000 256 > native/build/plan.json
```

[HSGuru 原榜单](https://www.hsguru.com/decks?archetype=any&exclude_bugged_sources=yes&format=2&limit=100&min_games=50&opponent_class=any&order_by=total&period=patch_37.2.2&player_has_coin=any&rank=diamond_to_legend&region[]=AM&region[]=EU&region[]=CN&region[]=unknown&region[]=AP&view_mode=grid)按标准模式 37.2.2、钻石至传说、各地区、至少 50 局、历史对局量降序筛选。仓库保存 2026-12-14 的前 100 套牌表，共 25 个流派、11 个职业。可将 `100` 换为 `10`。

后两个参数指定起始种子和种子数。每个种子以各半概率选择一种抽样方式，按对局量加权，或均匀抽流派后在流派内均匀抽牌表。双方按选中的方式独立抽取，允许镜像。每对牌表交换先后手各打一局，256 个种子共 512 局。重复生成和切片不改变牌表配对。

## 导出和对照

在 Linux 上准备支持 BF16 的 CUDA GPU、CUDA Toolkit、.NET 10 SDK 和已激活的 uv 虚拟环境。使用和驱动匹配的 CUDA 版 PyTorch，并安装 [requirements.txt](../requirements.txt) 中的依赖。实测环境使用 GCC 13.3、CUDA 12.8 和 PyTorch 2.11.0+cu128。默认 `CUDA_HOME=/usr/local/cuda`。

准备已校验的 R12a 权重和一份自博弈轨迹。首次运行可按[主说明](../README.md#模型与自博弈)用 Python 服务生成 `data/rollouts/rollout-0.jsonl`。导出至少需要 8 个多动作决策，建议保留 512 个以上供不同批次对照。检查点和轨迹都应来自可信来源。

```sh
export LIBTORCH=$(uv run --active python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent)')
export OMP_NUM_THREADS=1
make -C native build/policy_server build/policy_bench
dotnet build exp/Experiment.csproj -c Release
ckpt=checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt
sample=data/rollouts/rollout-0.jsonl
uv run --active python exp/export_native_policy.py "$ckpt" "$sample" native/build/policy
native/build/policy_bench native/build/policy/policy.pt native/build/policy/batch-*.pt
uv run --active python exp/test_native_server.py native/build/policy_server native/build/policy/policy.pt "$ckpt" "$sample"
```

`policy_bench` 用轨迹前缀做固定输入回放，单位是模型输入行/秒。`test_native_server.py` 启动临时服务，用相同输入和批次与原版快速服务逐字节比对，再测并发请求与坏帧恢复。服务只支持 V3 无历史模型、EOT mask v3 和 128/44/6 维协议。它仍用末事件判断回合结束，不能直接丢弃估值请求的事件流。

## 完整采样和训练

```sh
native/build/policy_server native/build/policy/policy.pt
```

服务仅监听本机，输出 `READY 端口号`。固定权重占用槽位 0，可查询 `vocab`、`stats`，支持单步、批量估值和批量策略，不支持热更新、Delta 或 Clock 头。用 Ctrl+C 结束进程。

在另一个终端从仓库根目录执行，将 `port` 设成实际端口。先预热两局，再计时采样进程启动到轨迹落盘。校验通过后才能按有效局数折算每小时吞吐。

```sh
printf 'R12a 端口号 '
read -r port
export AUTOSTONE_BENCH_CLIENT_CACHE=1
mkdir -p data
run=$(mktemp -d "$PWD/data/run-XXXXXXXX")
dll=exp/bin/Release/net10.0/Experiment.dll
model=gpu:127.0.0.1:$port/0
dotnet "$dll" autostone-rollout model="$model" opp_model=self search_mode=gumbel rollout_k=16 group_k=1 \
    decks=exp/standard-decks-v3722.json first=6809998 seeds=1 workers=2 out="$run/warm.jsonl"
time dotnet "$dll" autostone-rollout model="$model" opp_model=self search_mode=gumbel rollout_k=16 group_k=1 \
    matchups=native/build/plan.json workers=24 out="$run/rollout-0.jsonl"
uv run exp/check_matchups.py native/build/plan.json "$run"/rollout-*.jsonl
```

`matchups` 自带牌库，不能与 `decks` 或 `primary_deck(s)` 同用。可以传 `first` 和 `seeds` 切分范围，分片分别写入 `rollout-0.jsonl`、`rollout-1.jsonl` 等。检查器会核对标签、种子、座次、分组、动作下标和双方的搜索访问量。改变 `group_k` 时，检查器也要传对应的 `--group-k`。异步合批、BF16 舍入和缓存会影响具体决策，相同排表不保证轨迹逐步相同。

以下只训练刚验证过的分片。离线训练器按文件名收集 `rollout-*.jsonl` 和 `sibling-*.jsonl`，跳过 `warm.jsonl`。同一排表的不同性能测试不要混在一起训练。

```sh
uv run --active python exp/train_autostone.py exit --init checkpoints/hearthpilot-r12a-eotv3-mild-18k.pt \
    --offline-dirs "$run" --out "$run/train" --device cuda --bf16 --update-epochs 1 --batch-games 4 \
    --lr 0.000003 --mask-eot-dead-features --eot-mask-version 3
```

## 独立评测

保留 R12a 服务。在采样终端导出候选权重，并在独立端口启动候选服务。使用未参与训练的种子。核对 `paired_seeds` 等于排表种子数、`games` 和 `valid` 均为两倍种子数。看 `seed_wr_ci95` 时每对先后手只算一个独立样本。

```sh
uv run --active python exp/export_native_policy.py "$run/train/final.pt" "$run/rollout-0.jsonl" "$run/candidate"
OMP_NUM_THREADS=1 native/build/policy_server "$run/candidate/policy.pt" &
candidate_pid=$!
printf '候选端口号 '
read -r candidate_port
native/build/matchups native/hsguru-37.2.2-20261214.tsv 100 7200000 512 > "$run/duel.json"
dotnet "$dll" autostone-duel model="gpu:127.0.0.1:$candidate_port/0" opp_model="$model" \
    matchups="$run/duel.json" workers=24 search_mode=gumbel rollout_k=16 lethal_ms=0 mull_draws=4 out="$run/games.jsonl"
uv run exp/eval_autostone.py --analyze-only "$run/games.jsonl"
kill "$candidate_pid"
```
