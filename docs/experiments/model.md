# 多牌组策略与离线训练

## 2026-12-15 · 数据与口径

采样基线为 `69465e8`，牌码解析为 `7f11da6`，训练与离线评估为 `719b5e6`，独立随机采样为 `d257146`。模型实验在 Linux x86-64、Ryzen 9 9950X3D、RTX 5090、Python 3.12.3、PyTorch 2.11.0+cu128 和 NumPy 2.5.4 上运行。以下时间为北京时间。除注明 6 核的 512 局实验外，运行限 1 至 2 个 CPU 核，低优先级。本线只执行离线训练、推理对照与随机自博弈，候选对战由主会话负责。

使用 [HSGuru 37.2.2 前 100 套](../../native/hsguru-37.2.2-20261214.tsv)，共 11 职业、25 流派、336 种主牌。91 套 30 张、6 套 40 张、3 套 20 张。22 套含同伴，1 套单列备牌。双方均为 R12a BF16，Gumbel K16，可能当回合获胜时 K64，`group_k=1`。只取下表两批的 20 份 `rollout-*.jsonl`，排除预热和重复测速。每个种子的两局互换先后手，同属一个集合。按 `Seed % 10 == 0` 验证。

| 目录 | 种子范围 | 训练局 / 验证局 | 训练目标 / 验证目标 | 零访问多动作 |
| --- | --- | ---: | ---: | ---: |
| cpp114-4096 | 8000000–8002047 | 3686 / 410 | 279538 / 31434 | 543 |
| cpp126-4096 | 8100000–8102047 | 3686 / 410 | 281359 / 30545 | 539 |
| 合计 | 4096 个种子 | 7372 / 820 | 560897 / 61979 | 1082 |

已逐局核对种子、座位、排表对应关系和搜索访问量。策略指标为每个有访问量的多动作决策上 `KL(完成搜索后的目标分布 || 模型分布)` 的平均值。沿用 [completed_q_target](../../exp/train_autostone.py)，用冻结采样策略重算先验，结合 SearchQ、SearchVisits 和 RootValueLogit，c_visit=10、c_scale=0.5、不做 min-max 归一化。A 与 A′ 的训练器还保留胜方零访问步的旧 AWR 分支。B/C 只在上述有效目标上更新策略。价值指标按本人视角分别统计回合末和开局 AUC，和棋目标 0.5 参与二元交叉熵，AUC 只计明确胜负。离线指标无法换算成实战胜率。

### 可见性和输入

开局快照在换牌和开局效果后记录。[AutoStoneWorker](../../exp/AutoStoneWorker.cs) 用自身可知信息重建剩余牌库。把每个座位 Turn0 的手牌和 OwnDeck 相加，后手扣一枚 GAME_005，与原提交主牌逐卡比较，两批分别有 1863、1807 个座位不一致，合计 3670 / 16384。可见额外卡牌、缺牌和备牌带来的差异。不能用整局抽到的牌反推起始表。

C 从各批的 `plan.json` 读取本人牌表。若样本座位等于对局 Seat，则取 Primary，否则取 Opponent。标签仅作连接键。输入保留动态 OwnDeck、本人手牌、可见组件、场面、对手已打出的牌和合法动作。起始牌表无顺序，不包含标签、DeckID 或对手构筑。动态牌库也按卡牌 ID 排序，按数量加权。训练时的胜负、血量差、剩余回合数和搜索结果均只用于监督。源轨迹有对手手牌和牌库字段，A′、B、C 没有把它们打包到模型输入。此处以引擎给出的 State 和合法动作为可见边界，未复核每张卡的引擎可见性。

| 模型 | 初始化与输入 | 训练方法 |
| --- | --- | --- |
| A | R12a，V3，history_mode=none，EOT v3 | 历史 ExIt，保留原特权辅助价值头 |
| A′ | 同一 R12a | 同一 ExIt，追加 `--no-omniscient-critic`，本轮停用私有输入和损失 |
| B | 随机初始化，沿用 V3 的策略、公开价值主干和 EOT v3 | 对 R12a 轨迹做搜索蒸馏 |
| C | 随机初始化，在 B 的输入上增加本人起始集合和公开历史计数 | 同一批轨迹的搜索蒸馏 |

**A 的监督差异。** [历史记录](../../native/RESULTS.md)及原始训练命令、日志和检查点相符。原训练器与 `69465e8` 逐字节一致。A 默认启用私有价值头，输入为 OppHandIds、OppDeckCounts。虽然该头对公开局面向量停止梯度，卡牌嵌入仍共享。用原始 R12a 在种子 8000000、座位 1 的 49 步上仅反传 0.5 倍私有 BCE，card_delta.weight 与 sem_proj.weight 梯度范数为 0.03350、0.57092。清零私有张量后，策略和公开价值逐位相同，私有价值改变。A 的私有头首层线性权重相对原始 R12a 的差值 L2 为 0.12871。A′ 保留检查点结构以兼容旧模型，本轮不训练该头。R12a 更早的预训练史未知，不能由 A′ 证明其历史上从未用过私有数据。

**B/C 训练。** 仅复用 11084 个词号的卡牌映射，冻结采样器用于还原目标。学生不继承向量、参数或归一化统计，也不向原策略添加 KL 约束。V3 固定语义表的非零行独立采样正态分布，标准差 1/16，另保留可训练的零初始残差。稠密统计只从训练局计算。学生不装载私有价值或候选 Delta 优势头。B 有 9538826 个参数，C 有 7969290 个参数，均含未参与前向的模块，不计固定表。C 复用一层原序列编码块做集合注意力，B 保留原来的三层未启用历史块，因此参数总数不能直接说明推理成本。

B/C 均使用 AdamW、梯度范数上限 1、主干权重衰减 0.01、价值头和 card_delta 衰减 0.05。训练时 dropout 为 0.1，价值头为 0.3。前 5% 更新线性预热，随后余弦降至峰值的 10%。损失为搜索分布交叉熵、终局胜负 BCE 和 0.1 倍血量差与剩余回合的平滑 L1。价值及辅助监督权重为局中 0.25 / √步数、回合末 2.5、开局 1.5。A/A′ 的 TD 目标、锚定、正则化及更新方式沿用原 ExIt。四组比较的是训练方案，不能单独归因于架构。

### C 的推理接口

[牌表编码](../../exp/multideck.py)沿用 [decode_deck](../../exp/deck_pool.py)。参考 [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) 的无位置集合自注意力。模型让手牌、场面和计划向量通过交叉注意力读取本人牌组，单独保留剩余牌库的加权均值。

- `start_cards[D,N,4]` 为整数，四列是卡牌词号、数量、所属卡词号、角色。主牌角色 1、所属卡为 0。同伴角色 2，主牌计数中扣除相同份数。备牌及依附选择角色 3。后二者保留所属卡。按四列升序，零填充，掩码排除填充。对局过程中的 CompIds、CompRoles 沿用 V3，不能把未来生成的组件预填至起始表。
- `start_rows[B]` 仅为批内索引，相同牌表共用一次集合编码。推理服务可以按固定模型和牌表缓存编码，换权重必须失效。
- `event_counts[B,32]` 为 float32。对本人视角 EventsSeatN 的 `[0, EventCursor)` 统计累计次数后取 `log1p`。下标为 `EventType + 16 * IsOwn`。类型 1–11 是 AutoActionType 加一，12 为开局触发，13 为烧牌。忽略 0、5（选择）、8（交易）、10（准备）。不读取源卡、目标、Delta6 或事件后缀。Turn0 全零，分支搜索单独累计，超出 256 条仍保留全部前缀计数。
- 保持 `history_mode=none`，`use_deck_context=true`。旧协议缺少上述集合和计数，旧策略缓存键也不包含它们。缺少输入时模型报错，旧 Python 快速打包路径明确拒绝 C。导出使用下文的独立标识。本实验未修改采样协议或在线服务。

## 小批验证 · 12:13–12:17

先用 CPU FP32、单线程、种子 42、每批 2 局。两批各取相对起点 0、1、2、3、4、10 的两个座位，共训练 16 局 1207 个目标，验证 8 局。A′ 训练一轮，B/C 训练三轮。小批 C 按座位共享静态编码，正式版进一步合并内容相同的牌表，并将本人剩余牌库按 CardId 排序。下表耗时取训练器内部计时，重载耗时另计。

| 模型 | 验证 KL 按轮次 | 回合末 AUC 初始 → 末轮 | 开局 AUC 初始 → 末轮 | 训练 / 重载秒 |
| --- | --- | --- | --- | --- |
| A′ | 0.049971 → 0.049835 | 0.742704 → 0.740254 | 0.703125 → 0.703125 | 未单独计时 |
| B | 1.108159 → 0.960927 → 0.904014 → 0.890692 | 0.607708 → 0.475830 | 0.375 → 0.265625 | 89.31 / 5.96 |
| C | 1.097200 → 0.984549 → 0.935544 → 0.921033 | 0.485854 → 0.380708 | 0.421875 → 0.296875 | 85.58 / 6.31 |

B/C 从末轮检查点重载，三项指标分别与保存前完全一致。单独评估原始 R12a 和完整训练的历史 A，耗时 8.42、8.53 秒。A 在这 8 局为 KL 0.048428、回合末 AUC 0.709289、开局 AUC 0.656250。小样本只有 4 个独立验证种子，策略误差下降，价值指标不稳定。

在首个真实决策中同时替换对手手牌、对手牌库、对手牌表标签、未来事件、结果和搜索目标，C 额外倒置 OwnDeck。A′、B、C 三个小批检查点各自的 16、16、19 个输入张量和预测均逐位一致。[测试](../../exp/test_train_distill.py)另检查同牌表改名、换座、主牌打乱、备牌变化及公开前缀变化。

## 8192 局正式实验 · 12:20:13–12:36:11

复用历史 A，另按 A′、B、C 的顺序各训练一轮。三次运行均成功退出。使用单张 RTX 5090、BF16、每批 4 局、种子 42。A 与 A′ 学习率 3e-6。B/C 的峰值学习率选 3e-4 和 2e-4，C 多了直接参与前向的注意力路径，先试较小步长。没有做网格搜索。下表箭头左侧为各自训练前的验证结果。

| 模型 | 策略 KL ↓ | 回合末 AUC ↑ | 开局 AUC ↑ | 墙钟秒 | 最大 RSS KiB |
| --- | --- | --- | --- | ---: | ---: |
| A（历史） | 0.042082 → 0.040789 | 0.802596 → 0.805424 | 0.682962 → 0.690302 | 288.37 | 2210904 |
| A′ | 0.042082 → 0.040771 | 0.802596 → 0.805458 | 0.682962 → 0.690361 | 275.12 | 2191172 |
| B | 1.119893 → 0.357273 | 0.530919 → 0.773536 | 0.528670 → 0.655816 | 343.69 | 2209476 |
| C | 1.112350 → 0.400169 | 0.501857 → 0.771753 | 0.524290 → 0.658371 | 335.90 | 2250516 |

四组都使用 560897 个训练目标。B/C 训练过程的平均 KL 分别为 0.515303、0.544733，含初始高误差阶段。墙钟含索引、初始化、训练前后验证和写盘。B/C 还从训练集重算归一化统计，到首次验证结束就用了 147.83 和 149.11 秒。两者的 PyTorch CUDA 最大分配为 2366068736 和 2774986752 字节。A′ 未记录分配器峰值。每 2 秒采样一次，A′、B、C 观察到的整卡显存最大值为 13041、13664、13083 MiB，包含并存的其他进程。单次计时无法比较架构吞吐。

在这一轮中，B 的策略 KL 比 C 低 0.04290，回合末 AUC 高 0.00178。C 的开局 AUC 比 B 高 0.00256。两者都落后于 A′。A 和 A′ 差异很小，训练一次不足以判断私有辅助损失的效果。历史 A 在[同排表互换牌组的复核](../../native/RESULTS.md#固定排表复核与互换牌组)中对原始 R12a 胜率 51.26%。主会话后续反馈 A′、B 的各 4096 局初测为 51.12%、40.99%，本线未独立复核对局、换牌方向和区间。尚无达到 55% 的证据。

### 复跑

在具备相同依赖的训练机运行。以下示例在仓库根目录执行，`data` 指向两批分片的父目录，`r12a` 指向原采样检查点，`out` 为新的输出根目录。C 要求每批保留自己的排表文件。运行前按本机资源调度获取 GPU 时段并限制 CPU 线程。

```bash
common=(--offline-dirs "$data/cpp114-4096" "$data/cpp126-4096" --device cuda --bf16 --seed 42 --batch-games 4)
uv run --active python exp/train_autostone.py exit --init "$r12a" "${common[@]}" \
    --update-epochs 1 --lr 3e-6 --mask-eot-dead-features --eot-mask-version 3 \
    --no-omniscient-critic --out "$out/aprime"
uv run --active python exp/train_distill.py --collector "$r12a" "${common[@]}" \
    --student base --epochs 1 --lr 3e-4 --out "$out/base"
uv run --active python exp/train_distill.py --collector "$r12a" "${common[@]}" \
    --student multideck --epochs 1 --lr 2e-4 --out "$out/multideck"
uv run --active python exp/train_distill.py --collector "$r12a" "${common[@]}" \
    --evaluate "$out/multideck/final.pt"
```

最后一条只在验证集计算指标，可替换为其他同词表、同 EOT 掩码检查点。B 和 C 的训练数据来自 R12a 搜索，依赖冻结采样策略重建搜索目标，属于随机初始化蒸馏。

## 无教师的随机自博弈 · 12:16 和 12:22

使用 `d257146` 的 [random_selfplay.py](../../exp/random_selfplay.py)，从项目卡牌事实和全局标记生成 11126 个词号。不加载 R12a，不调用文本嵌入服务。种子 42 的随机 V3 策略同时控制双方，执行 Gumbel K2、lethal_k=2、lethal_ms=0、mull_draws=1、group_k=1、workers=1、include_privileged=0。动作由随机网络和搜索共同产生。两步均在同一训练机 CPU FP32 上完成。

```bash
native/build/matchups native/hsguru-37.2.2-20261214.tsv 100 9356000 2 > data/cold-plan.json
uv run --active python exp/random_selfplay.py --worker native/build/cpp/Experiment \
    --plan data/cold-plan.json --seed 42 --out data/cold
uv run --active python exp/train_distill.py --offline-dirs data/cold --collector data/cold/random.pt \
    --student multideck --epochs 1 --batch-games 2 --seed 43 --lr 2e-4 --out data/cold-student
```

从同一前 100 套牌池取种子 9356000、9356001，互换先后手共 4 局，涉及 3 套牌、3 个流派。Python 和 C++ 轨迹校验一致，零错误，无对手私有字段。记录 512 步、475 个有效多动作决策、944 次搜索访问。采样墙钟 12.14 秒，最大 RSS 741780 KiB。

另用种子 43 的随机 C 学生从这份数据更新一次。2 局训练、278 个目标、2 局验证。验证 KL 0.004141 → 0.003736，回合末 AUC 0.06341 → 0，开局 AUC 1 → 0。成功落盘，墙钟 10.73 秒，最大 RSS 3166272 KiB。只验证从无预训练权重到生成轨迹再更新的流程。一个验证种子和极小搜索预算无法说明棋力，KL 也不能和 K16 的搜索蒸馏横比。

## 原生导出与真实协议 · 12:28–12:50

[导出工具](../../exp/export_native_policy.py)版本 `197b537`，[对照工具](../../exp/check_multideck_policy.py)版本 `2cf4382`。校验取第一批的第 0 分片。导出后如需处理逐局压缩文件，使用 `f8744ef` 和集成分支的 `check_matchups.read_shard`、`8497d2c` 训练读取器。Python 3.14 以前另需 backports.zstd。每个压缩帧恰含一局。

```bash
sample="$data/cpp114-4096/rollout-0.jsonl"
for job in aprime base multideck; do
    uv run --active python exp/export_native_policy.py "$out/$job/final.pt" "$sample" "$out/export-$job"
done
uv run --active python exp/check_multideck_policy.py "$out/multideck/final.pt" \
    "$out/export-multideck/policy.pt" "$sample" "$out/wire" --device cuda
```

工具将训练检查点重算的输出与重载后的 TorchScript 对照。追加 `--port` 指向已加载同一模型的本地原生服务，可逐字节核验回包。必须匹配设备和精度，CPU 输出不能替代 CUDA 对照。训练和导出分别使用 `final.pt` 和 `policy.pt`，前者含未冻结模型参数，后者供执行。

- A′ 和 B 延用 `preprocess` 的 `none` 标识。C 第二段为 `deck_v1`，`vocab.json` 声明 `use_deck_context=true`。C 使用 `encode_decks(int64[D,N,4])` 获得 `start_memory[D,N+1,256]` 与布尔 `start_mask[D,N+1]`。保持返回精度，配合 `start_rows` 和 `event_counts` 传给 `forward` 或 `values`。仅估值无需动作字段。为避免旧客户端误用，需要能提供本人完整起始表和视角事件前缀，不能在缺少这些信号的顾问或未知对手模拟中使用。
- C 在操作码上加 0x80 位。完整帧含四字节大端长度，负载为小端。每行在原有 dense 之前依次写入 int32 的 N、N×4 牌表整数、32 个原始整数计数。接收端只取一次 log1p。历史仍最多 256 条。
- dt CPU BF16 使用原始 R12a 和正式 B 分别对照 1、8、32、128、256、512 行及重载结果。A′、B、C 在 12:41:16–12:41:22 使用 CUDA BF16，六种尺寸的策略和估值均逐位一致。导出墙钟 1.64、1.41、1.53 秒。三份策略分别为 71268995、69185958、72657052 字节。首四局覆盖 6 套牌，0x81 单行、0x82 开局 8 行和回合末 32 行、0x83 策略 32 行，合计 73 行。C 的静态编码、掩码、策略和单独估值与训练前向逐位一致，重载对照耗时 1.25 秒。主会话另确认这 73 行与原生服务逐字节一致。
- 在集成源码 `bc4f2ab` 的读取器上，dt CPU BF16 逐局压缩上述四局，1767517 字节变为 82935 字节。B/C 两种格式的 1、8、32、128 行输入和输出逐位相同。C 的四组请求和期望响应逐字节相同，请求与 CUDA 留档也相同。
- **回合结束后烧牌。** `999e881` 按主线约定对 0x82 在最近 256 条内找到最后一个非 13 的事件，仅己方 6 应用回合末掩码。烧牌仍保留在历史与累计次数中。首分片 340 局有 5511 条 EotSamples，其中 49 局的 65 条以烧牌结束，原先只看末条会漏判。修正后 5511 条全部识别，3 条历史超过 256。额外抽四局中 5 条以烧牌结束的样本，经 CPU BF16 重载对照通过，未计入上述 73 行。
- 早期 trace 将牌表批大小固定，改为读取张量的动态维度。CPU FP32 在小尺寸预计算出现最大 5.59e-8 的舍入差异，改用服务实际的 BF16 进行严格对照。TorchScript 存在弃用警告，动作和空候选分支有 trace 警告，分别保留专用路径。关闭 JIT 二次优化只用于回放。CPU 上训练及快速路径回归 25 项、8 子项通过，20 项只适用于 CUDA 而跳过。最终蒸馏测试 6 项通过。三个正式训练检查点均通过首步隐私扰动检查，A′ 私有头参数与 R12a 逐位相同，B/C 没有私有头。

## 无教师的原生冷启动 · 12:47–12:51

`ed0c8f2` 的 `--native-server` 从空输出目录开始。随机 V3 同时控制双方，先以 CPU Python 服务和 C++ 引擎对首个种子跑两局，仅为导出提供形状与对照。再用新生成的权重导出 CUDA BF16 策略，正式四局使用 C++ 引擎和原生策略服务。训练只读正式分片。仍采用前述 K2 配置，种子改为 9356010、9356011。

```bash
native/build/matchups native/hsguru-37.2.2-20261214.tsv 100 9356010 2 > data/native-plan.json
uv run --active python exp/random_selfplay.py --worker native/build/cpp/Experiment \
    --native-server native/build/policy_server --plan data/native-plan.json --seed 42 --out data/native-cold
cold=(--offline-dirs data/native-cold --collector data/native-cold/random.pt --device cuda --bf16 --batch-games 2 --seed 43)
uv run --active python exp/train_distill.py "${cold[@]}" --student multideck --lr 2e-4 --epochs 1 --out data/native-student
uv run --active python exp/train_distill.py "${cold[@]}" --evaluate data/native-student/final.pt
```

词表由 `violet-hold-2026-09.json` 的主表及覆盖表去重得到 10763 个卡号，另由 `Native.cs`、`FairBotState.cs` 与 `global_prompts` 得到 363 个全局标记。两集合不相交，只取标记名称，按字符串排序从 1 编号。CPU 准备阶段另行跟踪本作业的 openat 和 connect，2 局 260 步，仅打开本轮生成的 random.pt 作为模型输入，网络仅连接本机。与相同种子重建的全部参数和缓冲区逐位相同。没有读取预训练权重、文本向量或已有轨迹。卡池、合法动作、引擎规则和搜索仍提供先验。

正式四局覆盖 4 套牌、4 个流派，423 步、389 个有效搜索目标、772 次访问，零私有字段，C++ 与 Python 检查一致。墙钟 10.80 秒，包含 CPU 示例、导出和启动，最大 RSS 1605012 KiB。随机 C 学生用 2 局 135 个目标更新一步，2 局验证 KL 0.001765 → 0.001342，回合末 AUC 0.951355 → 0.938424，开局 AUC 1 → 1。训练 1.99 秒，重载 1.31 秒，验证指标逐项相同。该实验仅确认独立冷启动链路，不能用于采样测速或胜率估计。

## 后续验证

种子切分允许同牌表跨集合。另用主线相似组整体留出，只要任一方属于留出组，就将这个种子的两局从更新和归一化统计中排除。分别报告已见构筑新种子和留出构筑的结果，并区分持牌方向。B/C 在相同学习率、批量、更新次数和样本顺序下复测，再分别去掉起始牌表或事件摘要。固定候选后按新种子、换座与互换持牌对原始 R12a 做配对比较。无教师路线则扩大搜索预算和样本，在独立随机采样策略之间轮换并留出种子。

## 512 局独立随机采样与搜索蒸馏 · 13:00:09–13:03:28

**双方采样用随机初始 V3，另一个随机 C 学生拟合 V3 的搜索结果。** 这一轮没有用 C 产生训练轨迹。代码 `222bc68`，采集和训练使用同一台 RTX 5090，进程绑定 6 核，nice 15。牌池仍为前 100 套。种子 9357000–9357255 每个交换座次，共 512 局。随机策略种子 42，词表来自前述 11126 个公开词号。CPU 预热两局 K2，仅用于导出。正式原生服务 BF16，客户端缓存开启，单进程 12 路，Gumbel K16、斩杀 K64、lethal_ms=0、mull_draws=4、group_k=1，关闭私有字段。

```bash
native/build/matchups native/hsguru-37.2.2-20261214.tsv 100 9357000 256 > data/cold512-plan.json
AUTOSTONE_BENCH_CLIENT_CACHE=1 uv run --active python exp/random_selfplay.py \
    --worker native/build/cpp/Experiment --native-server native/build/policy_server \
    --plan data/cold512-plan.json --full-search --workers 12 --seed 42 --out data/cold512
native/build/check_matchups data/cold512/plan.json data/cold512/rollout-0.jsonl
cold=(--offline-dirs data/cold512 --collector data/cold512/random.pt --device cuda --bf16 --batch-games 4 --seed 43)
uv run --active python exp/train_distill.py "${cold[@]}" --student multideck --lr 3e-4 --epochs 1 --out data/cold512-student
uv run --active python exp/train_distill.py "${cold[@]}" --evaluate data/cold512-student/final.pt
```

实际 392288971 字节，44006 步、40070 个有效多动作目标、983870 次访问，另有 61 个零访问多动作。共 87 套牌、25 个流派，含 12 局镜像。C++ 和 Python 校验均通过，所有步骤均无对手私有字段，零对局错误。采集墙钟 162.98 秒，包含预热、导出、服务启动与校验，不计作采样基准。

C 种子 43，学习率 3e-4、批量 4、BF16 一轮。按种子规则训练 460 局，36113 个搜索目标，验证 52 局。验证 KL 0.030694 → 0.029524，回合末 AUC 0.407320 → 0.756240，开局 AUC 0.423817 → 0.648484。训练 21.47 秒，最大 RSS 2238644 KiB，PyTorch 最大分配 2308610048 字节。重载 6.30 秒，五项验证结果均精确复现。训练段和采集段合计观察到的整卡峰值为 12169 MiB，采样间隔 1 秒。随机策略的目标分布与 R12a 不同，不能用两批 KL 的绝对大小排出棋力。

## 同预算训练与恢复 · 13:01–13:03，索引复核 13:10:43–13:10:54

`2a16160` 为 5 万局方案加入[共享数据索引](../../exp/distill_data.py)、按种子留出和恢复训练。5 万局训练尚未执行。示例中 `data` 为包含压缩轨迹和排表的单个目录，`out` 为新的输出根目录。外部用统一的牌表相似分组生成 `held` 指向的非空 JSON 整数数组。命中任意一方时按整个种子留出，两座位均不参与常规切分。其余按既有种子规则处理。留出指标覆盖这类对局中的双方决策，未按持牌方向再拆分。

```bash
dataset=(--offline-dirs "$data" --holdout-seeds "$held" --data-index "$out/shared.pt")
uv run --active python exp/distill_data.py "${dataset[@]}"
budget=(--collector "$r12a" --device cuda --bf16 --seed 42 --batch-games 4 --epochs 1 --lr 3e-4 --save-every 500)
for student in base multideck; do
    uv run --active python exp/train_distill.py "${dataset[@]}" "${budget[@]}" \
        --student "$student" --out "$out/$student"
    uv run --active python exp/export_native_policy.py "$out/$student/final.pt" "$data/rollout-0.jsonl.zst" \
        "$out/export-$student" --expect-student "$student"
done
```

- 预处理在 CPU 上完成。带 `indexed_games` 的集成训练器只需顺序解压一次，同时收集物理偏移、检查重复对局并计算训练集统计。下次启动复用索引，训练每轮仍需读取各局。索引按路径、文件大小和修改时间核对只读分片及排表，断点恢复时还会核对采样器，不能检测保持大小及修改时间不变的内容替换。
- 索引成本单独取上文 512 局，逐局 zstd 压缩为 16866835 字节。用 `bc4f2ab` 的分片读取器、`2ea8e26` 的 `prepare_data`，单核 CPU、nice 19，不指定额外留出。先不传索引路径，扫描并重读训练局计算统计耗时 7.358 秒。传入新路径，单遍建索引耗时 3.963 秒，保存 11829 字节，复用耗时 1.805 毫秒。三次均为 460 训、52 验，逐项核对切分、物理偏移、均值和标准差，完全一致。计时不含压缩和训练。同一进程依次各测一次，受文件缓存和并发负载影响，不外推至 5 万局。
- `--max-updates` 限制单次运行步数，保留总轮数和学习率计划。中断后仍使用原输出目录和预算，追加 `--resume`。保存 `resume.pt` 中的模型、AdamW 状态、随机数状态、累计训练指标及步号。按训练种子重建各轮顺序。改变学生类型、离线分片、采样器、留出、批量、总轮数或学习率时拒绝恢复。
- `metrics.jsonl` 记录累计更新数和学习率。中间点用验证集前 128 局计算 `probe_*`，仅跟踪走势。启动和每轮完成时分别报告完整的 `val_*` 与 `holdout_*`。总预算完成后才输出 `final.pt`。导出时用 `--expect-student` 明确核对 B 或 C。
- 单核 CPU FP32，取 cpp114 种子 8000000–8000003 的 8 局，逐局 zstd。仅为验证切分，单独留出种子 8000003，4 训、2 验、2 留出。共享索引耗时 0.80 秒。两种学生均为种子 42、批量 2、学习率 3e-4、一轮 2 步、每步保存，共 345 个训练目标。B 的验证 KL 为 1.174543 → 1.126578 → 1.120674，末轮留出 KL 0.941103。C 的验证 KL 为 1.154496 → 1.106754 → 1.100988，末轮留出 KL 0.927643。验证集只有两局，因此本次中途抽查覆盖整份验证集。B、C 各耗时 10.65、11.80 秒。
- C 在一步后退出，再恢复完成，分别耗时 7.84、5.65 秒。首次对照工具无法对字符串使用张量比较，改为张量逐位比较、其余元数据直接比较。最终 129 个模型状态和所有元数据与连续训练相同。另有两轮跨批次恢复、拒绝变更留出和模型混用的合成测试。尚未验证 CUDA 中断后逐位复现。

## C 自采与原模型接续更新 · 13:07–13:08，防混用复核 13:13

`2ea8e26` 支持直接从随机 C 开始，双方由同一份 C 策略控制。需要支持 deck_v1 的原生客户端和服务。首轮指定的 `--multideck-example` 只为导出提供真实公开输入，读取其旁边的排表。不会把这批数据的动作目标、胜负或 V3 权重用于初始化或更新。示例命令计划采用新的两个种子，尚未在新客户端执行。

```bash
native/build/matchups native/hsguru-37.2.2-20261214.tsv 100 9358000 2 > data/c-plan.json
uv run --active python exp/random_selfplay.py --worker native/build/cpp/Experiment \
    --native-server native/build/policy_server --full-search --workers 2 --seed 42 \
    --multideck-example data/cold512/rollout-0.jsonl --plan data/c-plan.json --out data/c-round
uv run --active python exp/train_distill.py --collector data/c-round/collector.pt --offline-dirs data/c-round \
    --student multideck --from-collector --device cuda --bf16 --batch-games 2 --lr 3e-4 --seed 42 \
    --epochs 1 --out data/c-update
```

`--from-collector` 将同轮采样检查点复制为学生，原采样器冻结以还原搜索目标。学生保留全部参数和归一化统计，启动新的 AdamW。下一轮可在采样命令追加 `--init data/c-update/final.pt`，使用新的排表和输出目录。此路线使用独立公开词表，拒绝错用 R12a 词表的检查点。服务未声明牌表上下文时拒绝启动对局。

`9e629dc` 修正了只有 V3 的 `random.pt` 时跳过同轮检查的问题。自更新要求每个输入目录的 `collector.pt` 都存在且与命令指定的是同一文件。仅有 V3 轨迹和权重时仍按上文 512 局的方式蒸馏，不加 `--from-collector`。

在同一台训练机上用 CPU BF16 对照公开词表的新随机 C（种子 42），129 个状态与重新初始化的模型逐位一致，导出 1 至 512 行的六种批量和 73 行重载检查通过。集成读取器和本分支读取器各通过 8 项蒸馏和恢复测试，覆盖更新前参数完全一致、冻结采样器、学生更新、保留统计及拒绝旧服务、错误轮次和缺失采样权重。本分支首次测试副本缺少两个协议测试依赖，补齐后单独重跑受影响的测试通过。更新测试使用合成轨迹，实际 C 原生采样、接续更新和对战均待验证。
