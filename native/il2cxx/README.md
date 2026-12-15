# HearthPilot 独立 C++ 源码包

在 Linux x86-64 上解包后，从含有 `compile.sh` 的目录运行以下命令。包内已有三份程序的 C++20 源码和三个原生静态库，无需 .NET SDK、CLR 或 Python。重新转译、模型导出和训练在[开发仓库](https://github.com/Jassy930/HearthPilot/tree/native-sampling/native)进行。

## 编译并验证离线程序

需要 GNU Make、Clang 18、CMake、Ninja、binutils-gold、zlib 和 BDWGC 开发包，运行时需要 libgc、ICU 和 OpenSSL。三个程序都通过 `pal/minipal_linux.cc` 读取 Linux 单调时钟和 `/dev/urandom`。只有 EngineProof 通过 `pal/compression.cc` 直接使用系统 zlib，`--runtime-only` 会检查连续 gzip 数据和损坏校验。建议预留 25 GiB 磁盘空间。默认并行编译 4 路，可用 `JOBS` 调整。

```sh
export CC=clang-18 CXX=clang++-18
make -C native cpp
bin/Experiment client-wire-verify
bin/Experiment autostone-beam-ev-verify
bin/EngineProof --runtime-only
bin/HsSim sim --suite classic --seeds 0..0 --policy random > classic.jsonl
wc -l classic.jsonl
```

最后一项应输出 64 局。需要原始 C# 源码、历史夹具或对照程序的测试请在开发仓库运行。各项结果与限制见包内的 `RESULTS.md`。

## 采集训练对局

另备支持 BF16 的 NVIDIA GPU、CUDA Toolkit、CUDA 版 LibTorch、simdjson 开发包和可信的已导出策略文件。实测使用 CUDA 12.8 和 LibTorch 2.11.0。原始训练检查点需要先导出，三套已导出的 R12a、R12、V6 可直接使用。

```sh
export LIBTORCH=/path/to/libtorch CUDA_HOME=/usr/local/cuda
make -C native sampler
bash native/sample.sh /path/to/r12a.pt sample-8100000 100 8100000 2048 8 9
```

示例从 HSGuru 37.2.2 前 100 套独立抽取双方牌组，2,048 个种子互换座次共 4,096 局，使用 8 个进程、每进程 9 路并发。用 `10` 替换 `100` 可只抽前十。输出目录必须是新目录。仅使用通过校验的 `rollout-*.jsonl`，核对同目录下的 `checked.json`。测速复跑的数据不要重复送训。

## 比较两个模型

```sh
bash native/sample.sh --duel /path/to/candidate.pt /path/to/r12a.pt compare-8800000 100 8800000 512 12 4
```

上例在同一排表上交换先后手和牌组归属，512 个种子共 2,048 局。先传候选，再传基线。`compare-8800000/duel.json` 中的 `combined` 汇总候选胜率和以种子为单位的 95% 区间。该模式只写评测摘要，不产生训练轨迹。
