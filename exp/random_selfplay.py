"""从公开卡表和随机权重开始，或用上一轮的多牌组模型做双边 Gumbel 自博弈。"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

from build_v82_embeddings import global_prompts
from check_matchups import check, read_shard
import train_autostone as auto
from train_distill import initialize_tokens, random_model


def public_vocab():
    root = auto.EXP.parent / "fasterstone"
    facts = json.loads((root / "facts/violet-hold-2026-09.json").read_text(encoding="utf-8"))
    cards = {card["id"] for card in facts["cards"] + facts["overlay"]["cards"]}
    cards.update(global_prompts(root / "engine/SabberStoneCore/src/Enums/Native.cs", root / "plugin/FairBotState.cs"))
    return {card: i for i, card in enumerate(sorted(cards), 1)}


def check_public_game(game):
    # 无标签自博弈不能使用要求两套私有标签的 --training。必须在模型再次掩码前检查原始状态。
    for field in ("Turn0Samples", "EotSamples", "Steps"):
        for sample in game[field]:
            if sample["State"]["Dense128"][auto.HAND_AGE] != [0] * 5:
                raise ValueError(f"Unmasked hand age in {field} for seed {game['Seed']}")
            if sample.get("OppHandIds") is not None or sample.get("OppDeckCounts") is not None:
                raise ValueError(f"Unexpected private labels in {field} for seed {game['Seed']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    auto.add_hand_age_option(parser)
    parser.add_argument("--worker", type=Path, default=auto.DEFAULT_WORKER)
    parser.add_argument("--native-server", type=Path, help="导出后用原生 CUDA 服务采样")
    parser.add_argument("--multideck-example", type=Path, help="启用牌组输入，传入仅供导出使用的轨迹，同目录保留 plan.json")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--init", type=Path, help="接续上一轮多牌组自博弈的训练检查点")
    start.add_argument("--v4-s", action="store_true", help="随机初始化 D1 双项、D2 扁平和 E1 公开计数，屏蔽手牌年龄")
    parser.add_argument("--full-search", action="store_true", help="正式分片采用 K16、斩杀 K64、换牌抽样 4 次")
    parser.add_argument("--workers", type=int, default=1, help="正式分片的并行对局数")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(device="cpu", dotnet=auto.DEFAULT_DOTNET, port=0, bf16=False, compile=False)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected positive --workers")
    multideck = args.multideck_example is not None
    if multideck and not args.native_server:
        parser.error("Multi-deck self-play requires a native server")
    if (args.init or args.v4_s) and not multideck:
        parser.error("--init and --v4-s each require --multideck-example")
    out = args.out.resolve()
    plan = args.plan.read_text(encoding="utf-8")
    vocab = public_vocab()
    if args.init:
        model, saved_vocab = auto.load_checkpoint(args.init, "cpu")
        if saved_vocab != vocab or not model.config.use_deck_context:
            raise ValueError("Expected a multi-deck checkpoint using the public self-play vocabulary")
    elif args.v4_s:
        model = random_model(len(vocab) + 1, args.seed, True, action_head="flat", public_history="public_counts")
        initialize_tokens(model, "both")
    else:
        model = random_model(len(vocab) + 1, args.seed, multideck)
    if args.mask_hand_age or args.v4_s:
        model.config = replace(model.config, mask_hand_age=True)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / ("collector.pt" if multideck else "random.pt")
    auto.save_checkpoint(checkpoint, model, vocab, seed=None if args.init else args.seed)
    (out / "plan.json").write_text(plan, encoding="utf-8")
    rollout = out / "rollout-0.jsonl"

    def play(port, path, **options):
        full = args.full_search and path == rollout
        workers = args.workers if path == rollout else 1
        command = auto.worker_command(args, "autostone-rollout", model=f"gpu:127.0.0.1:{port}/0",
                                      opp_model="self", matchups=out / "plan.json", workers=workers, group_k=1,
                                      search_mode="gumbel", rollout_k=16 if full else 2, lethal_k=64 if full else 2,
                                      lethal_ms=0, mull_draws=4 if full else 1, plan_reuse=0,
                                      include_privileged=0, out=path, **options)
        result = auto.run_worker(command)
        if result["errors"]:
            raise RuntimeError(result)

    if not multideck:
        with auto.gpu_server(args, checkpoint) as port:
            if args.native_server:
                # 仅以自身首个种子的两局给 trace 提供形状，离线训练不读 warm.jsonl。
                play(port, out / "warm.jsonl", seeds=1)
            else:
                play(port, rollout)
    if args.native_server:
        from autostone_gpu_server import control_rpc
        from export_native_policy import export
        export(checkpoint, args.multideck_example or out / "warm.jsonl", out,
               expect_student="multideck" if multideck else "base")
        with subprocess.Popen([args.native_server, out / "policy.pt"], stdout=subprocess.PIPE, text=True) as server:
            try:
                ready = server.stdout.readline().split()
                if len(ready) != 2 or ready[0] != "READY":
                    raise RuntimeError(f"Native policy server did not start: {ready}")
                port = int(ready[1])
                info = control_rpc(port, "vocab", slot=0)
                if info["vocab"] != vocab or info.get("use_deck_context", False) != multideck:
                    raise ValueError("Native server vocabulary or deck context differs from the collector")
                if (not model.config.variants().items() <= info.items()
                        or info.get("mask_hand_age", False) != model.config.mask_hand_age):
                    raise ValueError("Native server configuration differs from the collector")
                play(port, rollout)
            finally:
                server.terminate()
    inspect = check_public_game if model.config.mask_hand_age else None
    print(json.dumps(check(json.loads(plan), read_shard(rollout), 1, inspect=inspect)))


if __name__ == "__main__":
    main()
