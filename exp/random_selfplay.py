"""从项目卡表和随机权重开始，生成一小批双边 Gumbel 自博弈轨迹。"""

import argparse
import json
from pathlib import Path
import subprocess

from build_v82_embeddings import global_prompts
from check_matchups import check, read_shard
import train_autostone as auto
from train_distill import random_model


def public_vocab():
    root = auto.EXP.parent / "fasterstone"
    facts = json.loads((root / "facts/violet-hold-2026-09.json").read_text(encoding="utf-8"))
    cards = {card["id"] for card in facts["cards"] + facts["overlay"]["cards"]}
    cards.update(global_prompts(root / "engine/SabberStoneCore/src/Enums/Native.cs", root / "plugin/FairBotState.cs"))
    return {card: i for i, card in enumerate(sorted(cards), 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=auto.DEFAULT_WORKER)
    parser.add_argument("--native-server", type=Path, help="以自身的 CPU 对局完成导出，再用原生 CUDA 服务采样")
    parser.add_argument("--full-search", action="store_true", help="正式分片采用 K16、斩杀 K64、换牌抽样 4 次")
    parser.add_argument("--workers", type=int, default=1, help="正式分片的并行对局数")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(device="cpu", dotnet=auto.DEFAULT_DOTNET, port=0, bf16=False, compile=False)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected positive --workers")
    out = args.out.resolve()
    plan = args.plan.read_text(encoding="utf-8")
    vocab = public_vocab()
    model = random_model(len(vocab) + 1, args.seed)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "random.pt"
    auto.save_checkpoint(checkpoint, model, vocab, seed=args.seed)
    (out / "plan.json").write_text(plan, encoding="utf-8")
    rollout = out / "rollout-0.jsonl"

    def play(port, path, **options):
        full = args.full_search and path == rollout
        workers = args.workers if path == rollout else 1
        command = auto.worker_command(args, "autostone-rollout", model=f"gpu:127.0.0.1:{port}/0",
                                      opp_model="self", matchups=out / "plan.json", workers=workers, group_k=1,
                                      search_mode="gumbel", rollout_k=16 if full else 2, lethal_k=64 if full else 2,
                                      lethal_ms=0, mull_draws=4 if full else 1,
                                      include_privileged=0, out=path, **options)
        result = auto.run_worker(command)
        if result["errors"]:
            raise RuntimeError(result)

    with auto.gpu_server(args, checkpoint) as port:
        if not args.native_server:
            play(port, rollout)
        else:
            # 仅以自身首个种子的两局给 trace 提供形状，离线训练不读 warm.jsonl。
            play(port, out / "warm.jsonl", seeds=1)
    if args.native_server:
        from autostone_gpu_server import control_rpc
        from export_native_policy import export
        export(checkpoint, out / "warm.jsonl", out)
        with subprocess.Popen([args.native_server, out / "policy.pt"], stdout=subprocess.PIPE, text=True) as server:
            try:
                ready = server.stdout.readline().split()
                if len(ready) != 2 or ready[0] != "READY":
                    raise RuntimeError(f"Native policy server did not start: {ready}")
                port = int(ready[1])
                if control_rpc(port, "vocab", slot=0)["vocab"] != vocab:
                    raise ValueError("Native server vocabulary differs from the random policy")
                play(port, rollout)
            finally:
                server.terminate()
    print(json.dumps(check(json.loads(plan), read_shard(rollout), 1)))


if __name__ == "__main__":
    main()
