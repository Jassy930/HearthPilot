"""从项目卡表和随机权重开始，用 CPU 生成一小批双边 Gumbel 自博弈轨迹。"""

import argparse
import json
from pathlib import Path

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
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(device="cpu", dotnet=auto.DEFAULT_DOTNET, port=0, bf16=False, compile=False)
    args = parser.parse_args()
    out = args.out.resolve()
    plan = args.plan.read_text(encoding="utf-8")
    vocab = public_vocab()
    model = random_model(len(vocab) + 1, args.seed)
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "random.pt"
    auto.save_checkpoint(checkpoint, model, vocab, seed=args.seed)
    (out / "plan.json").write_text(plan, encoding="utf-8")
    rollout = out / "rollout-0.jsonl"
    with auto.gpu_server(args, checkpoint) as port:
        command = auto.worker_command(args, "autostone-rollout", model=f"gpu:127.0.0.1:{port}/0",
                                      opp_model="self", matchups=out / "plan.json", workers=1, group_k=1,
                                      search_mode="gumbel", rollout_k=2, lethal_k=2, lethal_ms=0, mull_draws=1,
                                      include_privileged=0, out=rollout)
        result = auto.run_worker(command)
    if result["errors"]:
        raise RuntimeError(result)
    print(json.dumps(check(json.loads(plan), read_shard(rollout), 1)))


if __name__ == "__main__":
    main()
