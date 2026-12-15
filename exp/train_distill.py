"""从随机权重拟合已采集的 Gumbel 搜索目标，或用同一切分评估离线检查点。"""

import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

import train_autostone as auto


def random_model(vocab_size, seed, multideck=False):
    torch.manual_seed(seed)
    config = auto.AutoConfig(history_mode="none", mask_eot_dead_features=True, eot_mask_version=3,
                             use_omniscient_critic=False, use_deck_context=multideck,
                             history_layers=1 if multideck else 3)
    model = auto.AutoStoneNet(vocab_size, config)
    # V3 默认把语义表和可学习残差都置零。独立随机码使不同卡牌从第一步就可区分。
    model.sem_emb[1:].normal_(std=config.sem_dim ** -0.5)
    return model


def update(model, collector, optimizer, games, vocab, args):
    inputs, targets = auto.trajectory_batch(games, vocab, args.device, args, config=model.config)
    select = targets["has_search_q"]
    rows = targets["policy_rows"][select]
    with torch.no_grad(), auto.autocast(args):
        prior = collector.forward_game_trajectory(*inputs)
    with auto.autocast(args):
        output = model.forward_game_trajectory(*inputs)
    vf = F.binary_cross_entropy_with_logits(output["value_logit"], targets["outcome"], reduction="none")
    loss = auto.weighted_mean(vf + 0.1 * auto.auxiliary_loss(output, targets), targets["weights"])
    kl = 0.
    if len(rows):
        target = auto.search_policy_target(prior, inputs[0], targets, select, args)
        logp = auto.policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
        loss = loss - (target * logp).sum(-1).mean()
        kl = (torch.xlogy(target, target) - target * logp.detach()).sum().item()
    auto.optimize(model, optimizer, loss)
    return len(rows), kl


def run(args):
    started = time.perf_counter()
    train, val = auto.index_offline_games([(path, None) for path in args.offline_dirs])
    if not val or (not train and not args.evaluate):
        raise ValueError("Need validation (Seed % 10 == 0) and non-validation training games")
    collector, vocab = auto.load_checkpoint(args.collector, args.device)
    collector.eval().requires_grad_(False)
    if args.evaluate:
        model, saved_vocab = auto.load_checkpoint(args.evaluate, args.device)
        if saved_vocab != vocab:
            raise ValueError("Evaluation and collector vocabularies differ")
    else:
        model = random_model(len(vocab) + 1, args.seed, args.student == "multideck").to(args.device)
    if auto.eot_mask_settings(collector.config) != auto.eot_mask_settings(model.config):
        raise ValueError("Student and collector must use identical EOT masking")
    if model.config.use_deck_context:
        from multideck import load_decks
        args.decks = load_decks(args.offline_dirs, vocab)

    def validate():
        return auto.validate_own_games(model, collector, val, vocab, args, prior_models={None: collector})

    def report(**metrics):
        metrics.update(train_games=len(train), val_games=len(val), params=sum(p.numel() for p in model.parameters()),
                       seconds=time.perf_counter() - started)
        if torch.device(args.device).type == "cuda":
            metrics["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(args.device)
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        if not args.evaluate:
            with (args.out / "metrics.jsonl").open("a", encoding="utf-8") as log:
                print(line, file=log)

    if args.evaluate:
        report(**validate())
        return
    args.out.mkdir(parents=True, exist_ok=False)
    auto.set_dense_stats(model, (auto.load_indexed_games([entry])[0] for entry in train))
    optimizer = auto.online_optimizer(model, args.lr)
    rng = random.Random(args.seed)
    steps = math.ceil(len(train) / args.batch_games) * args.epochs
    warmup = max(1, steps // 20)
    step = 0
    report(epoch=0, **validate())
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        model.train()
        count = kl_sum = 0
        for entries in auto.batches(train, args.batch_games):
            step += 1
            lr = (args.lr * step / warmup if step <= warmup else
                  auto.schedule(args.lr, args.lr * 0.1, (step - warmup) / (steps - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            n, kl = update(model, collector, optimizer, auto.load_indexed_games(entries), vocab, args)
            count += n
            kl_sum += kl
        if not count:
            raise ValueError("No visited multi-action policy targets")
        metrics = validate()
        auto.save_checkpoint(args.out / "final.pt", model, vocab, epoch=epoch, seed=args.seed, lr=args.lr)
        report(epoch=epoch, train_policy_kl=kl_sum / count, search_policy_steps=count, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collector", type=Path, required=True, help="采样时的冻结策略，仅用于还原搜索目标")
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--student", choices=("base", "multideck"))
    mode.add_argument("--evaluate", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-games", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.set_defaults(in_turn_vf_weight=0.25, eot_vf_weight=2.5, turn0_weight=1.5,
                        gumbel_cvisit=10., gumbel_cscale=0.5, q_norm="none", q_norm_eps=0.01,
                        delta_teacher="search_q", delta_teacher_lambda=0., delta_max_groups_per_step=24)
    args = parser.parse_args()
    if args.student and args.out is None:
        parser.error("--student requires --out")
    if args.batch_games < 1 or args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive batch size, epochs and finite positive learning rate")
    run(args)


if __name__ == "__main__":
    main()
