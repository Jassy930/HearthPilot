"""随机初始化蒸馏或从本轮自博弈策略接续更新，并用相同切分评估离线检查点。"""

import argparse
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

import distill_aux
from distill_data import file_stamp, prepare_data, training_batches
import train_autostone as auto


def random_model(vocab_size, seed, multideck=False, *, action_head="v3", resource_encoder="mean",
                 public_history="counts", aux_task=None, aux_weight=.1, match_c_init=False, combat_bias=False,
                 bound_attacks=False, v4_size=None):
    if v4_size is not None and (not multideck or v4_size not in auto.V4_SIZES):
        raise ValueError("Expected a supported V4 size and a multideck student")
    shape = auto.V4_SIZES[v4_size] if v4_size else dict(history_layers=1 if multideck else 3)
    torch.manual_seed(seed)
    config = auto.AutoConfig(history_mode="none", mask_eot_dead_features=True, eot_mask_version=3,
                             use_omniscient_critic=False, use_deck_context=multideck,
                             **shape, action_head=action_head,
                             resource_encoder=resource_encoder, public_history=public_history,
                             aux_task=aux_task, aux_weight=aux_weight, match_c_init=match_c_init, combat_bias=combat_bias,
                             bound_attacks=bound_attacks)
    return auto.random_student(vocab_size, config)


def update(model, collector, optimizer, inputs, targets, args):
    select = targets["has_search_q"]
    rows = targets["policy_rows"][select]
    with torch.no_grad(), auto.autocast(args):
        prior_batch = inputs[0]
        prior_mode = collector.config.public_history
        if collector.config.use_deck_context and (prior_mode == "counts") != (model.config.public_history == "counts"):
            # 旧 C 还统计 11 和 12，换教师时必须从原始前缀按采样方的口径重建先验。
            from multideck import add_history
            prior_batch = {k: v for k, v in prior_batch.items() if k not in ("ev_meta", "ev_lengths")}
            add_history(prior_batch, inputs[1]["ev_meta"], inputs[2], inputs[3], public_history=prior_mode)
        prior = collector.forward_game_trajectory(prior_batch, *inputs[1:])
    supervised = model.config.aux_task and targets["aux_rows"]
    with auto.autocast(args):
        if supervised:
            output = model(inputs[0], return_rep=True)
            prediction = distill_aux.logits(model, output, args)
        else:
            output = model.forward_game_trajectory(*inputs)
    vf = F.binary_cross_entropy_with_logits(output["value_logit"], targets["outcome"], reduction="none")
    loss = auto.weighted_mean(vf + 0.1 * auto.auxiliary_loss(output, targets), targets["weights"])
    if supervised:
        loss = loss + model.config.aux_weight * distill_aux.loss(prediction, targets["aux_labels"], model.config.aux_task)
    kl = 0.
    if len(rows):
        target = auto.search_policy_target(prior, inputs[0], targets, select, args)
        logp = auto.policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
        odds = getattr(args, "single_win_odds", 1)
        train_target = single_win_target(target, targets, select, rows, odds) if odds != 1 else target
        loss = loss - (train_target * logp).sum(-1).mean()
        kl = (torch.xlogy(target, target) - target * logp.detach()).sum().item()
    auto.optimize(model, optimizer, loss)
    return len(rows), kl


def single_win_target(target, targets, select, rows, odds):
    """只调整当回合实胜且唯一一次访问落在实选高分动作上的训练目标。"""
    chosen = targets["chosen"][select, None]
    visits = targets["search_visits"][select]
    won = (targets["outcome"][rows] == 1) & (targets["turns"][rows] == 0)
    # Q=12 也可能来自非终局估值。未访问的动作还可能填入同样的分数。
    hit = ((won & (visits.sum(-1) == 1))[:, None] & (visits.gather(1, chosen) == 1)
           & (targets["search_q"][select].gather(1, chosen) == 12))
    p = target.gather(1, chosen)
    extra = p * hit * (odds - 1)
    return target.scatter(1, chosen, p + extra) / (1 + extra)


def run(args):
    started = time.perf_counter()
    variants = ("action_head", "resource_encoder", "public_history", "aux_task", "aux_weight",
                "match_c_init", "combat_bias", "bound_attacks")
    options = {k: getattr(args, k) for k in variants if getattr(args, k, None) is not None}
    size = getattr(args, "v4_size", None)
    collector, vocab = auto.load_checkpoint(args.collector, args.device)
    if args.evaluate:
        model, saved_vocab = auto.load_checkpoint(args.evaluate, args.device)
        if saved_vocab != vocab:
            raise ValueError("Evaluation and collector vocabularies differ")
        if getattr(args, "card_init", None):
            options["card_init"] = args.card_init
        for key, expected in options.items():
            actual = getattr(model.config, key)
            if actual != expected:
                raise ValueError(f"Expected {key}={expected}, got {actual}")
    elif args.from_collector:
        if not collector.config.use_deck_context or collector.priv_critic is not None:
            raise ValueError("Self-update requires a public multi-deck collector")
        for directory in args.offline_dirs:
            recorded = directory / "collector.pt"
            if not recorded.is_file() or not recorded.samefile(args.collector):
                raise ValueError("Self-update must use the collector saved with this round")
        torch.manual_seed(args.seed)
        model = deepcopy(collector)
    else:
        if size:
            options["v4_size"] = size
        model = random_model(len(vocab) + 1, args.seed, args.student == "multideck", **options)
        if args.card_init:
            from card_semantics import initialize_cards
            initialize_cards(model, vocab, args.card_init, args.seed)
        model = model.to(args.device)
        if args.token_init:
            model.config = replace(model.config, token_init=args.token_init)
        # 初始位置向量的均方根约为属性投影的十倍。只改起点，不改变前向或优化器。
        with torch.no_grad():
            if args.token_init in ("attributes", "both"):
                model.zone_attr_proj.weight.mul_(4.)
            if args.token_init in ("positions", "both"):
                model.slot_emb.weight.mul_(.25)
    init = model.config.variants()
    if args.mask_hand_age or model.config.mask_hand_age or collector.config.mask_hand_age:
        model.config = replace(model.config, mask_hand_age=True)
        collector.config = replace(collector.config, mask_hand_age=True)
        auto.warn_legacy_search()
    collector.eval().requires_grad_(False)
    if size and model.config.v4_size != size:
        raise ValueError(f"Expected v4_size={size}, got {model.config.v4_size}")
    if auto.eot_mask_settings(collector.config) != auto.eot_mask_settings(model.config):
        raise ValueError("Student and collector must use identical EOT masking")
    if collector.config.use_deck_context and not model.config.use_deck_context:
        raise ValueError("A deck-conditioned collector requires starting decks for target reconstruction")
    args.public_collector = collector.config.public_history != "counts"
    if getattr(args, "single_win_odds", 1) != 1:
        init["single_win_odds"] = args.single_win_odds
    defer_holdout = getattr(args, "defer_holdout", False)
    if defer_holdout:
        init["defer_holdout"] = True
    if model.config.use_deck_context:
        from multideck import load_decks
        args.decks = load_decks(args.offline_dirs, vocab)
    train, val, holdout, source = prepare_data(args, model, keep_stats=args.from_collector)

    def validate(rows, prefix="val"):
        metrics = auto.validate_own_games(model, collector, rows, vocab, args, prior_models={None: collector})
        return {key.replace("val_", prefix + "_", 1): value for key, value in metrics.items()}

    def full_validation():
        metrics = validate(val)
        if holdout and not defer_holdout:
            metrics.update(validate(holdout, "holdout"))
        return metrics

    history = []
    elapsed = 0.
    step = 0

    def report(**metrics):
        if model.config.mask_hand_age:
            metrics["mask_hand_age"] = True
        metrics.update(**init, step=step, student=args.student, use_deck_context=model.config.use_deck_context,
                       from_collector=args.from_collector,
                       train_games=len(train), val_games=len(val), holdout_games=len(holdout),
                       params=sum(p.numel() for p in model.parameters()), seconds=elapsed + time.perf_counter() - started)
        if torch.device(args.device).type == "cuda":
            metrics["peak_cuda_bytes"] = torch.cuda.max_memory_allocated(args.device)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        history.append(metrics)

    if args.evaluate:
        report(**full_validation())
        return
    task = model.config.aux_task
    train_args = distill_aux.label_args(args, task, vocab) if task else args
    settings = dict(**init, student=args.student, seed=args.seed, batch_games=args.batch_games, epochs=args.epochs,
                    lr=args.lr, bf16=args.bf16, device=args.device, source=source, collector=file_stamp(args.collector))
    if args.from_collector:
        settings["from_collector"] = True
    optimizer = auto.online_optimizer(model, args.lr)
    rng = random.Random(args.seed)
    per_epoch = math.ceil(len(train) / args.batch_games)
    steps = per_epoch * args.epochs
    warmup = max(1, steps // 20)
    resume = args.out / "resume.pt"
    cuda = torch.device(args.device).type == "cuda"
    count = kl_sum = 0
    aux_rows = aux_states = 0
    if args.resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved.get("settings") != settings or saved["vocab"] != vocab:
            raise ValueError("Resume requires the same student, collector, data, split and training budget")
        if args.card_init and not torch.equal(saved["state_dict"]["sem_emb"], model.sem_emb.cpu()):
            raise ValueError("Resume requires the same fixed public card vectors")
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        step, elapsed = history[-1]["step"], history[-1]["seconds"]
        count, kl_sum = saved["train_totals"]
        if task and step:
            aux_rows, aux_states = history[-1]["aux_rows"], history[-1]["aux_states"]
        torch.set_rng_state(saved["rng"])
        if cuda:
            torch.cuda.set_rng_state(saved["cuda_rng"], args.device)
        del saved
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        report(epoch=0, **full_validation())

    def write_metrics():
        tmp = args.out / "metrics.jsonl.tmp"
        tmp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history))
        tmp.replace(args.out / "metrics.jsonl")

    def save_progress():
        auto.save_checkpoint(resume, model, vocab, settings=settings, optimizer=optimizer.state_dict(),
                             history=history, train_totals=(count, kl_sum), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state(args.device) if cuda else None)
        write_metrics()

    if args.resume:
        # 最后一步也可能在断点替换后、指标替换前中断，此时不会再有下一次保存。
        write_metrics()
    else:
        save_progress()
    stop = min(steps, step + args.max_updates) if args.max_updates else steps
    for epoch in range(1, args.epochs + 1):
        # 重放固定种子的原地洗牌，也恢复了已完成轮次对下一轮顺序的影响。
        rng.shuffle(train)
        if step >= per_epoch * epoch:
            continue
        start = step % per_epoch
        if not start:
            count = kl_sum = 0
            aux_rows = aux_states = 0
        model.train()
        for inputs, targets in training_batches(train[start * args.batch_games:], train_args, vocab, model.config):
            step += 1
            lr = (args.lr * step / warmup if step <= warmup else
                  auto.schedule(args.lr, args.lr * 0.1, (step - warmup) / (steps - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            n, kl = update(model, collector, optimizer, inputs, targets, train_args)
            if task:
                aux_rows += targets["aux_rows"]
                aux_states += len(targets["outcome"])
            count += n
            kl_sum += kl
            complete = step % per_epoch == 0
            if complete or step == stop or step % args.save_every == 0:
                if complete and not count:
                    raise ValueError("No visited multi-action policy targets")
                if complete and task and not aux_rows:
                    raise ValueError("No labeled rows for the requested auxiliary task")
                metrics = full_validation() if complete else validate(val[:128], "probe")
                if task:
                    metrics.update(aux_rows=aux_rows, aux_states=aux_states)
                report(epoch=epoch, lr=lr, train_policy_kl=kl_sum / count if count else None,
                       search_policy_steps=count, **metrics)
                save_progress()
                if step == stop and step < steps:
                    return
                model.train()
    split = {"aux_holdout": source["held"]} if task else {}
    auto.save_checkpoint(args.out / "final.pt", model, vocab, epoch=args.epochs, seed=args.seed,
                         student=args.student, step=step, lr=args.lr, from_collector=args.from_collector, **init, **split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    auto.add_hand_age_option(parser)
    parser.add_argument("--collector", type=Path, required=True, help="冻结的采样策略，用于还原搜索目标，自更新时另复制为学生")
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--student", choices=("base", "multideck"))
    mode.add_argument("--evaluate", type=Path)
    parser.add_argument("--match-c-init", action="store_true", default=None,
                        help="随机 base 学生使用同种子多牌组学生的共享初值和固定随机码，评估时仅核对")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--from-collector", action="store_true", help="C 自博弈从本轮采样参数和归一化统计接续更新")
    parser.add_argument("--token-init", choices=("attributes", "positions", "both"),
                        help="仅随机学生初始化。属性投影权重乘 4、位置向量乘 0.25，或两者同时使用。默认保持原样。")
    parser.add_argument("--v4-size", choices=auto.V4_SIZES,
                        help="只改变多牌组学生主干规模，默认 s。评估或自更新时只核对检查点")
    parser.add_argument("--action-head", choices=auto.ACTION_HEADS, help="学生动作头，默认 v3，评估时仅核对")
    parser.add_argument("--combat-bias", action="store_true", default=None,
                        help="扁平动作头学习公开攻血差的线性偏置，评估时仅核对")
    parser.add_argument("--card-init", choices=auto.CARD_INITS, help="随机码混合公开属性或英文词袋，评估时仅核对")
    parser.add_argument("--resource-encoder", choices=auto.RESOURCE_ENCODERS, help="剩余牌库编码，默认 mean，评估时仅核对")
    parser.add_argument("--public-history", choices=auto.PUBLIC_HISTORIES, help="公开历史消融，默认 counts，评估时仅核对")
    parser.add_argument("--aux-task", choices=distill_aux.TASKS, help="单项训练辅助任务，评估时仅核对")
    parser.add_argument("--aux-weight", type=float, help="训练辅助损失权重，默认 0.1，评估时仅核对")
    parser.add_argument("--data-index", type=Path, help="两种学生共用的分片偏移、切分与训练集归一化统计")
    parser.add_argument("--bound-attacks", action="store_true", default=None,
                        help="随机学生仅将七列攻击特征限制在 ±50 后再归一化，评估时核对")
    parser.add_argument("--single-win-odds", type=int, choices=(1, 2), default=1,
                        help="仅训练时，实选为唯一一次访问且 Q=12、该回合实际获胜时的目标赔率倍数")
    auto.add_holdout_options(parser)
    parser.add_argument("--resume", action="store_true", help="从输出目录的 resume.pt 继续相同训练")
    parser.add_argument("--save-every", type=int, default=500, help="保存进度并抽查验证集前128局的更新间隔")
    parser.add_argument("--max-updates", type=int, help="本次最多更新次数，不改变总预算或学习率曲线")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-games", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="并行读取和编码训练批次的 CPU 进程数，0 为串行")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.set_defaults(in_turn_vf_weight=0.25, eot_vf_weight=2.5, turn0_weight=1.5,
                        gumbel_cvisit=10., gumbel_cscale=0.5, q_norm="none", q_norm_eps=0.01,
                        delta_teacher="search_q", delta_teacher_lambda=0., delta_max_groups_per_step=24)
    args = parser.parse_args()
    if args.student and args.out is None:
        parser.error("--student requires --out")
    if args.v4_size and (args.student == "base" or (getattr(args, "init_v3", None) and args.v4_size != "s")):
        parser.error("--v4-size requires a multideck student and cannot resize a V3 transfer")
    if args.combat_bias and not args.evaluate and (args.student != "multideck" or args.action_head != "flat"
                                                   or args.from_collector or getattr(args, "init_v3", None)):
        parser.error("--combat-bias requires a random multideck student with --action-head flat")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.single_win_odds != 1 and (args.evaluate or getattr(args, "search_change_weight", 1) != 1):
        parser.error("--single-win-odds requires training with unweighted search rows")
    if args.bound_attacks and (args.from_collector or getattr(args, "init_v3", None)):
        parser.error("--bound-attacks requires random initialization or a matching checkpoint for evaluation")
    if getattr(args, "defer_holdout", False) and not args.holdout_seeds:
        parser.error("--defer-holdout requires --holdout-seeds")
    if args.match_c_init and (args.student == "multideck" or args.from_collector or getattr(args, "init_v3", None)):
        parser.error("--match-c-init requires a randomly initialized base student or a matching checkpoint")
    if args.from_collector and args.student != "multideck":
        parser.error("--from-collector requires --student multideck")
    if args.evaluate and (args.resume or args.max_updates is not None):
        parser.error("Evaluation does not update or resume training")
    if args.token_init and (args.from_collector or args.evaluate):
        parser.error("--token-init requires a randomly initialized student")
    if args.card_init and (args.from_collector or getattr(args, "init_v3", None) or args.aux_task == "opponent-privileged"):
        parser.error("--card-init cannot use transferred weights or privileged supervision")
    if args.aux_weight is not None and not args.aux_task:
        parser.error("--aux-weight requires --aux-task")
    if (args.action_head or args.resource_encoder or args.public_history or args.aux_task) and (
            args.from_collector or args.student == "base"):
        parser.error("Specify the model variant only for a new multideck student or evaluation")
    if args.save_every < 1 or (args.max_updates is not None and args.max_updates < 1):
        parser.error("Expected positive update limits")
    if args.batch_games < 1 or args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive batch size, epochs and finite positive learning rate")
    run(args)


if __name__ == "__main__":
    main()
