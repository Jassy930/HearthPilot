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


@torch.no_grad()
def initialize_tokens(model, mode):
    # 初始位置向量的均方根约为属性投影的十倍。只改起点，不改变前向或优化器。
    model.config = replace(model.config, token_init=mode)
    if mode in ("attributes", "both"):
        model.zone_attr_proj.weight.mul_(4.)
    if mode in ("positions", "both"):
        model.slot_emb.weight.mul_(.25)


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
        ce = -(train_target * logp).sum(-1)
        weight = getattr(args, "search_change_weight", 1.)
        if weight == 1:
            loss = loss + ce.mean()
        else:
            # 只改变搜索改判样本的训练权重。验证、曲线和目标分布均保持原口径。
            changed = prior["policy_logits"][rows].argmax(-1) != target.argmax(-1)
            loss = loss + auto.weighted_mean(ce, torch.where(changed, weight, 1.))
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
    for directory in args.offline_dirs:
        auto.check_collector(directory, args.collector, self_update=args.from_collector)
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
    elif args.init_v3:
        from transfer_v4 import expand_to_m, initialize
        model = initialize(args.init_v3, vocab, args.seed, args.student == "multideck", **options)
        if args.deck_readout_init:
            from transfer_deck_init import initialize_deck_readout
            initialize_deck_readout(model, center_main_role=args.center_main_role)
        if size == "m":
            expand_to_m(model)
        model = model.to(args.device)
    elif args.from_collector:
        if not collector.config.use_deck_context or collector.priv_critic is not None:
            raise ValueError("Self-update requires a public multi-deck collector")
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
            initialize_tokens(model, args.token_init)
    init = model.config.variants()
    if args.init_v3:
        init["from_v3"] = True
        if args.deck_readout_init:
            init["deck_readout_init"] = True
        if args.center_main_role:
            init["center_main_role"] = True
        if args.freeze_count_weights:
            # V3 迁移已将投影清零。保留两组相同的可训练偏置，只去掉事件计数信号。
            model.event_counts.weight.requires_grad_(False)
            init["freeze_count_weights"] = True
    if args.no_dropout:
        init["no_dropout"] = True
    if args.branch_lr_scale != 1:
        init["branch_lr_scale"] = args.branch_lr_scale
    if args.search_change_weight != 1:
        init["search_change_weight"] = args.search_change_weight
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
    train, val, holdout, source = prepare_data(args, model, keep_stats=bool(args.from_collector or args.init_v3))

    def validate(rows, prefix="val"):
        before = time.perf_counter()
        metrics = auto.validate_own_games(model, collector, rows, vocab, args, prior_models={None: collector},
                                          probe=prefix == "probe")
        if getattr(args, "validation_workers", 0) and prefix != "holdout":
            # 预读全验与串行抽查的每局成本不同，估算扩量时间时分开测量。
            metrics.update(validation_workers=args.validation_workers, evaluation_seconds=time.perf_counter() - before)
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
                       **auto.training_cost(model, args.device), seconds=elapsed + time.perf_counter() - started)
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
    if args.init_v3:
        settings["initial_weights"] = file_stamp(args.init_v3)
    optimizer = auto.online_optimizer(model, args.lr)
    if args.branch_lr_scale != 1:
        from transfer_v4 import scale_branches
        scale_branches(model, optimizer, args.branch_lr_scale)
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
        # 与离线 ExIt 一致的无 dropout 对照仍需要梯度，验证后也恢复同一设置。
        model.train(not args.no_dropout)
        batches = training_batches(train[start * args.batch_games:], train_args, vocab, model.config)
        for inputs, targets in batches:
            step += 1
            lr = (args.lr * step / warmup if step <= warmup else
                  auto.schedule(args.lr, args.lr * 0.1, (step - warmup) / (steps - warmup)))
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1)
            n, kl = update(model, collector, optimizer, inputs, targets, train_args)
            if task:
                aux_rows += targets["aux_rows"]
                aux_states += len(targets["outcome"])
            count += n
            kl_sum += kl
            complete = step % per_epoch == 0
            if complete:
                # 末验会启动自己的预读进程。先耗尽训练迭代器，触发严格批数检查并释放训练批。
                del inputs, targets
                if next(batches, None) is not None:
                    raise ValueError("Unexpected training batch beyond the epoch budget")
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
                model.train(not args.no_dropout)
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
    parser.add_argument("--init-v3", type=Path, help="迁移无历史 V3 的公开决策参数及归一化，搜索先验仍来自 --collector")
    parser.add_argument("--deck-readout-init", action="store_true", help="迁移时将牌表分支的零初始化移到输出投影")
    parser.add_argument("--center-main-role", action="store_true", help="让普通主牌的单份和双份偏移在迁移初始化时互为相反数")
    parser.add_argument("--freeze-count-weights", action="store_true",
                        help="V3 迁移的 public_counts 对照，冻结零计数权重，保留偏置和牌表")
    parser.add_argument("--no-dropout", action="store_true", help="训练时关闭 dropout，与离线 ExIt 的前向模式一致")
    parser.add_argument("--search-change-weight", type=float, default=1.,
                        help="搜索目标首选与采样器先验不同时的策略损失权重，按批内权重和归一化")
    parser.add_argument("--branch-lr-scale", type=float, default=1.,
                        help="V3 迁移新增分支的学习率倍数，base + flat 仅缩放动作交互投影")
    parser.add_argument("--token-init", choices=("attributes", "positions", "both"),
                        help="仅随机学生初始化。属性投影权重乘 4、位置向量乘 0.25，或两者同时使用。默认保持原样。")
    parser.add_argument("--v4-size", choices=auto.V4_SIZES,
                        help="多牌组主干默认 s，V3 迁移可等价扩层到 m。评估或自更新时只核对检查点")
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
    auto.add_validation_workers(parser)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float)
    parser.set_defaults(in_turn_vf_weight=0.25, eot_vf_weight=2.5, turn0_weight=1.5,
                        gumbel_cvisit=10., gumbel_cscale=0.5, q_norm="none", q_norm_eps=0.01,
                        delta_teacher="search_q", delta_teacher_lambda=0., delta_max_groups_per_step=24)
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 3e-6 if args.init_v3 else 3e-4
    if (not math.isfinite(args.search_change_weight) or args.search_change_weight <= 0
            or (args.evaluate and args.search_change_weight != 1)):
        parser.error("--search-change-weight requires a positive finite training weight")
    if args.deck_readout_init and (not args.init_v3 or args.student != "multideck"):
        parser.error("--deck-readout-init requires --init-v3 --student multideck")
    if args.center_main_role and not args.deck_readout_init:
        parser.error("--center-main-role requires --deck-readout-init")
    if args.freeze_count_weights and (not args.init_v3 or args.student != "multideck"
                                      or args.public_history != "public_counts"):
        parser.error("--freeze-count-weights requires --init-v3 --student multideck --public-history public_counts")
    base_flat = args.student == "base" and args.action_head == "flat" and args.init_v3 is not None
    if args.branch_lr_scale != 1 and (not args.init_v3 or (args.student != "multideck" and not base_flat)
                                      or args.branch_lr_scale <= 0 or not math.isfinite(args.lr * args.branch_lr_scale)):
        parser.error("--branch-lr-scale requires a positive multiplier with --init-v3 and a deck or flat student")
    if args.init_v3 and (args.from_collector or args.evaluate or args.token_init or args.resource_encoder
                         or args.aux_task or args.action_head == "hierarchical"):
        parser.error("--init-v3 supports only a base or deck student with a v3, flat or query policy")
    if args.student and args.out is None:
        parser.error("--student requires --out")
    if args.v4_size and (args.student == "base" or (args.init_v3 and args.v4_size == "l")):
        parser.error("--v4-size requires a multideck student and cannot widen a V3 transfer to L")
    if args.combat_bias and not args.evaluate and (args.student != "multideck" or args.action_head != "flat"
                                                   or args.from_collector or getattr(args, "init_v3", None)):
        parser.error("--combat-bias requires a random multideck student with --action-head flat")
    if args.workers < 0 or args.validation_workers < 0:
        parser.error("--workers and --validation-workers must be non-negative")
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
    if args.evaluate and (args.resume or args.max_updates is not None or args.no_dropout):
        parser.error("Evaluation does not update or resume training")
    if args.token_init and (args.from_collector or args.evaluate):
        parser.error("--token-init requires a randomly initialized student")
    if args.card_init and (args.from_collector or args.init_v3 or args.aux_task == "opponent-privileged"):
        parser.error("--card-init cannot use transferred weights or privileged supervision")
    if args.aux_weight is not None and not args.aux_task:
        parser.error("--aux-weight requires --aux-task")
    if ((args.action_head and not base_flat) or args.resource_encoder or args.public_history or args.aux_task) and (
            args.from_collector or args.student == "base"):
        parser.error("These variants require a new multideck student except --init-v3 --student base --action-head flat")
    if args.save_every < 1 or (args.max_updates is not None and args.max_updates < 1):
        parser.error("Expected positive update limits")
    if args.batch_games < 1 or args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive batch size, epochs and finite positive learning rate")
    run(args)


if __name__ == "__main__":
    main()
