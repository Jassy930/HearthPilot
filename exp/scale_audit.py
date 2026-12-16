"""共同前缀 FP32 对照的输入核验。只复用已独立审计的索引，不重扫轨迹。"""

from collections import Counter
import json
import math
from pathlib import Path
import random

from deck_pool import read_plans
from distill_budget import rate
from duel_report import checked_population, full_population


def check_index(data, files, previous=None):
    source, splits = data["source"], data["splits"]
    held = set(source["held"])
    expected = dict(files=files, held=sorted(held), dense_dim=128, mask_hand_age=True, eot=(True, 3))
    if source != expected:
        raise ValueError("Different source or preprocessing in training index")
    plans = [Path(p) for p, _, _ in files if Path(p).name == "plan.json"]
    decks = {}
    pairs = read_plans(plans, decks)
    if not plans or held - pairs.keys() or not splits[0] or not splits[1]:
        raise ValueError("Incomplete training plans, validation or held seeds")
    population = checked_population(plans[0].parent, plans, held, decks) if held else full_population(plans)
    # 每个规模的文件表先列全部分片再列排表，须分别核对前缀。
    shards = files[:-len(plans)]
    if previous:
        old_shards, old_plans, old_splits, old_pool = previous
        if (shards[:len(old_shards)] != old_shards or plans[:len(old_plans)] != old_plans or population != old_pool
                or any(new[:len(old)] != old for old, new in zip(old_splits, splits, strict=True))):
            raise ValueError("Not a common physical prefix, split or public population")
    counts, used = Counter(), set()
    for part, rows in enumerate(splits):
        for shard, offset, seed in rows:
            if (not 0 <= shard < len(shards) or not 0 <= offset < shards[shard][1] or (shard, offset) in used
                    or part != (2 if seed in held else int(seed % 10 == 0))):
                raise ValueError("Wrong training, validation or holdout split")
            used.add((shard, offset))
            counts[seed] += 1
    if len(splits) != 3 or counts.keys() != pairs.keys() or any(n != 2 for n in counts.values()):
        raise ValueError("Expected two games per planned seed")
    return shards, plans, splits, population


def _two_epoch_counts(saved, per_epoch, sizes):
    # 训练器在每轮开始清零。一个保存点只更新本轮累计数，不能把中间抽查重复相加。
    history = saved["history"]
    if history[0]["step"] != 0:
        raise ValueError("Missing initial validation in two-epoch history")
    counts = []
    previous = -1
    for row in history:
        step = row["step"]
        epoch = math.ceil(step / per_epoch)
        if (step <= previous or row.get("epoch") != epoch
                or tuple(row.get(k) for k in ("train_games", "val_games", "holdout_games")) != sizes
                or ("probe_policy_kl" if step % per_epoch else "val_policy_kl") not in row):
            raise ValueError("Unexpected checkpoint order, epoch, split or validation in two-epoch history")
        if step:
            if previous % per_epoch == 0:
                counts.append(0)
            n = row.get("search_policy_steps")
            if (len(counts) != epoch or row.get("lr") is None or type(n) is not int or n < counts[-1]
                    or (step % per_epoch == 0 and not n)):
                raise ValueError("Missing epoch boundary, learning rate or invalid search target count")
            counts[-1] = n
        previous = step
    if (saved.get("train_totals", (None,))[0] != counts[-1] or counts[-1] > counts[0]
            or (previous == 2 * per_epoch and counts[-1] != counts[0])):
        raise ValueError("Inconsistent search target count across epochs or resume point")
    return counts


def training_budget(saved, data, collector, index, expected_step, *, two_epochs=False):
    source = data["source"]
    train, val, held = map(len, data["splits"])
    settings = saved["settings"]
    if isinstance(settings, str):
        # A′、exflat 及单轮自采只允许一个冻结的初值兼采集器。
        record = json.loads(settings)
        opts = record["options"]
        if (two_epochs or held or opts["mode"] != "exit" or opts["update_epochs"] != 1
                or opts["omniscient_critic"] is not False or opts["offline_pairs"] or opts["anchor"]
                or opts["bc_aux_weight"] or not opts["mask_hand_age"]
                or (opts["gumbel_cvisit"], opts["gumbel_cscale"], opts["q_norm"]) != (10., .5, "none")
                or list(map(tuple, record["files"])) != [*source["files"], collector, index] or saved["epoch"] != 1):
            raise ValueError("Expected single-collector public ExIt on this training index")
        order = list(range(train))
        random.Random(opts["seed"]).shuffle(order)
        if saved["ids"] != order:
            raise ValueError("Different training order in ExIt checkpoint")
        if any(row["policy_steps"] != row["search_policy_steps"] for row in saved["updates"]):
            raise ValueError("Unexpected legacy policy targets in ExIt")
        step = len(saved["updates"])
        targets = sum(row["search_policy_steps"] for row in saved["updates"])
        mode = "exit"
    else:
        opts = settings
        last = saved["history"][-1]
        mode = "transfer" if opts.get("from_v3") else "random"
        if opts.get("from_collector"):
            mode = "self"
        if opts["epochs"] != (2 if two_epochs else 1) or (two_epochs and mode != "random"):
            raise ValueError("Different distillation epoch budget or non-random two-epoch student")
        if (opts["source"] != source or opts["collector"] != collector
                or opts.get("initial_weights") != (collector if mode == "transfer" else None)
                or (mode == "self" and (opts["student"] != "multideck" or opts.get("from_v3")))
                or opts.get("privileged_supervision")
                or opts.get("single_win_odds", 1) != 1 or opts.get("search_change_weight", 1) != 1
                or (held and (mode != "random" or not opts.get("defer_holdout")
                              or any(k.startswith("holdout_") and k != "holdout_games" for r in saved["history"] for k in r)))
                or (last["train_games"], last["val_games"], last["holdout_games"]) != (train, val, held)):
            raise ValueError("Different distillation source, collector, initialization or deferred holdout")
        step, targets = last["step"], last.get("search_policy_steps", 0)
    per_epoch = math.ceil(train / opts["batch_games"])
    total = per_epoch * (2 if two_epochs else 1)
    if step != expected_step or not 0 < step <= total:
        raise ValueError(f"Expected step {expected_step} with search targets, got {step}/{total}")
    # 单轮 ExIt 恒定，蒸馏从全局第 1 步到总预算末步只走一次学习率曲线。
    peak = opts.get("lr")
    groups = saved.get("optimizer", {}).get("param_groups", ())
    extra = {}
    if two_epochs:
        if peak is None or not groups:
            raise ValueError("Missing two-epoch optimizer learning rate")
        counts = _two_epoch_counts(saved, per_epoch, (train, val, held))
        targets = sum(counts)
        extra.update(epochs=2, epoch_search_policy_steps=counts)
    if targets <= 0:
        raise ValueError("Expected positive training search target count")
    if peak is not None:
        if mode != "exit":
            for row in saved["history"]:
                if row["step"] and row.get("lr") is not None and not math.isclose(
                        row["lr"], rate(row["step"], total, peak), rel_tol=1e-12):
                    raise ValueError(f"Unexpected learning rate in history at step {row['step']}")
        expected = peak if mode == "exit" else rate(step, total, peak)
        if any(not math.isclose(g["lr"], expected * g.get("lr_scale", 1), rel_tol=1e-12) for g in groups):
            raise ValueError("Unexpected optimizer learning rate for training budget")
    return dict(mode=mode, seed=opts["seed"], batch_games=opts["batch_games"], bf16=opts["bf16"],
                peak_lr=peak, step_lrs=sorted({g["lr"] for g in groups}),
                train_games=train, val_games=val,
                holdout_games=held, step=step, total_steps=total, search_policy_steps=targets, **extra)


def verify(args, models):
    import torch
    import train_autostone as auto
    from distill_curve import verify_final
    from distill_data import data_files, file_stamp

    if not args.data_index or args.per_dir is not None or not args.mask_hand_age or (
            args.holdout_seeds and not args.defer_holdout):
        raise ValueError("Use --data-index --all --mask-hand-age and defer any holdout")
    specs = {name: (Path(index).resolve(), int(step)) for name, index, step in args.trained_on}
    if len(specs) != len(args.trained_on) or specs.keys() != models.keys() - {"collector"}:
        raise ValueError("Expected one --trained-on per student")
    paths = {name: Path(p) for name, p in (s.split("=", 1) for s in args.model)}
    teacher, collector = models["collector"][0], file_stamp(args.collector)
    previous, report, budgets = None, {}, {}
    for index in dict.fromkeys([args.data_index.resolve(), *(p for p, _ in specs.values())]):
        data = torch.load(index, weights_only=True, map_location="cpu")
        if bool(data["source"]["held"]) != bool(args.holdout_seeds):
            raise ValueError("Cannot mix ordinary training and deck holdout")
        dirs = [Path(p).parent for p, _, _ in data["source"]["files"] if Path(p).name == "plan.json"]
        for root in dirs:
            auto.check_collector(root, args.collector)
        previous = check_index(data, data_files(dirs)[1], previous)
        for name, (path, step) in specs.items():
            if path != index:
                continue
            if paths[name].name not in ("final.pt", f"step-{step}.pt"):
                raise ValueError("Expected final.pt or a matching step-N.pt snapshot")
            final = paths[name].name == "final.pt"
            checkpoint = paths[name].with_name("resume.pt") if final else paths[name]
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
            twice = name in getattr(args, "two_epochs", ())
            row = training_budget(saved, data, collector, file_stamp(index), step, two_epochs=twice)
            if final:
                if step != row["total_steps"]:
                    raise ValueError("Incomplete training for final.pt")
                expected = dict(epoch=2 if twice else 1)
                if twice:
                    expected["lr"] = row["peak_lr"]
                if row["mode"] != "exit":
                    expected.update(step=step, seed=row["seed"], student=saved["settings"]["student"])
                verify_final(paths[name].parent, saved, expected)
            del saved
            net = models[name][0]
            if row["mode"] == "self":
                for root in dirs:
                    auto.check_collector(root, args.collector, self_update=True)
                if not teacher.config.use_deck_context or teacher.priv_critic is not None or net.config != teacher.config:
                    raise ValueError("Expected the same public multideck collector for self-update")
            inherited = row["mode"] != "random"
            stats = (teacher.dense_mean, teacher.dense_std) if inherited else (data["mean"], data["std"])
            if (not net.config.mask_hand_age or net.config.bound_attacks or auto.eot_mask_settings(net.config) != (True, 3)
                    or not torch.equal(net.dense_mean, stats[0]) or not torch.equal(net.dense_std, stats[1])
                    or (inherited and (net.unknown_card_id_start != teacher.unknown_card_id_start
                                       or not torch.equal(net.sem_emb, teacher.sem_emb)))):
                raise ValueError(f"{name}: wrong fixed features or training statistics")
            common = row["seed"], row["batch_games"], row["bf16"]
            if budgets.setdefault("shared", common) != common:
                raise ValueError("Different training seed, batch or precision")
            counts = {step: row["search_policy_steps"]}
            if twice and step > row["total_steps"] // 2:
                counts[row["total_steps"] // 2] = row["epoch_search_policy_steps"][0]
            for point, count in counts.items():
                if budgets.setdefault((index, point), count) != count:
                    raise ValueError("Different target count at the same step")
            report[name] = row
    return report
