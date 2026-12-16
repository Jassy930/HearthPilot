"""从蒸馏断点提取同预算曲线。分开记录抽查、全量验证和留出，恢复点不重复计数。"""

import argparse
import json
import math
from pathlib import Path

import torch


def verify_final(path, saved, expected):
    final = torch.load(path / "final.pt", weights_only=True, map_location="cpu", mmap=True)
    model = {k: saved.get(k) for k in ("config", "vocab", "unknown_card_id_start")}
    for key, value in (model | expected).items():
        if final.get(key) != value:
            raise ValueError(f"{path.name}: final.pt differs from resume.pt in {key}")
    # 同架构、同一步数也可能误拿另一组的权重。
    a, b = saved["state_dict"], final["state_dict"]
    if a.keys() != b.keys() or any(a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k]) for k in a):
        raise ValueError(f"{path.name}: final.pt weights differ from resume.pt")
    if expected.get("freeze_count_weights") and b["event_counts.weight"].count_nonzero():
        raise ValueError(f"{path.name}: expected zero event count weights")


def read_run(path, *, final_key=None):
    # 只取与训练进度原子保存的记录，权重与优化器保持文件映射，不构建模型。
    saved = torch.load(path / "resume.pt", weights_only=True, map_location="cpu", mmap=True)
    settings, history = saved["settings"], saved["history"]
    if final_key is not None:
        steps = math.ceil(history[0]["train_games"] / settings["batch_games"]) * settings["epochs"]
        if history[-1]["step"] != steps:
            raise ValueError(f"{path.name}: incomplete training budget")
        expected = {k: settings.get(k) for k in ("student", "seed", "lr", "branch_lr_scale",
                                                 "center_main_role", "freeze_count_weights", final_key)}
        expected.update(step=steps, epoch=settings["epochs"])
        verify_final(path, saved, expected)
    return settings, history


def curves(runs, *, only_change=None):
    reference = next(iter(runs))
    baseline = runs[reference][0]
    allowed_modes = ("public_counts",)
    if only_change is not None:
        if len(runs) != 2:
            raise ValueError("Expected exactly two runs for a single change")
        other = list(runs.values())[1][0]
        changes = {k for k in baseline.keys() | other.keys() if baseline.get(k) != other.get(k)}
        if changes != {only_change}:
            raise ValueError(f"Expected only {only_change} to change, got {sorted(changes)}")
        # 唯一差异已在上面核对。E1 可切换同一公开白名单的汇总方式，仍排除旧 counts。
        allowed_modes = ("public_counts", "recent", "turns", "decay")
    budget = ("seed", "batch_games", "epochs", "device", "bf16")
    comparable = (*budget, "collector")
    expected_source = {k: v for k, v in baseline["source"].items() if k != "bound_attacks"}
    histories, models = {}, {}
    for name, (settings, history) in runs.items():
        # 限幅组应使用自己的统计。两组对照仍需同一份分片、留出和掩码。
        source = dict(settings["source"])
        if source.pop("bound_attacks", False) != settings.get("bound_attacks", False):
            raise ValueError(f"{name}: different bound_attacks in index and student")
        if source != expected_source:
            raise ValueError(f"{name}: different source")
        for key in comparable:
            if settings[key] != baseline[key]:
                raise ValueError(f"{name}: different {key}")
        if settings["student"] == "multideck" and settings.get("public_history") not in allowed_modes:
            raise ValueError(f"{name}: expected {' or '.join(allowed_modes)}")
        if not source.get("mask_hand_age") or source.get("eot") != (True, 3):
            raise ValueError(f"{name}: expected masked hand ages and EOT v3")
        steps = [row["step"] for row in history]
        if not steps or steps[0] != 0 or steps != sorted(set(steps)):
            raise ValueError(f"{name}: ambiguous checkpoint order")
        if any(r["params"] != history[0]["params"] or r.get("v4_size") != settings.get("v4_size") for r in history):
            raise ValueError(f"{name}: inconsistent parameter count or v4_size")
        histories[name] = dict(zip(steps, history))
        # 断点记录了私有路径，报告只保留训练配方和计数。
        model = {k: v for k, v in settings.items() if k not in (*comparable, "source", "initial_weights")}
        # 恢复进程的 CUDA 峰值从零开始。早期峰值可能只出现在另一组没有保存的步上。
        peak = max((r["peak_cuda_bytes"] for r in history if r.get("peak_cuda_bytes") is not None), default=None)
        models[name] = dict(model, params=history[0]["params"], last_step=steps[-1], peak_cuda_bytes=peak)

    initial = histories[reference][0]
    split = {k: initial[k] for k in ("train_games", "val_games", "holdout_games")}
    show_holdout = split["holdout_games"] and not any(s.get("defer_holdout") for s, _ in runs.values())
    batch = baseline["batch_games"]
    per_epoch = math.ceil(split["train_games"] / batch)
    common = sorted(set.intersection(*(set(h) for h in histories.values())))
    previous = 0
    points = []
    for step in common:
        epoch = math.ceil(step / per_epoch)
        start = max(0, (epoch - 1) * per_epoch)
        full = step % per_epoch == 0
        scopes = ["val"] if full else ["probe"]
        if full and show_holdout:
            scopes.append("holdout")
        base = histories[reference][step]
        n = base.get("search_policy_steps", 0)
        old_n = histories[reference][previous]["search_policy_steps"] if previous > start else 0
        if old_n > n:
            raise ValueError(f"Decreasing number of targets at step {step}")
        scores = {}
        for name, history in histories.items():
            row = history[step]
            if (row["epoch"] != epoch or any(row[k] != v for k, v in split.items())
                    or row.get("search_policy_steps") != base.get("search_policy_steps")):
                raise ValueError(f"{name}: different split or training budget at step {step}")
            # 每轮重置累计均值。用相邻共同节点的误差总和之差求窗口均值。
            window = None
            if n > old_n:
                total = row["train_policy_kl"] * n
                past = history[previous]["train_policy_kl"] * old_n if old_n else 0.
                window = (total - past) / (n - old_n)
            stats = dict(seconds=row["seconds"], lr=row.get("lr"), window_train_kl=window,
                         peak_cuda_bytes=row.get("peak_cuda_bytes"))
            for scope in scopes:
                stats[scope] = {k.removeprefix(scope + "_"): v for k, v in row.items()
                                if k.startswith(scope + "_") and k != scope + "_games"}
                key = scope + "_policy_kl"
                if row[key] is not None and base[key] is not None:
                    stats[scope]["delta_policy_kl"] = row[key] - base[key]
            scores[name] = stats
        seen = max(0, epoch - 1) * split["train_games"] + min(split["train_games"], (step - start) * batch)
        points.append(dict(step=step, epoch=epoch, games_seen=seen, window_targets=n - old_n,
                           probe_games=0 if full else min(128, split["val_games"]), models=scores))
        previous = step
    return dict(reference=reference, **split, **{k: baseline[k] for k in budget}, models=models, points=points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="NAME=DIR，目录包含 resume.pt，首组为参照")
    parser.add_argument("--only-change", help="对战前核对两组完整预算、最终权重和唯一变化的训练参数名")
    args = parser.parse_args()
    runs = {}
    for spec in args.run:
        name, _, directory = spec.partition("=")
        if not name or not directory or name in runs:
            parser.error("Expected unique NAME=DIR")
        runs[name] = read_run(Path(directory), final_key=args.only_change)
    print(json.dumps(curves(runs, only_change=args.only_change), indent=2, allow_nan=False))
