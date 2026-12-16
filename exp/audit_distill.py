"""在 CPU 上核对 B 或 lexquery 单轮蒸馏的快照、恢复点与末步。复用已审计的索引，不解压轨迹。"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import re

import torch

from card_semantics import initialize_cards
from distill_curve import verify_final
from distill_data import data_files, file_stamp
from scale_audit import check_index, training_budget
import train_autostone as auto
import train_distill as distill


LR = 3e-4


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def initial_student(student, seed, vocab):
    # 重建固定词向量及 AdamW 的参数次序，不执行前向或加载教师参数。
    with torch.random.fork_rng(devices=[]):
        if student == "lexquery":
            model = distill.random_model(len(vocab) + 1, seed, True, action_head="query", public_history="recent")
            initialize_cards(model, vocab, "lexical", seed)
            distill.initialize_tokens(model, "both")
        elif student == "B":
            model = distill.random_model(len(vocab) + 1, seed)
        else:
            raise ValueError("Expected B or lexquery")
    model.config = replace(model.config, mask_hand_age=True)
    return model


def check_state(saved, model, optimizer, step):
    if auto.model_config(saved["config"]) != model.config or saved.get("unknown_card_id_start") is not None:
        raise ValueError(f"Wrong student configuration at step {step}")
    state, initial = saved["state_dict"], model.state_dict()
    if state.keys() != initial.keys():
        raise ValueError(f"Unexpected model parameters at step {step}")
    if torch.equal(state["pol_head2.weight"], initial["pol_head2.weight"]):
        raise ValueError(f"Policy still at initialization at step {step}")
    for key, value in state.items():
        if (value.shape != initial[key].shape or value.dtype != initial[key].dtype or not torch.isfinite(value).all()
                or (key in ("sem_emb", "dense_mean", "dense_std") and not torch.equal(value, initial[key]))):
            raise ValueError(f"Wrong {key} at step {step}")
    for key in ("rng", "cuda_rng"):
        rng = saved.get(key)
        if not torch.is_tensor(rng) or rng.ndim != 1 or rng.dtype != torch.uint8 or rng.numel() < 16:
            raise ValueError(f"Missing or malformed {key} at step {step}")
    torch.Generator().set_state(saved["rng"])

    groups = saved["optimizer"]["param_groups"]
    expected = optimizer.state_dict()["param_groups"]
    keys = ("params", "weight_decay", "betas", "eps", "amsgrad", "maximize")
    for group, original in zip(groups, expected, strict=True):
        if group.get("lr_scale", 1) != 1 or any(group.get(k) != original[k] for k in keys):
            raise ValueError(f"Wrong AdamW parameter groups at step {step}")
    names = {id(p): name for name, p in model.named_parameters()}
    params = [names[id(p)] for group in optimizer.param_groups for p in group["params"]]
    moments = saved["optimizer"]["state"]
    if not moments or moments.keys() - set(range(len(params))):
        raise ValueError(f"Missing or unknown AdamW state at step {step}")
    for index, name in enumerate(params):
        # 未参与前向的参数（例如 B 的历史层）不会产生 AdamW 状态。
        if index not in moments and torch.equal(state[name], initial[name]):
            continue
        slot = moments.get(index, {})
        if slot.get("step") != step:
            raise ValueError(f"Wrong AdamW step for {name} at step {step}")
        for key in ("exp_avg", "exp_avg_sq"):
            x = slot.get(key)
            if (not torch.is_tensor(x) or x.shape != state[name].shape or x.dtype != state[name].dtype
                    or not torch.isfinite(x).all() or (key == "exp_avg_sq" and (x < 0).any())):
                raise ValueError(f"Wrong AdamW {key} for {name} at step {step}")
    return len(moments)


def audit(run, student, seed, games, collector, data_index, offline_dirs, snapshot=(), targets=None):
    data = load(data_index)
    for directory in offline_dirs:
        auto.check_collector(directory, collector)
    check_index(data, data_files(offline_dirs)[1])
    if any(part != sorted(part) for part in data["splits"]):
        raise ValueError("Expected index order by shard and physical offset before shuffling")
    train, val, held = map(len, data["splits"])
    if train + val != games or held:
        raise ValueError("Expected the requested number of games with no holdout")
    total = math.ceil(train / 4)
    vocab = load(collector)["vocab"]
    model = initial_student(student, seed, vocab)
    for field in ("mean", "std"):
        dest = getattr(model, "dense_" + field)
        if data[field].shape != dest.shape or data[field].dtype != dest.dtype:
            raise ValueError("Wrong normalization statistics in index")
        dest.copy_(data[field])
    optimizer = auto.online_optimizer(model, LR)
    cfg = model.config
    kind = "multideck" if cfg.use_deck_context else "base"
    base = dict(student=kind, **cfg.variants())
    recipe = dict(**base, seed=seed, epochs=1, batch_games=4, lr=LR, bf16=True,
                  source=data["source"], collector=file_stamp(collector))
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    steps = [row["step"] for row in metrics]
    if not steps or steps[0] != 0 or steps[-1] != total or steps != sorted(set(steps)):
        raise ValueError("Incomplete or unordered metrics history")
    expected = dict(**base, mask_hand_age=True, use_deck_context=cfg.use_deck_context, from_collector=False,
                    train_games=train, val_games=val, holdout_games=0, params=sum(p.numel() for p in model.parameters()))
    count = 0
    for row in metrics:
        step = row["step"]
        score = "val_policy_kl" if step in (0, total) else "probe_policy_kl"
        n = row.get("search_policy_steps", 0)
        if (any(row.get(k) != v for k, v in expected.items()) or row["epoch"] != int(step > 0)
                or row.get("aux_task") or row.get("privileged_supervision")
                or any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
                       for k in (score, "seconds", "peak_cuda_bytes"))
                or type(n) is not int or n < count or (not step and n) or (step and (not n or row.get("lr") is None))):
            raise ValueError(f"Wrong metrics or search targets at step {step}")
        count = n
    if targets is not None and count != targets:
        raise ValueError("Different total number of training targets")
    files = {total: run / "resume.pt"}
    for path in snapshot:
        match = re.fullmatch(r"step-([1-9][0-9]*)\.pt", path.name)
        if not match or (step := int(match[1])) in files or step not in steps:
            raise ValueError("Expected a distinct recorded intermediate step-N.pt")
        files[step] = path

    stages = []
    for step, path in sorted(files.items()):
        saved = load(path)
        settings = saved["settings"]
        if not isinstance(settings, dict):
            raise ValueError("Expected a random distillation checkpoint")
        device = recipe.setdefault("device", settings["device"])
        if torch.device(device).type != "cuda" or settings != recipe or saved["vocab"] != vocab:
            raise ValueError(f"Wrong recipe, vocabulary or collector at step {step}")
        if saved["history"] != metrics[:steps.index(step) + 1]:
            raise ValueError(f"History differs from metrics.jsonl at step {step}")
        budget = training_budget(saved, data, recipe["collector"], file_stamp(data_index), step)
        row = saved["history"][-1]
        n, kl = saved["train_totals"]
        if n != budget["search_policy_steps"] or kl / n != row["train_policy_kl"]:
            raise ValueError(f"Inconsistent train_totals at step {step}")
        slots = check_state(saved, model, optimizer, step)
        if step == total:
            verify_final(run, saved, dict(**base, step=step, epoch=1, seed=seed, lr=LR, from_collector=False,
                                          aux_task=None, privileged_supervision=None))
        score = "val_policy_kl" if step == total else "probe_policy_kl"
        stages.append(dict(step=step, lr=row["lr"], search_policy_steps=n, optimizer_slots=slots,
                           train_policy_kl=kl / n, seconds=row["seconds"], peak_cuda_bytes=row["peak_cuda_bytes"],
                           **{score: row[score]}))
    return dict(student=student, seed=seed, train_games=train, val_games=val, total_steps=total,
                action_head=cfg.action_head, public_history=cfg.public_history if cfg.use_deck_context else None,
                card_init=cfg.card_init, stages=stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--student", choices=("B", "lexquery"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--data-index", type=Path, required=True)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True, help="按训练顺序列出分片目录")
    parser.add_argument("--snapshot", type=Path, action="append", default=[], help="另存的 step-N.pt，可重复")
    parser.add_argument("--targets", type=int, help="独立核对得到的训练侧有访问搜索目标总数")
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
