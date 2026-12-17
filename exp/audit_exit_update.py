"""核对十万局学生首轮纯自采和等量混合 ExIt。复用已审计的亲本和原生轨迹，不运行前向。"""

import argparse
import filecmp
import json
import math
from pathlib import Path
import random

from audit_distill import check_state, load
from deck_pool import read_plan
from distill_curve import verify_final
from distill_data import data_files, file_stamp
from scale_audit import check_index
import train_autostone as auto


RECIPE = dict(mode="exit", seed=42, bf16=True, batch_games=4, update_epochs=1, lr=3e-6,
              mask_hand_age=True, omniscient_critic=False, priv_vf_weight=0, aux_weight=0,
              anchor=None, anchor_mode="decay", kl_bc_start=.01, kl_bc_zero_iter=3, kl_self_weight=.02,
              value_anchor_weight=0, bc_aux_weight=0, delta_w_adv=0, delta_aux_weight=0,
              eot_hist_consist_coef=0, v_mono_weight=0, td_weight=.5, lam_turn=.8, exit_vf_weight=1.,
              eot_vf_weight=2.5, entropy_coef=.01, gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none")


def read_round(directory, collector):
    if not (directory / "collector.pt").is_file():
        raise ValueError(f"Missing collector.pt in {directory.name}")
    auto.check_collector(directory, collector)
    pairs = read_plan(directory / "plan.json", {})
    remaining = {(s, seat) for s in pairs for seat in (1, 2)}
    rows = []
    for shard in auto.offline_rollout_shards(directory):
        for offset, game in auto.indexed_games(shard):
            seed, seat = game["Seed"], game["Seat"]
            if ((seed, seat) not in remaining or game["GroupId"] != 0 or game.get("Error")
                    or game["Winner"] not in (0, 1, 2) or (game["Primary"], game["Opponent"]) != pairs[seed]):
                raise ValueError(f"Invalid game {seed}/{seat} in {directory.name}")
            remaining.remove((seed, seat))
            # 零访问的多动作根不参与策略更新。按实际行动座判断败局，不能用排表主座。
            actors = [s["Seat"] for s in game["Steps"] if len(s["Actions"]) > 1 and sum(s["SearchVisits"])]
            losing = sum(game["Winner"] not in (0, actor) for actor in actors)
            rows.append((shard.resolve(), offset, seed, len(actors), losing))
    if remaining:
        raise ValueError(f"Missing games in {directory.name}")
    return rows


def check_run(run, index, dirs, rows, parent, teacher, model, vocab, optimizer):
    data = load(index)
    shards, files = data_files(dirs)
    check_index(data, files)
    train, val, held = data["splits"]
    if held or (len(train), len(val)) != (460, 52):
        raise ValueError("Expected 460 training and 52 validation games")
    for part, split in enumerate((train, val)):
        expected = [(path, offset, seed) for path, offset, seed, _, _ in rows if int(seed % 10 == 0) == part]
        if [(shards[i], offset, seed) for i, offset, seed in split] != expected:
            raise ValueError("Wrong physical index order, seed or offset")

    saved = load(run / "resume.pt")
    record = json.loads(saved["settings"])
    opts = record["options"]
    priors = [parent, teacher] if teacher else []
    expected_pairs = [[str(d), str(p)] for d, p in zip(dirs, priors, strict=True)] if teacher else []
    expected = RECIPE | dict(init=str(parent), data_index=str(index), offline_pairs=expected_pairs,
                             offline_dirs=[] if teacher else list(map(str, dirs)))
    for key, value in expected.items():
        if key not in opts or opts[key] != value:
            raise ValueError(f"Wrong ExIt option {key} in {run.name}")
    stamps = files + [file_stamp(p) for p in (parent, index, *priors)]
    if list(map(tuple, record["files"])) != stamps or saved["vocab"] != vocab:
        raise ValueError("Wrong ExIt sources, collectors or vocabulary")
    counts = [(n, lost) for _, _, seed, n, lost in rows if seed % 10]
    ids = list(range(len(train)))
    random.Random(42).shuffle(ids)
    updates = saved["updates"]
    if saved["ids"] != ids or saved["epoch"] != 1 or len(updates) != 115:
        raise ValueError("Wrong update count or shuffled training order")
    for batch, row in zip(auto.batches(ids, 4), updates, strict=True):
        n, lost = map(sum, zip(*(counts[i] for i in batch)))
        if (row["policy_steps"], row["search_policy_steps"], row["search_policy_losing_steps"]) != (n, n, lost):
            raise ValueError("Wrong per-batch search target counts")
        if row["priv_vf_loss"] or row["bc_aux_loss"] or row["kl_bc"] != row["kl_self"]:
            raise ValueError("Unexpected auxiliary loss or different policy references")
    if any(not math.isclose(g["lr"], 3e-6, rel_tol=1e-12) for g in saved["optimizer"]["param_groups"]):
        raise ValueError("Wrong optimizer learning rate")
    slots = check_state(saved, model, optimizer, len(updates))
    verify_final(run, saved, dict(epoch=1))
    metrics, = (run / "exit-log.jsonl").read_text().splitlines()
    metrics = json.loads(metrics)
    total = sum(n for n, _ in counts)
    if not total:
        raise ValueError("No training search targets")
    kl = sum(u["target_kl"] * u["search_policy_steps"] for u in updates) / total
    result = dict(epoch=1, lr=3e-6, train_games=len(train), val_games=len(val), mask_hand_age=True,
                  search_policy_steps=total, target_kl=kl)
    if not result.items() <= metrics.items():
        raise ValueError("Inconsistent exit-log.jsonl")
    return dict(**result, updates=len(updates), optimizer_slots=slots,
                val_search_steps=sum(n for _, _, seed, n, _ in rows if seed % 10 == 0))


def audit(parent, teacher, student, s0, s1, t1, self_run, mixed_run, self_index, mixed_index):
    model, vocab = auto.load_checkpoint(parent, "cpu")
    cfg = model.config
    kind = (cfg.use_deck_context, cfg.action_head, cfg.public_history, cfg.token_init, cfg.card_init)
    expected = {"B": (False, "v3", "counts", None, None),
                "lexquery": (True, "query", "recent", "both", "lexical")}[student]
    source = load(parent)
    identity = dict(seed=42, epoch=1, step=22500, from_collector=False, student="base" if student == "B" else "multideck")
    if (kind != expected or not cfg.mask_hand_age or cfg.use_omniscient_critic or cfg.aux_task
            or cfg.history_mode != "none" or auto.eot_mask_settings(cfg) != (True, 3)
            or not identity.items() <= source.items()):
        raise ValueError("Wrong 100k distilled parent")
    if filecmp.cmp(parent, teacher, shallow=False) or load(teacher)["vocab"] != vocab:
        raise ValueError("Expected a separate teacher with the parent vocabulary")
    a, b, c = [json.loads((d / "plan.json").read_text()) for d in (s0, s1, t1)]
    if b != c or a["First"] + 128 != b["First"] or len(a["Pairs"]) != 128 or len(b["Pairs"]) != 128:
        raise ValueError("Expected consecutive S0/S1 and identical S1/T1 plans")
    optimizer = auto.online_optimizer(model, 3e-6)
    first = read_round(s0, parent)
    result = dict(student=student, first=a["First"])
    for key, folder, index, other, prior in (("self", self_run, self_index, s1, None),
                                             ("mixed", mixed_run, mixed_index, t1, teacher)):
        rows = first + read_round(other, prior or parent)
        result[key] = check_run(folder, index, [s0, other], rows, parent, prior, model, vocab, optimizer)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", choices=("B", "lexquery"), required=True)
    for name in ("parent", "teacher", "s0", "s1", "t1", "self-run", "mixed-run", "self-index", "mixed-index"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(audit(**vars(parser.parse_args())), allow_nan=False))
