"""采集前分开留出具体牌表、相似组、完整流派，采集后核验实际牌池、索引和训练统计。"""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

from deck_holdout import held_seeds, public_population
from deck_pool import read_holdout, read_plans, similar_groups
from duel_report import exposure


def validation_pairs(pairs, train, val, keys, similar):
    """先按确切牌表判断。两套都已见、配对未见时，再核对组间是否见过。"""
    previous = {s: pairs[s] for s in train}
    by_list = exposure(previous, keys)[0]
    by_group = exposure(previous, similar)[0]
    kinds = {}
    for s in val:
        kind = by_list(*pairs[s])
        if kind == "new_pair":
            kind = "new_pair_seen_groups" if by_group(*pairs[s]) == "seen_pair" else "new_group_pair"
        kinds[s] = kind
    return kinds


def partition(pairs, decks, exact, groups, archetypes):
    if set(exact) - decks.keys():
        raise ValueError("Unknown exact deck")
    held = set(held_seeds(pairs, decks, groups, archetypes)) if groups or archetypes else set()
    keys = {name: deck.key() for name, deck in decks.items()}
    withheld = {keys[name] for name in exact}
    # 单套消融允许同组近邻，不能靠改名让完全相同的牌表进入训练。
    held.update(s for s, pair in pairs.items() if any(keys[d] in withheld for d in pair))
    train = {s for s in pairs if s % 10 and s not in held}
    val = pairs.keys() - train - held
    if not (train and val and held):
        raise ValueError("Need nonempty train, validation and holdout")
    known = {d for s in train for d in pairs[s]}
    similar = similar_groups(decks)
    types = {d: d.rsplit(" #", 1)[0] for d in decks}
    levels = {name: {table[d] for d in known} for name, table in
              (("deck", keys), ("group", similar), ("archetype", types))}

    def exposure(d):
        if keys[d] in levels["deck"]:
            return "seen"
        if similar[d] in levels["group"]:
            return "exact"
        return "group" if types[d] in levels["archetype"] else "archetype"

    sides = {d: exposure(d) for s in held for d in pairs[s]}
    if not withheld <= {keys[d] for d, level in sides.items() if level == "exact"}:
        raise ValueError("Exact holdout needs a distinct training neighbor in the same group")
    if not {similar[d] for d in groups} <= {similar[d] for d, level in sides.items() if level == "group"}:
        raise ValueError("Group holdout needs another training group in the same archetype")
    if not set(archetypes) <= {types[d] for d, level in sides.items() if level == "archetype"}:
        raise ValueError("Missing held-out archetype")
    report = dict(games=dict(train=2 * len(train), val=2 * len(val), holdout=2 * len(held)),
                  training={key: len(names) for key, names in levels.items()},
                  held_decks=Counter({keys[d]: level for d, level in sides.items()}.values()),
                  held_pairs=Counter("+".join(sorted(sides[d] for d in pairs[s])) for s in held),
                  val_pairs=Counter(validation_pairs(pairs, train, val, keys, similar).values()),
                  val_unseen_seeds=sum(any(exposure(d) != "seen" for d in pairs[s]) for s in val))
    return held, report


def verify_runs(runs, data):
    import torch
    from distill_curve import read_run

    if len(runs) != 2 or runs[0].resolve() == runs[1].resolve():
        raise ValueError("Expected two distinct training runs")
    games = tuple(map(len, data["splits"]))
    budget = None
    for path in runs:
        settings, history = read_run(path, final_key="defer_holdout")
        if settings["source"] != data["source"]:
            raise ValueError(f"{path.name}: training sources or held seeds differ from index")
        if settings.get("from_v3") or settings.get("from_collector") or not settings.get("defer_holdout"):
            raise ValueError(f"{path.name}: expected a random student with deferred holdout")
        if any(tuple(row[k] for k in ("train_games", "val_games", "holdout_games")) != games for row in history):
            raise ValueError(f"{path.name}: training split sizes differ from index")
        current = {k: settings[k] for k in ("collector", "seed", "epochs", "batch_games", "device", "bf16", "lr")}
        current["search_policy_steps"] = history[-1]["search_policy_steps"]
        if budget is not None and current != budget:
            raise ValueError("Different collectors, training seeds or budgets")
        budget = current
        # 两个学生可能同时沿用同一组错误统计，须分别对照本次索引。
        state = torch.load(path / "final.pt", map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        for key in ("mean", "std"):
            if not torch.equal(state["dense_" + key], data[key]):
                raise ValueError(f"{path.name}: final.pt dense_{key} differs from training index")


def _audit_rows(shard, config, held):
    import train_autostone as auto

    # 从每个分片开头独立重读。不能用待核对的偏移定位或跳过验证、留出局。
    for offset, game in auto.indexed_games(shard):
        seed, seat = game["Seed"], game["Seat"]
        if game["GroupId"] != 0 or game.get("Error") or game["Winner"] not in (0, 1, 2):
            raise ValueError(f"Invalid game {seed}/{seat}")
        split = 2 if seed in held else int(seed % 10 == 0)
        moments = tuple(auto.dense_moments(game, config)) if split == 0 else ()
        yield offset, seed, seat, (game["Primary"], game["Opponent"]), split, moments


def _audit_shard(shard, *, config, held):
    return list(_audit_rows(shard, config, held))


def verify_index(paths, pairs, held, index, *, bound_attacks=False, runs=None, workers=0):
    import torch
    import train_autostone as auto
    from distill_data import file_stamp

    shards = [p.resolve() for path in paths for p in auto.offline_rollout_shards(path.parent)]
    data = torch.load(index, map_location="cpu", weights_only=True)
    expected = dict(files=list(map(file_stamp, shards + paths)), held=sorted(held), dense_dim=128,
                    mask_hand_age=True, eot=(True, 3))
    if bound_attacks:
        expected["bound_attacks"] = True
    if data["source"] != expected:
        raise ValueError("Index sources, held seeds or strict preprocessing differ")
    if runs:
        verify_runs(runs, data)
    remaining = {(s, seat) for s in pairs for seat in (1, 2)}
    splits = [[], [], []]

    def training_moments():
        if workers:
            # 按原物理顺序逐局归约，每个进程只预读一片，避免把整批轨迹传回主进程。
            parts = torch.utils.data.DataLoader(
                shards, batch_size=None, num_workers=min(workers, len(shards)), multiprocessing_context="spawn",
                generator=torch.Generator(), prefetch_factor=1, timeout=120,
                collate_fn=partial(_audit_shard, config=config, held=held))
        else:
            parts = (_audit_rows(shard, config, held) for shard in shards)
        for i, rows in enumerate(parts):
            for offset, seed, seat, pair, split, moments in rows:
                if (seed, seat) not in remaining or pairs[seed] != pair:
                    raise ValueError(f"Unexpected or duplicate game {seed}/{seat}")
                remaining.remove((seed, seat))
                splits[split].append((i, offset, seed))
                yield from moments
        if remaining or splits != data["splits"]:
            raise ValueError("Incomplete games or mismatched split offsets")

    config = auto.AutoConfig(mask_hand_age=True, mask_eot_dead_features=True, eot_mask_version=3,
                             bound_attacks=bound_attacks)
    stats = SimpleNamespace(config=config, dense_mean=torch.zeros(128), dense_std=torch.ones(128))
    auto.apply_dense_moments(stats, training_moments())
    if not torch.equal(stats.dense_mean, data["mean"]) or not torch.equal(stats.dense_std, data["std"]):
        raise ValueError("Dense statistics differ from training-only normalization")


def run(args):
    paths, out = args.training, args.out
    runs = getattr(args, "runs", None)
    workers = getattr(args, "workers", 0)
    if workers < 0 or (workers and not args.data_index):
        raise ValueError("--workers requires --data-index and a nonnegative count")
    if runs and not args.data_index:
        raise ValueError("--runs requires --data-index")
    decks = {}
    pairs = read_plans(paths, decks)
    held, report = partition(pairs, decks, args.exact, args.group, args.archetype)
    population = public_population(paths, held)
    if len(population) != report["training"]["deck"]:
        raise ValueError("Duplicate training lists would reweight the public prior")
    if args.data_index:
        if read_holdout(out / "held.json") != held:
            raise ValueError("Saved holdout differs from selection")
        for directory in [out, *(p.parent for p in paths)]:
            saved = directory / "population.json"
            if not saved.is_file() or json.loads(saved.read_text()) != population:
                raise ValueError(f"Missing or mismatched training population in {directory}")
        verify_index(paths, pairs, held, args.data_index, bound_attacks=getattr(args, "bound_attacks", False),
                     runs=runs, workers=workers)
        if runs:
            report["verified_runs"] = len(runs)
    else:
        out.mkdir(parents=True)
        (out / "held.json").write_text(json.dumps(sorted(held)) + "\n")
        (out / "population.json").write_text(json.dumps(population, ensure_ascii=False) + "\n")
    return dict(**report, verified_index=bool(args.data_index))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True)
    parser.add_argument("--exact", action="append", default=[], help="仅留出本套，训练保留同组邻居")
    parser.add_argument("--group", action="append", default=[], help="留出相似组，训练保留同流派其他组")
    parser.add_argument("--archetype", action="append", default=[], help="留出整个流派及其相似组")
    parser.add_argument("--out", type=Path, required=True, help="采集前新建的切分目录")
    parser.add_argument("--data-index", type=Path, help="给出时仅复核实际采集目录及既有索引")
    parser.add_argument("--workers", type=int, default=0, help="分片复核进程数，0 为逐局串行")
    parser.add_argument("--runs", type=Path, nargs=2, metavar=("BASE", "CANDIDATE"),
                        help="与 --data-index 同用，核对两个随机学生的来源、切分、末步权重与训练统计")
    parser.add_argument("--bound-attacks", action="store_true", help="核对攻击限幅索引与训练局统计")
    print(json.dumps(run(parser.parse_args()), sort_keys=True))
