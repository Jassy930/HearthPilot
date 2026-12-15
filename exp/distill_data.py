"""两种学生共享的离线分片索引与训练集归一化统计。"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import train_autostone as auto


def file_stamp(path):
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def prepare_data(args, model, *, keep_stats=False):
    fit = not args.evaluate and not keep_stats
    shards = list(dict.fromkeys(p.resolve() for root in args.offline_dirs for p in auto.offline_rollout_shards(root)))
    if not shards:
        raise ValueError("No training shards found")
    plans = [root / "plan.json" for root in args.offline_dirs if (root / "plan.json").is_file()]
    held = set()
    if args.holdout_seeds:
        seeds = json.loads(args.holdout_seeds.read_text())
        if not isinstance(seeds, list) or not seeds or any(type(n) is not int for n in seeds):
            raise ValueError("Expected a nonempty JSON array of held-out seeds")
        held.update(seeds)
    source = dict(files=list(map(file_stamp, shards + plans)), held=sorted(held),
                  dense_dim=model.config.dense_dim, eot=auto.eot_mask_settings(model.config))
    index = args.data_index
    if index and index.is_file():
        data = torch.load(index, map_location="cpu", weights_only=True)
        if data.get("source") != source:
            raise ValueError("Shards, plans, holdout or preprocessing changed; use a fresh data index")
        train, val, holdout = ([auto.OfflineGame(shards[i], offset, seed, None) for i, offset, seed in rows]
                               for rows in data["splits"])
        if fit:
            model.dense_mean.copy_(data["mean"])
            model.dense_std.copy_(data["std"])
        return train, val, holdout, source

    train, val, holdout = [], [], []

    def training_games():
        seen = set()
        for path in shards:
            for offset, game in auto.indexed_games(path):
                if game["Winner"] not in (0, 1, 2):
                    continue
                seed = game["Seed"]
                key = seed, game["Seat"], game.get("GroupId", 0)
                if key in seen:
                    raise ValueError(f"Duplicate training game {key}")
                seen.add(key)
                split = holdout if seed in held else train if seed % 10 else val
                split.append(auto.OfflineGame(path, offset, seed, None))
                if split is train:
                    yield game
        if not train:
            raise ValueError("No training games after holdout")

    if index and fit and hasattr(auto, "indexed_games"):
        # 集成训练器提供逐局物理偏移，可在单次解压中同时完成索引和统计。
        auto.set_dense_stats(model, training_games())
    else:
        train, val = auto.index_offline_games([(path, None) for path in args.offline_dirs])
        if held:
            holdout = [entry for group in (train, val) for entry in group if entry.seed in held]
            train = [entry for entry in train if entry.seed not in held]
            val = [entry for entry in val if entry.seed not in held]
        if train and fit:
            auto.set_dense_stats(model, (auto.load_indexed_games([entry])[0] for entry in train))

    if held != {entry.seed for entry in holdout}:
        raise ValueError("Held-out seeds missing from training shards")
    if not val or (not train and not args.evaluate):
        raise ValueError("Need validation and training games after holdout")
    if index and fit:
        numbers = {path: i for i, path in enumerate(shards)}
        splits = [[(numbers[e.path], e.offset, e.seed) for e in group] for group in (train, val, holdout)]
        index.parent.mkdir(parents=True, exist_ok=True)
        tmp = index.with_suffix(index.suffix + ".tmp")
        torch.save(dict(source=source, splits=splits, mean=model.dense_mean.cpu(), std=model.dense_std.cpu()), tmp)
        tmp.replace(index)
    return train, val, holdout, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--data-index", type=Path, required=True)
    parser.add_argument("--holdout-seeds", type=Path)
    parser.set_defaults(evaluate=None)
    config = auto.AutoConfig(history_mode="none", mask_eot_dead_features=True, eot_mask_version=3)
    stats = SimpleNamespace(config=config, dense_mean=torch.zeros(config.dense_dim), dense_std=torch.ones(config.dense_dim))
    train, val, holdout, _ = prepare_data(parser.parse_args(), stats)
    print(json.dumps(dict(train_games=len(train), val_games=len(val), holdout_games=len(holdout))))
