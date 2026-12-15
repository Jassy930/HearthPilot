"""两种学生共享的离线分片索引与训练集归一化统计。"""

import argparse
from functools import partial
import json
import mmap
from pathlib import Path
from types import SimpleNamespace

import torch

import train_autostone as auto
from deck_pool import read_holdout


INDEX_CHUNK = 256


def file_stamp(path):
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def _pack_cpu(entries, *, args, vocab, config):
    games = auto.load_indexed_games(entries)
    encoded = (auto.encode_trajectory(g, vocab, args, config=config) for g in games)
    return entries, auto.pack_trajectories(encoded, "cpu", config=config, defer_event_log=True)


def training_batches(entries, args, vocab, config):
    if not args.workers:
        for group in auto.batches(entries, args.batch_games):
            yield auto.trajectory_batch(auto.load_indexed_games(group), vocab, args.device, args, config=config)
        return

    # 独立生成器避免预读进程的种子消耗训练的随机数，断点恢复仍按原批序。
    loader = torch.utils.data.DataLoader(
        entries, batch_size=args.batch_games, num_workers=args.workers, multiprocessing_context="spawn",
        # Unix 套接字路径过长时，子进程传输张量的后台线程可能报错后永久无响应。
        pin_memory=torch.device(args.device).type == "cuda", prefetch_factor=1, timeout=120,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=partial(_pack_cpu, args=args, vocab=vocab, config=config))

    def move(t):
        return t.to(args.device, non_blocking=True) if torch.is_tensor(t) else t

    for expected, (actual, packed) in zip(auto.batches(entries, args.batch_games), loader, strict=True):
        (states, history, indices, cursors), targets = packed
        # 同种子两座次不能靠种子区分。逐批对齐分片和帧偏移，包括不足一批的尾部。
        if actual != expected or len(targets["row_offsets"]) != len(expected) + 1:
            raise ValueError("Prefetched games differ from the requested batch or order")
        for fields in (states, history, targets):
            for key, value in fields.items():
                fields[key] = move(value)
        # CPU 和 CUDA 的 log1p 有舍入差异，与串行路径保持同一计算设备。
        if config.use_deck_context:
            states["event_counts"] = states["event_counts"].log1p()
        yield (states, history, move(indices), move(cursors)), targets


def _index_rows(path, config, held, start=0, limit=None):
    for offset, game in auto.indexed_games(path, start, limit):
        if game["Winner"] not in (0, 1, 2):
            continue
        seed = game["Seed"]
        key = seed, game["Seat"], game.get("GroupId", 0)
        stats = list(auto.dense_moments(game, config)) if seed % 10 and seed not in held else ()
        yield offset, key, stats


def _index_chunks(path):
    """每个并行任务只回传有限局数的逐局统计，压缩片仅预读帧边界。"""
    with path.open("rb") as stream:
        offset = 0
        if path.suffix != ".zst":
            for i, line in enumerate(stream):
                if i % INDEX_CHUNK == 0:
                    yield path, offset, INDEX_CHUNK
                offset += len(line)
            return
        try:
            from compression import zstd
        except ImportError:
            from backports import zstd
        size = path.stat().st_size
        if not size:
            yield path, 0, None
        while offset < size:
            # 每块释放映射，避免大文件已经访问的页面一直留在进程中。
            start = offset
            base = offset - offset % mmap.ALLOCATIONGRANULARITY
            try:
                with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ, offset=base) as data:
                    for _ in range(INDEX_CHUNK):
                        with memoryview(data)[offset - base:] as frame:
                            offset += zstd.get_frame_size(frame)
                        if offset == size:
                            break
            except zstd.ZstdError:
                # 预扫不抢先报错。由原解码器从该块起点顺序检查剩余帧和物理偏移。
                yield path, start, None
                return
            yield path, start, INDEX_CHUNK


def _index_chunk(task, *, config, held):
    path, start, limit = task
    return list(_index_rows(path, config, held, start, limit))


def data_files(directories):
    shards = list(dict.fromkeys(p.resolve() for root in directories for p in auto.offline_rollout_shards(root)))
    if not shards:
        raise ValueError("No training shards found")
    plans = [root / "plan.json" for root in directories if (root / "plan.json").is_file()]
    return shards, list(map(file_stamp, shards + plans))


def write_export_example(out, train, held):
    """从训练索引取原生导出和回包检查用的样例，避免把留出局写进 batch-*.pt。"""
    games, decks, plans = [], {}, {}
    decisions = 0
    for entry in train:
        if entry.seed in held or entry.seed % 10 == 0:
            raise ValueError(f"Non-training export seed {entry.seed}")
        game, = auto.load_indexed_games([entry])
        if game["Seed"] != entry.seed:
            raise ValueError(f"Wrong export offset at {entry.path}:{entry.offset}")
        count = sum(len(step["Actions"]) > 1 for step in game["Steps"])
        if not count:
            continue
        path = entry.path.parent / "plan.json"
        if path not in plans:
            plans[path] = {d["Label"]: d["Code"] for d in json.loads(path.read_text(encoding="utf-8"))["Decks"]}
        for label in (game["Primary"], game["Opponent"]):
            code = plans[path][label]
            if decks.setdefault(label, code) != code:
                raise ValueError(f"Conflicting export deck for {label}")
        for key in ("Steps", "Turn0Samples", "EotSamples"):
            for row in game.get(key) or ():
                row.pop("OppHandIds", None)
                row.pop("OppDeckCounts", None)
        games.append(game)
        decisions += count
        if decisions >= 512 and len(games) >= 4:
            break
    if decisions < 8:
        raise ValueError("Need at least eight multi-action training decisions for export")
    out.mkdir(parents=True)
    plan = dict(Decks=[dict(Label=name, Code=code) for name, code in decks.items()])
    (out / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    with (out / "sample.jsonl").open("w", encoding="utf-8") as stream:
        for game in games:
            print(json.dumps(game, separators=(",", ":")), file=stream)


def prepare_data(args, model, *, keep_stats=False, index_workers=0):
    fit = not keep_stats and not args.evaluate
    pairs = getattr(args, "offline_pairs", None)
    shards, files = data_files([d for d, _ in pairs] if pairs else args.offline_dirs)
    held = read_holdout(args.holdout_seeds)
    source = dict(files=files, held=sorted(held),
                  dense_dim=model.config.dense_dim, eot=auto.eot_mask_settings(model.config))
    if model.config.mask_hand_age:
        source["mask_hand_age"] = True
    if model.config.bound_attacks:
        source["bound_attacks"] = True
    index = args.data_index
    if index and index.is_file():
        data = torch.load(index, map_location="cpu", weights_only=True)
        if data.get("source") != source:
            raise ValueError("Shards, plans, holdout or preprocessing changed; use a fresh data index")
        # 索引只保存分片和偏移，搜索目标必须按本次指定的逐分片采集器恢复。
        priors = auto.offline_shard_priors(pairs) if pairs else dict.fromkeys(shards)
        train, val, holdout = ([auto.OfflineGame(shards[i], offset, seed, priors[shards[i]]) for i, offset, seed in rows]
                               for rows in data["splits"])
        if fit:
            model.dense_mean.copy_(data["mean"])
            model.dense_std.copy_(data["std"])
        return train, val, holdout, source

    train, val, holdout = [], [], []

    def training_moments():
        seen = set()
        if index_workers:
            # 保留分片及逐局归约顺序，避免浮点相加顺序改变模型初值。
            chunks = [chunk for path in shards for chunk in _index_chunks(path)]
            parts = torch.utils.data.DataLoader(
                chunks, batch_size=None, num_workers=index_workers, multiprocessing_context="spawn",
                generator=torch.Generator(), prefetch_factor=1, timeout=120,
                collate_fn=partial(_index_chunk, config=model.config, held=held))
            paths = (path for path, _, _ in chunks)
        else:
            paths = shards
            parts = (_index_rows(path, model.config, held) for path in shards)
        for path, rows in zip(paths, parts, strict=True):
            for offset, key, stats in rows:
                seed = key[0]
                auto.check_unique_game(seen, key)
                split = holdout if seed in held else train if seed % 10 else val
                split.append(auto.OfflineGame(path, offset, seed, None))
                yield from stats
        if not train:
            raise ValueError("No training games after holdout")

    if index and fit:
        # 集成训练器提供逐局物理偏移，可在单次解压中同时完成索引和统计。
        auto.apply_dense_moments(model, training_moments())
    else:
        train, val = auto.index_offline_games(pairs or [(path, None) for path in args.offline_dirs])
        train, val, holdout = auto.split_holdout(train, val, held)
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
    auto.add_hand_age_option(parser)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--data-index", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=0, help="并行解压和统计分片的进程数，0 为串行流式读取")
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--export-example", type=Path, help="在新目录生成仅含训练局的 sample.jsonl 和配套牌表")
    parser.add_argument("--bound-attacks", action="store_true", help="以有界攻击特征计算统计，单独保存索引")
    parser.set_defaults(evaluate=None)
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    config = auto.AutoConfig(history_mode="none", mask_eot_dead_features=True, eot_mask_version=3,
                             mask_hand_age=args.mask_hand_age, bound_attacks=args.bound_attacks)
    stats = SimpleNamespace(config=config, dense_mean=torch.zeros(config.dense_dim), dense_std=torch.ones(config.dense_dim))
    train, val, holdout, source = prepare_data(args, stats, index_workers=args.workers)
    if args.export_example:
        write_export_example(args.export_example, train, set(source["held"]))
    print(json.dumps(dict(train_games=len(train), val_games=len(val), holdout_games=len(holdout))))
