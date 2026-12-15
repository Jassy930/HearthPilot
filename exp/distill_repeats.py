"""同训练种子配对，所有模型一次遍历相同的普通验证局。区间只计验证种子的波动。"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

import decision_probe
from decision_probe_causality import check_cursors
from decision_probe_modules import same_features
from deck_pool import read_holdout
from distill_curve import read_run
from distill_data import data_files, file_stamp
from distill_probe import DistillProbe
from eval_opponent import paired_gain
import v4_table


def paired(training, seeds, values, *, linearized=False):
    """按训练种子、参照/候选、同一观测行排列。验证簇在跨训练平均后只计一次。"""
    values = np.asarray(values, dtype=np.float64)
    if len(set(training)) != len(training) or len(training) < 2:
        raise ValueError("Expected multiple distinct training seeds")
    if values.shape != (len(training), 2, len(seeds)) or not len(seeds) or not np.isfinite(values).all():
        raise ValueError("Expected finite aligned validation rows")
    diff = values[:, 1] - values[:, 0]
    ids, group = np.unique(seeds, return_inverse=True)
    row = diff.mean(axis=0)
    delta = paired_gain(row, group)
    result = dict(rows=len(seeds), validation_seeds=len(ids), delta=delta["mean"], validation_ci95=delta["ci95"],
                  training_sd=float(diff.mean(axis=1).std(ddof=1)),
                  by_training_seed={str(seed): dict(base=float(a.mean()), candidate=float(b.mean()),
                                                     **paired_gain(b - a, group))
                                    for seed, (a, b) in zip(training, values, strict=True)})
    if not linearized:
        per_seed = np.bincount(group, weights=row) / np.bincount(group)
        result["equal_seed"] = paired_gain(per_seed, np.arange(len(ids)))
    return result


def auc_rows(outcome, scores):
    """AUC 加逐行影响函数，均值仍是 AUC；同分算半，正负样本分别按本类数量归一。"""
    won = outcome == 1
    placement = np.empty(len(won))
    for take in (won, ~won):
        other = np.sort(scores[~take])
        left = np.searchsorted(other, scores[take], side="left")
        right = np.searchsorted(other, scores[take], side="right")
        placement[take] = (left + right) / (2 * len(other))
    placement[~won] = 1 - placement[~won]
    auc = placement[won].mean()
    return auc + (placement - auc) * len(won) / np.where(won, won.sum(), (~won).sum())


def check_fp32(table, training, checks):
    """按 v4_table 的 8 位小数核对。旧表的差值有时使用第三个参照。"""
    result = {}
    for seed, path, base, candidate in checks:
        seed = str(int(seed))
        if int(seed) not in training or seed in result or base == candidate:
            raise ValueError("Expected one FP32 table per known training seed and distinct model names")
        with Path(path).open(encoding="utf-8-sig") as stream:
            rows = [r for r in csv.DictReader(stream) if r["split"] == "validation"
                    and r["model"] in (base, candidate) and r.get("seed", seed) == seed]
        if len(rows) != 2 or {r["model"] for r in rows} != {base, candidate}:
            raise ValueError(f"{seed}: expected one validation row per FP32 model")
        names = dict(zip(training[int(seed)], (base, candidate), strict=True))
        result[seed] = {}
        for key, name in names.items():
            row = next(r for r in rows if r["model"] == name)
            actual = table[key]
            ref = names.get(actual["reference"], actual["reference"])
            direct = ref == row["reference"]
            for field, value in actual.items():
                if field in ("model", "reference", "split"):
                    continue
                if not direct and field.endswith(("delta", "ci95_low", "ci95_high")):
                    continue
                raw = row.get(field)
                if raw is None or (raw == "") != (value is None) or (raw and not math.isclose(
                        float(raw), value, rel_tol=0, abs_tol=5.001e-9)):
                    raise ValueError(f"{seed} {name}: FP32 {field} differs ({raw} vs {value})")
            result[seed][name] = dict(table_reference=row["reference"], paired_checked=direct)
    return result


class RepeatProbe(DistillProbe):
    def __init__(self, models, pool, training, device, checks=()):
        decision_probe.prepare_public_models(models, device)
        refs = [(base, "collector") for base, _ in training.values()]
        refs.extend((candidate, base) for base, candidate in training.values())
        super().__init__(models, pool, mask_hand_age=True, device=device, references=refs)
        self.training = training
        self.checks = checks

    def add(self, game):
        check_cursors(game)
        super().add(game)
        self.values["seed"].append(torch.full_like(self.values["kind"][-1], game["Seed"]))

    def report(self):
        if not self.rows["seed"]:
            raise ValueError("No visited multi-action policy targets")

        def gather(data, key):
            return torch.cat(data[key]).numpy()

        def compare(data, metric, keep, transform, *, auc=False):
            values = [[transform(gather(data, (name, metric))[keep]) for name in pair]
                      for pair in self.training.values()]
            return paired(self.training, gather(data, "seed")[keep], values, linearized=auc)

        report = dict(games=self.games, validation_seeds=len(self.seeds))
        for key in v4_table.POLICY:
            report[key] = compare(self.rows, key, slice(None), lambda x: x)
        complex_rows = gather(self.rows, "actions") >= 8
        if complex_rows.any():
            report["actions_8_plus"] = compare(self.rows, "kl", complex_rows, lambda x: x)
        kind = gather(self.values, "kind")
        outcome = gather(self.values, "outcome")
        for code, phase in enumerate(("decision", "eot", "opening")):
            take = kind == code
            decisive = take & (outcome != .5)
            result = report[phase] = dict(rows=int(take.sum()), decisive=int(decisive.sum()), auc=None)
            if take.any():
                result["brier"] = compare(self.values, "logit", take, lambda x: np.square(
                    torch.from_numpy(x).double().sigmoid().numpy() - outcome[take]))
            if len(np.unique(outcome[decisive])) == 2:
                result["auc"] = compare(self.values, "logit", decisive,
                                        lambda x: auc_rows(outcome[decisive], x), auc=True)
        if self.checks:
            table = {r["model"]: r for r in v4_table.rows({"validation": super().report()})}
            report["fp32_checked"] = check_fp32(table, self.training, self.checks)
        return report


def matched_runs(args):
    files = data_files(args.offline_dirs)[1]
    held = sorted(read_holdout(args.holdout_seeds))
    collector = file_stamp(args.collector)
    training, recipes = {}, {}
    args.model = [f"collector={args.collector}"]
    budget = None
    for base, candidate in args.pair:
        if base.resolve() == candidate.resolve():
            raise ValueError("Expected distinct base and candidate")
        names = []
        for side, folder in (("base", base), ("candidate", candidate)):
            try:
                settings, history = read_run(folder, final_key="from_v3")
            except (KeyError, TypeError) as error:
                raise ValueError(f"{folder.name}: expected a train_distill checkpoint with training seed") from error
            source, last = settings["source"], history[-1]
            if (source["files"] != files or source["held"] != held or settings["collector"] != collector
                    or not source.get("mask_hand_age") or source["eot"] != (True, 3)
                    or (held and not settings.get("defer_holdout"))):
                raise ValueError("Expected the same masked data, deferred holdout and collector")
            actual = {k: last[k] for k in ("train_games", "val_games", "holdout_games", "step", "search_policy_steps")}
            actual.update({k: settings[k] for k in ("epochs", "batch_games", "bf16", "device", "lr")})
            if budget is None:
                budget = actual
            if budget != actual or actual["holdout_games"] != 2 * len(held):
                raise ValueError("Different training budget or split")
            recipe = dict(settings)
            seed = recipe.pop("seed")
            if recipe.pop("card_seed", seed) != seed or recipes.setdefault(side, recipe) != recipe:
                raise ValueError(f"Different {side} training recipe across seeds")
            if side == "base":
                base_seed = seed
            if seed != base_seed or seed in training:
                raise ValueError("Mismatched or duplicate training seed")
            names.append(f"{side}-{seed}")
            args.model.append(f"{names[-1]}={folder / 'final.pt'}")
        training[base_seed] = names
    base, candidate = recipes["base"], recipes["candidate"]
    changed = sorted(k for k in base.keys() | candidate.keys() if base.get(k) != candidate.get(k))
    if set(changed) & {"source", "initial_weights", "from_v3", "from_collector", "no_dropout",
                       "search_change_weight", "single_win_odds"}:
        raise ValueError(f"Different training inputs, initialization or objective: {changed}")
    return training, budget, changed, base.get("from_v3", False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--data-index", type=Path, required=True)
    parser.add_argument("--holdout-seeds", type=Path, help="与训练相同，只排除，不加载这些局")
    parser.add_argument("--collector", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pair", action="append", type=Path, nargs=2, required=True, metavar=("BASE", "CANDIDATE"),
                        help="同训练种子的两个蒸馏目录，每个含 resume.pt 和 final.pt。每个训练种子传一组")
    parser.add_argument("--fp32", action="append", nargs=4, default=[], metavar=("SEED", "CSV", "BASE", "CANDIDATE"),
                        help="可重复。核对此训练种子的 v4_table 普通验证表及两个模型名")
    args = parser.parse_args(argv)
    if len(args.pair) < 2:
        parser.error("Need multiple paired training seeds")
    args.per_dir, args.defer_holdout = None, bool(args.holdout_seeds)
    training, budget, changed, transferred = matched_runs(args)

    def create(models, decks):
        if transferred:
            first = models[next(iter(training.values()))[0]][0]
            if any(not same_features(first, models[key][0]) for pair in training.values() for key in pair):
                raise ValueError("Different transferred normalization or fixed card vectors")
        return RepeatProbe(models, decks, training, args.device, args.fp32)

    report = decision_probe.run(args, create)
    if report["validation"]["games"] != budget["val_games"]:
        raise ValueError("Validation game count differs from training")
    report.update(training_seeds=list(training), budget=budget, changed_settings=changed, device=args.device)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
