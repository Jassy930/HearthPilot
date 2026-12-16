"""只用合成验证局，复核跨训练种子的聚类和原 FP32 表。"""

from collections import Counter
import csv
import json

import numpy as np
import pytest
import torch

from deck_pool import Deck
from distill_data import data_files, file_stamp
from distill_probe import DistillProbe
from distill_repeats import auc_rows, check_fp32, main, paired
from eval_opponent import paired_gain
from test_decision_probe_modules import DECKS, game
from test_distill_resume import tiny
from test_train_distill import VOCAB
import train_autostone as auto
from transfer_v4 import initialize
import v4_table


def test_common_validation_clusters_are_not_replicated_by_training_seeds():
    one = np.array([[0., 0., 0.], [1., 1., -1.]])
    result = paired([42, 43, 44], [10, 10, 20], [one] * 3)
    assert result["delta"] == pytest.approx(1 / 3)
    assert result["validation_seeds"] == 2 and result["training_sd"] == pytest.approx(0.)
    assert result["equal_seed"]["mean"] == 0
    assert result["validation_ci95"] == pytest.approx(paired_gain(one[1], [0, 0, 1])["ci95"])
    assert result["by_training_seed"]["43"]["ci95"] == result["validation_ci95"]
    mixed = paired([42, 43], [10, 10, 20], [one, one[::-1]])
    assert mixed["training_sd"] > 0 and mixed["validation_ci95"] == [0., 0.]
    with pytest.raises(ValueError, match="distinct"):
        paired([42, 42], [10, 10, 20], [one, one])


def test_auc_uses_each_models_ranks_and_half_ties_before_averaging():
    y = np.array([0., 0., 1., 0., 1.])
    logits = np.array([[0., 1., 1., 0., 2.], [0., 1., -10., 0., -10.]])
    control = auc_rows(y, np.zeros(len(y)))
    values = [[control, auc_rows(y, x)] for x in logits]
    result = paired([42, 43], [10, 10, 20, 20, 20], values, linearized=True)
    expected = np.mean([auto.binary_auc(y, x) for x in logits])
    assert result["delta"] == pytest.approx(expected - .5)
    assert result["delta"] != auto.binary_auc(y, logits.mean(0)) - .5
    assert "equal_seed" not in result


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


@pytest.mark.parametrize("metric", ["kl", "eot_auc", "ci95_high", "delta", "rows"])
def test_csv_never_borrows_another_references_difference(tmp_path, metric):
    path = tmp_path / "fp32.csv"
    table = {m: dict(model=m, split="validation", reference=ref, rows=88, kl=.040123456,
                     eot_auc=.7, ci95_high=.001, delta=.000123456)
             for m, ref in (("a", "collector"), ("b", "a"))}
    checks = [("42", path, "base", "candidate")]
    rows = [dict(table["a"], model="base"), dict(table["b"], model="candidate", reference="base")]
    rows[1][metric] += 1
    write_table(path, rows)
    with pytest.raises(ValueError, match=metric):
        check_fp32(table, {42: ("a", "b")}, checks)
    if metric in ("ci95_high", "delta"):
        rows[1]["reference"] = "third"
        write_table(path, rows)
        status = check_fp32(table, {42: ("a", "b")}, checks)
        assert not status["42"]["candidate"]["paired_checked"]


def test_indexed_cli_matches_each_independent_fp32_probe_and_excludes_held(tmp_path, monkeypatch, capsys):
    root, held, index, prior = (tmp_path / p for p in ("data", "held.json", "index.pt", "prior.pt"))
    root.mkdir()
    held.write_text("[30]")

    def decode(code):
        return Deck(2, "MAGE", Counter(code), Counter(), Counter())

    monkeypatch.setattr("deck_pool.decode_deck", decode)
    codes = dict(zip(DECKS, ("c", "bb"), strict=True))
    pool = {k: decode(c) for k, c in codes.items()}
    plan = dict(First=10, Decks=[dict(Label=k, Code=c) for k, c in codes.items()], Pairs=[[0, 1]] * 21)
    (root / "plan.json").write_text(json.dumps(plan))
    games, splits = [], [[], [], []]
    with (root / "rollout-0.jsonl").open("wb") as stream:
        for s in range(10, 31):
            for seat in (1, 2):
                split = 2 if s == 30 else int(s % 10 == 0)
                splits[split].append((0, stream.tell(), s))
                line = "not validation"
                if split == 1:
                    games.append(dict(game(), Seat=seat, Seed=s, Winner=seat if s == 10 else 0, GroupId=0))
                    line = json.dumps(games[-1])
                stream.write(line.encode() + b"\n")
    source = dict(files=data_files([root])[1], held=[30], mask_hand_age=True, eot=(True, 3), dense_dim=128)
    torch.save(dict(source=source, splits=splits), index)
    teacher = tiny(5, 41).eval()
    auto.save_checkpoint(prior, teacher, VOCAB)
    args = ["--offline-dirs", root, "--collector", prior, "--data-index", index, "--holdout-seeds", held]
    dirs, tables = {}, {}
    for seed in (42, 43, 44):
        models = {"collector": (teacher, VOCAB, {})}
        dirs[seed] = [tmp_path / f"{name}-{seed}" for name in ("base", "recent")]
        for multi, folder in zip((False, True), dirs[seed]):
            variants = dict(action_head="query", public_history="recent") if multi else {}
            model = initialize(prior, VOCAB, seed, multi, **variants).eval()
            name = "recent" if multi else "base"
            models[name] = model, VOCAB, DECKS if multi else {}
            common = dict(seed=seed, lr=3e-6, from_v3=True, defer_holdout=True,
                          student="multideck" if multi else "base", **variants)
            settings = dict(**common, batch_games=4, epochs=1, bf16=False, device="cpu",
                            collector=file_stamp(prior), initial_weights=file_stamp(prior), source=source)
            history = [dict(train_games=36, step=0), dict(train_games=36, val_games=4, holdout_games=2,
                                                         step=9, search_policy_steps=72)]
            auto.save_checkpoint(folder / "resume.pt", model, VOCAB, settings=settings, history=history)
            auto.save_checkpoint(folder / "final.pt", model, VOCAB, epoch=1, step=9, **common)
        probe = DistillProbe(models, pool, mask_hand_age=True, references=[("base", "collector")])
        for g in games:
            probe.add(g)
        csv_path = tmp_path / f"{seed}.csv"
        tables[seed] = list(v4_table.rows(dict(validation=probe.report())))
        write_table(csv_path, tables[seed])
        args.extend(["--pair", *dirs[seed], "--fp32", seed, csv_path, "base", "recent"])

    main(list(map(str, args)))
    result = json.loads(capsys.readouterr().out)
    assert "holdout" not in result and result["training_seeds"] == [42, 43, 44]
    data = result["validation"]
    assert data["games"] == 4 and data["validation_seeds"] == 2 and data["kl"]["rows"] == 8
    assert data["eot"]["decisive"] == 2 and data["eot"]["brier"]["rows"] == 4
    assert data["opening"]["auc"]["validation_ci95"] is None
    assert all(data["fp32_checked"][str(s)]["recent"]["paired_checked"] for s in dirs)
    for seed, (_, base, candidate) in tables.items():
        for key in v4_table.POLICY:
            one = data[key]["by_training_seed"][str(seed)]
            assert one["mean"] == pytest.approx(candidate[key] - base[key])
        assert data["kl"]["by_training_seed"][str(seed)]["ci95"] == pytest.approx(
            [candidate["ci95_low"], candidate["ci95_high"]])
        for phase in ("decision", "eot", "opening"):
            for key in ("auc", "brier"):
                one = data[phase][key]["by_training_seed"][str(seed)]
                assert one["candidate"] == pytest.approx(candidate[f"{phase}_{key}"])
                assert one["base"] == pytest.approx(base[f"{phase}_{key}"])
    for left, right in ((42, 42), (43, 44)):
        with pytest.raises(ValueError, match="training seed"):
            main(list(map(str, [*args[:8], "--pair", *dirs[42], "--pair", dirs[left][0], dirs[right][1]])))
    with pytest.raises(ValueError, match="holdout"):
        main(list(map(str, args[:6] + args[8:])))
    resume = dirs[44][1] / "resume.pt"
    saved = torch.load(resume, weights_only=True)
    saved["settings"]["branch_lr_scale"] = 10
    torch.save(saved, resume)
    with pytest.raises(ValueError, match="branch_lr_scale"):
        main(list(map(str, args)))
    # 第三次训练内部的断点与末步一致，但与另外两个种子的配方不同。
    final = dirs[44][1] / "final.pt"
    original = torch.load(final, weights_only=True)
    torch.save(dict(original, branch_lr_scale=10), final)
    with pytest.raises(ValueError, match="training recipe"):
        main(list(map(str, args)))
    torch.save(original, final)
    del saved["settings"]["branch_lr_scale"]
    saved["history"][-1]["search_policy_steps"] += 1
    torch.save(saved, resume)
    with pytest.raises(ValueError, match="budget"):
        main(list(map(str, args)))
