"""D1 × flat 只复用普通验证的四条逐行预测。"""

from collections import Counter
from dataclasses import replace
from functools import partial
import json

import numpy as np
import pytest
import torch

from deck_pool import Deck
from distill_data import data_files, file_stamp
from distill_probe import d1_flat_effect, main
from test_decision_probe_modules import DECKS, game
from test_distill_resume import tiny
from test_train_distill import VOCAB
import train_autostone as auto
from train_distill import initialize_tokens, random_model
from v4_table import rows


ARMS = ("multideck", "d1-both", "d2-flat", "mixed-flat")


def test_difference_before_clustering_keeps_covariance_and_unequal_seed_sizes():
    c, d1, flat = np.array([[4., 1., 3., 5.], [3., 2., 4., 1.], [8., 2., 9., 9.]])
    joint = d1 + flat - c
    data = {}
    for key in ("kl", "type", "source", "target", "branch", "top1", "top3", "top1_gap"):
        for name, y in zip(ARMS, (c, d1, flat, joint), strict=True):
            data[name, key] = y.copy()
    data[ARMS[-1], "kl"][-1] += 4
    actions = np.array([2, 2, 2, 9])
    masks = dict(actions_2=actions == 2, actions_3_7=actions == 3, actions_8_plus=actions >= 8)
    result = d1_flat_effect(data, np.array([0, 0, 0, 1]), ARMS, masks)
    # 行差 [0,0,0,4]，两个簇的中心化和为 -3、3，聚类标准误为 1.5。
    assert result["kl"]["mean"] == 1.
    assert result["kl"]["ci95"] == pytest.approx([-1.94, 3.94])
    assert result["top1_gap"] == dict(mean=0., ci95=[0., 0.])
    assert result["actions_3_7"] == dict(rows=0, seeds=0)
    assert result["actions_8_plus"] == dict(rows=1, seeds=1, kl=dict(mean=4., ci95=None))


def test_four_arm_cli_checks_run_identity_and_preserves_old_report(tmp_path, monkeypatch, capsys):
    prior, index, held = (tmp_path / name for name in ("teacher.pt", "data.pt", "held.json"))
    auto.save_checkpoint(prior, tiny(5, 41), VOCAB)
    held.write_text("[30]")
    monkeypatch.setattr("deck_pool.decode_deck", lambda code: Deck(2, "MAGE", Counter(code), Counter(), Counter()))
    plan = dict(First=10, Decks=[dict(Label=k, Code=c) for k, c in zip(DECKS, ("c", "bb"))],
                Pairs=[[0, 1]] * 21)
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    splits = [[], [], []]
    with (tmp_path / "rollout-0.jsonl").open("wb") as stream:
        for seed in range(10, 31):
            for seat in (1, 2):
                part = 2 if seed == 30 else int(seed % 10 == 0)
                splits[part].append((0, stream.tell(), seed))
                record = dict(game(), Seat=seat, Seed=seed, GroupId=0)
                stream.write((json.dumps(record) if part == 1 else "not validation").encode() + b"\n")
    source = dict(files=data_files([tmp_path])[1], held=[30], mask_hand_age=True, eot=(True, 3), dense_dim=128)
    torch.save(dict(source=source, splits=splits, mean=torch.zeros(128), std=torch.ones(128)), index)
    args = ["--offline-dirs", str(tmp_path), "--collector", str(prior), "--data-index", str(index),
            "--all", "--holdout-seeds", str(held), "--defer-holdout"]
    monkeypatch.setattr(auto, "AutoConfig", partial(auto.AutoConfig, sem_dim=8, emb_dim=8, d_model=16,
                        n_heads=2, ffn_dim=32, state_layers=1, policy_hidden=16, value_hidden=16))
    variants = ((False, "v3"), (True, "v3"), (False, "flat"), (True, "flat"))
    initial = {}
    for name, (d1, head) in zip(ARMS, variants, strict=True):
        student = random_model(5, 42, True, public_history="public_counts", action_head=head)
        if d1:
            initialize_tokens(student, "both")
        student.config = replace(student.config, mask_hand_age=True)
        if not initial:
            rng = torch.get_rng_state()
        assert torch.equal(rng, torch.get_rng_state())
        scales = {"zone_attr_proj.weight": 4, "slot_emb.weight": .25} if d1 else {}
        for key, weight in student.state_dict().items():
            assert torch.equal(weight, initial.setdefault(key, weight) * scales.get(key, 1)), key
        folder = tmp_path / name
        common = dict(seed=42, lr=3e-4, student="multideck", defer_holdout=True, **student.config.variants())
        settings = dict(**common, batch_games=4, epochs=1, bf16=False, device="cpu",
                        collector=file_stamp(prior), source=source)
        history = [dict(train_games=36, step=0),
                   dict(train_games=36, val_games=4, holdout_games=2, step=9, search_policy_steps=72)]
        auto.save_checkpoint(folder / "resume.pt", student, VOCAB, settings=settings, history=history)
        auto.save_checkpoint(folder / "final.pt", student, VOCAB, step=9, epoch=1, **common)
        args.extend(["--model", f"{name}={folder / 'final.pt'}"])
    main(args)
    old = json.loads(capsys.readouterr().out)
    (tmp_path / "population.json").write_text(json.dumps({d["Label"]: d["Code"] for d in plan["Decks"]}))
    scale = ["--mask-hand-age"]
    for name in ARMS:
        scale.extend(["--trained-on", name, str(index), "9"])
    snapshot = tmp_path / "step-9.pt"
    snapshot.write_bytes((folder / "resume.pt").read_bytes())
    main([*args[:-1], f"{name}={snapshot}", *scale])
    audited = json.loads(capsys.readouterr().out)
    assert list(rows(audited)) == list(rows(old))
    budgets = audited["validation"].pop("training_budgets")
    assert audited == old and all(budgets[n]["search_policy_steps"] == 72 for n in ARMS)
    with pytest.raises(ValueError, match="live recovery"):
        main([*args[:-1], f"{name}={folder / 'resume.pt'}", *scale])
    flags = ["--d1-flat", *ARMS]
    main(args + flags)
    report = json.loads(capsys.readouterr().out)
    assert list(rows(report)) == list(rows(old))
    interaction = report["validation"].pop("d1_flat")
    assert report == old and set(report) == {"validation"}
    assert (interaction["training_seed"], interaction["seeds"], interaction["rows"]) == (42, 2, 8)
    assert (interaction["step"], interaction["search_policy_steps"]) == (9, 72)
    for key in ("kl", "top1", "top3", "type", "source", "target", "branch", "top1_gap"):
        if key == "top1_gap" and key not in old["validation"]["models"][ARMS[0]]:
            continue
        c, d1, flat, both = (old["validation"]["models"][name][key] for name in ARMS)
        assert interaction[key]["mean"] == pytest.approx((both - d1) - (flat - c))
    with pytest.raises(ValueError, match="deferred"):
        main([arg for arg in args if arg != "--defer-holdout"] + flags)
    with pytest.raises(ValueError, match="order"):
        main(args + ["--d1-flat", ARMS[0], ARMS[2], ARMS[1], ARMS[3]])

    # 四组使用相同的错误统计也要拒绝。
    torch.save(dict(source=source, splits=splits, mean=torch.ones(128), std=torch.ones(128)), index)
    with pytest.raises(ValueError, match="training statistics"):
        main(args + flags)
    with pytest.raises(ValueError, match="training statistics"):
        main(args + scale)
    torch.save(dict(source=source, splits=splits, mean=torch.zeros(128), std=torch.ones(128)), index)
    # 联合组的断点与末步彼此匹配，仍须与其余三组核对。
    for change, count, error in ((dict(seed=43), 72, "seed"), (dict(from_v3=True), 72, "initialization"),
                                 ({}, 71, "budget")):
        altered = [history[0], dict(history[-1], search_policy_steps=count)]
        auto.save_checkpoint(folder / "resume.pt", student, VOCAB, settings=settings | change, history=altered)
        auto.save_checkpoint(folder / "final.pt", student, VOCAB, step=9, epoch=1, **(common | change))
        with pytest.raises(ValueError, match=error):
            main(args + flags)
        with pytest.raises(ValueError, match="target count" if error == "budget" else error):
            main(args + scale)
    student.sem_emb[1].zero_()
    auto.save_checkpoint(folder / "resume.pt", student, VOCAB, settings=settings, history=history)
    auto.save_checkpoint(folder / "final.pt", student, VOCAB, step=9, epoch=1, **common)
    with pytest.raises(ValueError, match="fixed features"):
        main(args + flags)
