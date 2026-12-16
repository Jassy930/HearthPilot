"""复用公开输入和推迟留出计分均不应改变训练目标与权重。"""

from dataclasses import replace
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import train_autostone as auto
import train_distill as distill
import distill_data
import random_selfplay
from distill_curve import curves, read_run
from distill_data import prepare_data, write_export_example
from test_distill_resume import tiny
from test_train_distill import VOCAB
from test_train_hand_age import sample, write_games
from test_v4 import DECKS


@pytest.mark.parametrize("case", [
    "base", "deck", "public", "legacy_counts", "hand_age", "eot", "private", "mixed"])
@torch.no_grad()
def test_single_collector_reuses_only_equivalent_public_inputs(case):
    args = SimpleNamespace(device="cpu", bf16=False, decks=DECKS, in_turn_vf_weight=.25, turn0_weight=1.5,
                           gumbel_cvisit=10., gumbel_cscale=.5, q_norm="none", q_norm_eps=.01)
    games = [sample(1.), sample(.25)]
    for g in games:
        g["EventsSeat1"][0]["EventType"] = 12
    games[1]["Steps"].pop()
    student = tiny(5, 42, case != "base", mask_hand_age=case != "hand_age", token_init="both",
                   public_history="counts" if case == "base" else "public_counts").config
    prior = tiny(5, 43, case in ("legacy_counts", "public"), mask_hand_age=True,
                 public_history="recent" if case == "public" else "counts").eval()
    if case == "eot":
        prior.config = replace(prior.config, eot_mask_version=2)
    inputs, targets = auto.trajectory_batch(games, VOCAB, "cpu", args, config=student, privileged=case == "private")
    models = {0: prior, 1: tiny(5, 44, mask_hand_age=True).eval()}
    keys = [0, int(case == "mixed")]
    parts = [[g] for g in games] if case == "mixed" else [games]
    outputs = []
    for i, part in enumerate(parts):
        raw, _ = auto.trajectory_batch(part, VOCAB, "cpu", args, config=models[i].config)
        outputs.append(models[i].forward_game_trajectory(*raw))
    expected = {k: torch.cat([out[k] for out in outputs]) for k in ("value_logit", "policy_logits")}
    with patch.object(auto, "trajectory_batch", wraps=auto.trajectory_batch) as pack:
        actual = auto.collector_rollout_outputs(games, keys, models, inputs, targets, VOCAB, args, student)
    assert pack.call_count == (0 if case in ("base", "deck", "public") else len(parts))
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def target(out):
        return auto.search_policy_target(out, inputs[0], targets, targets["has_search_q"], args)

    torch.testing.assert_close(target(actual), target(expected), rtol=0, atol=0)


@pytest.fixture
def held(tmp_path):
    held = tmp_path / "held.json"
    held.write_text("[2, 20]")
    with (tmp_path / "rollout-0.jsonl").open("w") as stream:
        for seed in (1, 2, 3, 5, 10, 20):
            for seat in (1, 2):
                g = dict(sample(1.), Seed=seed, Seat=seat)
                g["Steps"][0]["State"]["Dense128"][0] = seed
                print(json.dumps(g), file=stream)
    return held


@pytest.mark.parametrize("seed", [1, 10, 2, 20])
@pytest.mark.parametrize("location", ["same", "shard", "directory"])
@pytest.mark.parametrize("mode", ["fit", "keep", "evaluate"])
def test_duplicate_games_rejected_before_split(tmp_path, held, seed, location, mode):
    dirs = [tmp_path]
    if location == "directory":
        dirs.append(tmp_path / "other")
        dirs[-1].mkdir()
    path = dirs[-1] / ("sibling-1.jsonl" if location == "shard" else "rollout-0.jsonl")
    with path.open("a") as stream:
        print(json.dumps(dict(sample(.5), Seed=seed, Seat=2, GroupId=0, Winner=0)), file=stream)
    index = tmp_path / "data.pt"
    stats = SimpleNamespace(config=auto.AutoConfig(), dense_mean=torch.zeros(128), dense_std=torch.ones(128))
    for target in (index, None):
        args = SimpleNamespace(offline_dirs=dirs, data_index=target, holdout_seeds=held, evaluate=mode == "evaluate")
        with pytest.raises(ValueError, match=rf"Duplicate training game \({seed}, 2, 0\)"):
            prepare_data(args, stats, keep_stats=mode == "keep")
        assert not index.exists()


def test_no_index_preserves_groups_priors_and_statistics(tmp_path, held):
    with (tmp_path / "sibling-1.jsonl").open("w") as stream:
        for group, winner in ((0, -1), (1, 1)):
            print(json.dumps(dict(sample(.5), Seed=1, Seat=2, GroupId=group, Winner=winner)), file=stream)
    prior = tmp_path / "collector.pt"
    index = tmp_path / "data.pt"
    args = SimpleNamespace(offline_dirs=[tmp_path], data_index=index, holdout_seeds=held, evaluate=None,
                           offline_pairs=[(tmp_path, prior)] * 2)
    stats = SimpleNamespace(config=auto.AutoConfig(), dense_mean=torch.full((128,), -1.), dense_std=torch.ones(128))
    direct = auto.index_offline_games(args.offline_pairs)
    scanned = prepare_data(args, stats, keep_stats=True)
    assert scanned[:3] == auto.split_holdout(*direct, {2, 20})
    assert list(map(len, scanned[:3])) == [7, 2, 4]
    assert all(e.prior_key == prior.resolve() for split in scanned[:3] for e in split)
    assert stats.dense_mean.eq(-1).all() and not index.exists()
    args.data_index = None
    args.evaluate = True
    assert prepare_data(args, stats) == scanned and stats.dense_mean.eq(-1).all()
    args.evaluate = False
    args.offline_pairs = None
    fitted = prepare_data(args, stats)
    mean, std = stats.dense_mean.clone(), stats.dense_std.clone()
    args.data_index = index
    assert prepare_data(args, stats) == fitted
    assert torch.equal(mean, stats.dense_mean) and torch.equal(std, stats.dense_std)
    args.offline_pairs = [(tmp_path, prior)]
    stats.dense_mean.fill_(-1)
    with patch.object(auto, "indexed_games", side_effect=AssertionError("unexpected scan")):
        assert prepare_data(args, stats, keep_stats=True) == scanned
    assert stats.dense_mean.eq(-1).all()


def test_export_examples_skip_held_validation_and_private_labels(tmp_path, held):
    plan = dict(Decks=[dict(Label=name, Code=name) for name in ("mine", "other", "held")])
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    shard = tmp_path / "rollout-0.jsonl"
    games = list(auto.read_games([shard]))
    for game in games:
        game["Steps"][0].update(OppHandIds=["private"], OppDeckCounts=["private"])
    shard.write_text("".join(json.dumps(g) + "\n" for g in games))
    args = SimpleNamespace(offline_dirs=[tmp_path], data_index=tmp_path / "data.pt", holdout_seeds=held, evaluate=None)
    train, val, blind, source = prepare_data(args, tiny(5, 42))
    out = tmp_path / "examples"
    reserved = set(source["held"])
    with pytest.raises(ValueError, match="eight"):
        write_export_example(out, train[:1], reserved)
    write_export_example(out, train, reserved)
    sample_path = out / "sample.jsonl"
    assert [g["Seed"] for g in auto.read_games([sample_path])] == [1, 1, 3, 3, 5, 5]
    assert "private" not in sample_path.read_text() and "held" not in (out / "plan.json").read_text()
    with pytest.raises(FileExistsError):
        write_export_example(out, train, reserved)
    for entry in (blind[0], val[0]):
        with pytest.raises(ValueError, match="Non-training"):
            write_export_example(out, [entry], reserved)
        with pytest.raises(ValueError, match="offset"):
            write_export_example(out, [train[0]._replace(offset=entry.offset)], reserved)


@pytest.mark.parametrize("mode", ["exit", "distill"])
def test_deferred_games_do_not_reach_training_or_validation(tmp_path, held, mode, capsys):
    ckpt, index = tmp_path / "teacher.pt", tmp_path / "data.pt"
    model = tiny(5, 43, mask_hand_age=True)
    model.dense_mean.fill_(.75)
    auto.save_checkpoint(ckpt, model, VOCAB)
    data = SimpleNamespace(offline_dirs=[tmp_path], data_index=index, holdout_seeds=held, evaluate=None)
    train, val, test, _ = prepare_data(data, model)
    assert [[e.seed for e in part] for part in (train, val, test)] == [[1, 1, 3, 3, 5, 5], [10, 10], [2, 2, 20, 20]]
    assert model.dense_mean[0] == 3.
    common = ["--device", "cpu", "--seed", "42", "--batch-games", "4", "--mask-hand-age",
              "--offline-dirs", str(tmp_path), "--holdout-seeds", str(held), "--data-index", str(index)]
    teacher = ["--collector", str(ckpt)]

    def fit(name, *options):
        if mode == "exit":
            argv = ["exit", "--init", str(ckpt), "--update-epochs", "1", "--no-omniscient-critic"]
        else:
            argv = [*teacher, "--student", "base", "--epochs", "2"]
        with (patch.object(sys, "argv", ["train", *argv, *common, "--out", str(tmp_path / name), *options]),
              patch.object(distill, "random_model", tiny)):
            (auto if mode == "exit" else distill).main()

    fit("control")
    original = auto.load_indexed_games

    def masked(entries):
        assert not any(entry.seed in (2, 20) for entry in entries)
        return original(entries)

    with patch.object(auto, "load_indexed_games", masked):
        if mode == "exit":
            fit("blind", "--defer-holdout")
        else:
            fit("blind", "--defer-holdout", "--max-updates", "1")
            with pytest.raises(ValueError, match="Resume requires"):
                fit("blind", "--resume")
            fit("blind", "--defer-holdout", "--resume", "--save-every", "3")
            result = curves({k: read_run(tmp_path / k) for k in ("control", "blind")})
            assert all("holdout" not in row for p in result["points"] for row in p["models"].values())
    ref, actual = (auto.load_checkpoint(tmp_path / k / "final.pt", "cpu")[0] for k in ("control", "blind"))
    assert actual.dense_mean[0] == (.75 if mode == "exit" else 3.)
    torch.testing.assert_close(ref.state_dict(), actual.state_dict(), rtol=0, atol=0)
    log = "exit-log.jsonl" if mode == "exit" else "metrics.jsonl"
    for row in (tmp_path / "blind" / log).read_text().splitlines():
        metrics = json.loads(row)
        assert metrics["defer_holdout"] and metrics["holdout_games"] == 4
        assert {k for k in metrics if k.startswith("holdout_")} == {"holdout_games"}
    capsys.readouterr()
    with patch.object(sys, "argv", ["test", *teacher, *common, "--evaluate", str(tmp_path / "blind/final.pt")]):
        distill.main()
    expected = json.loads((tmp_path / "control" / log).read_text().splitlines()[-1])
    assert json.loads(capsys.readouterr().out)["holdout_policy_kl"] == expected["holdout_policy_kl"]


def test_resume_repairs_last_metrics_without_repeating_update(tmp_path):
    out, ckpt = tmp_path / "fit", tmp_path / "teacher.pt"
    metrics = out / "metrics.jsonl"
    data = write_games(tmp_path / "games", 0.).parent
    auto.save_checkpoint(ckpt, tiny(5, 43), VOCAB)
    argv = ["train", "--student", "base", "--collector", str(ckpt), "--offline-dirs", str(data), "--out", str(out)]
    original = Path.replace

    def interrupt(path, target):
        if target == metrics and metrics.exists():
            raise InterruptedError
        return original(path, target)

    with patch.object(distill, "random_model", tiny):
        with patch.object(sys, "argv", argv), patch.object(Path, "replace", interrupt), pytest.raises(InterruptedError):
            distill.main()
        assert not (out / "final.pt").exists()
        history = read_run(out)[1]
        assert len(history) == 2 and len(metrics.read_text().splitlines()) == 1
        with patch.object(sys, "argv", [*argv, "--resume"]), patch.object(distill, "update", side_effect=AssertionError):
            distill.main()
    assert (out / "final.pt").is_file()
    assert list(map(json.loads, metrics.read_text().splitlines())) == history


def test_value_ft_excludes_both_seats_from_updates_and_selection(tmp_path, held):
    init, out = tmp_path / "teacher.pt", tmp_path / "value"
    auto.save_checkpoint(init, tiny(5, 43), VOCAB)
    argv = ["train", "value-ft", "--device", "cpu", "--init", str(init), "--data-dirs", str(tmp_path), "--out", str(out),
            "--epochs", "1", "--freeze-trunk", "--no-omniscient-critic", "--mask-hand-age",
            "--holdout-seeds", str(held)]
    read = auto.load_indexed_games
    seen = []

    def record(entries):
        seen.extend(e.seed for e in entries)
        return read(entries)

    with patch.object(sys, "argv", argv), patch.object(auto, "load_indexed_games", record):
        auto.main()
    assert sorted(seen) == [1, 1, 3, 3, 5, 5, 10, 10, 10, 10]
    row = json.loads((out / "value-ft-log.jsonl").read_text())
    assert [row[k] for k in ("train_games", "val_games", "holdout_games")] == [6, 2, 4]
    assert row["post_val_policy_kl"] == 0
    held.write_text("[10,20]")
    with patch.object(sys, "argv", argv), pytest.raises(ValueError, match="after holdout"):
        auto.main()


@pytest.mark.parametrize("head", ["query", "flat"])
def test_value_ft_loads_multideck_shards_and_freezes_all_policy_parameters(tmp_path, head):
    train = write_games(tmp_path / "train", .1)
    val = write_games(tmp_path / "val", .2)
    init, out = tmp_path / "v4.pt", tmp_path / "fit"
    model = tiny(5, 42, True, public_history="recent", action_head=head, combat_bias=head == "flat")
    auto.save_checkpoint(init, model, VOCAB)
    argv = ["train", "value-ft", "--device", "cpu", "--init", str(init), "--out", str(out),
            "--data-dirs", str(train.parent), "--val-dirs", str(val), "--epochs", "1",
            "--freeze-policy-delta", "--mask-hand-age", "--no-omniscient-critic"]
    with patch.object(sys, "argv", argv), patch("multideck.load_decks", return_value=DECKS) as load:
        auto.main()
    assert set(load.call_args.args[0]) == {train.parent, val.parent}
    fitted, _ = auto.load_checkpoint(out / "final.pt", "cpu")
    assert fitted.config.mask_hand_age and fitted.config.public_history == "recent"
    for key, before in model.named_parameters():
        if key.startswith(("pol_", "delta_")) or key == "combat_bias":
            assert torch.equal(before, fitted.get_parameter(key)), key
    assert not torch.equal(model.value_head[-1].weight, fitted.value_head[-1].weight)


@pytest.fixture
def zstd():
    try:
        from compression import zstd
    except ImportError:
        zstd = pytest.importorskip("backports.zstd")
    return zstd


@pytest.fixture
def compressed_tail(tmp_path, zstd):
    held = tmp_path / "held.json"
    held.write_text("[4, 40]")
    for part, seeds in enumerate(((1, 30, 2), (10, 4, 20, 3, 40))):
        with (tmp_path / f"rollout-{part}.jsonl.zst").open("wb") as out:
            for seed in seeds:
                for seat in (1, 2):
                    g = dict(sample(.7), Seed=seed, Seat=seat, Winner=seat)
                    g["Steps"][0]["State"]["Dense128"][17] = seed + seat / 10
                    out.write(zstd.compress((json.dumps(g) + "\n").encode()))
    args = SimpleNamespace(offline_dirs=[tmp_path], holdout_seeds=held, data_index=tmp_path / "index.pt",
                           evaluate=False, batch_games=4, seed=42, workers=0, validation_workers=0,
                           in_turn_vf_weight=.25, turn0_weight=1.5, gumbel_cvisit=10., gumbel_cscale=.5,
                           q_norm="none", q_norm_eps=.01, decks=dict(DECKS, other=DECKS["mine"]))
    train, val, reserved, _ = prepare_data(args, tiny(5, 17, mask_hand_age=True))
    assert list(map(len, (train, val, reserved))) == [6, 6, 4]
    return args, val


@pytest.mark.parametrize("device,head,history", [
    ("cpu", "v3", "public_counts"), ("cpu", "flat", "counts"), ("cpu", "query", "recent"),
    pytest.param("cuda", "query", "recent", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA BF16")),
])
def test_full_validation_prefetch_preserves_order_tail_targets_and_rng(compressed_tail, device, head, history):
    args, val = compressed_tail
    args.device, args.bf16 = device, device == "cuda"
    model = tiny(5, 7, history != "counts", mask_hand_age=True, action_head=head, public_history=history).to(device)
    collector = tiny(5, 8, mask_hand_age=True).to(device).eval()

    def validate():
        with patch.object(auto, "search_policy_target", wraps=auto.search_policy_target) as target:
            results = auto.validate_own_games(model, collector, val, VOCAB, args, prior_models={None: collector})
        batches = [(call.args[1], call.args[2]["search_q"], call.args[2]["search_visits"])
                   for call in target.call_args_list]
        assert [len(q) for _, q, _ in batches] == [8, 4]
        return results, batches

    expected = validate()
    cpu_rng, python_rng = torch.get_rng_state(), random.getstate()
    if args.bf16:
        cuda_rng = torch.cuda.get_rng_state()
    args.validation_workers = 2
    with patch.object(auto, "load_indexed_games", side_effect=AssertionError("unexpected main-process read")):
        actual = validate()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert args.workers == 0 and torch.equal(cpu_rng, torch.get_rng_state()) and python_rng == random.getstate()
    if args.bf16:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())


def test_prefetch_rejects_missing_tail_or_reordered_seats(compressed_tail):
    args, val = compressed_tail
    args.workers, args.device = 1, "cpu"
    config = tiny(5, 17, mask_hand_age=True).config
    first, tail = [distill_data._pack_cpu(items, args=args, vocab=VOCAB, config=config)
                   for items in auto.batches(val, args.batch_games)]
    swapped = [val[-1], val[-2]]
    assert swapped[0].seed == swapped[1].seed and swapped[0].offset != swapped[1].offset
    for result in ([first], [first, tail, tail], [first, (swapped, tail[1])], [first, (tail[0], first[1])]):
        with patch.object(torch.utils.data, "DataLoader", return_value=result), pytest.raises(ValueError):
            list(distill_data.training_batches(val, args, VOCAB, config))


def test_probe_and_reference_reencoding_keep_raw_games(compressed_tail):
    args, val = compressed_tail
    args.device, args.bf16, args.validation_workers = "cpu", False, 1
    student = tiny(5, 1, True, mask_hand_age=True, public_history="recent")
    prior = tiny(5, 2, mask_hand_age=True).eval()
    legacy = tiny(5, 3, True, mask_hand_age=True).eval()
    with patch.object(distill_data, "training_batches", side_effect=AssertionError("unexpected prefetch")):
        for models, probe in (({None: prior}, True), ({None: legacy}, False), ({None: prior, 1: legacy}, False)):
            metrics = auto.validate_own_games(student, prior, val, VOCAB, args, prior_models=models, probe=probe)
            assert metrics["val_policy_kl"] is not None
        args.value_anchor_weight = .2
        metrics = auto.validate_own_games(student, prior, val, VOCAB, args, prior_models={None: prior})
        assert "val_value_anchor_mse" in metrics


@pytest.mark.parametrize("mode", ["exit", "distill"])
def test_validation_workers_can_change_at_resume(tmp_path, compressed_tail, monkeypatch, mode):
    args, _ = compressed_tail
    path = tmp_path / "prior.pt"
    auto.save_checkpoint(path, tiny(5, 18, mask_hand_age=True), VOCAB)
    monkeypatch.setattr(distill, "random_model", tiny)
    monkeypatch.setattr("multideck.load_decks", lambda *_: args.decks)

    def run(name, *options):
        common = ["--offline-dirs", str(tmp_path), "--data-index", str(args.data_index), "--device", "cpu",
                  "--batch-games", "4", "--holdout-seeds", str(args.holdout_seeds), "--defer-holdout",
                  "--out", str(tmp_path / name), "--mask-hand-age", "--seed", "42", "--save-every", "1"]
        if mode == "exit":
            argv = ["auto", "exit", "--init", str(path), "--no-omniscient-critic", "--update-epochs", "1"]
        else:
            argv = ["distill", "--student", "multideck", "--collector", str(path), "--public-history", "recent",
                    "--action-head", "query", "--epochs", "2"]
        with patch.object(sys, "argv", [*argv, *common, *options]):
            (auto if mode == "exit" else distill).main()

    def compare():
        serial, prefetched = (torch.load(tmp_path / name / "resume.pt", weights_only=True)
                              for name in ("serial", "prefetch"))
        for key in ("state_dict", "optimizer", "rng"):
            torch.testing.assert_close(serial[key], prefetched[key], atol=0, rtol=0)
        stats = torch.load(args.data_index if mode == "distill" else path, weights_only=True)
        for key in ("mean", "std"):
            expected = stats[key] if mode == "distill" else stats["state_dict"]["dense_" + key]
            assert torch.equal(serial["state_dict"]["dense_" + key], expected)

    if mode == "exit":
        run("serial")
        with patch.object(auto, "validate_own_games", wraps=auto.validate_own_games) as validate:
            run("prefetch", "--validation-workers", "1")
            assert validate.call_count == 2
        compare()
        run("prefetch", "--resume")
        assert (tmp_path / "serial/exit-log.jsonl").read_bytes() == (tmp_path / "prefetch/exit-log.jsonl").read_bytes()
    else:
        run("serial", "--max-updates", "1")
        run("prefetch", "--workers", "1", "--validation-workers", "1", "--max-updates", "1")
        compare()
        run("serial", "--resume")
        # 首轮只剩 2 局，下一轮有 4+2 局。中途抽查保留训练迭代器，末验必须已耗尽。
        reading = False
        validate = auto.validate_own_games

        def batches(*args):
            nonlocal reading
            reading = True
            yield from distill_data.training_batches(*args)
            reading = False

        def check_validation(*args, **kwargs):
            assert reading == kwargs["probe"]
            return validate(*args, **kwargs)

        with patch.object(distill, "training_batches", batches), patch.object(auto, "validate_own_games", check_validation):
            run("prefetch", "--resume", "--workers", "1")

        def metrics(name):
            _, rows = read_run(tmp_path / name, final_key="public_history")
            assert [r["step"] for r in rows] == [0, 1, 2, 3, 4]
            return [{k: v for k, v in r.items() if k not in ("seconds", "evaluation_seconds", "validation_workers")}
                    for r in rows]
        assert metrics("serial") == metrics("prefetch")
    compare()


def test_two_epoch_tail_resume_and_audited_snapshots(tmp_path, monkeypatch, capsys):
    from distill_probe import main as probe
    from test_duel_external import deck, plan

    monkeypatch.setattr("deck_pool.decode_deck", deck)
    monkeypatch.setattr(distill, "random_model", tiny)
    folder, prior, index = tmp_path / "data", tmp_path / "prior.pt", tmp_path / "index.pt"
    path = plan(folder, 10, {"other": "c", "mine": "bb"})
    path.write_text(json.dumps(dict(json.loads(path.read_text()), Pairs=[[0, 1]] * 4)))
    with (folder / "rollout-0.jsonl").open("w") as f:
        for seed in range(10, 14):
            for seat in (1, 2):
                g = dict(sample(0.), Seed=seed, Seat=seat, Winner=seat, GroupId=0)
                g["Steps"][0]["State"]["Dense128"][17] = seed
                g["Steps"][1].update(Seat=2, EventCursor=0)  # 第二条零访问，不计策略目标
                print(json.dumps(g), file=f)
    auto.save_checkpoint(prior, tiny(5, 17, mask_hand_age=True), VOCAB)
    common = ["--collector", str(prior), "--offline-dirs", str(folder), "--data-index", str(index), "--mask-hand-age"]

    def fit(out, *flags):
        argv = ["train", *common, "--student", "base", "--out", str(out), "--epochs", "2",
                "--seed", "42", "--batch-games", "4", "--save-every", "1", *flags]
        with patch.object(sys, "argv", argv):
            distill.main()

    single, direct, split = tmp_path / "single", tmp_path / "direct", tmp_path / "split"
    fit(single, "--epochs", "1")
    fit(direct)
    fit(split, "--max-updates", "2")
    half = split / "step-2.pt"
    half.write_bytes((split / "resume.pt").read_bytes())
    with pytest.raises(ValueError, match="training budget"):
        fit(split, "--resume", "--epochs", "1")
    fit(split, "--resume", "--max-updates", "1")
    fit(split, "--resume")
    a, b = (torch.load(root / "resume.pt", weights_only=True) for root in (direct, split))
    for key in ("state_dict", "optimizer", "rng", "train_totals"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert [r.get("search_policy_steps") for r in b["history"]] == [None, 4, 6, 4, 6]
    points = curves(dict(split=read_run(split)))["points"]
    assert [(p["games_seen"], p["window_targets"]) for p in points] == [(0, 0), (4, 4), (6, 2), (10, 4), (12, 2)]
    assert torch.equal(b["state_dict"]["dense_mean"], torch.load(index, weights_only=True)["mean"])

    args = [*common, "--all", "--model", f"single={single / 'final.pt'}", "--trained-on", "single", str(index), "2",
            "--model", f"half={half}", "--trained-on", "half", str(index), "2",
            "--model", f"full={split / 'final.pt'}", "--trained-on", "full", str(index), "4"]
    with pytest.raises(ValueError, match="epoch budget"):
        probe(args)
    with pytest.raises(SystemExit):
        probe([*args, "--two-epochs", "unknown"])
    capsys.readouterr()
    args.extend(["--two-epochs", "half", "--two-epochs", "full"])
    probe(args)
    result = json.loads(capsys.readouterr().out)["validation"]
    assert result["games"] == result["rows"] == 2
    budgets = result["training_budgets"]
    assert budgets["half"]["total_steps"] == budgets["full"]["total_steps"] == 4
    assert budgets["single"]["search_policy_steps"] == budgets["half"]["search_policy_steps"] == 6
    assert budgets["single"]["step_lrs"] != budgets["half"]["step_lrs"]
    assert budgets["full"]["search_policy_steps"] == 12

    # 两轮都少算同样的目标，单看末步无法发现。用同一索引的一轮记录交叉核对。
    for row in b["history"][2::2]:
        row["search_policy_steps"] -= 1
    b["train_totals"] = (5, b["train_totals"][1])
    torch.save(b, split / "resume.pt")
    with pytest.raises(ValueError, match="target count at the same step"):
        probe(args)


@pytest.mark.parametrize("flat", [False, True])
def test_exit_skip_epoch_copies_preserves_tail_recovery_and_evaluation(tmp_path, compressed_tail, flat):
    args, _ = compressed_tail
    prior = tmp_path / "init.pt"
    auto.save_checkpoint(prior, tiny(5, 18, mask_hand_age=True), VOCAB)

    def run(name, *flags):
        argv = ["auto", "exit", "--init", str(prior), "--no-omniscient-critic", "--device", "cpu",
                "--update-epochs", "1", "--batch-games", "4", "--seed", "42", "--offline-dirs", str(tmp_path),
                "--data-index", str(args.data_index), "--holdout-seeds", str(args.holdout_seeds),
                "--defer-holdout", "--out", str(tmp_path / name)]
        if flat:
            argv.extend(["--flat-lr-scale", "10"])
        argv.extend(flags)
        with patch.object(sys, "argv", argv):
            auto.main()

    skip = "--skip-epoch-copies"
    for extra in ([], ["--save-every", "3", "--update-epochs", "2"]):
        with pytest.raises(SystemExit):
            run("invalid", skip, *extra)
    for flags in (["--max-updates", "1"], ["--max-updates", "0", "--save-every", "1"]):
        with pytest.raises(SystemExit):
            run("invalid", *flags)
    run("full", "--save-every", "3")
    full, light = tmp_path / "full", tmp_path / "light"
    # 比较点不必落在周期保存处。原子替换滚动断点后，评估副本仍对应首批。
    run("light", "--save-every", "3", skip, "--max-updates", "1")
    assert {p.name for p in light.glob("*.pt")} == {"resume.pt"}
    assert not (light / "exit-log.jsonl").read_text()
    snapshot = tmp_path / "step-1.pt"
    snapshot.write_bytes((light / "resume.pt").read_bytes())
    run("light", skip, "--resume", "--max-updates", "1")
    assert (light / "final.pt").is_file()
    assert {p.name for p in full.glob("*.pt")} == {"epoch-0001.pt", "best.pt", "final.pt", "resume.pt"}
    with pytest.raises(SystemExit):
        run("full", skip, "--resume")
    with patch.object(auto, "online_update", side_effect=AssertionError("repeated tail batch")):
        run("light", skip, "--resume")
    assert {p.name for p in light.glob("*.pt")} == {"final.pt", "resume.pt"}
    assert (full / "exit-log.jsonl").read_bytes() == (light / "exit-log.jsonl").read_bytes()
    a, b = (torch.load(path / "resume.pt", weights_only=True) for path in (full, light))
    assert len(b["updates"]) == 2 and len(b["ids"]) == 6
    assert "peak_cuda_bytes" not in b
    for path in [*full.glob("*.pt"), light / "final.pt"]:
        saved = torch.load(path, weights_only=True)
        assert saved["epoch"] == 1 and saved["vocab"] == VOCAB
        torch.testing.assert_close(b["state_dict"], saved["state_dict"], rtol=0, atol=0)

    # 原来仅有一个滚动恢复点时，允许在第二批前改为精简落盘。
    update = auto.online_update
    split = tmp_path / "split"

    def interrupt(*args, **kwargs):
        if (split / "resume.pt").exists():
            raise InterruptedError
        return update(*args, **kwargs)

    with patch.object(auto, "online_update", interrupt), pytest.raises(InterruptedError):
        run("split", "--save-every", "1")
    assert {p.name for p in split.glob("*.pt")} == {"resume.pt"}
    stopped = torch.load(split / "resume.pt", weights_only=True)
    first = torch.load(snapshot, weights_only=True)
    assert first["settings"] == stopped["settings"] and first["save_every"] == 3
    for key in ("state_dict", "optimizer", "rng", "updates", "ids"):
        torch.testing.assert_close(first[key], stopped[key], rtol=0, atol=0)
    options = json.loads(stopped["settings"])["options"]
    assert len(stopped["updates"]) == 1 and "skip_epoch_copies" not in options and "max_updates" not in options
    assert options.get("flat_lr_scale") == (10 if flat else None)
    assert ("flat_lr_scale" in options) == flat
    with pytest.raises(ValueError, match="Resume requires"):
        run("split", skip, "--resume", "--flat-lr-scale", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        run("split", skip, "--resume", "--lr", ".001")
    with patch.object(auto, "online_update", wraps=update) as resumed:
        run("split", skip, "--resume")
        assert resumed.call_count == 1 and len(resumed.call_args.args[4]) == 2
    assert {p.name for p in split.glob("*.pt")} == {"final.pt", "resume.pt"}
    assert (split / "exit-log.jsonl").read_bytes() == (full / "exit-log.jsonl").read_bytes()
    c = torch.load(split / "resume.pt", weights_only=True)
    assert a["settings"] == b["settings"] == c["settings"]
    for key in ("state_dict", "optimizer", "rng", "updates", "ids"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        torch.testing.assert_close(a[key], c[key], rtol=0, atol=0)
    for name in ("resume.pt", "final.pt"):
        loaded, _ = auto.load_checkpoint(split / name, "cpu")
        torch.testing.assert_close(loaded.state_dict(), a["state_dict"], rtol=0, atol=0)

    # 在 CPU 夹具中只替换显存读数。先恢复旧格式断点完成尾批，再模拟只重做末验。
    peak = tmp_path / "peak"
    peak.mkdir()
    torch.save(stopped, peak / "resume.pt")
    cost = auto.cuda_cost
    with patch.object(auto, "cuda_cost", lambda device, previous=0: cost("cuda:2", previous)), \
            patch.object(torch.cuda, "max_memory_allocated", return_value=900) as allocated:
        run("peak", skip, "--resume")
        assert torch.load(peak / "resume.pt", weights_only=True)["peak_cuda_bytes"] == 900
        with patch.object(auto, "online_update", side_effect=AssertionError("repeated tail batch")):
            for current in (500, 1200):
                allocated.return_value = current
                run("peak", skip, "--resume")
                assert json.loads((peak / "exit-log.jsonl").read_text())["peak_cuda_bytes"] == max(900, current)
    assert "peak_cuda_bytes" not in torch.load(peak / "final.pt", weights_only=True)


def test_cold_start_checks_raw_states_before_network_masking():
    g = sample(0.)
    for row in g["Steps"]:
        row.pop("OppHandIds")
        row["OppDeckCounts"] = None
    random_selfplay.check_public_game(g)
    for key in ("OppHandIds", "OppDeckCounts"):
        g["Steps"][1][key] = []
        with pytest.raises(ValueError, match="private labels"):
            random_selfplay.check_public_game(g)
        del g["Steps"][1][key]
    for key in ("Turn0Samples", "EotSamples", "Steps"):
        row = g[key][-1]
        row["State"] = dict(row["State"], Dense128=[0.] * 128)
        row["State"]["Dense128"][88] = 1
        with pytest.raises(ValueError, match=key):
            random_selfplay.check_public_game(g)
        row["State"]["Dense128"][88] = 0


def test_cold_start_two_compressed_rounds_and_resume(tmp_path, monkeypatch, zstd, capsys):
    from distill_probe import main as probe
    from test_duel_external import deck

    monkeypatch.setattr("deck_pool.decode_deck", deck)
    monkeypatch.setattr(random_selfplay, "public_vocab", lambda: VOCAB)
    monkeypatch.setattr(random_selfplay, "random_model", tiny)
    monkeypatch.setattr("multideck.load_decks", lambda *_: dict(DECKS, other=DECKS["mine"]))
    info = dict(vocab=VOCAB, use_deck_context=True, mask_hand_age=True, token_init="both",
                action_head="flat", public_history="public_counts", history_mode="public")

    def rollout(command):
        assert {"opp_model=self", "rollout_k=16", "lethal_k=64", "mull_draws=4",
                "plan_reuse=0", "include_privileged=0"} <= set(command)
        g = sample(0.)
        g["Steps"][1].update(Seat=2, EventCursor=0, SearchVisits=[2, 1])
        for step in g["Steps"]:
            del step["OppHandIds"], step["OppDeckCounts"]
        raw.write_text("".join(json.dumps(dict(g, Seed=s, Seat=i, GroupId=0)) + "\n"
                               for s in (first, first + 1) for i in (1, 2)))
        return dict(errors=0)

    def fit(out, *options):
        argv = ["train", "--from-collector", "--student", "multideck", "--collector", str(collector),
                "--offline-dirs", str(folder), "--data-index", str(index), "--batch-games", "1", "--out", str(out)]
        monkeypatch.setattr(sys, "argv", argv + list(map(str, options)))
        distill.main()

    update = distill.update

    def check_prior(model, frozen, *args):
        assert model is not frozen and not frozen.training and not any(p.requires_grad for p in frozen.parameters())
        torch.testing.assert_close(frozen.state_dict(), prior.state_dict(), rtol=0, atol=0)
        return update(model, frozen, *args)

    monkeypatch.setattr(distill, "update", check_prior)
    example = tmp_path / "shape.jsonl"
    for first in (10, 20):
        plan, folder, out = tmp_path / "plan.json", tmp_path / f"round{first}", tmp_path / f"fit{first}"
        plan.write_text(json.dumps(dict(First=first, Pairs=[[0, 1]] * 2,
                                        Decks=[dict(Label=k, Code="abb") for k in ("other", "mine")])))
        raw, collector, index = folder / "rollout-0.jsonl", folder / "collector.pt", folder / "data.pt"
        start = ["--v4-s"] if first == 10 else ["--init", str(previous / "final.pt")]
        argv = ["cold", "--plan", str(plan), "--out", str(folder), "--worker", "Experiment", "--full-search",
                "--native-server", "policy_server", "--multideck-example", str(example), *start]
        with (patch.object(sys, "argv", argv), patch("export_native_policy.export") as export_policy,
              patch("autostone_gpu_server.control_rpc", return_value=info), patch("subprocess.Popen") as server,
              patch.object(auto, "run_worker", side_effect=rollout)):
            server.return_value.__enter__.return_value.stdout.readline.return_value = "READY 1002"
            random_selfplay.main()
        export_policy.assert_called_once_with(collector, example, folder, expect_student="multideck")
        prior, _ = auto.load_checkpoint(collector, "cpu")
        if first == 20:
            torch.testing.assert_close(prior.state_dict(), student.state_dict(), rtol=0, atol=0)
        example = raw.with_suffix(".jsonl.zst")
        example.write_bytes(b"".join(map(zstd.compress, raw.read_bytes().splitlines(keepends=True))))
        raw.rename(folder / "original.jsonl")
        args = SimpleNamespace(offline_dirs=[folder], holdout_seeds=None, data_index=index, evaluate=False)
        stats = tiny(5, 42, mask_hand_age=True)
        prepare_data(args, stats)
        assert stats.dense_mean[17] == 4 and prior.dense_mean[17] == 0
        if first == 20:
            with pytest.raises(ValueError, match="saved with this round"):
                fit(out, "--collector", old_collector)
            with pytest.raises(ValueError, match="fresh data index"):
                fit(out, "--data-index", old_index)
            with pytest.raises(ValueError, match="Resume requires"):
                fit(previous, "--resume")
            fit(out, "--max-updates", 1)
            # 同路径误换采集器时，samefile 仍通过，断点必须独立校验本轮目标来源。
            original = collector.rename(folder / "saved.pt")
            collector.write_bytes(old_collector.read_bytes())
            with pytest.raises(ValueError, match="Resume requires"):
                fit(out, "--resume")
            original.replace(collector)
            fit(out, "--resume")
            full = tmp_path / "continuous"
            fit(full)
            resumed, direct = (torch.load(p / "resume.pt", weights_only=True) for p in (out, full))
            for key in ("state_dict", "optimizer", "rng", "train_totals"):
                torch.testing.assert_close(resumed[key], direct[key], atol=0, rtol=0)
        else:
            fit(out)
        settings, history = read_run(out, final_key="from_collector")
        assert settings["collector"] == distill_data.file_stamp(collector) and history[-1]["step"] == 2
        student, _ = auto.load_checkpoint(out / "final.pt", "cpu")
        assert student.config == prior.config and student.config.mask_hand_age
        assert torch.equal(student.dense_mean, prior.dense_mean) and not student.dense_mean.count_nonzero()
        assert not torch.equal(student.pol_head2.weight, prior.pol_head2.weight)
        previous, old_collector, old_index = out, collector, index

    # 两条路线复用第二轮同一采集器和索引。归一化必须来自上一轮，不能取第二轮训练统计。
    shared = ["--offline-dirs", str(folder), "--data-index", str(index), "--mask-hand-age"]
    exit_run = tmp_path / "exit"
    with patch.object(sys, "argv", ["train", "exit", *shared, "--init", str(collector), "--device", "cpu",
                                    "--no-omniscient-critic", "--update-epochs", "1", "--save-every", "1",
                                    "--seed", "42", "--batch-games", "1", "--out", str(exit_run)]):
        auto.main()
    capsys.readouterr()
    probe([*shared, "--all", "--collector", str(collector),
           "--model", f"self={out / 'final.pt'}", "--trained-on", "self", str(index), "2",
           "--model", f"exit={exit_run / 'final.pt'}", "--trained-on", "exit", str(index), "2"])
    budgets = json.loads(capsys.readouterr().out)["validation"]["training_budgets"]
    assert budgets["self"]["mode"] == "self" and budgets["exit"]["mode"] == "exit"
    assert budgets["self"]["search_policy_steps"] == budgets["exit"]["search_policy_steps"] == 4


def test_parallel_index_chunks_keep_physical_offsets_and_moments(tmp_path, zstd):
    n = distill_data.INDEX_CHUNK
    held = tmp_path / "held.json"
    held.write_text(json.dumps([n + 2, 2 * n + 1]))
    for part, ext in enumerate((".jsonl", ".jsonl.zst")):
        path = tmp_path / f"rollout-{part}{ext}"
        offsets = []
        with path.open("wb") as f:
            for i in range(n * 2 + part):
                if i % n == 0:
                    offsets.append(f.tell())
                seed = 2 * n * part + i + 1
                row = dict(State=dict(Dense128=[seed / 13.] * 128))
                g = dict(Seed=seed, Seat=1, Winner=-1 if i == n else 1, Steps=[row], EotSamples=[row])
                line = b" " if i == n - 1 else json.dumps(g).encode()
                if i != n * 2 + part - 1:
                    line += b"\n"
                f.write(zstd.compress(line) if part else line)
        assert list(distill_data._index_chunks(path)) == [(path, off, n) for off in offsets]

    def build(workers):
        stats = SimpleNamespace(config=auto.AutoConfig(mask_hand_age=True, mask_eot_dead_features=True,
                                                       eot_mask_version=3),
                                dense_mean=torch.zeros(128), dense_std=torch.ones(128))
        args = SimpleNamespace(offline_dirs=[tmp_path], data_index=tmp_path / f"{workers}.pt",
                               holdout_seeds=held, evaluate=None)
        return (prepare_data(args, stats, index_workers=workers), stats.dense_mean, stats.dense_std)

    split, mean, std = build(0)
    parallel, other_mean, other_std = build(2)
    assert parallel == split and torch.equal(mean, other_mean) and torch.equal(std, other_std)
    assert [g.seed for g in split[2]] == [n + 2, 2 * n + 1]
    assert sum(map(len, split[:3])) == 4 * n - 3


def test_zstd_index_reports_original_frame_error_and_offset(tmp_path, zstd):
    path = tmp_path / "rollout-0.jsonl.zst"
    config = auto.AutoConfig()
    args = SimpleNamespace(offline_dirs=[tmp_path], data_index=tmp_path / "index.pt", holdout_seeds=None,
                           evaluate=None)
    model = SimpleNamespace(config=config, dense_mean=torch.zeros(128), dense_std=torch.ones(128))
    n = distill_data.INDEX_CHUNK
    lines = [(json.dumps(dict(Seed=i, Seat=1, Winner=1)) + "\n").encode() for i in range(n + 2)]
    prefix = b"".join(map(zstd.compress, lines[:n]))
    multi = zstd.compress(lines[n] + lines[n + 1])
    bad_line = f"Expected one JSONL record per zstd frame at {len(prefix)}"
    for data, error in (
        (b"", "Empty zstd shard"),
        (multi, "Expected one JSONL record per zstd frame at 0"),
        (prefix + multi, bad_line),
        (prefix + multi + b"x", bad_line),
        (prefix + zstd.compress(lines[n].rstrip()) + zstd.compress(lines[n + 1]), bad_line),
        (prefix + zstd.compress(lines[n])[:-1], f"Truncated zstd frame at {len(prefix)}"),
    ):
        path.write_bytes(data)
        with pytest.raises(ValueError, match=error):
            prepare_data(args, model, index_workers=0)
        with pytest.raises(ValueError, match=error):
            for chunk in distill_data._index_chunks(path):
                distill_data._index_chunk(chunk, config=config, held=set())
        assert not args.data_index.exists()


def test_auxiliary_bc_reads_only_selected_records_in_original_order(tmp_path, zstd):
    games = [dict(sample(.1), Seed=s, Seat=seat) for s in (1, 2, 10, 11, 20, 25) for seat in (1, 2)]
    games[6]["Steps"] = []
    games[7]["Winner"] = -1
    lines = [(json.dumps(g) + "\n").encode() for g in games]
    (tmp_path / "rollout-0.jsonl").write_bytes(b"".join(lines[:3]))
    (tmp_path / "rollout-1.jsonl.zst").write_bytes(b"".join(map(zstd.compress, lines[3:])))
    args = SimpleNamespace(bc_aux_weight=.1, bc_aux_dirs=[tmp_path])
    with patch.object(auto, "load_indexed_games", wraps=auto.load_indexed_games) as read:
        expert = auto.load_online_expert(args, excluded={2})
        read.assert_not_called()
        assert len(expert) == 4
        expected = games[:2] + games[-2:]
        rng, old = random.Random(42), random.Random(42)
        for _ in range(16):
            assert rng.choice(expert) == old.choice(expected)
        assert rng.getstate() == old.getstate()
        assert read.call_count == 16 and all(len(c.args[0]) == 1 for c in read.call_args_list)
    assert list(auto.load_online_expert(args)) == games[:6] + games[-2:]


def test_offline_exit_excludes_validation_and_held_seeds_from_auxiliary_bc(tmp_path, held):
    ckpt = tmp_path / "teacher.pt"
    auto.save_checkpoint(ckpt, tiny(5, 42), VOCAB)
    argv = ["train", "exit", "--device", "cpu", "--init", str(ckpt), "--out", str(tmp_path / "fit"),
            "--offline-dirs", str(tmp_path), "--bc-aux-dirs", str(tmp_path), "--bc-aux-weight", ".1",
            "--holdout-seeds", str(held), "--defer-holdout", "--update-epochs", "1", "--no-omniscient-critic",
            "--save-every", "1"]
    load = auto.load_online_expert

    def checked(*args, **kwargs):
        games = load(*args, **kwargs)
        assert sorted(g["Seed"] for g in games) == [1, 1, 3, 3, 5, 5]
        return games

    with patch.object(sys, "argv", argv), patch.object(auto, "load_online_expert", checked):
        auto.main()
    checkpoint = tmp_path / "fit/resume.pt"
    with patch.object(sys, "argv", argv[:-2]), patch.object(auto, "train_exit_offline") as run:
        with pytest.raises(SystemExit):
            auto.main()
        run.assert_not_called()
    saved = torch.load(checkpoint, weights_only=True)
    settings = json.loads(saved["settings"])
    assert settings["options"].pop("exclude_eval_from_bc")
    saved["settings"] = json.dumps(settings, sort_keys=True)
    torch.save(saved, checkpoint)
    with patch.object(sys, "argv", [*argv, "--resume"]), pytest.raises(ValueError, match="Resume requires"):
        auto.main()


def test_external_auxiliary_games_cannot_reintroduce_a_reserved_deck(tmp_path, held):
    ckpt = tmp_path / "student.pt"
    auto.save_checkpoint(ckpt, tiny(5, 42), VOCAB)
    external = tmp_path / "other.jsonl"
    external.write_text("".join(json.dumps(dict(sample(.3), Seed=i)) + "\n" for i in (30, 31)))
    argv = ["train", "exit", "--device", "cpu", "--init", str(ckpt), "--out", str(tmp_path / "fit"),
            "--offline-dirs", str(tmp_path), "--bc-aux-dirs", str(external), "--bc-aux-weight", ".1",
            "--holdout-seeds", str(held), "--defer-holdout", "--update-epochs", "1", "--no-omniscient-critic"]
    with patch.object(sys, "argv", argv), pytest.raises(ValueError, match="training shards"):
        auto.main()
    args = SimpleNamespace(bc_aux_weight=.1, bc_aux_dirs=[external])
    assert [g["Seed"] for g in auto.load_online_expert(args, excluded={10})] == [31]
    assert [g["Seed"] for g in auto.load_online_expert(args)] == [30, 31]


def test_offline_exit_keeps_each_recorded_collector_with_a_shared_index(tmp_path):
    dirs = [write_games(tmp_path / name, age).parent for name, age in (("one", .1), ("two", .2))]
    second = dirs[1] / "rollout-0.jsonl"
    games = [dict(g, Seed=g["Seed"] + 100) for g in auto.read_games([second])]
    second.write_text("".join(json.dumps(g) + "\n" for g in games))
    priors = [d / "collector.pt" for d in dirs]
    init, index = tmp_path / "student.pt", tmp_path / "data.pt"
    for i, path in enumerate([init, *priors]):
        auto.save_checkpoint(path, tiny(5, i), VOCAB)
    args = SimpleNamespace(offline_dirs=dirs, data_index=index, holdout_seeds=None, evaluate=None)
    prepare_data(args, tiny(5, 0))
    argv = ["train", "exit", "--device", "cpu", "--init", str(init), "--out", str(tmp_path / "out"),
            "--seed", "5", "--dry-run-target-kl"]
    pairs = ["--offline-pairs", *(f"{d}={p}" for d, p in zip(dirs, priors))]
    with patch.object(auto, "dry_run_target_kl", return_value={}) as probe:
        for options in ([], ["--data-index", str(index)]):
            with patch.object(sys, "argv", [*argv, *options, *pairs]):
                auto.main()
            entries, references, *_ = probe.call_args.args
            assert set(references) == set(priors)
            assert {e.seed: e.prior_key for e in entries} == {10: priors[0], 20: priors[0],
                                                              110: priors[1], 120: priors[1]}
            for source in (["--offline-dirs", *map(str, dirs)], [*pairs[:2], f"{dirs[1]}={priors[0]}"]):
                with patch.object(sys, "argv", [*argv, *options, *source]), pytest.raises(ValueError, match="collector.pt"):
                    auto.main()


@pytest.mark.parametrize("record", ["collector.pt", "random.pt"])
def test_training_and_probes_refuse_another_rounds_prior(tmp_path, record):
    import decision_probe

    prior = tmp_path / "other.pt"
    prior.write_bytes(b"first-round")
    (tmp_path / record).write_bytes(b"other-round")
    common = ["--collector", str(prior), "--offline-dirs", str(tmp_path)]
    for mode in (["--student", "base", "--out", str(tmp_path / "fit")], ["--evaluate", str(prior)]):
        with (patch.object(sys, "argv", ["distill", *common, *mode]),
              patch.object(auto, "load_checkpoint", side_effect=AssertionError("loaded mismatched prior")),
              pytest.raises(ValueError, match=record)):
            distill.main()
    args = SimpleNamespace(offline_dirs=[tmp_path], collector=prior, holdout_seeds=None, per_dir=1, model=[])
    with pytest.raises(ValueError, match=record):
        decision_probe.run(args)
    copy = tmp_path / "copy.pt"
    copy.write_bytes((tmp_path / record).read_bytes())
    auto.check_collector(tmp_path, copy)
    with pytest.raises(ValueError, match="this round"):
        auto.check_collector(tmp_path, copy, self_update=True)


@pytest.mark.parametrize("role", ["learner", "collector", "anchor", "self"])
def test_offline_exit_multideck_roles(tmp_path, role):
    folder = write_games(tmp_path / "games", .8).parent
    base, deck = tmp_path / "base.pt", tmp_path / "deck.pt"
    auto.save_checkpoint(base, tiny(5, 2), VOCAB)
    auto.save_checkpoint(deck, tiny(5, 3, True, public_history="recent", action_head="query"), VOCAB)
    learner = deck if role in ("learner", "self") else base
    collector = deck if role == "collector" else base
    source = ["--offline-dirs", str(folder)] if role == "self" else ["--offline-pairs", f"{folder}={collector}"]
    out = tmp_path / "fit"
    argv = ["train", "exit", "--device", "cpu", "--init", str(learner), "--out", str(out),
            "--anchor", str(deck if role == "anchor" else learner), "--no-omniscient-critic",
            "--update-epochs", "1", "--mask-hand-age", *source]
    with patch("multideck.load_decks", return_value=DECKS) as load:
        if role == "collector":
            with patch.object(sys, "argv", [*argv, "--dry-run-target-kl"]):
                auto.main()
        if role == "learner":
            for flag in ("--eot-hist-consist-coef", "--v-mono-weight"):
                with patch.object(sys, "argv", [*argv, flag, ".1"]), pytest.raises(ValueError, match="Deck context"):
                    auto.main()
        argv += ["--save-every", "1"]
        with patch.object(sys, "argv", argv):
            auto.main()
        assert set(load.call_args.args[0]) == {folder}
        with patch.object(sys, "argv", [*argv, "--resume"]), patch.object(auto, "online_update", side_effect=AssertionError):
            auto.main()
    student, _ = auto.load_checkpoint(out / "final.pt", "cpu")
    start, _ = auto.load_checkpoint(learner, "cpu")
    assert student.config.use_deck_context == (learner == deck)
    assert not torch.equal(start.pol_head2.weight, student.pol_head2.weight)
