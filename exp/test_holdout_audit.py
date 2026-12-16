from collections import Counter
import json
from types import SimpleNamespace

import pytest
import torch

import deck_pool
from distill_data import prepare_data
import holdout_audit as audit
import train_autostone as auto


@pytest.fixture
def schedule(tmp_path, monkeypatch):
    def deck(code):
        return deck_pool.Deck(2, "MAGE", Counter(code), Counter(), Counter())

    monkeypatch.setattr(deck_pool, "decode_deck", deck)
    # A4 与 A6 只通过未实际出场的 A5 相连。A3 是 A2 的改名牌表。
    codes = {"A #1": "abcdef", "A #2": "abcdeg", "A #3": "abcdeg", "A #4": "uvwxyz",
             "A #5": "uvwxij", "A #6": "uvijkl", "B #1": "mnopqr", "C #1": "012345"}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(First=10, Decks=[dict(Label=k, Code=v) for k, v in codes.items()],
                                    Pairs=[[0, 7], [7, 0], [0, 1], [2, 1], [0, 3], [5, 7], [6, 0], [0, 7]])))
    return SimpleNamespace(training=[plan], exact=["A #2"], group=["A #5"], archetype=["B"],
                           out=tmp_path / "split", data_index=None)


def test_exact_alias_closure_and_population(schedule):
    report = audit.run(schedule)
    assert report["games"] == dict(train=4, val=2, holdout=10)
    assert report["held_decks"] == dict(exact=1, group=2, archetype=1, seen=2)
    assert report["held_pairs"]["exact+exact"] == 1
    assert deck_pool.read_holdout(schedule.out / "held.json") == set(range(12, 17))
    assert json.loads((schedule.out / "population.json").read_text()) == {"A #1": "abcdef", "C #1": "012345"}
    with pytest.raises(FileExistsError):
        audit.run(schedule)
    schedule.exact.append("A #4")
    with pytest.raises(ValueError, match="training neighbor"):
        audit.run(schedule)


def test_duplicate_aliases_must_not_reweight_the_training_pool(schedule):
    schedule.exact = []
    with pytest.raises(ValueError, match="reweight"):
        audit.run(schedule)


def build_index(schedule):
    audit.run(schedule)
    for plan in schedule.training:
        path = plan.parent / "rollout-0.jsonl"
        if path.exists():
            continue
        (plan.parent / "population.json").write_bytes((schedule.out / "population.json").read_bytes())
        with path.open("x") as stream:
            for seed, (a, b) in deck_pool.read_plan(plan, {}).items():
                state = dict(Dense128=[seed if seed in (11, 17, 18) else 1000] * 128)
                for seat in (1, 2):
                    game = dict(Seed=seed, Seat=seat, GroupId=0, Primary=a, Opponent=b, Winner=seat,
                                Steps=[dict(State=state)], EotSamples=[dict(State=state)], Turn0Samples=[])
                    print(json.dumps(game), file=stream)
    schedule.data_index = schedule.out / "data.pt"
    args = SimpleNamespace(offline_dirs=[p.parent for p in schedule.training], holdout_seeds=schedule.out / "held.json",
                           evaluate=False, data_index=schedule.data_index)
    cfg = auto.AutoConfig(mask_hand_age=True, mask_eot_dead_features=True, eot_mask_version=3)
    stats = SimpleNamespace(config=cfg, dense_mean=torch.zeros(128), dense_std=torch.ones(128))
    prepare_data(args, stats)
    return torch.load(schedule.data_index, weights_only=True)


def test_index_rechecks_both_seats_physical_offsets_and_training_only_stats(schedule, tmp_path):
    index = build_index(schedule)
    assert index["mean"][[0, 76, 84, 107]].tolist() == [14., 7., 0., 7.]
    saved = tmp_path / "population.json"
    for text in ("{}", json.dumps({"A #2": "abcdeg", "C #1": "012345"})):
        saved.write_text(text)
        with pytest.raises(ValueError, match="population"):
            audit.run(schedule)
    saved.write_bytes((schedule.out / "population.json").read_bytes())
    assert audit.run(schedule)["verified_index"]
    index["mean"][0] = 99
    torch.save(index, schedule.data_index)
    with pytest.raises(ValueError, match="normalization"):
        audit.run(schedule)
    # 留下正确的种子号和分片标记，只把训练偏移指向留出局。
    index["mean"][0] = 14
    index["splits"][0][0] = (0, index["splits"][2][0][1], 11)
    torch.save(index, schedule.data_index)
    with pytest.raises(ValueError, match="split offsets"):
        audit.run(schedule)
    (schedule.out / "held.json").write_text("[12]")
    with pytest.raises(ValueError, match="Saved holdout"):
        audit.run(schedule)


def test_parallel_recheck_reads_compressed_shards_in_order(schedule, tmp_path):
    try:
        from compression import zstd
    except ImportError:
        zstd = pytest.importorskip("backports.zstd")
    schedule.workers = 2
    with pytest.raises(ValueError, match="--data-index"):
        audit.run(schedule)
    schedule.workers = 0
    original = build_index(schedule)
    raw = tmp_path / "rollout-0.jsonl"
    lines = raw.rename(tmp_path / "original").read_bytes().splitlines(keepends=True)
    for i, part in enumerate((lines[:7], lines[7:])):
        (tmp_path / f"rollout-{i}.jsonl.zst").write_bytes(b"".join(zstd.compress(line) for line in part))
    schedule.data_index = tmp_path / "compressed.pt"
    args = SimpleNamespace(offline_dirs=[tmp_path], holdout_seeds=schedule.out / "held.json",
                           evaluate=False, data_index=schedule.data_index)
    config = auto.AutoConfig(mask_hand_age=True, mask_eot_dead_features=True, eot_mask_version=3)
    prepare_data(args, SimpleNamespace(config=config, dense_mean=torch.zeros(128), dense_std=torch.ones(128)))
    index = torch.load(schedule.data_index, weights_only=True)
    for key in ("mean", "std"):
        assert torch.equal(original[key], index[key])
    serial = audit.run(schedule)
    schedule.workers = 2
    assert serial == audit.run(schedule)
    # 留出局也要逐座核对，即使完全不参与均值和方差。
    index["splits"][2][3] = index["splits"][2][2]
    torch.save(index, schedule.data_index)
    with pytest.raises(ValueError, match="split offsets"):
        audit.run(schedule)


def write_run(folder, data, **changes):
    folder.mkdir(exist_ok=True)
    settings = dict(source=data["source"], seed=42, batch_games=4, epochs=1, student="multideck",
                    collector="prior", lr=3e-4, device="cpu", bf16=True, defer_holdout=True)
    settings.update(changes)
    train, val, held = map(len, data["splits"])
    sizes = dict(train_games=train, val_games=val, holdout_games=held)
    steps = (train + 3) // 4
    history = [dict(step=0, **sizes), dict(step=steps, **sizes, search_policy_steps=train)]
    state = dict(dense_mean=data["mean"], dense_std=data["std"], w=torch.tensor([folder.name == "lex"]))
    model = dict(config={}, vocab={}, state_dict=state)
    torch.save(dict(model, settings=settings, history=history), folder / "resume.pt")
    torch.save(dict(model, step=steps, epoch=1, **{k: settings[k] for k in ("student", "seed", "lr", "defer_holdout")}),
               folder / "final.pt")


def test_same_public_pool_does_not_make_prefixes_interchangeable(schedule, tmp_path):
    short = build_index(schedule)
    tail = tmp_path / "tail" / "plan.json"
    tail.parent.mkdir()
    plan = json.loads(schedule.training[0].read_text())
    tail.write_text(json.dumps(dict(plan, First=18, Pairs=[[0, 7], [0, 1], [7, 0]])))
    full = SimpleNamespace(**dict(vars(schedule), training=[*schedule.training, tail], data_index=None,
                                  out=tmp_path / "full"))
    long = build_index(full)
    assert (full.out / "population.json").read_bytes() == (schedule.out / "population.json").read_bytes()
    assert short["source"]["held"] + [19] == long["source"]["held"]
    assert "verified_runs" not in audit.run(schedule)
    schedule.runs = full.runs = [tmp_path / "c", tmp_path / "lex"]
    for folder in full.runs:
        write_run(folder, long)
    assert audit.run(full)["verified_runs"] == 2
    with pytest.raises(ValueError, match="training sources"):
        audit.run(schedule)
    for key in ("files", "held"):
        write_run(full.runs[1], long, source={**long["source"], key: short["source"][key]})
        with pytest.raises(ValueError, match="held seeds"):
            audit.run(full)
    full.data_index = None
    with pytest.raises(ValueError, match="requires --data-index"):
        audit.run(full)


@pytest.mark.parametrize("field", ["mean", "std"])
def test_identical_wrong_statistics_in_both_students_are_rejected(schedule, tmp_path, field):
    data = build_index(schedule)
    data[field][0] += 1
    schedule.runs = [tmp_path / "c", tmp_path / "lex"]
    for folder in schedule.runs:
        write_run(folder, data)
    with pytest.raises(ValueError, match="dense_" + field):
        audit.run(schedule)


def test_runs_check_the_actual_last_weights_and_blind_training(schedule, tmp_path):
    data = build_index(schedule)
    a, b = schedule.runs = [tmp_path / "c", tmp_path / "lex"]
    write_run(a, data)
    with pytest.raises(ValueError, match="distinct"):
        audit.verify_runs([a, a], data)
    for change in (dict(from_collector=True), dict(from_v3=True), dict(defer_holdout=False)):
        write_run(b, data, **change)
        with pytest.raises(ValueError, match="random student"):
            audit.run(schedule)
    for change in (dict(seed=43), dict(collector="other")):
        write_run(b, data, **change)
        with pytest.raises(ValueError, match="budgets"):
            audit.run(schedule)
    write_run(b, data)
    (b / "final.pt").write_bytes((a / "final.pt").read_bytes())
    with pytest.raises(ValueError, match="weights differ"):
        audit.run(schedule)
