import json
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from action_heads import action_groups, combat_features, joint_log_probs
from export_native_policy import export, prepared_inputs
from test_distill_resume import tiny
from test_train_distill import VOCAB, game
import train_autostone as auto
import train_distill as distill


VARIANTS = [dict(action_head="flat"), dict(action_head="hierarchical"),
            dict(action_head="query", public_history="public_counts"),
            dict(action_head="flat", public_history="public_counts", combat_bias=True),
            dict(resource_encoder="set"), dict(resource_encoder="cross"),
            dict(action_head="flat", public_history="public_counts", resource_encoder="difference"),
            dict(action_head="query", public_history="recent", resource_encoder="difference"),
            *(dict(public_history=mode) for mode in ("public_counts", "recent", "turns", "decay"))]
DECKS = {"mine": ((1, 1, 0, 1), (2, 2, 0, 1))}


def inputs_for(g, cfg):
    args = SimpleNamespace(in_turn_vf_weight=.25, turn0_weight=1.5, decks=DECKS)
    return auto.trajectory_batch([g], VOCAB, "cpu", args, config=cfg)[0]


@pytest.mark.parametrize("masked,mode", [(False, b"none"), (True, b"none_v2")])
def test_base_export_value_mask(tmp_path, masked, mode):
    checkpoint = tmp_path / "base.pt"
    auto.save_checkpoint(checkpoint, tiny(5, 42), VOCAB)
    shard = tmp_path / "rollout-0.jsonl"
    g = game()
    g["Steps"] *= 8
    shard.write_text(json.dumps(g) + "\n")
    export(checkpoint, shard, tmp_path, device="cpu", mask_hand_age=masked)
    metadata = {"vocab.json": "", "preprocess": ""}
    torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=metadata)
    info = json.loads(metadata["vocab.json"])
    assert info["history_mode"] == "none"
    assert info.get("mask_hand_age", False) is masked
    assert metadata["preprocess"].split()[:2] == [b"3", mode]


@pytest.mark.parametrize("variant", VARIANTS)
def test_shared_initialization_and_visibility(variant):
    baseline = distill.random_model(5, 42, True).eval()
    rng = torch.get_rng_state()
    model = distill.random_model(5, 42, True, **variant).eval()
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in baseline.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    g = game()
    inputs = inputs_for(g, model.config)
    output = model.forward_game_trajectory(*inputs)
    torch.testing.assert_close(model(inputs[0]), output, atol=0, rtol=0)
    single = model({k: v[:1] for k, v in inputs[0].items()})
    torch.testing.assert_close(single, {k: v[:1] for k, v in output.items()})
    g["Steps"][0].update(OppHandIds=["a"], OppDeckCounts=[], ChosenIdx=0)
    g["EventsSeat1"][2].update(EventType=2, SourceCardId="a")
    g["Primary"] = "hidden"
    g["Steps"][0]["State"]["OwnDeck"].reverse()
    changed = inputs_for(g, model.config)
    assert not torch.equal(inputs[1]["ev_meta"], changed[1]["ev_meta"])
    torch.testing.assert_close(inputs[0], changed[0], atol=0, rtol=0)
    torch.testing.assert_close(model.forward_game_trajectory(*changed), output, atol=0, rtol=0)


def action_game():
    g = game()
    step = g["Steps"][0]
    play, end = step["Actions"]
    target = dict(play, TargetTokenIdx=1, HasTarget=True)
    fallback = dict(play, TargetCardId="c", HasTarget=True)
    step["Actions"] = [play, end, target, fallback, dict(play, Position=1), dict(play, ChooseOne=1)]
    step["SearchQ"] = [0.] * 6
    step["SearchVisits"] = [1] * 6
    return g


def combat_game():
    g = game()
    step = g["Steps"][0]
    step["State"]["Tokens"] = [dict(CardId="a", Zone=4, Slot=0, Attrs=[.3, .4]),
                               dict(CardId="b", Zone=5, Slot=0, Attrs=[.3, .3])]
    step["Actions"][0].update(ActionType=1, TargetTokenIdx=2, HasTarget=True)
    return g


def test_combat_bias_uses_visible_pointers_only_and_preserves_flat_mask():
    with pytest.raises(ValueError, match="flat"):
        tiny(5, 42, True, action_head="hierarchical", combat_bias=True)
    base = tiny(5, 42, True, action_head="flat").eval()
    model = tiny(5, 42, True, action_head="flat", combat_bias=True).eval()
    inputs = inputs_for(combat_game(), model.config)
    x = inputs[0]
    expected = base(x)
    torch.testing.assert_close(model.forward_game_trajectory(*inputs), expected, atol=0, rtol=0)
    bits = combat_features(x)
    assert bits[0, 0].nonzero().flatten().tolist() == [0, 2, 5, 6, 9]
    assert not bits[0, 1].any()
    with torch.no_grad():
        model.combat_bias[6] = 1
    out = model(x)
    assert torch.equal(out["value_logit"], expected["value_logit"])
    logits = out["policy_logits"]
    assert logits[0, 0] == expected["policy_logits"][0, 0] + 1
    assert logits[0, 1] == expected["policy_logits"][0, 1] and logits[1].isneginf().all()
    logits[0, 0].backward()
    assert torch.equal(model.combat_bias.grad, bits[0, 0].float())
    for k in ("act_info", "act_ids", "act_mask", "act_flags"):
        x[k] = x[k][:, [1, 0, 0, 0]]
    x["act_mask"][0, -1] = False
    duplicate = model(x)["policy_logits"][0]
    assert duplicate[-1].isneginf() and duplicate[1] == duplicate[2]
    torch.testing.assert_close(duplicate[1:3].logsumexp(0), logits[0, 0])
    x["act_info"][0, 1:, 2] = torch.tensor([-1, 0, 3])
    assert not combat_features(x).any()
    x["act_info"][0, 1:, 2] = 2
    x["tok_attrs"][0, 1, 3] = 1
    assert not combat_features(x)[0, 1, 2]
    x["tok_attrs"][0, 1, 3] = 0
    x["tok_attrs"][0, 1, 19] = 1
    x["tok_attrs"][0, :, 8] = 1
    bits = combat_features(x)[0, 1]
    assert not bits[2] and bits[14:].all()
    x["tok_mask"][0, 1] = False
    assert not combat_features(x).any()
    x["tok_mask"][0, 1] = True
    empty = {k: v[:, :0] if k.startswith("tok_") else v for k, v in x.items()}
    assert not combat_features(empty).any()
    x["tok_zone"][0] = torch.tensor([1, 2])
    x["act_info"][0, 1:, 0] = 2
    x["tok_attrs"][0, 0, 3] = .5
    assert combat_features(x)[0, 1].nonzero().flatten().tolist() == [1, 13]
    x["tok_attrs"][0, 0, 3] = .6
    assert combat_features(x)[0, 1].nonzero().flatten().tolist() == [1, 12, 13]


def test_action_group_keys_are_exact_for_wire_fields():
    high, low = 2**31 - 1, -(2**31)
    info = torch.tensor([[[0, 1, 2, -1, -1], [0, 1, 2, -1, -1], [1, 1, 2, -1, -1],
                          [0, -1, 2, -1, -1], [0, 1, -1, -1, -1], [0, 1, 2, low, -1],
                          [0, 1, 2, -1, low], [0, 1, 2, high, high], [0, 1, 2, -1, -1]]])
    ids = torch.full((1, info.size(1), 2), high)
    ids[0, 0] = 0  # 有指针时忽略卡号
    flags = torch.zeros(1, info.size(1), 4)
    flags[0, -1, 3] = 1
    groups = action_groups(info, ids, flags)[0]
    assert groups[0] == groups[1] and groups[1:].unique().numel() == len(groups) - 1
    flags = torch.tensor([[[(i >> j) & 1 for j in range(4)] for i in range(16)]])
    assert action_groups(info[:, :1].expand(1, 16, -1), ids[:, :1].expand(1, 16, -1), flags).unique().numel() == 16


def test_hierarchy_normalizes_only_distinct_legal_children():
    # 两种类型，第一种有两来源，第一来源有两个目标。无目标分支有两站位，首个站位重复。
    info = torch.tensor([[[0, 1, -1, 1, 0], [0, 1, -1, 2, 0], [0, 1, -1, 1, 0],
                          [0, 1, 2, 1, 0], [0, 2, -1, 1, 0], [5, -1, -1, -1, 0], [3, -1, -1, 0, 0]]])
    flags = torch.zeros(1, 7, 4)
    flags[0, 3, 0] = 1
    groups = action_groups(info, torch.zeros(1, 7, 2).long(), flags, hierarchical=True)
    valid = torch.tensor([[True] * 6 + [False]])
    scores = torch.zeros(1, 7, 4)
    scores[:, -1] = 1e5
    actual = joint_log_probs(scores, groups, valid)[0, :-1].exp()
    torch.testing.assert_close(actual, torch.tensor([1/32, 1/16, 1/32, 1/8, 1/4, 1/2]))
    # 对末级极端偏好只在该父节点内重新分配质量。
    scores[0, 1, 3] = 1e4
    logp = joint_log_probs(scores, groups, valid)[0, :-1]
    assert torch.isfinite(logp).all()
    torch.testing.assert_close(logp.exp(), torch.tensor([0., 1/8, 0., 1/8, 1/4, 1/2]))


@pytest.mark.parametrize("head", ["flat", "hierarchical", "query"])
def test_actions_are_ordered_masked_and_duplicates_share_mass(head):
    model = tiny(5, 42, True, action_head=head).eval()
    g = action_game()
    batch = inputs_for(g, model.config)[0]
    logits = model(batch)["policy_logits"]
    assert logits.shape == (2, 6) and torch.isfinite(logits[0]).all() and logits[1].isneginf().all()
    assert logits[0].unique().numel() == 6
    order = [3, 0, 5, 1, 2, 4, 2, 1]
    for k in ("act_info", "act_ids", "act_flags", "act_mask"):
        batch[k] = batch[k][:, order]
    batch["act_mask"][0, -1] = False
    scores = model(batch)["policy_logits"]
    assert scores[0, -1].isneginf()
    actual = scores[0].softmax(0)
    assert actual[4] == actual[6]
    expected = logits[0].softmax(0)
    torch.testing.assert_close(torch.zeros_like(expected).scatter_add_(0, torch.tensor(order), actual), expected)
    scores[0, 4].backward()
    head_weight = model.pol_hierarchy.context.weight if head == "hierarchical" else model.pol_interaction.weight
    assert head_weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    if head == "query":
        assert model.pol_query.kv.weight.grad.abs().sum() > 0
        assert model.pol_query.qkv.weight.grad.abs().sum() > 0
        model.train()
        train = model(batch)["policy_logits"][0]
        assert train[4] == train[6]
    if head == "hierarchical":
        torch.testing.assert_close(logits[0].logsumexp(0), torch.tensor(0.))
        torch.testing.assert_close(scores[0].logsumexp(0), torch.tensor(0.))
        only = model({k: v[:, :2] if k.startswith("act_") else v
                      for k, v in inputs_for(g, model.config)[0].items()})["policy_logits"]
        torch.testing.assert_close(logits[0, 1], only[0, 1])


def test_action_query_respects_padding_with_distinct_policy_width():
    cfg = replace(tiny(5, 42, True, action_head="query").config, policy_hidden=11)
    model = auto.AutoStoneNet(5, cfg).eval()
    g = action_game()
    tokens = g["Steps"][0]["State"]["Tokens"]
    tokens.append(dict(tokens[0], Slot=1))
    batch = inputs_for(g, cfg)[0]
    batch["tok_mask"][:, -1] = False
    expected = model(batch)
    batch["tok_attrs"][:, -1] += 30
    torch.testing.assert_close(model(batch), expected, atol=0, rtol=0)
    batch["tok_mask"][:, -1] = True
    assert not torch.equal(model(batch)["policy_logits"], expected["policy_logits"])


@pytest.mark.parametrize("mode", ["set", "cross"])
def test_dynamic_resources_are_an_unordered_visible_multiset(mode):
    model = tiny(5, 42, True, resource_encoder=mode).eval()
    batch = inputs_for(game(), model.config)[0]

    def observe(ids, counts):
        inputs = dict(batch, deck=torch.tensor([ids] * 2, dtype=torch.long),
                      deck_counts=torch.tensor([counts] * 2, dtype=torch.float32))
        return model(inputs, return_rep=True)

    empty = observe([], [])
    assert torch.isfinite(empty["state_rep"]).all()
    torch.testing.assert_close(empty, observe([0, 1], [4, 0]))
    initial = observe([1, 2], [1, 2])
    torch.testing.assert_close(initial, observe([2, 0, 1], [2, 0, 1]))
    for ids, counts in (([2], [2]), ([1, 2], [2, 2]), ([1, 2, 3], [1, 2, 1]), ([3, 2], [1, 2])):
        assert not torch.equal(initial["state_rep"], observe(ids, counts)["state_rep"])
    assert not torch.equal(observe([1], [1])["state_rep"], observe([1], [2])["state_rep"])
    model.unknown_card_id_start = 3
    torch.testing.assert_close(initial, observe([1, 2, 3], [1, 2, 7]))
    initial["policy_logits"][0, 0].backward()
    for param in model.resources.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


@torch.no_grad()
def test_cross_only_adds_reads_of_the_masked_starting_deck():
    base = tiny(5, 42, True, resource_encoder="set").eval()
    cross = tiny(5, 42, True, resource_encoder="cross").eval()
    for k, v in base.state_dict().items():
        assert torch.equal(v, cross.state_dict()[k]), k
    assert all(k.startswith("resources.cross") for k in cross.state_dict().keys() - base.state_dict().keys())
    batch = inputs_for(game(), cross.config)[0]
    memory, mask = cross.encode_starting_decks(batch["start_cards"])
    cards, counts = cross.embed_card(batch["deck"]), batch["deck_counts"]
    memory, mask = memory[batch["start_rows"]], mask[batch["start_rows"]]
    dynamic = cross.resources(cards, counts, memory, mask)
    assert not torch.equal(dynamic, cross.resources(cards, counts, memory * 0, mask))
    torch.testing.assert_close(dynamic, cross.resources(cards, counts, memory.flip(1), mask.flip(1)))
    mask[:, 1] = False
    masked = cross.resources(cards, counts, memory, mask)
    memory[:, 1] = 100
    torch.testing.assert_close(masked, cross.resources(cards, counts, memory, mask), rtol=0, atol=0)
    cross.resources.cross.out.weight.zero_()
    cross.resources.cross.out.bias.zero_()
    torch.testing.assert_close(cross(batch), base(batch), rtol=0, atol=0)


def test_evaluation_checks_requested_variant_before_loading_data(tmp_path, capsys):
    model = tiny(5, 42, True, action_head="flat", resource_encoder="cross")
    checkpoint = tmp_path / "model.pt"
    auto.save_checkpoint(checkpoint, model, VOCAB)
    args = SimpleNamespace(collector=checkpoint, evaluate=checkpoint, device="cpu",
                           offline_dirs=[tmp_path], from_collector=False)
    for key, other in (("action_head", "hierarchical"), ("resource_encoder", "mean"), ("public_history", "turns"),
                       ("combat_bias", True)):
        with pytest.raises(ValueError, match=key):
            distill.run(SimpleNamespace(**vars(args), **{key: other}))
    shard = tmp_path / "rollout-0.jsonl"
    shard.write_text(json.dumps(dict(game(), Seed=10)) + "\n")
    argv = ["train_distill.py", "--collector", str(checkpoint), "--evaluate", str(checkpoint),
            "--offline-dirs", str(tmp_path), "--action-head", "flat", "--resource-encoder", "cross",
            "--public-history", "counts"]
    with patch.object(sys, "argv", argv), patch("multideck.load_decks", return_value=DECKS):
        distill.main()
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["step"] == 0 and model.config.variants().items() <= metrics.items()


@pytest.mark.parametrize("variant", VARIANTS)
def test_training_resume_self_update_and_native_export(tmp_path, variant):
    collector = tmp_path / "collector.pt"
    auto.save_checkpoint(collector, tiny(5, 33, True, **variant), VOCAB)
    shard = tmp_path / "rollout-0.jsonl"
    combat = variant.get("combat_bias", False)
    sample = combat_game if combat else game
    shard.write_text("".join(json.dumps(dict(sample(), Seed=i)) + "\n" for i in (1, 2, 10)))
    flags = []
    for key, val in variant.items():
        flags.append("--" + key.replace("_", "-"))
        if val is not True:
            flags.append(val)

    def fit(name, *extra):
        argv = ["train_distill.py", "--collector", str(collector), "--student", "multideck",
                "--offline-dirs", str(tmp_path), "--out", str(tmp_path / name), "--batch-games", "1",
                "--mask-hand-age", *extra]
        with (patch.object(sys, "argv", argv), patch.object(distill, "random_model", tiny),
              patch("multideck.load_decks", return_value=DECKS)):
            distill.main()
        return tmp_path / name / "final.pt"

    fit("part", *flags, "--max-updates", "1")
    with pytest.raises(ValueError, match="Resume requires"):
        fit("part", *(flags[:-1] if combat else ()), "--resume")
    final = fit("part", *flags, "--resume")
    model, _ = auto.load_checkpoint(final, "cpu")
    complete, _ = auto.load_checkpoint(fit("full", *flags), "cpu")
    torch.testing.assert_close(model.state_dict(), complete.state_dict(), atol=0, rtol=0)
    updated, _ = auto.load_checkpoint(fit("self", "--from-collector"), "cpu")
    assert model.config.variants() == updated.config.variants() == variant
    with pytest.raises(SystemExit):
        fit("bad", "--from-collector", *flags)
    with pytest.raises(ValueError, match="action head"):
        export(final, shard, tmp_path, device="cpu", expect_action_head="v3" if "action_head" in variant else "flat")
    with pytest.raises(ValueError, match="resource encoder"):
        export(final, shard, tmp_path, device="cpu", expect_resource_encoder="mean" if "resource_encoder" in variant else "set")
    with pytest.raises(ValueError, match="public history"):
        export(final, shard, tmp_path, device="cpu", expect_public_history="counts" if "public_history" in variant else "recent")
    if combat:
        assert model.combat_bias.abs().sum() > 0
        with pytest.raises(ValueError, match="combat bias"):
            export(final, shard, tmp_path, device="cpu", expect_combat_bias=False)
    g = sample()
    g["Steps"] *= 8
    shard.write_text(json.dumps(g) + "\n")
    with patch("export_native_policy.load_decks", return_value=DECKS):
        export(final, shard, tmp_path, device="cpu", expect_student="multideck",
               expect_action_head=model.config.action_head, expect_resource_encoder=model.config.resource_encoder,
               expect_public_history=model.config.public_history, expect_combat_bias=combat, prepared=combat)
    metadata = {"vocab.json": "", "preprocess": ""}
    trace = torch.jit.load(str(tmp_path / "policy.pt"), _extra_files=metadata)
    info = json.loads(metadata["vocab.json"])
    public = "public_history" in variant
    assert variant.items() <= info.items()
    assert info["history_mode"] == ("public" if public else "none")
    assert metadata["preprocess"].split()[1] == (b"deck_v2" if public else b"deck_v1")
    if combat:
        from check_multideck_policy import check
        policy = tmp_path / "policy.pt"
        old = tiny(5, 42, True, action_head="flat", public_history="public_counts", mask_hand_age=True)
        with patch.object(auto, "load_checkpoint", return_value=(old, VOCAB)), pytest.raises(
                AssertionError, match="Policy combat_bias"):
            check(final, policy, shard, tmp_path, "cpu", None)
        with patch("check_multideck_policy.control_rpc", return_value=dict(info, combat_bias=False)), pytest.raises(
                AssertionError, match="Server combat_bias"):
            check(final, policy, shard, tmp_path, "cpu", 1)
    if public:
        fixture = torch.load(tmp_path / "batch-8.pt", weights_only=True)
        assert fixture["ev_meta"].shape == (8, 1, 5)
        assert not fixture["ev_meta"][..., 2:4].any()
        assert not any(fixture[k].count_nonzero() for k in ("ev_src", "ev_tgt", "ev_delta"))
    model.eval()
    for width, deck_width in ((0, 0), (1, 1), (6, 2), (79, 4)):
        g = combat_game() if combat else action_game()
        step = g["Steps"][0]
        if public:
            step["EventCursor"] = {0: 0, 1: 1, 6: 3, 79: 450}[width]
            g["EventsSeat1"] *= 150
        batch = inputs_for(g, model.config)[0]
        batch["deck"] = torch.arange(1, deck_width + 1).expand(2, -1)
        batch["deck_counts"] = torch.ones(2, deck_width)
        for key in ("act_info", "act_ids", "act_flags", "act_mask"):
            batch[key] = batch[key][:, torch.arange(width) % len(step["Actions"])]
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            expected = model(batch)
        if public:
            batch["ev_meta"] = batch["ev_meta"][:, :batch["ev_lengths"].max()]
        with torch.jit.optimized_execution(False):
            batch["start_memory"], batch["start_mask"] = trace.encode_decks(batch.pop("start_cards"))
            torch.testing.assert_close(trace(batch)[:, 1:], expected["policy_logits"], atol=0, rtol=0)
            if combat:
                policy, _ = prepared_inputs(batch, model.config.public_history)
                torch.testing.assert_close(trace.prepared_policy(policy), trace(batch), atol=0, rtol=0)
            values = trace.values({k: v for k, v in batch.items() if not k.startswith("act_")})
            torch.testing.assert_close(values[:, 0], expected["value_logit"], atol=0, rtol=0)
