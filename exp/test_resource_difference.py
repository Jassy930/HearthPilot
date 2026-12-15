import json

import torch

from export_native_policy import Policy, prepared_inputs
from resource_difference import pack_stock, paired_counts
from test_distill_resume import tiny
from test_prepared_policy import package
from test_v4 import action_game, inputs_for


OPTIONS = dict(action_head="flat", public_history="public_counts", mask_hand_age=True)


def test_stock_observes_only_known_net_changes():
    # 同号主牌与同伴合并，备牌不算起始库存。相邻大卡号在 BF16 下也不能碰撞。
    cards = torch.tensor([[[11084, 1, 0, 1], [11084, 1, 2, 2], [11085, 2, 0, 1], [3, 1, 2, 3], [0, 0, 0, 0]]])
    batch = dict(tok_mask=torch.tensor([[True, True, True, False]]), tok_zone=torch.tensor([[2, 1, 3, 1]]),
                 tok_attrs=torch.zeros(1, 4, 44), deck_counts=torch.tensor([[1., 1., 2., 1., 1.]]))
    batch["tok_attrs"][0, :, 13] = torch.tensor([1., 6 / 30, 1., 1.])
    known = torch.tensor([[11084, 3, 11085, 11085, 0]])

    def observe(rows, ids):
        card, count, _, role = rows.unbind(-1)
        cache = pack_stock(torch.empty(1, 6, 0, dtype=torch.bfloat16), card, count, role)
        keys, weights, totals = paired_counts(cache, ids, batch)
        return {k: w for k, w in zip(keys[0].tolist(), weights[0].tolist()) if k}, totals[0].tolist()

    # 动态新增、同号复制入库、替换和未知缺口只由已知快照决定。
    expected = {3: [0, 1, 0, 1], 11084: [2, 1, 1, 0], 11085: [2, 3, 0, 1]}, [4, 5, 1, 2, 1, 0, 1]
    assert observe(cards, known) == expected
    # 对方、回手或生成到手、被遮蔽的槽位、未知卡数量均不改变可见库存。
    batch["tok_attrs"][0, [0, 2, 3], 13] = 9
    batch["deck_counts"][0, -1] = 99
    batch["deck_counts"] = batch["deck_counts"].flip(1)
    assert observe(cards.flip(1), known.flip(1)) == expected
    batch["tok_attrs"][0, 1, 13] = 3 / 30
    assert observe(cards.flip(1), known.flip(1))[1][-3:] == [0, 2, 1]
    batch["tok_mask"][0, 1] = False
    assert observe(cards.flip(1), known.flip(1))[1][-3:] == [0, 0, 0]
    # 总数不变，换成另一个卡号，必须同时记下对应的净减和净增。
    batch["deck_counts"] = torch.tensor([[2., 2.]])
    replaced, totals = observe(cards, torch.tensor([[11085, 4]]))
    assert totals[:4] == [4, 4, 2, 2]
    assert replaced[11084] == [2, 0, 2, 0] and replaced[4] == [0, 2, 0, 2]
    batch["deck_counts"] = batch["deck_counts"][:, :0]
    assert observe(cards, known[:, :0])[1] == [4, 0, 4, 0, 0, 0, 0]


def test_difference_starts_at_mean_and_preserves_visibility():
    base = tiny(5, 42, True, **OPTIONS).eval()
    rng = torch.get_rng_state()
    model = tiny(5, 42, True, resource_encoder="difference", **OPTIONS).eval()
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in base.state_dict().items():
        assert torch.equal(value, model.state_dict()[key]), key
    g = action_game()
    inputs = inputs_for(g, model.config)
    batch = inputs[0]
    output = model.forward_game_trajectory(*inputs)
    torch.testing.assert_close(output, base(batch), rtol=0, atol=0)
    output["policy_logits"][0, 0].backward()
    for param in model.resources.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    with torch.no_grad():
        model.resources.channels[2:].fill_(1)
        changed = dict(batch, deck_counts=batch["deck_counts"] * 2)
        torch.testing.assert_close(base(changed), base(batch), rtol=0, atol=0)
        assert not torch.equal(model(changed)["value_logit"], base(changed)["value_logit"])
        # 只改变所选牌表和已知余量的行序，含被遮罩的缓存行。
        shuffled = dict(changed, start_cards=batch["start_cards"].flip(1), deck=batch["deck"].flip(1),
                        deck_counts=changed["deck_counts"].flip(1))
        torch.testing.assert_close(model(shuffled), model(changed))
        memory, mask = model.encode_starting_decks(batch["start_cards"])
        cached = dict(changed, start_memory=torch.cat((memory, memory[:, 1:]), 1),
                      start_mask=torch.cat((mask, torch.zeros_like(mask[:, 1:])), 1))
        torch.testing.assert_close(model(cached), model(changed))
        assert model(cached)["policy_logits"][1].isneginf().all()
        g["Steps"][0]["State"]["OwnDeck"][0]["Count"] = 2
        g["Steps"][0]["State"]["OwnDeck"][1]["Count"] = 4
        g["Steps"][0].update(OppHandIds=["a"], OppDeckCounts=[], ChosenIdx=0)
        g["EventsSeat1"][2].update(EventType=1, SourceCardId="b")
        g["Primary"] = "private"
        torch.testing.assert_close(model.forward_game_trajectory(*inputs_for(g, model.config)), model(changed), atol=0, rtol=0)
        model.unknown_card_id_start = 3
        extra = dict(batch, deck=torch.tensor([[2, 3, 1]] * 2), deck_counts=torch.tensor([[2., 7., 1.]] * 2))
        torch.testing.assert_close(model(extra), model(batch))
        stock, _ = model.encode_starting_decks(torch.tensor([[[3, 2, 0, 1]]]))
        assert not stock[:, :, -5:].any()


@torch.no_grad()
def test_nonzero_difference_survives_cached_deck_v2_export(tmp_path):
    model = tiny(5, 42, True, resource_encoder="difference", **OPTIONS).eval()
    for param in model.resources.parameters():
        param.normal_(std=.2)
    net, files = package(tmp_path, model, prepared=True, expect_resource_encoder="difference")
    assert files["preprocess"].split()[1] == b"deck_v2"
    assert json.loads(files["vocab.json"])["resource_encoder"] == "difference"
    for width in (0, 3):
        batch = inputs_for(action_game(), model.config)[0]
        batch["start_cards"] = torch.tensor([[[1, 1, 0, 1], [2, 1, 1, 2], [4, 1, 2, 3]],
                                             [[3, 2, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]])
        batch["start_rows"] = torch.tensor([1, 0])
        batch["deck"] = torch.tensor([[3, 2, 3], [2, 4, 0]])[:, :width]
        batch["deck_counts"] = torch.ones(2, width)
        batch["tok_zone"][:, 0] = 1
        batch["tok_attrs"][:, 0, 13] = torch.tensor([5., 1.]) / 30
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            expected = Policy(model)(batch)
            encoded = model.encode_starting_decks(batch["start_cards"])
        with torch.jit.optimized_execution(False):
            batch["start_memory"], batch["start_mask"] = net.encode_decks(batch.pop("start_cards"))
            torch.testing.assert_close((batch["start_memory"], batch["start_mask"]), encoded, rtol=0, atol=0)
            policy, values = prepared_inputs(batch, "public_counts")
            torch.testing.assert_close(net(batch), expected, rtol=0, atol=0)
            torch.testing.assert_close(net.values(batch), expected[:, :1], rtol=0, atol=0)
            torch.testing.assert_close(net.prepared_policy(policy), expected, rtol=0, atol=0)
            torch.testing.assert_close(net.prepared_values(values), expected[:, :1], rtol=0, atol=0)
