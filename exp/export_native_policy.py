"""离线导出策略网络及真实轨迹的对照数据，供 C++ 独立执行。"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from action_heads import action_groups, group_counts
from autostone_fast_inference import _serving_model, prepare_policy_rows, strict_value_history
from autostone_gpu_server import prev_turns_prefix_length
from check_matchups import read_shard
from distill_aux import TASKS
from multideck import add_context, check_public_turns, load_decks, public_kind
from train_autostone import (
    ACTION_HEADS, CARD_INITS, PUBLIC_HISTORIES, RESOURCE_ENCODERS, V4_SIZES, add_hand_age_option, clock_metrics_from_logits,
    encode_events, encode_state, eot_mask_tag_ids, load_checkpoint, pack_history, pack_states,
)


class Policy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        out = self.model(batch)
        return torch.cat((out["value_logit"][:, None], out["policy_logits"]), dim=1)

    def values(self, batch):
        return self.model(batch)["value_logit"][:, None]

    def encode_decks(self, start_cards):
        return self.model.encode_starting_decks(start_cards)

    def prepared_policy(self, batch):
        out = self.model.score_states(batch, None, None, None, prepared="policy")
        return torch.cat((out["value_logit"][:, None], out["policy_logits"]), dim=1)

    def prepared_values(self, batch):
        out = self.model.score_states(batch, None, None, None, prepared="values")
        return out["value_logit"][:, None]

    def _group(self, batch, clock):
        out = self.model(batch, return_rep=True)
        rep = out["state_rep"]
        root = batch["root_indices"]
        n = rep.size(0) - root.size(0)
        tokens = ()
        if self.model.delta_xattn is not None:
            tok, mask = out["tok_rep"], out["tok_mask"]
            tokens = (tok[root], mask[root], tok[n:], mask[n:])
        adv = self.model.predict_delta_adv(rep[root], rep[n:], *tokens)
        result = [adv, out["value_logit"][n:]]
        if clock:
            logits = self.model.predict_clock(rep)
            metrics = clock_metrics_from_logits(logits["goldfish_logits"], logits["survival_logits"])
            result.extend((metrics.goldfish_expected, metrics.survival_expected, metrics.pwin_race))
        return torch.cat(result)

    def delta(self, batch):
        return self._group(batch, False)

    def clock(self, batch):
        return self._group(batch, True)

    # 交叉注意力在整批没有实体时跳过归约，trace 需要保留这个独立分支。
    def delta_empty(self, batch):
        return self.delta(batch)

    def clock_empty(self, batch):
        return self.clock(batch)


def prepared_inputs(batch, mode):
    """导出时按 flat_v1 构造同形状对照，不改变普通方法的样本或历史。"""
    values = {k: v for k, v in batch.items() if not k.startswith(("ev_", "act_"))}
    if mode not in ("counts", "public_counts"):
        width, dtype = {"recent": (32, np.int64), "turns": (256, np.float32), "decay": (32, np.float64)}[mode]
        meta = batch["ev_meta"].cpu().numpy()
        summary = np.zeros((len(meta), width), dtype=dtype)
        for row, events, size in zip(summary, meta, batch["ev_lengths"].tolist()):
            events = events[:size]
            events = events[public_kind(events[:, 0])]
            if not len(events):
                continue
            codes = events[:, 0] + 16 * events[:, 1]
            if mode == "recent":
                recent = codes[-32:]
                row[-len(recent):] = recent
            elif mode == "turns":
                age = events[:, 4].max() - events[:, 4]
                np.add.at(row, (32 * age + codes)[age < 8], 1)
            else:
                for code in codes:
                    if code % 16 == 6:
                        row *= .5
                    row[code] += 1
        values["public_summary"] = torch.from_numpy(summary).to(batch["dense"].device)
    policy = {**values, **{k: v for k, v in batch.items() if k.startswith("act_")}}
    groups = action_groups(batch["act_info"], batch["act_ids"], batch["act_flags"])
    mask = batch["act_mask"]
    policy["duplicate_counts"] = group_counts(groups, mask).masked_fill(~mask, 1)
    return policy, values


@torch.no_grad()
def export(checkpoint, rollout, out, *, device="cuda", expect_student=None, mask_hand_age=False,
           expect_action_head=None, expect_resource_encoder=None, expect_public_history=None, expect_aux_task=None,
           expect_card_init=None, expect_combat_bias=None, expect_bound_attacks=None, expect_v4_size=None, prepared=False,
           expect_deck_summary=None):
    model, vocab = load_checkpoint(checkpoint, device, mask_hand_age=mask_hand_age)
    model.eval().requires_grad_(False)
    cfg = model.config
    prepared = (prepared and cfg.use_deck_context and (cfg.action_head in ("flat", "query") or cfg.deck_summary)
                and model.unknown_card_id_start is None)
    if expect_deck_summary is not None and cfg.deck_summary != expect_deck_summary:
        raise ValueError(f"Expected deck_summary={expect_deck_summary}, got {cfg.deck_summary}")
    if expect_card_init is not None and (cfg.card_init or "none") != expect_card_init:
        raise ValueError(f"Expected card initialization {expect_card_init}, got {cfg.card_init}")
    if expect_action_head is not None and cfg.action_head != expect_action_head:
        raise ValueError(f"Expected action head {expect_action_head}, got {cfg.action_head}")
    if expect_combat_bias is not None and cfg.combat_bias != expect_combat_bias:
        raise ValueError(f"Expected combat bias {expect_combat_bias}, got {cfg.combat_bias}")
    if expect_bound_attacks is not None and cfg.bound_attacks != expect_bound_attacks:
        raise ValueError(f"Expected bound_attacks={expect_bound_attacks}, got {cfg.bound_attacks}")
    if expect_v4_size is not None and cfg.v4_size != expect_v4_size:
        raise ValueError(f"Expected v4_size={expect_v4_size}, got {cfg.v4_size}")
    if expect_resource_encoder is not None and cfg.resource_encoder != expect_resource_encoder:
        raise ValueError(f"Expected resource encoder {expect_resource_encoder}, got {cfg.resource_encoder}")
    if expect_public_history is not None and cfg.public_history != expect_public_history:
        raise ValueError(f"Expected public history {expect_public_history}, got {cfg.public_history}")
    if expect_aux_task is not None and (cfg.aux_task or "none") != expect_aux_task:
        raise ValueError(f"Expected auxiliary task {expect_aux_task}, got {cfg.aux_task}")
    if cfg.aux_task:
        del model.aux_head
    if expect_student is not None:
        actual = "multideck" if cfg.use_deck_context else "base"
        if actual != expect_student or cfg.use_omniscient_critic or cfg.use_delta_head or cfg.history_mode != "none":
            raise ValueError(f"Checkpoint does not match requested student {expect_student}")
    if (cfg.arch_version != 3 or cfg.max_events != 256
            or (cfg.dense_dim, cfg.tok_attr_dim, cfg.max_comp, cfg.event_delta_dim) != (128, 44, 6, 6)):
        raise ValueError("Expected V3 with V8.2 wire dimensions and a 256-event window")

    def autocast():
        return torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False)

    # 只取当前视角公开的模型输入，不导出训练用的全知特征。
    sizes = (1, 8, 32, 128, 256, 512)
    rows = []
    if cfg.use_deck_context:
        decks = load_decks([rollout.parent], vocab)
        histories, history_rows, cursors = [], [], []
    for line in read_shard(rollout):
        game = json.loads(line)
        if cfg.public_history != "counts":
            check_public_turns(game, public_history=cfg.public_history)
        if cfg.history_mode != "none" or cfg.use_deck_context:
            events = {seat: encode_events(game[f"EventsSeat{seat}"], vocab) for seat in (1, 2)}
        if cfg.use_deck_context:
            base = len(histories)
            histories.extend(events.values())
        for step in game["Steps"]:
            if len(step["Actions"]) > 1:
                row = encode_state(step, vocab, config=cfg)
                if cfg.history_mode != "none" or cfg.use_deck_context:
                    cursor = step["EventCursor"]
                    history = events[step["Seat"]]
                    if not 0 <= cursor <= len(history["ev_src"]):
                        raise ValueError("Invalid event cursor in rollout")
                if cfg.use_deck_context:
                    row["start_cards"] = decks[game["Primary" if step["Seat"] == game["Seat"] else "Opponent"]]
                    history_rows.append(base + step["Seat"] - 1)
                    cursors.append(cursor)
                elif cfg.history_mode != "none":
                    start = max(0, cursor - cfg.max_events)
                    if cfg.history_mode == "prev_turns":
                        cursor = start + prev_turns_prefix_length(np.asarray(history["ev_meta"][start:cursor]))
                    row.update({k: v[start:cursor] for k, v in history.items()})
                rows.append(row)
            if len(rows) == sizes[-1]:
                break
        if len(rows) == sizes[-1]:
            break
    if len(rows) < 8:
        raise ValueError("Need at least eight decisions with multiple actions")
    global_ids, eot_ids = eot_mask_tag_ids(vocab, cfg)
    rows = prepare_policy_rows(rows, cfg, global_ids)
    serving, _ = _serving_model(model, device)
    if serving is None:
        raise ValueError("Embedding table exceeds the fast serving limit")
    if cfg.history_mode == "prev_turns":
        # 客户端最多发 256 条事件，服务已截到上一回合，图中无需再截一次。
        serving.config = replace(cfg, history_mode="full")

    def pack(size):
        batch = pack_states(rows[:size], device, config=cfg)
        if cfg.use_deck_context:
            add_context((batch, pack_history(histories, device), torch.tensor(history_rows[:size], device=device),
                         torch.tensor(cursors[:size], device=device)), rows[:size], public_history=cfg.public_history)
            if cfg.public_history != "counts":
                width = int(batch["ev_lengths"].max())
                batch["ev_meta"] = batch["ev_meta"][:, :width].contiguous()
                batch["ev_src"] = batch["ev_meta"].new_zeros((size, width))
                batch["ev_tgt"] = torch.zeros_like(batch["ev_src"])
                batch["ev_delta"] = batch["dense"].new_zeros((size, width, 6))
        elif cfg.history_mode != "none":
            batch.update(pack_history(rows[:size], device))
        return batch

    # 固定权重下，组件只依赖卡号和角色，动作未指向实体时的向量只依赖卡号。
    with autocast():
        ids = torch.arange(model.card_delta.num_embeddings, device=device)
        roles = torch.arange(model.comp_role_emb.num_embeddings, device=device)
        components = serving.embed_components(ids[:, None], roles).flatten(0, 1).contiguous()
        pointers = serving.embed_pointer(ids).contiguous()
    serving.embed_components = lambda ids, role: torch.nn.functional.embedding(ids * roles.numel() + role, components)
    serving.embed_pointer = lambda ids: torch.nn.functional.embedding(ids, pointers)
    torch._C._jit_set_autocast_mode(False)
    with autocast():
        example = (pack(8),)
        methods = {"forward": example, "values": example}
        if cfg.use_deck_context:
            cards = example[0].pop("start_cards")
            methods["encode_decks"] = (cards,)
            example[0]["start_memory"], example[0]["start_mask"] = serving.encode_starting_decks(cards)
        if prepared:
            policy, values = prepared_inputs(example[0], cfg.public_history)
            methods.update(prepared_policy=(policy,), prepared_values=(values,))
        if cfg.use_delta_head:
            group = dict(example[0], root_indices=torch.arange(6, device=device) % 2)
            empty = {k: v[:, :0] if k.startswith(("tok_", "act_")) else v for k, v in group.items()}
            methods.update(delta=(group,), delta_empty=(empty,))
            if cfg.use_clock_head:
                methods.update(clock=(group,), clock_empty=(empty,))
        trace = torch.jit.trace_module(Policy(serving).eval(), methods, check_trace=False)
    trace = torch.jit.freeze(trace, preserved_attrs=list(methods), optimize_numerics=False)
    for name in methods.keys() - {"forward", "values"}:
        with autocast():
            expected = getattr(Policy(model), name)(*methods[name])
        with torch.jit.optimized_execution(False):
            torch.testing.assert_close(getattr(trace, name)(*methods[name]), expected, rtol=0, atol=0)
    out.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        if size > len(rows):
            break
        batch = pack(size)
        with autocast():
            expected = Policy(model)(batch)
        # JIT 的二次优化会改变多组件卡牌的 BF16 结果。C++ 回放也必须关闭。
        with torch.jit.optimized_execution(False):
            if cfg.use_deck_context:
                cards = batch.pop("start_cards")
                batch["start_memory"], batch["start_mask"] = trace.encode_decks(cards)
            torch.testing.assert_close(trace(batch), expected, rtol=0, atol=0)
            torch.testing.assert_close(trace.values(batch), expected[:, :1], rtol=0, atol=0)
            if prepared:
                policy, values = prepared_inputs(batch, cfg.public_history)
                torch.testing.assert_close(trace.prepared_policy(policy), expected, rtol=0, atol=0)
                torch.testing.assert_close(trace.prepared_values(values), expected[:, :1], rtol=0, atol=0)
        torch.save({k: v.cpu() for k, v in dict(batch, expected=expected).items()}, out / f"batch-{size}.pt")
        print(f"batch={size} tokens={batch['tok_ids'].size(1)} actions={batch['act_info'].size(1)}")
    # 将协议和掩码与权重放在同一个文件，服务只声明已实现的推理接口。
    info = dict(vocab=vocab, arch_version=3, dense_dim=128, tok_attr_dim=44, max_comp=6,
                history_mode=cfg.history_mode, static_weights=True, has_delta_head="delta" in methods, has_clock_head="clock" in methods)
    if cfg.use_deck_context:
        info["use_deck_context"] = True
    if cfg.mask_hand_age:
        info["mask_hand_age"] = True
    info.update(cfg.variants())
    version = cfg.eot_mask_version if cfg.mask_eot_dead_features else 0
    mode = "deck_v1" if cfg.use_deck_context else cfg.history_mode
    if not cfg.use_deck_context and strict_value_history(cfg):
        mode = "none_v2"
    if cfg.public_history != "counts":
        mode = "deck_v2"
        info["history_mode"] = "public"  # 禁用只按当前状态缓存、会略过历史的旧客户端路径。
    tags = [version, mode, len(vocab), cfg.ev_type_vocab,
            len(global_ids), *sorted(global_ids), len(eot_ids), *sorted(eot_ids)]
    files = {"vocab.json": json.dumps(info), "preprocess": " ".join(map(str, tags))}
    if prepared:
        files["prepared"] = "flat_v1 " + cfg.public_history
    torch.jit.save(trace, str(out / "policy.pt"), _extra_files=files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_hand_age_option(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="与目标服务设备一致")
    parser.add_argument("--expect-student", choices=("base", "multideck"), help="核对 B/C 学生类型后再导出")
    parser.add_argument("--expect-v4-size", choices=V4_SIZES, help="核对多牌组主干规模")
    parser.add_argument("--expect-action-head", choices=ACTION_HEADS, help="核对训练检查点的动作头")
    parser.add_argument("--expect-deck-summary", action=argparse.BooleanOptionalAction, help="核对本人牌表摘要分支")
    parser.add_argument("--expect-combat-bias", action=argparse.BooleanOptionalAction, help="核对是否启用攻血差偏置")
    parser.add_argument("--expect-bound-attacks", action=argparse.BooleanOptionalAction, help="核对归一化前的攻击限幅")
    parser.add_argument("--expect-resource-encoder", choices=RESOURCE_ENCODERS, help="核对剩余牌库编码方式")
    parser.add_argument("--expect-public-history", choices=PUBLIC_HISTORIES, help="核对公开历史编码方式")
    parser.add_argument("--expect-aux-task", choices=("none", *TASKS), help="核对仅训练使用的辅助监督")
    parser.add_argument("--expect-card-init", choices=("none", *CARD_INITS), help="核对是否使用本地卡牌初始化")
    parser.add_argument("--prepared", action="store_true", help="为兼容的多牌组模型附加原生预处理方法")
    args = parser.parse_args()
    export(args.checkpoint, args.rollout, args.out, device=args.device, expect_student=args.expect_student,
           mask_hand_age=args.mask_hand_age, expect_v4_size=args.expect_v4_size,
           expect_action_head=args.expect_action_head, expect_resource_encoder=args.expect_resource_encoder,
           expect_public_history=args.expect_public_history, expect_aux_task=args.expect_aux_task,
           expect_card_init=args.expect_card_init, expect_combat_bias=args.expect_combat_bias,
           expect_bound_attacks=args.expect_bound_attacks, expect_deck_summary=args.expect_deck_summary,
           prepared=args.prepared)
