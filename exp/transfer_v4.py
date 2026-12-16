"""用无历史 V3 初始化公开决策网络，单独保留采样教师。"""

from dataclasses import replace

import torch

import train_autostone as auto


def new_branch(key, *, multideck=True):
    if not multideck:
        return key.startswith("pol_interaction.")
    return key.startswith(("hist_", "history_", "deck_", "event_counts.", "public_events.",
                           "pol_interaction.", "pol_query.", "pol_query_norm.")) or ".cross" in key


@torch.no_grad()
def expand_to_m(model):
    """在 CPU 上就地扩展 S，保留已有参数、统计和随机流。"""
    if model.config.v4_size != "s":
        raise ValueError("Expansion to V4-M requires a V4-S backbone")
    cfg = replace(model.config, **auto.V4_SIZES["m"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x54)
        for blocks, depth, cross in ((model.history_blocks, cfg.history_layers, False),
                                     (model.state_blocks, cfg.state_layers, True)):
            for _ in range(len(blocks), depth):
                block = auto.PreLNBlock(cfg, cross=cross)
                # Pre-LN 的每个残差分支只清零最后的投影，首步仍能更新这些投影。
                outputs = [block.attn.out, block.ffn[-1]]
                if cross:
                    block.cross.kv.bias.zero_()
                    outputs.append(block.cross.out)
                for layer in outputs:
                    layer.weight.zero_()
                    layer.bias.zero_()
                blocks.append(block.train(model.training))
    model.config = cfg


def scale_branches(model, optimizer, scale):
    # 按迁移时跳过的参数切分，保留原优化器的衰减和其他选项。
    branch = {p for name, p in model.named_parameters() if new_branch(name, multideck=model.config.use_deck_context)}
    if model.config.v4_size == "m":
        # 牌表块已全部归入新增分支。新增局面块的自注意力、前馈和归一化也没有 V3 来源。
        for block in model.state_blocks[auto.V4_SIZES["s"]["state_layers"]:]:
            branch.update(block.parameters())
    for group in list(optimizer.param_groups):
        fresh = [p for p in group["params"] if p in branch]
        if fresh:
            group["params"] = [p for p in group["params"] if p not in branch]
            optimizer.add_param_group(dict(group, params=fresh, lr_scale=scale))


@torch.no_grad()
def initialize(path, vocab, seed, multideck, *, action_head="v3", public_history="counts"):
    old, ids = auto.load_checkpoint(path, "cpu", mask_hand_age=True)
    if ids != vocab:
        raise ValueError("Transfer requires matching vocabulary")
    return public_student(old, multideck, action_head=action_head, public_history=public_history, seed=seed)


@torch.no_grad()
def public_student(old, multideck, *, action_head, public_history="counts", seed=None, deck_summary=False):
    c = old.config
    if (not c.mask_hand_age or c.arch_version != 3 or c.history_mode != "none" or c.use_deck_context
            or c.eot_mask_version != 3 or c.action_head != "v3" or action_head not in ("v3", "flat", "query")):
        raise ValueError("Transfer requires masked hand ages, EOT v3 and a no-history V3 source with a v3 head")
    cfg = replace(c, use_deck_context=multideck, history_layers=1 if multideck else c.history_layers,
                  use_omniscient_critic=False, use_clock_head=False, use_delta_head=False, delta_arch=1,
                  action_head=action_head, public_history=public_history, deck_summary=deck_summary)
    if seed is not None:
        torch.manual_seed(seed)
    model = auto.AutoStoneNet(len(old.sem_emb), cfg)
    model.unknown_card_id_start = old.unknown_card_id_start
    # 旧模型的事件编码器和跨注意力从未参与无历史前向。新牌表分支从独立初值开始。
    source = old.state_dict()
    for key, tensor in model.state_dict().items():
        if new_branch(key, multideck=multideck):
            continue
        tensor.copy_(source[key])
    if action_head in ("flat", "query"):
        # 相同描述的动作仍按 D2 平分组内概率。
        model.pol_interaction.weight.zero_()
    if multideck:
        # 初始附加向量与跨注意力输出严格为零，保留到各分支的梯度路径。
        model.history_norm.weight.zero_()
        model.history_norm.bias.zero_()
        model.event_counts.weight.zero_()
        if deck_summary:
            model.hist_proj.weight.zero_()
        else:
            model.event_counts.bias.zero_()
        for block in model.state_blocks:
            block.cross.kv.bias.zero_()
            block.cross.out.bias.zero_()
        if action_head == "query":
            model.pol_query.out.weight.zero_()
            model.pol_query.out.bias.zero_()
        if public_history == "recent":
            model.public_events.output[-1].weight.zero_()
        elif public_history in ("turns", "decay"):
            model.public_events.weight.zero_()
    return model
