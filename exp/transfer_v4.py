"""用无历史 V3 初始化公开决策网络，单独保留采样教师。"""

from dataclasses import replace

import torch

import train_autostone as auto


def new_branch(key):
    return key.startswith(("hist_", "history_", "deck_", "event_counts.", "public_events.",
                           "pol_interaction.", "pol_query.", "pol_query_norm.")) or ".cross" in key


def scale_branches(model, optimizer, scale):
    # 按迁移时跳过的参数切分，保留原优化器的衰减和其他选项。
    branch = {p for name, p in model.named_parameters() if new_branch(name)}
    for group in list(optimizer.param_groups):
        fresh = [p for p in group["params"] if p in branch]
        if fresh:
            group["params"] = [p for p in group["params"] if p not in branch]
            optimizer.add_param_group(dict(group, params=fresh, lr_scale=scale))


@torch.no_grad()
def initialize(path, vocab, seed, multideck, *, action_head="v3", public_history="counts"):
    old, ids = auto.load_checkpoint(path, "cpu", mask_hand_age=True)
    c = old.config
    if (ids != vocab or c.arch_version != 3 or c.history_mode != "none" or c.use_deck_context
            or c.eot_mask_version != 3 or action_head not in ("v3", "flat", "query")):
        raise ValueError("Transfer requires matching V3 vocabulary, EOT v3, no history and a v3, flat or query policy")
    cfg = replace(c, use_deck_context=multideck, history_layers=1 if multideck else c.history_layers,
                  use_omniscient_critic=False, use_clock_head=False, use_delta_head=False, delta_arch=1,
                  action_head=action_head, public_history=public_history)
    torch.manual_seed(seed)
    model = auto.AutoStoneNet(len(ids) + 1, cfg)
    model.unknown_card_id_start = old.unknown_card_id_start
    # 旧模型的事件编码器和跨注意力从未参与无历史前向。新牌表分支从独立初值开始。
    source = old.state_dict()
    for key, tensor in model.state_dict().items():
        if multideck and new_branch(key):
            continue
        tensor.copy_(source[key])
    if multideck:
        # 初始附加向量与跨注意力输出严格为零，保留到各分支的梯度路径。
        model.history_norm.weight.zero_()
        model.history_norm.bias.zero_()
        model.event_counts.weight.zero_()
        model.event_counts.bias.zero_()
        for block in model.state_blocks:
            block.cross.kv.bias.zero_()
            block.cross.out.bias.zero_()
        if action_head in ("flat", "query"):
            # 相同描述的动作仍按 D2 平分组内概率。
            model.pol_interaction.weight.zero_()
        if action_head == "query":
            model.pol_query.out.weight.zero_()
            model.pol_query.out.bias.zero_()
        if public_history == "recent":
            model.public_events.output[-1].weight.zero_()
        elif public_history in ("turns", "decay"):
            model.public_events.weight.zero_()
    return model
