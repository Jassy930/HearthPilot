"""V4 只按动作的可见描述分组，输出顺序仍由合法动作列表决定。"""

import torch


def action_groups(info, ids, flags):
    kind, src, tgt, pos, choice = info.unbind(-1)
    src = torch.where(src > 0, src, -ids[..., 0])
    tgt = torch.where(tgt > 0, tgt, -ids[..., 1])
    has_target, own, enemy, board = flags.long().unbind(-1)
    # 未知目标与无目标必须分开。其余标志与站位和抉择一同区分末级分支。
    keys = torch.stack((kind, src, 2 * tgt + has_target, pos, choice, own + 2 * enemy + 4 * board), -1)
    # 按列稳定排序，避免构造 [批量, 动作数, 动作数] 及假定卡号或分支数上限。
    order = keys[..., -1].argsort(dim=1)
    for i in range(4, -1, -1):
        column = keys[..., i].gather(1, order)
        order = order.gather(1, column.argsort(dim=1, stable=True))
    sorted_keys = keys.gather(1, order.unsqueeze(-1).expand_as(keys))
    changed = (sorted_keys[:, 1:] != sorted_keys[:, :-1]).any(-1)
    groups = torch.cat((torch.zeros_like(order[:, :1]), changed.long().cumsum(1)), 1)
    return torch.empty_like(groups).scatter_(1, order, groups)


def split_duplicates(logits, groups, mask):
    counts = torch.zeros_like(groups).scatter_add_(1, groups, mask.long()).gather(1, groups)
    return logits.float() - counts.clamp_min(1).float().log()
