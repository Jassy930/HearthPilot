"""V4 只按动作的可见描述分组，输出顺序仍由合法动作列表决定。"""

import torch


def action_groups(info, ids, flags):
    kind, src, tgt, pos, choice = info.unbind(-1)
    src = torch.where(src > 0, src, -ids[..., 0])
    tgt = torch.where(tgt > 0, tgt, -ids[..., 1])
    has_target, own, enemy, board = flags.long().unbind(-1)
    # wire 和训练张量的原始字段均为 int32，可逐位拼接成 int64，不截断负位置或回退卡号。
    keys = torch.stack(((kind << 32) | (src & 0xffffffff),
                        16 * tgt + 8 * has_target + 4 * own + 2 * enemy + board,
                        (pos << 32) | (choice & 0xffffffff)), -1)
    order = keys[..., -1].argsort(dim=1)
    for i in (1, 0):
        column = keys[..., i].gather(1, order)
        order = order.gather(1, column.argsort(dim=1, stable=True))
    sorted_keys = keys.gather(1, order.unsqueeze(-1).expand_as(keys))
    changed = (sorted_keys[:, 1:] != sorted_keys[:, :-1]).any(-1)
    groups = torch.cat((torch.zeros_like(order[:, :1]), changed.long().cumsum(1)), 1)
    return torch.empty_like(groups).scatter_(1, order, groups)


def split_duplicates(logits, groups, mask):
    counts = torch.zeros_like(groups).scatter_add_(1, groups, mask.long()).gather(1, groups)
    return logits.float() - counts.clamp_min(1).float().log()
