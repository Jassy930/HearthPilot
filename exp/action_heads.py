"""V4 只按动作的可见描述分组，输出顺序仍由合法动作列表决定。"""

import torch
from torch import nn


def action_groups(info, ids, flags, *, hierarchical=False):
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
    left, right = sorted_keys[:, 1:], sorted_keys[:, :-1]
    changed = (left != right).any(-1)
    if hierarchical:
        kind = (left[..., 0] >> 32) != (right[..., 0] >> 32)
        source = left[..., 0] != right[..., 0]
        target = source | ((left[..., 1] >> 3) != (right[..., 1] >> 3))
        changed = torch.stack((kind, source, target, changed), -1)
        order = order.unsqueeze(-1).expand(-1, -1, 4)
    groups = torch.cat((torch.zeros_like(order[:, :1]), changed.long().cumsum(1)), 1)
    return torch.empty_like(groups).scatter_(1, order, groups)


def group_counts(groups, mask):
    counts = torch.zeros_like(groups).scatter_add_(1, groups, mask.long()).gather(1, groups)
    return counts.clamp_min(1).float()


def split_duplicates(logits, groups, mask):
    return logits.float() - group_counts(groups, mask).log()


def joint_log_probs(scores, groups, mask):
    """每个父节点只归一化其不同的合法子节点，最后将联合概率均分给完全相同的叶子。"""
    parent = torch.cat((torch.zeros_like(groups[..., :1]), groups[..., :-1]), -1)
    valid = mask.unsqueeze(-1).expand_as(groups)
    counts = group_counts(groups, valid)
    maxima = torch.full_like(scores, -torch.inf).scatter_reduce_(
        1, parent, scores.detach().masked_fill(~valid, -torch.inf), "amax")
    centered = (scores - maxima.gather(1, parent)).masked_fill(~valid, 0)
    # 同一子节点在每个后代上重复打分。用双精度累计，降低 CUDA 原子加顺序对 FP32 的影响。
    weights = centered.exp().masked_fill(~valid, 0) / counts
    sums = torch.zeros_like(scores, dtype=torch.float64).scatter_add_(1, parent, weights.double())
    normalizer = sums.gather(1, parent).float().clamp_min(1e-30).log()
    return (centered - normalizer).sum(-1) - counts[..., -1].log()


class HierarchicalPolicy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.context = nn.Linear(2 * width, 12 + 2 * width)
        self.kind = nn.Embedding(12, 2 * width)
        self.target_from_source = nn.Linear(width, width, bias=False)
        self.scale = width ** -.5

    def forward(self, context, kind, source, target, branch, groups, mask):
        # 父级查询只依赖该级的前缀。增加站位或抉择不能改变选中来源和目标的概率。
        state = self.context(context)
        types = state[:, :12].gather(1, kind)
        src_q, tgt_q = (state[:, None, 12:] + self.kind(kind).to(state.dtype)).chunk(2, -1)
        src = (src_q * source).sum(-1, dtype=torch.float32) * self.scale
        tgt = ((tgt_q + self.target_from_source(source)) * target).sum(-1, dtype=torch.float32) * self.scale
        scores = torch.stack((types.float(), src, tgt, branch.float()), -1)
        return joint_log_probs(scores, groups, mask)
