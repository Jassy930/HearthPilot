"""只对齐本人起始牌表与当前已知余量。两次快照的净差不能识别实际消耗。"""

import torch
from torch import nn
from torch.nn import functional as F


def pack_stock(memory, ids, counts, roles):
    # 静态编码可能是 BF16。按字节保存卡号，避免相邻卡号舍入为同一张牌。
    ids = ids.masked_fill((roles != 1) & (roles != 2), 0)
    fields = [(ids >> shift) & 255 for shift in (0, 8, 16, 24)]
    stock = torch.stack([*fields, counts.masked_fill(ids == 0, 0)], -1)
    return torch.cat((memory, F.pad(stock.to(memory.dtype), (0, 0, 1, 0))), -1)


def paired_counts(stock, known, batch):
    low, mid, high, top, start = stock[:, 1:].long().unbind(-1)
    initial = low + (mid << 8) + (high << 16) + (top << 24)
    current = batch["deck_counts"].masked_fill(known == 0, 0).clamp_min(0).long()
    # 同号主牌、同伴及多条已知量各自合并，开销只取决于两张表的宽度。
    ids, order = torch.cat((initial, known), 1).sort(1)
    first = F.pad(ids[:, 1:] != ids[:, :-1], (1, 0), value=True)
    group = first.long().cumsum(1) - 1
    keys = torch.zeros_like(ids).scatter_add_(1, group, ids * first)

    def combine(values):
        return torch.zeros_like(ids).scatter_add_(1, group, values.gather(1, order)).float()

    before = combine(torch.cat((start, torch.zeros_like(current)), 1))
    now = combine(torch.cat((torch.zeros_like(start), current), 1))
    weights = torch.stack((before, now, (before - now).relu(), (now - before).relu()), -1)
    totals = weights.sum(1)
    hero = batch["tok_mask"] & batch["tok_zone"].eq(1)
    present = hero.any(1)
    size = (batch["tok_attrs"][:, :, 13].masked_fill(~hero, 0).sum(1) * 30).round()
    gap = (size - totals[:, 1]) * present
    return keys, weights, torch.cat((totals, torch.stack((gap.relu(), (-gap).relu(), present), 1)), 1)


class ResourceDifference(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.channels = nn.Parameter(torch.zeros(4, width))
        self.scalars = nn.Parameter(torch.zeros(7, width))

    def forward(self, cards, weights, totals):
        pooled = torch.bmm(weights.transpose(1, 2), cards) / totals[:, :4, None].clamp_min(1).sqrt()
        return (pooled * self.channels).sum(1) + totals.log1p() @ self.scalars
