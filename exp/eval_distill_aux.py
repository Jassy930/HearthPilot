"""单独检查训练辅助头的校准。仅加载训练检查点，不参与策略评测或原生服务。"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

import distill_aux
from distill_data import prepare_data
from deck_pool import read_holdout
from multideck import load_decks
import train_autostone as auto


class Calibration:
    def __init__(self, device):
        self.bins = torch.zeros(10, 5, dtype=torch.float64, device=device)

    def add(self, logits, labels):
        valid = labels >= 0
        target = labels.clamp_min(0).float()
        p = logits.sigmoid()
        nll = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        fields = torch.stack((valid, p, target, (p - target).square(), nll), -1)
        index = (p * 10).long().clamp_max(9).flatten()
        values = fields.masked_fill(~valid.unsqueeze(-1), 0.).reshape(-1, 5)
        self.bins.scatter_add_(0, index[:, None].expand_as(values), values.double())

    def metrics(self):
        bins = self.bins.cpu()
        count, prob, positives, brier, nll = bins.sum(0).tolist()
        if not count:
            return dict(count=0, positives=0, prevalence=None, predicted=None, brier=None, nll=None, ece10=None)
        ece = (bins[:, 1] - bins[:, 2]).abs().sum().item() / count
        return dict(count=int(count), positives=int(positives), prevalence=positives / count,
                    predicted=prob / count, brier=brier / count, nll=nll / count, ece10=ece)


@torch.no_grad()
def evaluate(model, vocab, entries, args):
    task = model.config.aux_task
    if not task or not entries:
        raise ValueError("Need a checkpoint with an auxiliary head and a nonempty split")
    model.eval()
    labeled = states = 0
    labels = distill_aux.label_args(args, task, vocab)
    names = distill_aux.SCALARS.get(task)
    scores = {name: Calibration(args.device) for name in names or ("all_cards", "top_card")}
    roles = ("main", "companion", "sideboard") if task == "resources" else ()
    scores.update({name: Calibration(args.device) for name in roles})
    for group in auto.batches(entries, args.batch_games):
        inputs, targets = auto.trajectory_batch(auto.load_indexed_games(group), vocab, args.device,
                                                labels, config=model.config)
        states += len(targets["outcome"])
        labeled += targets["aux_rows"]
        if not targets["aux_rows"]:
            continue
        with auto.autocast(args):
            output = model(inputs[0], return_rep=True)
            logits = distill_aux.logits(model, output, labels)
        y = targets["aux_labels"]
        if names:
            for i, name in enumerate(names):
                scores[name].add(logits[:, i], y[:, i])
        else:
            scores["all_cards"].add(logits, y)
            top = logits.masked_fill(y < 0, -torch.inf).argmax(1, keepdim=True)
            scores["top_card"].add(logits.gather(1, top), y.gather(1, top))
            if roles:
                role = inputs[0]["start_cards"][inputs[0]["start_rows"], :, 3]
                for i, name in enumerate(roles, 1):
                    scores[name].add(logits, y.masked_fill(role != i, -1))
    metrics = {name: score.metrics() for name, score in scores.items()}
    if not names and not roles:
        metrics["candidates"] = len(labels.columns)
    return dict(**model.config.variants(), games=len(entries), states=states, labeled=labeled, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--offline-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--data-index", type=Path)
    parser.add_argument("--holdout-seeds", type=Path)
    parser.add_argument("--split", choices=("val", "holdout"), default="val")
    parser.add_argument("--batch-games", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.set_defaults(in_turn_vf_weight=.25, eot_vf_weight=2.5, turn0_weight=1.5, evaluate=True)
    args = parser.parse_args()
    if args.batch_games < 1:
        parser.error("--batch-games must be positive")
    # 只读元数据。禁止临时把已训练的局改标成留出局。
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    held = saved.get("aux_holdout", saved.get("settings", {}).get("source", {}).get("held"))
    if held != sorted(read_holdout(args.holdout_seeds)):
        raise ValueError("Calibration requires the holdout seeds recorded during training")
    del saved
    model, vocab = auto.load_checkpoint(args.checkpoint, args.device)
    args.decks = load_decks(args.offline_dirs, vocab)
    _, val, held, _ = prepare_data(args, model, keep_stats=True)
    metrics = evaluate(model, vocab, val if args.split == "val" else held, args)
    print(json.dumps(dict(split=args.split, **metrics), allow_nan=False))


if __name__ == "__main__":
    main()
