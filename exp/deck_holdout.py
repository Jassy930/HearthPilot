"""按整副牌的相似组隔离训练对局，或生成不与训练池相连的独立评测牌池。"""

import argparse
import json
from pathlib import Path

from deck_pool import decode_deck, read_holdout, read_plans, similar_groups
from duel_report import training_pairs


def held_seeds(pairs, decks, representatives, archetypes):
    labels = {name: name.rsplit(" #", 1)[0] for name in decks}
    missing = (set(representatives) - decks.keys()) | (set(archetypes) - set(labels.values()))
    if missing:
        raise ValueError(f"Unknown holdout selection: {sorted(missing)}")
    groups = similar_groups(decks)
    held = {groups[d] for d, name in labels.items() if d in representatives or name in archetypes}
    seeds = sorted(s for s, (a, b) in pairs.items() if groups[a] in held or groups[b] in held)
    if not seeds or len(seeds) == len(pairs):
        raise ValueError("Expected both held-out and retained matches")
    return seeds


def independent_pool(decks, codes):
    # 联合分组使两套候选牌之间的传递关系也能阻断近似泄漏。
    extra = {f"unclassified #{i}": decode_deck(code) for i, code in enumerate(codes, 1)}
    if extra.keys() & decks.keys():
        raise ValueError("Evaluation labels collide with training labels")
    groups = similar_groups(decks | extra)
    excluded = {groups[d] for d in decks}
    # 每组取输入中第一套，编号是本地序号，权重 1 表示均匀采样。
    selected = []
    for i, (label, code) in enumerate(zip(extra, codes, strict=True), 1):
        if groups[label] not in excluded:
            selected.append(f"{i}\tunclassified\t1\t{code}")
            excluded.add(groups[label])
    if len(selected) < 2:
        raise ValueError("Need at least two independent evaluation groups")
    return "id\tarchetype\tgames\tcode\n" + "\n".join(selected) + "\n"


def public_population(paths, held):
    train = training_pairs(paths, {}, (), held)
    used = {label for pair in train.values() for label in pair}
    return {row["Label"]: row["Code"] for path in paths
            for row in json.loads(path.read_text(encoding="utf-8"))["Decks"] if row["Label"] in used}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, nargs="+", required=True, help="各批次的完整 plan.json")
    parser.add_argument("--group", action="append", default=[], help="近似组内任一排表标签，可重复")
    parser.add_argument("--archetype", action="append", default=[], help="完整流派名，可重复")
    parser.add_argument("--external", type=Path, help="给定名字到牌码的 JSON 字典，改为输出独立牌池 TSV")
    parser.add_argument("--population", action="store_true", help="只导出实际训练用的公开候选牌表")
    parser.add_argument("--holdout-seeds", type=Path, help="从公开候选中排除留出种子，须与训练时一致")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.holdout_seeds and not args.population:
        parser.error("--holdout-seeds requires --population")
    if args.population:
        if args.external or args.group or args.archetype:
            parser.error("Use the training split for --population")
        output = json.dumps(public_population(args.training, read_holdout(args.holdout_seeds)), ensure_ascii=False) + "\n"
    elif args.external:
        if args.group or args.archetype:
            parser.error("External pools exclude the entire training pool")
        decks = {}
        read_plans(args.training, decks)
        source = json.loads(args.external.read_text(encoding="utf-8"))
        output = independent_pool(decks, list(source.values()))
    else:
        decks = {}
        pairs = read_plans(args.training, decks)
        output = json.dumps(held_seeds(pairs, decks, args.group, args.archetype)) + "\n"
    with args.out.open("x", encoding="utf-8") as f:
        f.write(output)


if __name__ == "__main__":
    main()
