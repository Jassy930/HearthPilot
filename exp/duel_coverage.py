"""独立构筑与训练排表的静态覆盖。只读清单、公开卡表和导出词表，不读取胜负或模型张量。"""
import argparse
from collections import Counter
import csv
from itertools import chain, combinations
import json
from pathlib import Path
import re
from zipfile import ZipFile

from build_v82_embeddings import clean_card_text
from deck_pool import read_plan
from duel_report import check_paired_inputs, population, training_pairs


def vocabulary(path, known, cards):
    with ZipFile(path) as archive:
        name, = (n for n in archive.namelist() if n.endswith("/extra/vocab.json"))
        info = json.loads(archive.read(name))
        _, mode, rows, *_ = archive.read(name.removesuffix("vocab.json") + "preprocess").split()
    vocab = info["vocab"]
    if not vocab or int(rows) != len(vocab) or sorted(vocab.values()) != list(range(1, len(vocab) + 1)):
        raise ValueError("Expected distinct positive vocabulary rows")
    # 旧模型没有 card_init 元数据，不能从缺省值反推固定语义向量的来源。
    return vocab, dict(rows=len(vocab), train_oov=len(known - vocab.keys()), external_oov=len(cards - vocab.keys()),
                       mode=mode.decode(), card_init=info.get("card_init"), max_comp=info.get("max_comp"))


def inventory(decks):
    main = {c for d in decks for c in d.main}
    side = {c for d in decks for _, c in d.sideboards}
    return main, side, main | side


def new_slots(deck, known):
    return sum(n for c, n in deck.main.items() if c not in known)


def pairs(deck):
    # 每副牌中两个不同卡号只计一次，重复张数另在 slots 里计。
    return combinations(sorted(deck.main), 2)


def prior_support(decks, public):
    prior = Counter(no_candidate=0, absent=0, constant_positive=0, variable=0)
    for deck in decks:
        pool = [d for d in public if d.hero_class == deck.hero_class]
        prior["no_decks" if not pool else "single_decks" if len(pool) == 1 else "multi_decks"] += 1
        for c, n in deck.main.items():
            counts = {d.main[c] for d in pool}
            # DeckInference 首次看到此卡时，同职业所有候选张数一致就不会改变相对概率。
            if not counts:
                prior["no_candidate"] += n
            elif counts == {0}:
                prior["absent"] += n
            elif len(counts) == 1:
                prior["constant_positive"] += n
            else:
                prior["variable"] += n
    return prior


def coverage(train, external, public):
    main, side, known = inventory(train)
    other, extra, all_other = inventory(external)
    report = dict(train=dict(decks=len(train), main=len(main), side=len(side), union=len(known)),
                  external=dict(decks=len(external), main=len(other), side=len(extra), union=len(all_other)),
                  new_ids=dict(main_vs_main=len(other - main), side_vs_side=len(extra - side),
                               union_vs_union=len(all_other - known)))
    for role in ("companions", "sideboards"):
        old = {key for d in train for key in getattr(d, role)}
        links = Counter(key for d in external for key in getattr(d, role).elements())
        report[role] = dict(train_links=len(old), external_links=len(links),
                            slots=links.total(), new_links=len(links.keys() - old))

    seen = {p for d in train for p in pairs(d)}
    slots, combos = Counter(), Counter()
    for deck in external:
        slots["main"] += deck.main.total()
        novel = new_slots(deck, known)
        slots["new_any_role"] += novel
        slots["decks_with_new"] += int(novel > 0)
        # AutoMulliganPool 仅将 Beatrix 的一张备牌展开为十份。同伴已在 main 中。
        for (owner, child), n in deck.sideboards.items():
            if owner == "JAIL_397":
                slots["opening_extra"] += 10 * n
                slots["opening_extra_new"] += 10 * n * (child not in known)
        for p in pairs(deck):
            if p in seen:
                combos["seen"] += 1
            elif p[0] in main and p[1] in main:
                combos["both_seen_separately"] += 1
            else:
                combos["includes_new_main"] += 1
    return dict(report, slots=slots, main_pairs=combos, train_same_class_public=prior_support(train, public),
                same_class_public=prior_support(external, public))


def printed(cards, known, catalog):
    # 印刷标签只用来定位候选动作机制，不能证明该局出现过这些合法动作。
    def counts(ids):
        result = Counter(ids=len(ids))
        for card in ids:
            row = catalog[card]
            tags = dict(row["tags"])
            result["effect_text"] += bool(re.search("[a-zA-Z0-9]", clean_card_text(row.get("text") or "")))
            result["location"] += tags.get(202) == 39
            for name, tag in (("choose_one", 443), ("tradeable", 1720), ("prepare", 4354), ("old_god", 4754)):
                result[name] += bool(tags.get(tag))
        return result

    return dict(train=counts(known), external=counts(cards), new=counts(cards - known))


def analyze(run, compare, training, frozen):
    if frozen.resolve().parent in (run.resolve(), compare.resolve()) or run.resolve() == compare.resolve():
        raise ValueError("Expected two separate runs and a preregistered plan")
    plan = run / "plan.json"
    check_paired_inputs(plan, compare, frozen_plan=frozen)
    pool = population(run)
    if not pool or population(frozen.parent) not in (None, pool):
        raise ValueError("Missing or mismatched public population")
    decks = {}
    evaluation = read_plan(plan, decks)
    if any(k.rsplit(" #", 1)[0] != "unclassified" for k in decks):
        raise ValueError("Expected independent evaluation decks")
    external = list(decks.values())
    train = training_pairs(training, decks, evaluation, directory=run)
    used = set(chain.from_iterable(train.values()))
    sampled = [decks[k] for k in used]
    result = coverage(sampled, external, [decks[k] for k in pool])
    result.update(training_seeds=len(train), evaluation_seeds=len(evaluation), public_decks=len(pool))
    known, cards = inventory(sampled)[2], inventory(external)[2]
    # 新牌张数至少 1/4 为高暴露。每个种子只有两个持牌方向，不将换座当独立样本。
    high = {k for k in set(chain.from_iterable(evaluation.values()))
            if 4 * new_slots(decks[k], known) >= decks[k].main.total()}
    result["high_decks_drawn"] = len(high)
    result["seed_pairs_by_high_decks"] = Counter(int(a in high) + int(b in high) for a, b in evaluation.values())
    data = json.loads((Path(__file__).resolve().parents[1] / "fasterstone/facts/violet-hold-2026-09.json").read_text())
    catalog = {c["id"]: c for c in data["cards"] + data["overlay"]["cards"] if not c.get("snapshot")}
    if (known | cards) - catalog.keys():
        raise ValueError("Missing card definitions in the public catalog")
    result["printed"] = printed(cards, known, catalog)
    # check_paired_inputs 已检查两轮模型角色、相同基准路径和搜索条件。
    def routes(folder):
        with (folder / "duel-run.tsv").open(encoding="utf-8", newline="") as f:
            return dict(csv.reader(f, dialect="excel-tab", strict=True))

    first = routes(run)
    paths = dict(candidate=first["candidate"], comparison=routes(compare)["candidate"], baseline=first["baseline"])
    vocabs, result["vocab"] = {}, {}
    for role, path in paths.items():
        vocabs[role], result["vocab"][role] = vocabulary(path, known, cards)
    result["identical_vocab"] = vocabs["candidate"] == vocabs["comparison"] == vocabs["baseline"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--compare-run", type=Path, required=True)
    parser.add_argument("--training", nargs="+", type=Path, required=True)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.compare_run, args.training, args.frozen_plan), sort_keys=True, indent=2))
