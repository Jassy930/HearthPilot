#include "deck_inputs.h"
#include <cassert>

using namespace std;

// 一条无实体、有一个事件的状态。策略另有一个动作。
static string payload(int op, int count) {
    string frame{char(op), 0, char(count), 0};
    for (int i = 0; i < count + (op == 1 || op >= 4); ++i) {
        frame.append(524, 0);
        frame.append("\1\0\0\0", 4);
        frame.append(37, 0);
        if (op == 1 || op == 3) {
            frame.append("\1\0\0\0", 4);
            frame.append(34, 0);
        }
    }
    return frame;
}

static void test_preparation() {
    using namespace deck_inputs;
    wire::Masks plain("3 none 32 16 0 0"), deck("3 deck_v1 32 16 0 0"), events("3 deck_v2 32 16 0 0");
    assert(mode(plain, "flat_v1 counts") == Mode::off && mode(deck, "") == Mode::off);
    assert(mode(deck, "flat_v1 counts") == Mode::counts && mode(deck, "flat_v1 recent") == Mode::off);
    assert(mode(events, "flat_v1 counts") == Mode::off && mode(events, "flat_v2 recent") == Mode::off);
    assert(mode(events, "flat_v1 public_counts") == Mode::counts && mode(events, "flat_v1 recent") == Mode::recent);
    assert(mode(events, "flat_v1 turns") == Mode::turns && mode(events, "flat_v1 decay") == Mode::decay);

    wire::Row r;
    for (int i = 0; i < 3; ++i) {
        r.info.insert(r.info.end(), {2, 1, 2, -1, 3});
        r.cards.insert(r.cards.end(), {7, 8});
        r.flags.insert(r.flags.end(), {0, 0, 1, 0});
    }
    // 正指针忽略卡号。逐个修改中间动作的字段，首尾仍为同一叶子。
    r.cards[2] = 9;
    r.cards[3] = 10;
    auto check = [&](bool same) {
        array<float, 4> counts{};
        assert(supported(r, Mode::counts));
        duplicates(r, counts.data(), counts.size());
        assert((counts == (same ? array<float, 4>{3, 3, 3, 1} : array<float, 4>{2, 1, 2, 1})));
    };
    check(true);
    for (int i = 5; i < 10; ++i) {
        ++r.info[i];
        check(false);
        --r.info[i];
    }
    for (int i = 4; i < 8; ++i) {
        r.flags[i] = 1 - r.flags[i];
        check(false);
        r.flags[i] = 1 - r.flags[i];
    }
    for (int i : {1, 2}) {
        r.info[i] = r.info[i + 10] = -1;
        r.info[i + 5] = 0;
        check(false);
        r.cards[i + 1] = r.cards[i - 1];
        check(true);
    }
    r.flags[0] = .5f;
    assert(!supported(r, Mode::counts));
    r.flags[0] = 1;
    r.info.resize(256 * 5);
    assert(supported(r, Mode::counts));
    r.info.resize(257 * 5);
    assert(!supported(r, Mode::counts));

    wire::Row e;
    e.ev_meta = {1, 0, 0, 0, 1, 6, 1, 0, 0, 9, 7, 0, 0, 0, 2};
    int64_t tail[32]{};
    float ages[256]{};
    double weights[32]{};
    recent(e, tail);
    turns(e, ages);
    deck_inputs::decay(e, weights);
    assert(tail[28] == 0 && tail[29] == 1 && tail[30] == 22 && tail[31] == 7);
    assert(ages[22] == 1 && ages[7 * 32 + 7] == 1 && ages[7 * 32 + 1] == 0);
    assert(weights[1] == .5 && weights[22] == 1 && weights[7] == 1);
    for (int i = 1; i <= 45; ++i) e.ev_meta.insert(e.ev_meta.end(), {6, 0, 0, 0, 10});
    recent(e, tail);
    assert(ranges::all_of(tail, [](int64_t x) { return x == 6; }));
    assert(!supported(e, Mode::decay) && supported(e, Mode::turns));
    e.ev_meta.resize(e.ev_meta.size() - 5);
    assert(supported(e, Mode::decay));
}

int main() {
    test_preparation();
    wire::Masks full("3 full 32 16 0 0"), none("3 none 32 16 0 0");
    wire::Request req;
    wire::Masks multi("3 deck_v1 32 16 0 0");
    auto legacy = payload(2, 1);
    string deck = legacy;
    deck[0] = char(0x82);
    const int32_t cards[] = {2, 1, 2, 0, 1, 3, 1, 1, 3};
    deck.insert(4, reinterpret_cast<const char*>(cards), sizeof(cards));
    const size_t events = 4 + sizeof(cards), dense = events + 32 * 4;
    deck.insert(events, 32 * 4, 0);
    deck[events + 17 * 4] = 4;
    deck[dense + 76 * 4 + 3] = 0x40;
    req.decode(deck, multi);
    assert(req.op == 2 && req.rows[0].starting.size() == 8 && req.rows[0].event_counts[17] == 4);
    assert(req.rows[0].dense[76] == 2.f);
    // 己方结束回合后追加对方爆牌，仍要用训练时的 EOT 掩码。
    auto burn = deck.substr(0, dense + 524);
    burn.append(4 + 16 + 10 + 48, 0);
    burn[dense + 524] = 2;
    burn[dense + 544] = 6;
    burn[dense + 545] = 1;
    burn[dense + 549] = 13;
    req.decode(burn, multi);
    assert(req.rows[0].dense[76] == 0.f);
    wire::Masks strict("3 none_v2 32 16 0 0");
    assert(!strict.deck_context && !strict.history);
    string plain_burn = burn.substr(0, 4) + burn.substr(dense);
    plain_burn[0] = 2;
    plain_burn[4 + 107 * 4 + 3] = 0x40;
    req.decode(plain_burn, none);
    assert(req.rows[0].dense[76] == 2.f && req.rows[0].dense[107] == 2.f);
    req.decode(plain_burn, strict);
    assert(req.rows[0].dense[76] == 0.f && req.rows[0].dense[107] == 0.f);
    plain_burn[4 + 545] = 0;
    req.decode(plain_burn, strict);
    assert(req.rows[0].dense[76] == 2.f);
    plain_burn[4 + 544] = 13;
    plain_burn[4 + 545] = 1;
    req.decode(plain_burn, strict);
    assert(req.rows[0].dense[76] == 2.f);
    auto reject = [&](const string& frame, const wire::Masks& masks) {
        try { req.decode(frame, masks); assert(false); } catch (const invalid_argument&) {}
    };
    wire::Masks public_events("3 deck_v2 32 16 0 0");
    assert(public_events.deck_context && public_events.history && !public_events.previous);
    const size_t history = dense + 524, meta = history + 4 + 16, delta = meta + 10;
    burn[events + 17 * 4] = 0;
    burn[events + 22 * 4] = 1;
    burn[events + 13 * 4] = 1;
    burn[meta + 4] = burn[meta + 9] = 22;
    req.decode(burn, public_events);
    auto& row = req.rows[0];
    assert(row.dense[76] == 0.f && row.ev_src == vector<int32_t>(2) && row.ev_tgt == vector<int32_t>(2));
    assert(row.ev_meta == vector<uint8_t>({6, 1, 0, 0, 22, 13, 0, 0, 0, 22}) && row.ev_delta == vector<float>(12));
    // 同一请求缓冲区中切换事件顺序，局面、动作和累计计数相同。
    auto root = burn;
    root[0] = char(0x81);
    root[2] = 0;
    root.append(4 + 34, 0);
    root[burn.size()] = 1;
    req.decode(root, public_events);
    auto first = row.ev_meta;
    auto branch = root;
    branch[0] = char(0x83);
    branch[2] = 1;
    swap_ranges(branch.begin() + meta, branch.begin() + meta + 5, branch.begin() + meta + 5);
    req.decode(branch, public_events);
    assert(row.actions() == 1 && row.ev_meta == vector<uint8_t>({13, 0, 0, 0, 22, 6, 1, 0, 0, 22}));
    req.decode(root, public_events);
    assert(row.ev_meta == first);
    req.decode(root, multi);
    assert(row.ev_meta.empty() && row.ev_src.empty() && row.ev_delta.empty());
    auto empty = deck.substr(0, history) + string(4, 0);
    reject(empty, public_events);
    empty[events + 17 * 4] = 0;
    req.decode(empty, public_events);
    assert(row.ev_meta.empty() && row.ev_tgt.empty());
    auto limit = empty + string(256 * 37, 0);
    limit[history + 1] = limit[events + 4 + 1] = 1;
    for (int i = 0; i < 256; ++i) limit[history + 4 + 256 * 8 + 5 * i] = 1;
    req.decode(limit, public_events);
    assert(row.ev_src.size() == 256 && row.ev_meta.size() == 256 * 5);
    limit[events + 4 * 2] = 1;
    req.decode(limit, public_events);
    limit[events + 4 * 11] = 1;
    reject(limit, public_events);
    limit[events + 4 * 11] = 0;
    limit[events + 4 * 12] = 1;
    reject(limit, public_events);
    req.decode(limit, multi);
    limit[events + 4 * 12] = 0;
    limit[history] = 1;
    reject(limit, public_events);
    reject(legacy, public_events);
    reject(burn.substr(0, burn.size() - 1), public_events);
    for (auto [offset, value] : initializer_list<pair<size_t, char>>{
            {history + 4, 1}, {history + 12, 1}, {meta + 2, 1}, {meta + 3, 1}, {meta + 4, 64},
            {meta, 5}, {meta, 11}, {meta, 12}, {meta + 1, 0}, {events + 22 * 4, 2}, {events + 13 * 4, 0},
            {delta + 3, 0x40}}) {
        auto bad = burn;
        bad[offset] = value;
        reject(bad, public_events);
    }
    auto bad_delta = burn;
    bad_delta[delta + 2] = char(0xc0);
    bad_delta[delta + 3] = 0x7f;
    reject(bad_delta, public_events);
    req.decode(burn, public_events);
    assert(row.ev_meta == first);

    reject(legacy, multi);
    reject(deck, none);
    for (auto [offset, value] : initializer_list<pair<size_t, char>>{
            {4, 0}, {8, 33}, {12, 0}, {16, 1}, {20, 4}, {32, 0}, {events + 5 * 4, 1}, {events + 26 * 4, 1}}) {
        auto invalid = deck;
        invalid[offset] = value;
        reject(invalid, multi);
    }
    req.decode(legacy, none);
    assert(req.rows[0].starting.empty() && req.rows[0].event_counts.empty());
    auto policy = payload(3, 4);
    for (int op : {2, 4, 5}) {
        req.decode(policy, full);
        assert(req.rows.size() == 4);
        auto* last = &req.rows.back();
        for (auto& row : req.rows) {
            assert(row.actions() == 1 && row.ev_src.size() == 1);
            row.output.assign(2, 1.f);
        }

        auto value = payload(op, 1);
        req.decode(value, none);
        assert(req.rows.size() == (op == 2 ? 1u : 2u));
        for (auto& row : req.rows) {
            assert(row.info.empty() && row.cards.empty() && row.flags.empty() && row.output.empty());
            assert(row.ev_src.empty() && row.ev_tgt.empty() && row.ev_meta.empty() && row.ev_delta.empty());
        }
        try {
            req.decode(string_view(policy).substr(0, policy.size() - 1), full);
            assert(false);
        } catch (const invalid_argument&) {}
        req.decode(policy, full);
        assert(&req.rows.back() == last && req.rows.back().output.empty());
    }
}
