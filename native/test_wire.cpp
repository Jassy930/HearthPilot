#include "wire.h"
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

int main() {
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
    auto reject = [&](const string& frame, const wire::Masks& masks) {
        try { req.decode(frame, masks); assert(false); } catch (const invalid_argument&) {}
    };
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
