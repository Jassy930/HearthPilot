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
