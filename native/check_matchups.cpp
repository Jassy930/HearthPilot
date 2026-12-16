#include <simdjson.h>
#ifdef WITH_ZSTD
#include "rollout_zstd.h"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <vector>

using namespace std;
using simdjson::dom::element;

static void require(bool ok, const char* message) {
    if (!ok) throw invalid_argument(message);
}

static void features(element values, size_t width) {
    auto xs = values.get_array().value();
    require(xs.size() == width, "Wrong feature width");
    for (element x : xs) require(x.is_number(), "Invalid feature");
}

static void public_card(element id) {
    require(id.get_string().value() != "JAIL_EVENT_100t", "Watfin answer in model input");
}

static void counts(element cards, bool privileged = false) {
    for (element c : cards.get_array()) {
        require(c["Id"].is_string() && c["Count"].get_uint64().value() > 0, "Invalid card counts");
        if (!privileged) public_card(c["Id"]);
    }
}

// AutoOpening 没有游标，私有辅助标签只随正式采样的决策保存。
static void training(element game) {
    array<size_t, 2> lengths{};
    auto steps = game["Steps"].get_array().value();
    size_t i = 0;
    for (auto name : {"EventsSeat1", "EventsSeat2"}) {
        auto events = game[name].get_array().value();
        lengths[i++] = events.size();
        auto next = steps.begin();
        size_t cursor = 0;
        for (element e : events) {
            require(e["Turn"].is_int64() && e["TurnStep"].is_int64() && e["EventType"].is_uint64() &&
                    e["IsOwn"].is_bool() && e["TargetSide"].is_int64() &&
                    e["SourceCardId"].is_string() && e["TargetCardId"].is_string(), "Invalid event");
            public_card(e["SourceCardId"]);
            public_card(e["TargetCardId"]);
            features(e["Delta6"], 6);
            auto kind = e["EventType"].get_uint64().value();
            require(kind >= 1 && kind <= 13, "Invalid event type");
            if (kind <= 11) {
                require(next != steps.end(), "Extra action in event history");
                element step = *next;
                bool own = step["Seat"].get_uint64().value() == i;
                auto chosen = step["Actions"].at(step["ChosenIdx"].get_uint64().value());
                require(e["IsOwn"].get_bool().value() == own &&
                        e["Turn"].get_int64().value() == step["Turn"].get_int64().value() &&
                        chosen["ActionType"].get_uint64().value() == kind - 1 &&
                        (!own || step["EventCursor"].get_uint64().value() == cursor), "Invalid decision cursor");
                ++next;
            }
            ++cursor;
        }
        require(next == steps.end(), "Missing action in event history");
    }
    require(game["Turns"].get_uint64().value() > 0, "Invalid turn count");
    array<double, 2> initiative{};
    for (string_view name : {"Turn0Samples", "EotSamples", "Steps"}) {
        auto samples = game[name].get_array().value();
        require(samples.size() > 0, "Empty training samples");
        unsigned seats = 0;
        for (element sample : samples) {
            auto seat = sample["Seat"].get_uint64().value();
            require(seat == 1 || seat == 2, "Invalid sample seat");
            seats |= 1u << (seat - 1);
            element state = sample["State"];
            require(state["Turn"].is_int64(), "Missing state turn");
            features(state["Dense128"], 128);
            auto dense = state["Dense128"].get_array().value();
            double first = dense.at(33).get_double().value();
            if (name == "Turn0Samples") {
                require(first == 0 || first == 1, "Invalid opening initiative");
                initiative[seat - 1] = first;
            } else require(first == initiative[seat - 1], "Inconsistent seat initiative");
            for (size_t k = 84; k < 89; ++k)
                require(dense.at(k).get_double().value() == 0, "Unmasked opponent hand age");
            require(dense.at(98).get_double().value() == 0, "Private Aya coin in model input");
            counts(state["OwnDeck"]);
            counts(state["OppPlayed"]);
            auto tokens = state["Tokens"].get_array().value();
            require(tokens.size() >= 2, "Missing hero tokens");
            for (element t : tokens) {
                require(t["CardId"].is_string() && t["Zone"].is_uint64() && t["Slot"].is_int64(), "Invalid token");
                features(t["Attrs"], 44);
                auto zone = t["Zone"].get_uint64().value();
                string_view id = t["CardId"].get_string().value();
                public_card(t["CardId"]);
                if (zone == 7 && (id == "JAIL_504t" || id == "JAIL_504t2" || id == "JAIL_504t3"))
                    require(t["Attrs"].get_array().at(4).get_double().value() == 0, "Private Aya coin in model input");
                if (id == "MEND_046t" || id == "TIME_704t" || id == "BE_055t" || id == "EDR_454t" || id == "EDR_259e1") {
                    auto attrs = t["Attrs"].get_array().value();
                    auto zero = [&](size_t i) { return attrs.at(i).get_double().value() == 0; };
                    if (zone == 3) require(zero(3) && zero(4), "Entity number in model input");
                    if (zone == 4 || zone == 5) require(zero(41), "Entity number in model input");
                    if ((zone == 6 || zone == 7) && id == "EDR_259e1") require(zero(8), "Entity number in model input");
                }
                if (zone == 6 || zone == 7) {
                    bool pair = id == "BE_EVENT_103e";
                    if (pair || id == "TLC_435e" || id == "TLC_442e" || id == "TLC_900e") {
                        auto visible = [&](double x) {
                            if (x == 0) return true;
                            for (element h : tokens)
                                if (h["Zone"].get_uint64().value() == 3 &&
                                    abs(log1p(1. + h["Slot"].get_uint64().value()) - x) <= 1e-6) return true;
                            return false;
                        };
                        auto attrs = t["Attrs"].get_array().value();
                        double a = attrs.at(8).get_double().value(), b = attrs.at(9).get_double().value();
                        require(zone == 6 && visible(a) && (pair ? (a == 0 || b - a > 2e-6) && visible(b) : b == 0),
                                "Invalid private hand binding");
                    }
                }
                auto ids = t["CompIds"], roles = t["CompRoles"];
                if (!ids.error() || !roles.error()) {
                    auto cards = ids.get_array().value(), kinds = roles.get_array().value();
                    require(cards.size() == kinds.size() && cards.size() <= 6, "Invalid component counts");
                    for (element id : cards) public_card(id);
                    for (element role : kinds) {
                        require(role.is_uint64(), "Invalid component role");
                        if (zone == 5 || zone == 7)
                            require(role.get_uint64().value() != 5, "Private stored spell on opponent");
                    }
                }
            }
            if (name == "Turn0Samples") continue;
            require(sample["EventCursor"].get_uint64().value() <= lengths[seat - 1], "Invalid event cursor");
            require(sample["Turn"].is_int64() && sample["OwnHp"].is_int64() && sample["OppHp"].is_int64(),
                    "Missing turn or health");
            if (name != "Steps") continue;
            require(sample["OldLogProb"].is_number() && sample["OldValueProb"].is_number(), "Missing policy estimates");
            for (element id : sample["OppHandIds"].get_array()) require(id.is_string(), "Invalid private card");
            counts(sample["OppDeckCounts"], true);
            for (element a : sample["Actions"].get_array()) {
                for (auto key : {"SourceTokenIdx", "TargetTokenIdx"}) {
                    auto idx = a[key].get_int64().value();
                    require(idx >= -1 && idx <= int64_t(tokens.size()), "Invalid token index");
                }
                require(a["ActionType"].is_int64() && a["Position"].is_int64() && a["ChooseOne"].is_int64() &&
                        a["SourceCardId"].is_string() && a["TargetCardId"].is_string() && a["HasTarget"].is_bool() &&
                        a["TargetIsOwnHero"].is_bool() && a["TargetIsEnemyHero"].is_bool() &&
                        a["IsMinionPlayWithBoard"].is_bool(), "Invalid action features");
                public_card(a["SourceCardId"]);
                public_card(a["TargetCardId"]);
            }
        }
        if (name == "Turn0Samples") {
            require(samples.size() == 2 && seats == 3, "Missing opening seat");
            require(initiative[0] != initiative[1], "Invalid opening initiative");
        }
    }
}

struct Check {
    int64_t first, groups;
    vector<pair<string_view, string_view>> pairs;
    vector<int8_t> winners;
    set<string_view> primary, opponent;
    size_t games = 0, mirrors = 0, steps = 0, searched = 0, zero = 0;
    uint64_t search_visits = 0;
    size_t mulligan_trials = 0;

    Check(element plan, int64_t k) : first(plan["First"].get_int64()), groups(k) {
        vector<string_view> labels;
        set<string_view> unique;
        for (element deck : plan["Decks"].get_array()) {
            string_view label = deck["Label"].get_string();
            require(unique.insert(label).second, "Duplicate deck label");
            labels.push_back(label);
        }
        require(groups >= 1 && groups <= 8 && labels.size() >= 2 && first >= 0 && first <= INT32_MAX,
                "Invalid match plan or group count");
        for (element p : plan["Pairs"].get_array()) {
            require(p.get_array().size() == 2, "Invalid pair");
            auto deck = [&](size_t i) {
                uint64_t index = p.at(i).get_uint64();
                require(index < labels.size(), "Invalid deck index");
                return labels[index];
            };
            pairs.emplace_back(deck(0), deck(1));
        }
        require(!pairs.empty() && pairs.size() <= uint64_t(INT32_MAX - first) + 1, "Invalid seed range");
        winners.resize(2 * groups * pairs.size(), -1);
    }

    void game(element g, int round) {
        auto error = g["Error"];
        require(error.error() == simdjson::NO_SUCH_FIELD || error.is_null(), "Game reported an error");
        int64_t seed = g["Seed"].get_int64(), seat = g["Seat"].get_int64();
        int64_t group = round < 0 ? g["GroupId"].get_int64().value() : round;
        uint64_t winner = g["Winner"].get_uint64();
        require(seed >= first && uint64_t(seed - first) < pairs.size() && seat >= 1 && seat <= 2 &&
                group >= 0 && group < groups && winner <= 2, "Invalid game");
        size_t index = ((seed - first) * 2 + seat - 1) * groups + group;
        require(winners[index] == -1, "Duplicate game");
        winners[index] = static_cast<int8_t>(winner);
        auto [a, b] = pairs[seed - first];
        require(g["Primary"].get_string().value() == a && g["Opponent"].get_string().value() == b, "Wrong decks");
        ++games;
        if (round >= 0) {
            require(g["Turns"].get_uint64().value() > 0 && g["Steps"].is_uint64(), "Invalid duel summary");
            if (auto trial = g["MulliganTrial"]; trial.error() != simdjson::NO_SUCH_FIELD) {
                require(trial["Seat"].get_int64().value() == (round == 0 ? seat : 3 - seat),
                        "Wrong mulligan candidate seat");
                auto cards = trial["Cards"].get_array().value(), kept = trial["Kept"].get_array().value();
                require(cards.size() && cards.size() == kept.size(), "Invalid mulligan hand");
                for (element c : cards) require(!c.get_string().value().empty() && c.get_string().value() != "GAME_005",
                                                "Invalid mulligan card");
                for (element b : kept) require(b.is_bool(), "Invalid mulligan choice");
                ++mulligan_trials;
            }
            return;
        }
        primary.insert(a);
        opponent.insert(b);
        mirrors += a == b;
        unsigned seats = 0;
        for (element step : g["Steps"].get_array()) {
            size_t n = step["Actions"].get_array().size();
            uint64_t actor = step["Seat"].get_uint64();
            require(actor >= 1 && actor <= 2 && step["ChosenIdx"].get_uint64().value() < n, "Invalid action");
            ++steps;
            if (n == 1) continue;
            auto q = step["SearchQ"].get_array().value(), visits = step["SearchVisits"].get_array().value();
            require(q.size() == n && visits.size() == n && isfinite(step["RootValueLogit"].get_double().value()),
                    "Invalid search");
            for (element score : q) require(isfinite(score.get_double().value()), "Non-finite search score");
            auto before = search_visits;
            for (element v : visits) {
                auto count = v.get_uint64().value();
                require(count <= INT32_MAX, "Invalid search visit count");
                search_visits += count;
            }
            if (search_visits != before) {
                ++searched;
                seats |= 1u << (actor - 1);
            } else ++zero;
        }
        require(seats == 3, "Missing two-sided search");
    }

    void report_rounds(int begin, int end) const {
        const int per_seed = 2 * (end - begin);
        const size_t total = per_seed * pairs.size();
        array<size_t, 5> histogram{};
        size_t draws = 0, wins[2]{};
        for (size_t i = 0; i < pairs.size(); ++i) {
            int won = 0;
            for (int seat = 1; seat <= 2; ++seat) {
                for (int r = begin; r < end; ++r) {
                    // Seat 始终指向排表第一副牌，第二轮由基线持有。
                    int candidate = r == 0 ? seat : 3 - seat;
                    int winner = winners[(2 * i + seat - 1) * 2 + r];
                    draws += winner == 0;
                    if (winner == candidate) {
                        ++wins[candidate - 1];
                        ++won;
                    }
                }
            }
            ++histogram[won];
        }
        size_t won = wins[0] + wins[1];
        double rate = double(won) / total;
        cout << "{\"games\":" << total << ",\"wins\":" << won << ",\"losses\":" << total - won - draws
             << ",\"draws\":" << draws << ",\"first_wins\":" << wins[0] << ",\"second_wins\":" << wins[1]
             << ",\"winrate\":" << rate << ",\"seed_win_histogram\":[";
        double squares = 0;
        for (int i = 0; i <= per_seed; ++i) {
            cout << (i ? "," : "") << histogram[i];
            double difference = double(i) / per_seed - rate;
            squares += histogram[i] * difference * difference;
        }
        cout << "],\"seed_wr_ci95\":[";
        if (pairs.size() > 1) {
            // 同一排表种子下两种座次、两种持牌方式共用一个独立样本。
            double half = 1.959963984540054 * sqrt(squares / (pairs.size() - 1) / pairs.size());
            cout << max(0., rate - half) << ',' << min(1., rate + half);
        } else cout << "null,null";
        cout << "]}";
    }

    void finish(bool duel) {
        if (games != winners.size()) throw invalid_argument("Expected " + to_string(winners.size()) +
                                                       " games, got " + to_string(games));
        if (duel) {
            require(!mulligan_trials || mulligan_trials == games, "Mixed full and mulligan-only duels");
            cout << setprecision(17) << "{\"paired_seeds\":" << pairs.size();
            if (mulligan_trials) cout << ",\"mulligan_only\":true";
            cout << ",\"primary\":";
            report_rounds(0, 1);
            cout << ",\"opponent\":";
            report_rounds(1, 2);
            cout << ",\"combined\":";
            report_rounds(0, 2);
            cout << "}\n";
            return;
        }
        set<string_view> decks = primary, archetypes;
        decks.insert(opponent.begin(), opponent.end());
        for (auto label : decks) archetypes.insert(label.substr(0, label.rfind(" #")));
        cout << "{\"mirrors\":" << mirrors << ",\"steps\":" << steps << ",\"search_steps\":" << searched;
        cout << ",\"search_visits\":" << search_visits;
        if (zero) cout << ",\"zero_visit_steps\":" << zero;
        cout << ",\"games\":" << games << ",\"primary\":" << primary.size()
             << ",\"opponent\":" << opponent.size() << ",\"decks\":" << decks.size()
             << ",\"archetypes\":" << archetypes.size() << "}\n";
    }
};

int main(int argc, char** argv) try {
#ifdef WITH_ZSTD
    if (argc == 2 && string_view(argv[1]) == "--pack") {
        ios::sync_with_stdio(false);
        cin.tie(nullptr);
        rollout::pack(cin, cout);
        return 0;
    }
#endif
    int groups = 1;
    bool duel = argc >= 3 && string_view(argv[2]) == "--duel";
    bool full = argc >= 3 && string_view(argv[2]) == "--training";
    int split = argc;
    if (duel) {
        groups = 2;
        split = find(argv + 3, argv + argc, string_view("--swap")) - argv;
        require(split > 3 && split < argc - 1, "Usage: check_matchups PLAN.json --duel PRIMARY... --swap OPPONENT...");
    } else if (argc >= 4 && string_view(argv[argc - 2]) == "--group-k") {
        string_view value = argv[argc - 1];
        require(value.size() == 1 && value[0] >= '1' && value[0] <= '8', "Expected group_k in 1..8");
        groups = value[0] - '0';
        argc -= 2;
    }
    require(argc >= (full ? 4 : 3), "Usage: check_matchups PLAN.json [--training] ROLLOUT.jsonl... [--group-k N]");
    // 牌组标签引用排表的解析缓冲区，轨迹另用一个解析器逐行读取。
    simdjson::dom::parser plan, rows;
    Check check(plan.load(argv[1]).value(), groups);
    string line;
    set<string_view> inputs;
    for (int i = duel || full ? 3 : 2; i < argc; ++i) {
        if (i == split) continue;
        if (duel) require(inputs.insert(argv[i]).second, "Repeated duel file");
        ifstream input(argv[i]);
        size_t number = 0;
        try {
            auto game = [&] {
                if (++number == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
                element g = rows.parse(line).value();
                check.game(g, duel ? int(i > split) : -1);
                if (full) training(g);
            };
#ifdef WITH_ZSTD
            string_view name = argv[i];
            if (name.ends_with(".zst") || name.ends_with(".zst.tmp")) rollout::unpack(input, line, game);
            else
#endif
                while (getline(input, line)) game();
            require(input.eof() && !input.bad(), "Read error");
        } catch (const exception& e) {
            throw runtime_error(string(argv[i]) + ":" + to_string(number) + ": " + e.what());
        }
    }
    check.finish(duel);
    return 0;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
