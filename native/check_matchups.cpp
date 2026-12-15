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

struct Check {
    int64_t first, groups;
    vector<pair<string_view, string_view>> pairs;
    vector<int8_t> winners;
    set<string_view> primary, opponent;
    size_t games = 0, mirrors = 0, steps = 0, searched = 0, zero = 0;
    uint64_t search_visits = 0;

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
            cout << setprecision(17) << "{\"paired_seeds\":" << pairs.size() << ",\"primary\":";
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
    require(argc >= 3, "Usage: check_matchups PLAN.json ROLLOUT.jsonl... [--group-k N]");
    // 牌组标签引用排表的解析缓冲区，轨迹另用一个解析器逐行读取。
    simdjson::dom::parser plan, rows;
    Check check(plan.load(argv[1]).value(), groups);
    string line;
    set<string_view> inputs;
    for (int i = duel ? 3 : 2; i < argc; ++i) {
        if (i == split) continue;
        if (duel) require(inputs.insert(argv[i]).second, "Repeated duel file");
        ifstream input(argv[i]);
        size_t number = 0;
        try {
            auto game = [&] {
                if (++number == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
                check.game(rows.parse(line).value(), duel ? int(i > split) : -1);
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
