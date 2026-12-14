#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

int number(const string& text) {
    int n;
    auto [end, error] = from_chars(text.data(), text.data() + text.size(), n);
    if (error != errc{} || end != text.data() + text.size() || n < 0)
        throw invalid_argument("Invalid nonnegative integer: " + text);
    return n;
}

struct Deck {
    string label, code;
    uint32_t total;
};

int main(int argc, char** argv) try {
    if (argc != 5) throw invalid_argument("Usage: matchups POOL.tsv TOP FIRST SEEDS");
    int top = number(argv[2]), first = number(argv[3]), count = number(argv[4]);
    if (top < 2 || !count || count > INT32_MAX / 2 || first > INT32_MAX - (count - 1))
        throw invalid_argument("Expected TOP >= 2 and a nonempty Int32 seed range");

    ifstream input(argv[1]);
    string line;
    if (!getline(input, line) || line != "id\tarchetype\tgames\tcode")
        throw invalid_argument("Expected a pool with header: id archetype games code (tab-separated)");
    vector<Deck> decks;
    vector<vector<int>> groups;
    map<string, size_t> index;
    set<int> ids;
    set<string> codes;
    uint64_t total = 0;
    int previous = INT32_MAX;
    for (int i = 0; i < top; ++i) {
        if (!getline(input, line)) throw invalid_argument("Fewer decks than TOP");
        istringstream row(line);
        string id, name, games, code;
        if (!getline(row, id, '\t') || !getline(row, name, '\t') || !getline(row, games, '\t') ||
            !getline(row, code) || name.empty() || any_of(name.begin(), name.end(), [](unsigned char c) { return c < 32; }) ||
            code.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=") != string::npos ||
            !ids.insert(number(id)).second || !codes.insert(code).second)
            throw invalid_argument("Malformed or duplicate deck at rank " + to_string(i + 1));
        int weight = number(games);
        total += weight;
        if (!weight || weight > previous || total > UINT32_MAX)
            throw invalid_argument("Expected positive games in descending order, total <= UINT32_MAX");
        previous = weight;
        decks.push_back({name + " #" + id, code, static_cast<uint32_t>(total)});
        auto [it, added] = index.try_emplace(name, groups.size());
        if (added) groups.emplace_back();
        groups[it->second].push_back(i);
    }

    cout << "{\"First\":" << first << ",\"Decks\":[";
    for (int i = 0; i < top; ++i) {
        if (i) cout << ',';
        cout << "{\"Label\":" << quoted(decks[i].label) << ",\"Code\":" << quoted(decks[i].code) << '}';
    }
    cout << "],\"Pairs\":[";
    for (int i = 0; i < count; ++i) {
        mt19937 rng(first + i);
        // 自己做拒绝采样，避免 libc++ 和 libstdc++ 的分布实现差异。
        auto draw = [&](uint32_t n) -> uint32_t {
            uint32_t x;
            do { x = rng(); } while (x < -n % n);
            return x % n;
        };
        bool popular = draw(2);
        auto pick = [&]() -> int {
            if (popular) {
                auto ticket = draw(total);
                return upper_bound(decks.begin(), decks.end(), ticket,
                    [](uint32_t k, const Deck& d) { return k < d.total; }) - decks.begin();
            }
            auto& group = groups[draw(groups.size())];
            return group[draw(group.size())];
        };
        if (i) cout << ',';
        cout << '[' << pick() << ',' << pick() << ']';
    }
    cout << "]}\n" << flush;
    return cout ? 0 : 1;
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
