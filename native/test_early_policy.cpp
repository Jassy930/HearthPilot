// Linux 无模型夹具。主动压满本进程的一端，检查短写和 EAGAIN 均只补发一次余字节。
#include "early_policy.h"
#include <unistd.h>
#include <cassert>
#include <iostream>
#include <map>
#include <thread>

using namespace std;

struct Client {
    struct Request {
        int op;
        string payload;
        string response() const { return payload; }
    } request;
};

int main() {
    map<int, Client> clients;
    map<int, int> peer;
    vector<int> pending;
    auto add = [&](int op, size_t size) {
        int s[2], limit = 4096;
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
        assert(setsockopt(s[0], SOL_SOCKET, SO_SNDBUF, &limit, sizeof limit) == 0);
        clients[s[0]] = {{op, string(1, 0) + string(size, char(op))}};
        pending.push_back(s[0]);
        peer[s[0]] = s[1];
        return s[0];
    };
    auto root = add(1, 12), value = add(2, 8), branch = add(3, 40);
    auto partial = add(3, 128 << 10), full = add(1, 20), closed = add(3, 4);
    string fill(4096, 'x');
    size_t occupied = 0;
    for (;;) {
        auto n = send(full, fill.data(), fill.size(), MSG_DONTWAIT);
        if (n <= 0) break;
        occupied += n;
    }
    assert(occupied && errno == EAGAIN);
    close(peer.at(closed));
    auto original = pending;
    early_policy::Replies control{false}, early{true};
    control.release(pending, clients);
    assert(pending == original && control.sent == 0 && control.tails.empty());
    early.release(pending, clients);
    assert(pending == vector<int>{value});
    assert(early.mixed == 1 && early.roots == 2 && early.branches == 3 && early.values == 1);
    assert(early.sent == 2 && early.deferred == 2 && early.failed == 1 && early.tails.size() == 2);
    assert(early.tails[0].first == partial && early.tails[0].second.size() < (128 << 10));
    assert(early.tails[1].first == full && early.tails[1].second.size() == 25);
    auto check = [&](int fd) {
        uint32_t size;
        int rx = peer.at(fd);
        const auto& expected = clients.at(fd).request.payload;
        assert(recv(rx, &size, 4, MSG_WAITALL) == 4 && ntohl(size) == expected.size());
        string bytes(expected.size(), 0);
        assert(recv(rx, bytes.data(), bytes.size(), MSG_WAITALL) == ssize_t(bytes.size()) && bytes == expected);
    };
    check(root);
    check(branch);
    fill.resize(occupied);
    assert(recv(peer.at(full), fill.data(), occupied, MSG_WAITALL) == ssize_t(occupied));
    thread reader([&] { check(partial); });
    early.finish();
    reader.join();
    check(full);
    assert(early.tails.empty() && early.failed == 1);
    for (auto [fd, rx] : peer) {
        char c;
        if (fd != closed) {
            assert(recv(rx, &c, 1, MSG_DONTWAIT) < 0 && errno == EAGAIN);
            close(rx);
        }
        close(fd);
    }
    cout << "EARLY_SEND_OK\n";
}
