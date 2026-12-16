#pragma once

#include <arpa/inet.h>
#include <sys/socket.h>
#include <cerrno>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace early_policy {
inline std::string frame(std::string payload) {
    uint32_t header = htonl(payload.size());
    payload.insert(0, reinterpret_cast<const char*>(&header), 4);
    return payload;
}

inline bool send_bytes(int fd, std::string_view& bytes, int flags = 0) {
    while (!bytes.empty()) {
        auto n = send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL | flags);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (flags & MSG_DONTWAIT) && (errno == EAGAIN || errno == EWOULDBLOCK)) return true;
        if (n <= 0) {
            shutdown(fd, SHUT_RDWR);
            return false;
        }
        bytes.remove_prefix(n);
        if (flags & MSG_DONTWAIT) break; // 慢连接只试一次，不能把原有发送超时移到估值之前。
    }
    return true;
}

struct Replies {
    bool enabled;
    size_t mixed = 0, roots = 0, branches = 0, values = 0, sent = 0, deferred = 0, failed = 0;
    std::vector<std::pair<int, std::string>> tails{};

    void release(std::vector<int>& pending, const auto& clients) {
        ++mixed;
        std::erase_if(pending, [&](int fd) {
            const auto& request = clients.at(fd).request;
            if (request.op == 2) {
                ++values;
                return false;
            }
            ++(request.op == 1 ? roots : branches);
            if (!enabled) return false;
            auto buf = frame(request.response());
            std::string_view rest = buf;
            if (!send_bytes(fd, rest, MSG_DONTWAIT)) ++failed;
            else if (rest.empty()) ++sent;
            else {
                ++deferred;
                tails.emplace_back(fd, rest);
            }
            return true;
        });
    }

    void finish() {
        for (const auto& [fd, tail] : tails) {
            std::string_view rest = tail;
            if (!send_bytes(fd, rest)) ++failed;
        }
        tails.clear();
    }

    void report(std::ostream& out) const {
        out << "Deck early " << enabled << ' ' << mixed << ' ' << roots << ' ' << branches << ' '
            << values << ' ' << sent << ' ' << deferred << ' ' << failed << '\n';
    }
};
}
