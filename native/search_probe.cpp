// 仅加载到 Linux IL2CXX 的 Experiment。
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <sys/socket.h>
#include <typeinfo>
#include <unistd.h>

namespace {
std::atomic<unsigned long> roots{}, reports{};
std::atomic<unsigned> threads{};
thread_local unsigned long current{};

// 自博弈每个落盘决策恰有一次 EvaluateStep。换牌、路径与终点使用批量操作码。
void sent(const void* bytes, size_t size) {
    if (size < 8) return;
    const auto* b = static_cast<const unsigned char*>(bytes);
    if ((b[4] & 127) != 1 || b[6] || b[7]) return;
    size_t length = (size_t(b[0]) << 24) + (b[1] << 16) + (b[2] << 8) + b[3];
    if (length + 4 != size) return;
    if (!current) ++threads;
    current = ++roots;
}

__attribute__((destructor)) void totals() {
    std::fprintf(stderr, "HP_SEARCH_TOTAL %lu %u %lu\n", roots.load(), threads.load(), reports.load());
}
}

extern "C" ssize_t send(int fd, const void* data, size_t length, int flags) {
    static auto next = reinterpret_cast<decltype(&send)>(dlsym(RTLD_NEXT, "send"));
    auto n = next(fd, data, length, flags);
    int saved = errno;
    if (n > 0) sent(data, length);
    errno = saved;
    return n;
}

extern "C" ssize_t sendmsg(int fd, const msghdr* msg, int flags) {
    static auto next = reinterpret_cast<decltype(&sendmsg)>(dlsym(RTLD_NEXT, "sendmsg"));
    auto n = next(fd, msg, flags);
    int saved = errno;
    if (n > 0 && msg->msg_iovlen == 1) sent(msg->msg_iov[0].iov_base, msg->msg_iov[0].iov_len);
    errno = saved;
    return n;
}

extern "C" bool report_search_throw(void*, unsigned long);

// 转译运行时通过 C++ 异常传递托管对象指针，其他异常原样转发。
extern "C" [[noreturn]] void observe(void*, std::type_info*, void (*)(void*)) asm("__cxa_throw");
extern "C" [[noreturn]] void observe(void* p, std::type_info* type, void (*destroy)(void*)) {
    int saved = errno;
    static auto next = reinterpret_cast<decltype(&observe)>(dlsym(RTLD_NEXT, "__cxa_throw"));
    if (std::strcmp(type->name(), "PN6il2cxx9t__objectE") == 0 && report_search_throw(p, current)) ++reports;
    errno = saved;
    next(p, type, destroy);
    __builtin_unreachable();
}
