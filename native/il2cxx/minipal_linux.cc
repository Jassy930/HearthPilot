// SPDX-License-Identifier: MIT
// Copyright (c) .NET Foundation and Contributors
// 适配 dotnet/runtime v10.0.13 的 minipal/{time,random}.c，许可随包置于 pal/LICENSE.TXT。
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

// libSystem.Native.a 的两个单调时钟分别以纳秒和毫秒计。
extern "C" std::int64_t minipal_hires_ticks() {
    timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) std::abort();
    return ts.tv_sec * 1'000'000'000LL + ts.tv_nsec;
}

extern "C" std::int64_t minipal_lowres_ticks() {
    timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_COARSE, &ts) != 0) std::abort();
    return ts.tv_sec * 1'000LL + ts.tv_nsec / 1'000'000;
}

static int entropySource() {
    // 进程共享只读描述符。仅永久缺失设备时记住失败，其他打开错误允许稍后重试。
    static std::atomic<int> source{-1};
    int current = source.load();
    if (current != -1) return current;
    int fd;
    do {
        fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        if (errno != ENOENT) return -1;
        fd = -2;
    }
    if (source.compare_exchange_strong(current, fd)) return fd;
    if (fd >= 0) close(fd);
    return current;
}

extern "C" int32_t minipal_get_cryptographically_secure_random_bytes(uint8_t* data, int32_t length) {
    if (length < 0) {
        errno = EINVAL;
        return -1;
    }
    int fd = entropySource();
    if (fd < 0) return -1;
    while (length > 0) {
        ssize_t n = read(fd, data, length);
        if (n < 0 && errno == EINTR) continue;
        if (n == 0) errno = EIO;
        if (n <= 0) return -1;
        data += n;
        length -= n;
    }
    return 0;
}

extern "C" void minipal_get_non_cryptographically_secure_random_bytes(uint8_t* data, int32_t length) {
    // 普通接口额外混入每四字节一次的 lrand48。独立状态避免改写调用方的全局随机序列。
    minipal_get_cryptographically_secure_random_bytes(data, length);
    static std::mutex lock;
    std::lock_guard guard(lock);
    static auto state = [] {
        drand48_data seed{};
        srand48_r(std::time(nullptr), &seed);
        return seed;
    }();
    long bits = 0;
    for (int32_t i = 0; i < length; ++i) {
        if (i % 4 == 0) lrand48_r(&state, &bits);
        data[i] ^= static_cast<uint8_t>(bits);
        bits >>= 8;
    }
}
