#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <unistd.h>

// 调用不变的 System.Native 入口。只有链接测试替换系统调用，输出只含合成字节。
static bool missing, readError;
static int opens, reads;
static uint8_t nextByte;
extern "C" {
int64_t SystemNative_GetTimestamp();
int64_t SystemNative_GetLowResolutionTimestamp();
int32_t SystemNative_GetCryptographicallySecureRandomBytes(uint8_t*, int32_t);
void SystemNative_GetNonCryptographicallySecureRandomBytes(uint8_t*, int32_t);

int __wrap_clock_gettime(clockid_t clock, timespec* out) {
    assert(clock == CLOCK_MONOTONIC || clock == CLOCK_MONOTONIC_COARSE);
    *out = {clock == CLOCK_MONOTONIC ? 3'000'000'000L : 2'999'999'999L, 987'654'321};
    return 0;
}

time_t __wrap_time(time_t* out) {
    if (out) *out = 41;
    return 41;
}

int __wrap_open(const char* path, int flags, ...) {
    assert(std::strcmp(path, "/dev/urandom") == 0);
    assert((flags & O_ACCMODE) == O_RDONLY && (flags & O_CLOEXEC));
    if (++opens == 3 && !missing) return 42;
    errno = missing ? ENOENT : opens == 2 ? EINTR : EMFILE;
    return -1;
}
int __wrap_open64(const char* path, int flags, ...) { return __wrap_open(path, flags); }

ssize_t __wrap_read(int fd, void* data, size_t size) {
    assert(fd == 42);
    if (++reads == 1 || readError) {
        errno = readError ? EIO : EINTR;
        return -1;
    }
    size = std::min<size_t>(size, 7);
    for (size_t i = 0; i < size; ++i) static_cast<uint8_t*>(data)[i] = nextByte++;
    return size;
}
}

int main(int argc, char**) {
    std::array<uint8_t, 259> bytes{};
    uint8_t* data = bytes.data() + 1;
    const auto secure = SystemNative_GetCryptographicallySecureRandomBytes;
    if (argc > 1) {
        missing = true;
        assert(secure(data, 1) == -1 && errno == ENOENT);
        assert(secure(data, 1) == -1 && opens == 1 && reads == 0);
        return 0;
    }
    assert(SystemNative_GetTimestamp() == 3'000'000'000'987'654'321LL);
    assert(SystemNative_GetLowResolutionTimestamp() == 2'999'999'999'987LL);
    assert(secure(data, 1) == -1 && errno == EMFILE);
    for (int n : {1, 0, 3, 4, 5, 7, 8, 31, 257}) {
        bytes.fill(0xab);
        uint8_t expected = nextByte;
        assert(secure(data, n) == 0 && opens == 3);
        for (int i = 0; i < n; ++i) assert(data[i] == expected++);
        assert(bytes.front() == 0xab && data[n] == 0xab);
        SystemNative_GetNonCryptographicallySecureRandomBytes(data, n);
        assert(bytes.front() == 0xab && data[n] == 0xab);
        std::fwrite(data, 1, n, stdout);
    }
    readError = true;
    assert(secure(data, 1) == -1 && errno == EIO);
    SystemNative_GetNonCryptographicallySecureRandomBytes(data, 8);
    std::fwrite(data, 1, 8, stdout);
}
