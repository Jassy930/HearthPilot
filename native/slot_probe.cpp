// 仅给原生 Experiment 单路重放加载。统计已用小对象槽，不能用于计时。
#define GC_THREADS
#define GC_NO_THREAD_REDIRECTS
#include <gc/gc.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <map>
#include <sys/socket.h>

namespace {
using U = unsigned long;
static_assert(sizeof(void*) == sizeof(U));

struct Chain {
    GC_word epoch;
    GC_hidden_pointer hidden[256];
    size_t n, size;
};

struct Count {
    U slots{}, bytes{}, firstSlots{}, firstBytes{};
};

struct Samples {
    Chain pending[64]{};
    std::map<U, Count> types;
    uint32_t rng = 533409;
    U sampled{}, crossed{}, mixed{}, tooLong{}, foreign{}, calls{}, slots{}, bytes{};
    ~Samples() {
        if (!calls) return;
        U tail = 0;
        for (const auto& c : pending) tail += c.n != 0;
        for (const auto& [key, v] : types)
            std::fprintf(stderr, "HP_SLOT %lx %lu %lu %lu %lu\n",
                         key, v.slots, v.bytes, v.firstSlots, v.firstBytes);
        std::fprintf(stderr, "HP_SLOT_TOTAL %lu %lu %lu %lu %lu %lu %lu %lu %lu\n",
                     calls, sampled, crossed, tail, tooLong, foreign, mixed, slots, bytes);
    }
};
std::atomic<bool> active{};
thread_local Samples sample;

struct Image {
    U base{}, lo{}, end{};
    Image() {
        dl_iterate_phdr([](dl_phdr_info* info, size_t, void* arg) {
            if (*info->dlpi_name) return 0;
            auto& image = *static_cast<Image*>(arg);
            image.base = info->dlpi_addr;
            for (int i = 0; i < info->dlpi_phnum; ++i) {
                const auto& ph = info->dlpi_phdr[i];
                if (ph.p_type == PT_LOAD && (ph.p_flags & PF_W)) {
                    image.lo = image.base + ph.p_vaddr;
                    image.end = image.lo + ph.p_memsz;
                }
            }
            return 1;
        }, this);
        if (!end) std::abort();
    }
};

// 地址仅在同一轮 GC 且持分配锁时解码。该运行时从不显式释放普通托管对象。
void collect(Chain& chain) {
    static const Image image;
    struct Read {
        Chain* c;
        U types[256];
    } read{&chain, {}};
    auto ok = GC_call_with_alloc_lock([](void* arg) -> void* {
        auto& r = *static_cast<Read*>(arg);
        if (r.c->epoch != GC_get_gc_no()) return nullptr;
        for (size_t i = 0; i < r.c->n; ++i)
            std::memcpy(r.types + i, GC_REVEAL_POINTER(r.c->hidden[i]), sizeof(U));
        return arg;
    }, &read);
    if (!ok) { ++sample.crossed; return; }
    for (size_t i = 0; i < chain.n; ++i)
        if (read.types[i] < image.lo || read.types[i] >= image.end) {
            ++sample.foreign;
            return;
        }
    sample.slots += chain.n;
    sample.bytes += chain.n * chain.size;
    U first = read.types[0];
    auto& head = sample.types[first - image.base];
    head.firstSlots += chain.n;
    head.firstBytes += chain.n * chain.size;
    for (size_t i = 0; i < chain.n; ++i) {
        auto& count = sample.types[read.types[i] - image.base];
        ++count.slots;
        count.bytes += chain.size;
        sample.mixed += read.types[i] != first;
    }
}
}

extern "C" int connect(int fd, const sockaddr* addr, socklen_t n) {
    static auto real = reinterpret_cast<decltype(&connect)>(dlsym(RTLD_NEXT, "connect"));
    if (addr && (addr->sa_family == AF_INET || addr->sa_family == AF_INET6))
        active.store(true, std::memory_order_relaxed);
    return real(fd, addr, n);
}

extern "C" void* GC_malloc_many(size_t size) {
    static auto real = reinterpret_cast<decltype(&GC_malloc_many)>(dlsym(RTLD_NEXT, "GC_malloc_many"));
    // 只观察 gc_engine.h 中每线程 64 类的小对象补充。
    if (!active.load(std::memory_order_relaxed) || size >= 1024 || size % 16 != 15) return real(size);
    ++sample.calls;
    auto& c = sample.pending[size / 16];
    if (c.n) {
        collect(c);
        c.n = 0;
    }
    auto p = real(size);
    sample.rng = sample.rng * 1664525u + 1013904223u;
    if (!p || (sample.rng >> 27)) return p;
    ++sample.sampled;
    c.size = GC_size(p);
    GC_call_with_alloc_lock([](void* arg) -> void* {
        if (GC_is_incremental_mode()) std::abort();
        static_cast<Chain*>(arg)->epoch = GC_get_gc_no();
        return nullptr;
    }, &c);
    for (auto q = p; q; q = GC_NEXT(q)) {
        if (c.n == 256) {
            ++sample.tooLong;
            c.n = 0;
            break;
        }
        c.hidden[c.n++] = GC_HIDE_POINTER(q);
    }
    return p;
}
