// 固定伪随机种子下前 96 次补充会抽中 25、30、49、76、96。
#define GC_THREADS
#define GC_NO_THREAD_REDIRECTS
#include <gc/gc.h>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <sys/socket.h>

template<typename T> struct t__type_of { static inline int v__instance; };
struct t_First {};
struct t_Other {};

int main() {
    GC_set_all_interior_pointers(1);
    GC_INIT();
    assert(GC_expand_hp(8 << 20));
    sockaddr addr{AF_INET, {}};
    assert(connect(-1, &addr, sizeof(addr)) == -1);
    size_t used = 0, bytes = 0, mixed = 0;
    for (unsigned call = 1; call <= 96; ++call) {
        auto p = GC_malloc_many(63);
        assert(p);
        auto width = GC_size(p);
        size_t slots = 0;
        while (p) {
            auto next = GC_NEXT(p);
            GC_NEXT(p) = call == 49 ? nullptr : slots % 2 ?
                &t__type_of<t_Other>::v__instance : &t__type_of<t_First>::v__instance;
            ++slots;
            p = next;
        }
        if (call == 30) GC_gcollect();
        if (call == 25 || call == 76) {
            assert(slots >= 2);
            used += slots;
            mixed += slots / 2;
            bytes += slots * width;
        }
    }
    std::fprintf(stderr, "EXPECT %zu %zu %zu\n", used, mixed, bytes);
}
