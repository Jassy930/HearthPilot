// clang++ -std=c++20 -I"$out/IL2CXX/IL2CXX/src/recyclone/include" test_gc_shutdown.cc -lgc -pthread
#include "gc_engine.h"
#include <cstdlib>
#include <latch>

struct Type {};
struct Thread : recyclone::t_object<Type> {
    recyclone::t_thread<Type>* v_internal = nullptr;
    bool v__background = true;
};

struct Engine : recyclone::t_engine<Type> {
    Engine() : t_engine({}) {}
    void startFinalizer(Thread& finalizer) {
        f_start(&finalizer, [&] { v_thread__finalizer = finalizer.v_internal; }, [this] { f_finalizer(); });
    }
};

int main() {
    Engine engine;
    Thread worker, replacement, foreground, finalizer;
    foreground.v__background = finalizer.v__background = false;
    engine.startFinalizer(finalizer);
    std::thread([] { Engine::t_attachment callback; assert(callback.v_thread); }).join();
    std::latch started(1), exiting(1);
    auto request = [&](Thread& thread) {
        engine.f_start(&thread, [] { std::abort(); }, [] { std::abort(); });
    };
    auto mustReject = [&](Thread& thread) {
        try { request(thread); }
        catch (const std::runtime_error&) { return; }
        std::abort();
    };
    engine.f_start(&worker, [&] { worker.v_internal->v_background = true; }, [&] {
        started.count_down();
        exiting.wait();
        mustReject(worker);
        mustReject(foreground);
        request(replacement);
        assert(!replacement.v_internal);
    });
    started.wait();
    mustReject(worker);
    engine.f_join_foregrounds();
    mustReject(replacement);
    exiting.count_down();
    engine.f_join(&worker);
    assert(!worker.v_internal);
    engine.f_quit_finalizer();
    assert(!finalizer.v_internal);
}
