#pragma once

// 转译后的对象仍用 Recyclone 的槽位布局。引用由保守式 GC 跟踪。
#include <recyclone/slot.h>
#define GC_THREADS
#define GC_NO_THREAD_REDIRECTS
#include <gc/gc.h>
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <deque>
#include <array>
#include <cassert>
#include <iostream>
#include <csignal>
#include <climits>
#include <cmath>
#include <cuchar>
#include <iomanip>
#include <sstream>
#include <span>
#include <functional>

// 普通 C++ 堆和 TLS 不保证被扫描。静态字段、线程状态和强句柄显式持有根。
struct t_gc_root {
    static void* operator new(size_t size) {
        if (auto p = GC_malloc_uncollectable(size)) return p;
        throw std::bad_alloc();
    }
    static void operator delete(void* p) { GC_free(p); }
};

namespace recyclone {

template<class T> using t_scan = void(*)(t_object<T>*);
template<class T> inline void f_epoch_point() {}
template<class T> inline auto f_epoch_region(auto fn) { return fn(); }
template<class T> inline auto f_epoch_noiger(auto fn) { return fn(); }

template<class T>
class t_object {
    friend T;
    T* v_type;
    bool v_finalizee;
    static void f_fire(void* data, void*) {
        auto p = static_cast<t_object*>(data);
        if (std::atomic_ref(p->v_finalizee).exchange(false)) t_engine<T>::v_do_finalize(p);
    }
protected:
    t_object(size_t) {}
public:
    using t_type = T;
    t_object() = default;
    void f_be(T* type) { v_type = type; }
    T* f_type() const { return v_type; }
    void f_finalizee__(bool active) {
        std::atomic_ref(v_finalizee).store(active);
        GC_register_finalizer_no_order(this, active ? f_fire : nullptr, nullptr, nullptr, nullptr);
    }
};

template<class T>
inline t_object<T>* f_allocate(size_t size) {
    // GC_malloc_many 的链表头存在线程根里，取出对象时清掉它占用的首字。
    if (size <= 512 && t_thread<T>::v_current) {
        auto rank = (size + 15) / 16;
        auto& next = t_thread<T>::v_current->v_free[rank];
        auto p = next;
        if (!p) {
            p = GC_malloc_many(rank * 16);
            if (!p) throw std::bad_alloc();
        }
        next = GC_NEXT(p);
        GC_NEXT(p) = nullptr;
        return static_cast<t_object<T>*>(p);
    }
    if (auto p = GC_malloc(size)) return static_cast<t_object<T>*>(p);
    throw std::bad_alloc();
}

template<class T>
struct t_thread : t_gc_root {
    static inline thread_local t_thread* v_current = nullptr;
    void* v_free[33]{};
    t_object<T>* v_owner = nullptr;
    pthread_t v_handle;
    bool v_background = false;
    bool v_started = false;
    bool v_registered = false;
    void* v_bottom;
    void* v_limit;
    static t_thread* f_current() { return v_current; }
    bool f_on_stack(void* address) const { return address >= v_limit && address < v_bottom; }
    int f_done() const { return v_started ? 0 : -1; }
    auto f_handle() const { return v_handle; }
    static bool f_register() {
        if (!GC_thread_is_registered()) {
            GC_stack_base stack;
            if (GC_get_stack_base(&stack) != GC_SUCCESS || GC_register_my_thread(&stack) != GC_SUCCESS)
                throw std::runtime_error("GC thread registration failed");
            return true;
        }
        return false;
    }
    void f_initialize(bool registered = false) {
        v_registered = registered || f_register();
        v_current = this;
        v_handle = pthread_self();
        pthread_attr_t attr;
        if (int e = pthread_getattr_np(v_handle, &attr)) throw std::system_error(e, std::generic_category());
        size_t size;
        int error = pthread_attr_getstack(&attr, &v_limit, &size);
        pthread_attr_destroy(&attr);
        if (error) throw std::system_error(error, std::generic_category());
        v_bottom = static_cast<char*>(v_limit) + size;
        v_started = true;
    }
};

template<class T>
class t_engine {
    friend t_engine* f_engine<T>();
    static inline thread_local t_engine* v_instance = nullptr;
    // 原生库回调可能来自没有经过 f_start 的线程。
    static inline t_engine* v_host = nullptr;
    using thread = t_thread<T>;
    std::vector<thread*> v_threads;
    std::atomic_bool v_exiting{}, v_quit{};
    std::atomic_uint64_t v_requests{}, v_served{};
    void f_notify() {
        ++v_requests;
        v_requests.notify_one();
    }
    void f_release(thread* item) {
        auto unregister = item->v_registered;
        {
            std::lock_guard lock(v_thread__mutex);
            std::erase(v_threads, item);
            delete item;
        }
        thread::v_current = nullptr;
        v_instance = nullptr;
        v_thread__condition.notify_all();
        if (unregister) GC_unregister_my_thread();
    }
protected:
    thread* v_thread__main;
    thread* v_thread__finalizer = nullptr;
    std::mutex v_thread__mutex;
    std::condition_variable v_thread__condition;
    void f_finalizer() {
        uint64_t done = 0;
        for (;;) {
            v_requests.wait(done);
            done = v_requests.load();
            GC_invoke_finalizers();
            v_served.store(done);
            v_served.notify_all();
            if (v_quit) return;
        }
    }
public:
    static inline void (*v_do_finalize)(t_object<T>*);
    struct t_options { bool v_verbose = false; };
    t_engine(const t_options&, void* = nullptr) {
        v_host = v_instance = this;
        GC_set_all_interior_pointers(1);
        GC_set_java_finalization(1);
        GC_set_finalize_on_demand(1);
        GC_set_markers_count(2);
        GC_INIT();
        GC_allow_register_threads();
        GC_set_finalizer_notifier([]{ v_host->f_notify(); });
        GC_set_free_space_divisor(1);
        GC_expand_hp(192 * 1024 * 1024);
        v_thread__main = new thread;
        v_thread__main->f_initialize();
    }
    struct t_attachment {
        thread* v_thread = nullptr;
        t_attachment() {
            if (v_instance) return;
            v_instance = v_host;
            auto registered = thread::f_register();
            v_thread = new thread;
            v_thread->f_initialize(registered);
        }
        ~t_attachment() {
            if (v_thread) v_instance->f_release(v_thread);
        }
    };
    void f_finalize() {
        if (thread::v_current == v_thread__finalizer) return;
        auto ticket = ++v_requests;
        v_requests.notify_one();
        for (auto n = v_served.load(); n < ticket; n = v_served.load()) v_served.wait(n);
    }
    bool f_exiting() const { return v_exiting; }
    void f_start(auto* owner, auto initialize, auto main) {
        std::lock_guard lock(v_thread__mutex);
        if (v_exiting || owner->v_internal) throw std::runtime_error("cannot start thread");
        auto item = new thread;
        item->v_owner = owner;
        v_threads.push_back(item);
        owner->v_internal = item;
        try {
            std::thread([=, this] {
                v_instance = this;
                {
                    std::lock_guard guard(v_thread__mutex);
                    item->f_initialize();
                    initialize();
                    v_thread__condition.notify_all();
                }
                main();
                {
                    std::lock_guard guard(v_thread__mutex);
                    owner->v_internal = nullptr;
                }
                f_release(item);
            }).detach();
        } catch (...) {
            owner->v_internal = nullptr;
            v_threads.pop_back();
            delete item;
            throw;
        }
    }
    void f_join(auto* owner) {
        std::unique_lock lock(v_thread__mutex);
        if (owner->v_internal == thread::v_current || owner->v_internal == v_thread__main)
            throw std::runtime_error("cannot join current or engine thread");
        v_thread__condition.wait(lock, [&] { return !owner->v_internal; });
    }
    void f_join_foregrounds() {
        std::unique_lock lock(v_thread__mutex);
        v_thread__condition.wait(lock, [&] {
            for (auto item : v_threads)
                if (item != v_thread__finalizer && !item->v_background) return false;
            return true;
        });
        v_exiting = true;
    }
    void f_quit_finalizer() {
        GC_gcollect();
        f_finalize();
        v_quit = true;
        f_notify();
        std::unique_lock lock(v_thread__mutex);
        v_thread__condition.wait(lock, [&] {
            return std::find(v_threads.begin(), v_threads.end(), v_thread__finalizer) == v_threads.end();
        });
    }
};

template<class T> inline t_engine<T>* f_engine() { return t_engine<T>::v_instance; }
}
