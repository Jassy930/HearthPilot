#include "inference.h"
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

using namespace std;
using inference::Engine;

static int checked(int rc) {
    if (rc < 0) throw system_error(errno, generic_category());
    return rc;
}

struct Client {
    bool busy = false;
    uint32_t header = 0;
    size_t received = 0;
    string frame;
    wire::Request request;

    bool receive(int fd) {
        while (true) {
            bool prefix = received < 4;
            char* dst = prefix ? reinterpret_cast<char*>(&header) + received : frame.data() + (received - 4);
            size_t left = prefix ? 4 - received : frame.size() - (received - 4);
            auto n = recv(fd, dst, left, MSG_DONTWAIT);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return false;
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw runtime_error("Disconnected");
            received += n;
            if (received == 4) {
                auto size = ntohl(header);
                if (!size || size > wire::max_frame) throw runtime_error("Invalid frame length");
                frame.resize(size);
            } else if (received == frame.size() + 4) {
                received = 0;
                return true;
            }
        }
    }
};

// 线程只写本批次的 Row。主线程收到完成通知前不读写这些连接，也不释放请求。
struct ExactWorker {
    struct Job {
        inference::ExactBatches batches;
        vector<int> clients;
    };
    int ready = checked(eventfd(0, EFD_CLOEXEC));
    mutex guard;
    condition_variable_any work;
    deque<Job> pending;
    vector<int> completed;
    exception_ptr error;
    jthread worker;

    void wake() {
        while (eventfd_write(ready, 1) < 0)
            if (errno != EINTR) throw system_error(errno, generic_category());
    }

    void start(Engine& engine) {
        c10::cuda::getCurrentCUDAStream().synchronize();
        worker = jthread([this, &engine](stop_token stop) {
            try {
                c10::InferenceMode inference_mode;
                torch::jit::setGraphExecutorOptimize(false);
                c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
                for (;;) {
                    Job job;
                    {
                        unique_lock lock(guard);
                        if (!work.wait(lock, stop, [&] { return !pending.empty(); })) return;
                        job = std::move(pending.front());
                        pending.pop_front();
                    }
                    for (auto& batch : job.batches) engine.predict_exact(batch);
                    lock_guard lock(guard);
                    completed.insert(completed.end(), job.clients.begin(), job.clients.end());
                    wake();
                }
            } catch (...) {
                lock_guard lock(guard);
                error = current_exception();
                wake();
            }
        });
    }

    void submit(Job job, Engine& engine) {
        lock_guard lock(guard);
        // deck_v1 全部走原尺寸前向。只合并仍在排队的请求，不延迟空闲 GPU 或改动 R12a 重算。
        if (engine.masks.deck_context && !pending.empty() && job.batches.size() == 1) {
            auto& tail = pending.back();
            auto& rows = tail.batches.back();
            const auto& next = job.batches.front();
            if (rows.size() + next.size() <= 256) {
                rows.insert(rows.end(), next.begin(), next.end());
                tail.clients.insert(tail.clients.end(), job.clients.begin(), job.clients.end());
                --engine.batches;
                return;
            }
        }
        pending.push_back(std::move(job));
        work.notify_one();
    }

    vector<int> take() {
        lock_guard lock(guard);
        eventfd_t count;
        while (eventfd_read(ready, &count) < 0)
            if (errno != EINTR) throw system_error(errno, generic_category());
        if (error) rethrow_exception(error);
        return exchange(completed, {});
    }
};

static void send_frame(int fd, string payload) {
    uint32_t header = htonl(payload.size());
    payload.insert(0, reinterpret_cast<const char*>(&header), 4);
    size_t pos = 0;
    while (pos < payload.size()) {
        auto n = send(fd, payload.data() + pos, payload.size() - pos, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            shutdown(fd, SHUT_RDWR);
            return;
        }
        pos += n;
    }
}

static string control(string command, const string& vocab, const Engine& engine) {
    erase_if(command, [](unsigned char c) { return isspace(c); });
    if (command == R"({"op":"vocab","slot":0})" || command == R"({"op":"vocab"})")
        return vocab;
    if (command == R"({"op":"stats"})") {
        if (engine.prepared != deck_inputs::Mode::off)
            cerr << "Deck prepared rows=" << engine.prepared_rows << '\n';
#ifdef HEARTHPILOT_RECENT_GRAPH
        if (engine.split_recent) {
            const auto& p = engine.policy_events;
            const auto& v = engine.value_events;
            cerr << "Recent graph calls=" << p.calls.load() + v.calls.load()
                 << " captured=" << p.captures.load() + v.captures.load()
                 << " replayed=" << p.replays.load() + v.replays.load() << '\n';
        }
#endif
        ostringstream out;
        out << R"({"rows":)" << engine.rows << R"(,"batches":)" << engine.batches
            << R"(,"graphs":)" << engine.cache.size() + engine.graph_count << R"(,"ties":)" << engine.ties
            << R"(,"fallback":)" << engine.fallback << '}';
        return out.str();
    }
    return R"({"error":"Expected vocab slot 0 or stats"})";
}

int main(int argc, char** argv) try {
    if (argc != 2) throw invalid_argument("Usage: policy_server policy.pt");
    c10::InferenceMode inference_mode;
    torch::jit::setGraphExecutorOptimize(false);
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool());
    torch::jit::ExtraFilesMap meta{{"vocab.json", ""}, {"preprocess", ""}, {"prepared", ""}, {"eot_v3", ""}};
    auto model = torch::jit::load(argv[1], at::kCUDA, meta);
    model.eval();
    wire::Masks masks(meta.at("preprocess").empty() ? "3 none " + meta.at("eot_v3") : meta.at("preprocess"));
    Engine engine{std::move(model), masks, {}};
    if (auto* value = getenv("HEARTHPILOT_DECK_GRAPHS"))
        engine.enable_deck_graphs = string_view(value) == "1";
    if (meta.at("vocab.json").empty() || !engine.model.find_method("values"))
        throw runtime_error("Missing model metadata or values method, re-export policy.pt");
    if (masks.deck_context != bool(engine.model.find_method("encode_decks")))
        throw runtime_error("Inconsistent deck_v1 metadata and encoder, re-export policy.pt");

    const char* prepare = getenv("HEARTHPILOT_DECK_PREP");
    if (prepare && string_view(prepare) == "1") {
        auto mode = deck_inputs::mode(masks, meta.at("prepared"));
        if (mode != deck_inputs::Mode::off && engine.model.find_method("prepared_policy") &&
                engine.model.find_method("prepared_values")) {
            engine.prepared = mode;
            cerr << "Deck preparation " << meta.at("prepared") << '\n';
        } else cerr << "No supported deck preparation, using original methods\n";
    }

#ifdef HEARTHPILOT_RECENT_GRAPH
    if (engine.prepared == deck_inputs::Mode::recent) {
        engine.split_recent = engine.policy_events.split(engine.model.get_method("prepared_policy").graph()) &&
                              engine.value_events.split(engine.model.get_method("prepared_values").graph());
        cerr << (engine.split_recent ? "Recent graph enabled\n" : "Unsupported recent graph, keeping prepared methods\n");
    }
#endif
    int listener = checked(socket(AF_INET, SOCK_STREAM, 0));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    checked(bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof addr));
    socklen_t len = sizeof addr;
    checked(getsockname(listener, reinterpret_cast<sockaddr*>(&addr), &len));
    checked(listen(listener, 128));
    map<int, Client> clients;
    ExactWorker exact;
    if (!masks.history) exact.start(engine);
    cout << "READY " << ntohs(addr.sin_port) << endl;

    // 每条连接同一时刻只有一个请求。一次 poll 收齐的跨局输入共同前向。
    while (true) {
        vector<pollfd> fds{{listener, POLLIN, 0}, {exact.ready, POLLIN, 0}};
        for (auto& [fd, client] : clients)
            if (!client.busy) fds.push_back({fd, POLLIN, 0});
        int ready = poll(fds.data(), fds.size(), -1);
        if (ready < 0 && errno == EINTR) continue;
        checked(ready);
        if (fds[0].revents & POLLIN) {
            int fd = checked(accept(listener, nullptr, nullptr));
            int on = 1;
            timeval timeout{5, 0};
            checked(setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on));
            checked(setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout));
            clients.try_emplace(fd);
        }

        if (fds[1].revents & POLLIN) {
            for (int fd : exact.take()) {
                auto& client = clients.at(fd);
                send_frame(fd, client.request.response());
                client.busy = false;
            }
        }
        vector<int> pending;
        vector<wire::Row*> batch, values;
        array<vector<wire::Request*>, 2> groups;
        for (auto [fd, events, revents] : fds) {
            if (fd == listener || fd == exact.ready || !revents) continue;
            auto& c = clients.at(fd);
            try {
                if (!c.receive(fd)) continue;
                if (c.frame[0] == 0) {
                    send_frame(fd, char(0) + control(c.frame.substr(1), meta.at("vocab.json"), engine));
                    continue;
                }
                c.request.decode(c.frame, masks);
                if (c.request.op >= 4) {
                    if (!engine.model.find_method("delta"))
                        throw invalid_argument("Checkpoint has no delta advantage head");
                    if (c.request.op == 5 && !engine.model.find_method("clock"))
                        throw invalid_argument("Checkpoint has no clock head");
                    groups[c.request.op - 4].push_back(&c.request);
                } else {
                    auto& rows = masks.history && c.request.op == 2 ? values : batch;
                    for (auto& row : c.request.rows) rows.push_back(&row);
                }
                pending.push_back(fd);
            } catch (const invalid_argument& e) {
                send_frame(fd, char(1) + string(e.what()));
            } catch (const runtime_error&) {
                close(fd);
                clients.erase(fd);
            }
        }
        // 无历史模型复用混合批次。带历史时，策略和估值的补齐宽度与重算规则不同。
        ExactWorker::Job job;
        engine.predict(batch, true, job.batches);
        engine.predict(values, false, job.batches);
        engine.predict_groups(groups[0], 4);
        engine.predict_groups(groups[1], 5);
        for (int fd : pending) {
            auto& client = clients.at(fd);
            auto& request = client.request;
            if (request.op < 4 && ranges::any_of(request.rows, [](const auto& row) { return row.output.empty(); })) {
                client.busy = true;
                job.clients.push_back(fd);
            } else send_frame(fd, request.response());
        }
        if (!job.batches.empty()) exact.submit(std::move(job), engine);
    }
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
