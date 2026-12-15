#include <cstdint>
#include <cstdlib>
#include <zlib.h>

// .NET 10 的 ZLibNative.ZStream 只暴露缓冲区和游标，zlib 自身的状态跨调用保留。
struct ManagedZStream {
    Bytef* next_in;
    Bytef* next_out;
    const char* msg;
    z_stream* state;
    std::uint32_t avail_in;
    std::uint32_t avail_out;

    int run(auto operation) {
        state->next_in = next_in;
        state->next_out = next_out;
        state->avail_in = avail_in;
        state->avail_out = avail_out;
        int rc = operation(state);
        next_in = state->next_in;
        next_out = state->next_out;
        avail_in = state->avail_in;
        avail_out = state->avail_out;
        msg = state->msg;
        return rc;
    }

    int init(auto operation) {
        state = static_cast<z_stream*>(std::calloc(1, sizeof(z_stream)));
        return state ? run(operation) : Z_MEM_ERROR;
    }

    int end(auto operation) {
        int rc = operation(state);
        std::free(state);
        state = nullptr;
        return rc;
    }
};
static_assert(sizeof(ManagedZStream) == 40);

extern "C" {
int CompressionNative_DeflateInit2_(ManagedZStream* s, int level, int method, int bits, int memory, int strategy) {
    return s->init([&](z_stream* stream) { return deflateInit2(stream, level, method, bits, memory, strategy); });
}
int CompressionNative_Deflate(ManagedZStream* s, int flush) {
    return s->run([&](z_stream* stream) { return deflate(stream, flush); });
}
int CompressionNative_DeflateEnd(ManagedZStream* s) { return s->end(deflateEnd); }

int CompressionNative_InflateInit2_(ManagedZStream* s, int bits) {
    return s->init([&](z_stream* stream) { return inflateInit2(stream, bits); });
}
int CompressionNative_Inflate(ManagedZStream* s, int flush) {
    return s->run([&](z_stream* stream) { return inflate(stream, flush); });
}
int CompressionNative_InflateReset2_(ManagedZStream* s, int bits) {
    return s->run([&](z_stream* stream) { return inflateReset2(stream, bits); });
}
int CompressionNative_InflateEnd(ManagedZStream* s) { return s->end(inflateEnd); }
}
