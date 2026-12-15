#pragma once

#include <zstd.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace rollout {
inline size_t checked(size_t status) {
    if (ZSTD_isError(status)) throw std::runtime_error(ZSTD_getErrorName(status));
    return status;
}

// 每行单独成帧，训练打乱局序后直接按压缩文件的字节偏移重读。
inline void pack(std::istream& input, std::ostream& output) {
    std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> ctx(ZSTD_createCCtx(), ZSTD_freeCCtx);
    if (!ctx) throw std::bad_alloc();
    checked(ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_compressionLevel, 1));
    checked(ZSTD_CCtx_setParameter(ctx.get(), ZSTD_c_checksumFlag, 1));
    std::string line;
    std::vector<char> frame;
    while (std::getline(input, line)) {
        if (!input.eof()) line += '\n';
        frame.resize(ZSTD_compressBound(line.size()));
        auto size = checked(ZSTD_compress2(ctx.get(), frame.data(), frame.size(), line.data(), line.size()));
        if (!output.write(frame.data(), size)) throw std::runtime_error("Write error");
    }
    if (!input.eof() || input.bad() || frame.empty()) throw std::runtime_error("Empty or unreadable input");
    if (!output.flush()) throw std::runtime_error("Write error");
}

template<class Game>
void unpack(std::istream& input, std::string& line, Game game) {
    std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> ctx(ZSTD_createDCtx(), ZSTD_freeDCtx);
    if (!ctx) throw std::bad_alloc();
    std::vector<char> compressed(ZSTD_DStreamInSize()), raw(ZSTD_DStreamOutSize());
    size_t remaining = 1;
    bool newline = true;
    line.clear();
    while (input.read(compressed.data(), compressed.size()) || input.gcount()) {
        ZSTD_inBuffer in{compressed.data(), size_t(input.gcount()), 0};
        while (in.pos < in.size) {
            ZSTD_outBuffer out{raw.data(), raw.size(), 0};
            remaining = checked(ZSTD_decompressStream(ctx.get(), &out, &in));
            std::string_view chunk(raw.data(), out.pos);
            if (!newline || (!chunk.empty() && (line.ends_with('\n') || chunk.find('\n') < chunk.size() - 1)))
                throw std::runtime_error("Expected one JSONL record per zstd frame");
            line.append(chunk);
            if (!remaining) {
                if (line.empty()) throw std::runtime_error("Empty zstd frame");
                newline = line.back() == '\n';
                game();
                line.clear();
            }
        }
    }
    if (remaining) throw std::runtime_error("Empty or truncated zstd shard");
}
}
