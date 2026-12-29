#include "lyrion.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool emit(const char* piece, int, void*) {
    if (piece) std::fputs(piece, stdout);
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: jarvis_host MODEL.bin PROMPT [MAX_TOKENS]\n");
        return 2;
    }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) return 3;
    std::fseek(f, 0, SEEK_END);
    long size = std::ftell(f);
    std::rewind(f);
    if (size <= 0) { std::fclose(f); return 4; }
    auto* blob = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(size)));
    if (!blob) { std::fclose(f); return 5; }
    if (std::fread(blob, 1, static_cast<size_t>(size), f) != static_cast<size_t>(size)) {
        std::fclose(f); std::free(blob); return 6;
    }
    std::fclose(f);

    OsoModel model{};
    if (!oso_init_from_buffer(&model, blob, static_cast<size_t>(size))) {
        oso_destroy(&model);
        std::fprintf(stderr, "model_init_failed\n");
        return 7;
    }
    OsoGenParams params{};
    params.max_tokens = argc >= 4 ? std::atoi(argv[3]) : 64;
    params.temperature = argc >= 5 ? static_cast<float>(std::atof(argv[4])) : 0.0f;
    params.top_p = 0.90f;
    params.repeat_penalty = params.temperature > 0.0f ? 1.15f : 1.0f;
    params.stop_str1 = "Tú:";
    params.stop_str2 = "\n";
    int generated = 0;
    int status = oso_generate(&model, argv[2], &params, emit, nullptr, &generated);
    std::fputc('\n', stdout);
    oso_destroy(&model);
    return status == 0 ? 0 : 8;
}
