// Guards the attention defaults. Every engine starts with the fast kernels, whoever creates it: until
// 2026-12-30 only Model::load turned them on, and the image text encoder ran on the reference ones.
// The decode kernel is chosen once when a turn starts, so a high threshold leaves every short
// conversation on the reference kernel, which slows down as the context grows (84 -> 73 tok/s on the E4B).
#include "engine.hpp"
#include "inference_session.hpp"
#include <cstdio>

static int failures = 0;
static void expect(bool ok, const char* who, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s: %s\n", who, what);
    ++failures;
}

static void check_defaults(const char* who, const helios::AttentionOptions& a) {
    expect(a.flash_decode, who, "flash decode is off by default");
    expect(a.flash_decode_min_seq <= 64, who, "turns starting below flash_decode_min_seq keep the slow kernel");
    expect(a.split_decode, who, "split decode is off by default");
    expect(a.flash_prefill, who, "flash prefill is off by default");
    expect(a.gemm_prefill, who, "GEMM prefill is off by default");
    expect(a.coalesced_prefill, who, "coalesced prefill is off by default");
}

int main() {
    check_defaults("EngineConfig", helios::EngineConfig{}.attention);
    check_defaults("Model::Config", helios::Model::Config{}.attention);
    const auto reference = helios::AttentionOptions::reference();
    expect(!reference.flash_decode && !reference.split_decode && !reference.flash_prefill && !reference.gemm_prefill &&
               !reference.coalesced_prefill, "reference()", "some fast kernel is still on");
    if (!failures) std::printf("PASS: fast attention by default in every engine\n");
    return failures ? 1 : 0;
}
