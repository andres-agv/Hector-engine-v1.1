// Guards the decode attention default. The kernel is chosen once when a turn
// starts, so a high threshold leaves every short conversation on the reference
// kernel, which slows down as the context grows (84 -> 73 tok/s on the E4B).
#include "inference_session.hpp"
#include <cstdio>

int main() {
    const helios::Model::Config config;
    if (!config.use_flash_decode) {
        std::printf("FAIL: flash decode is off by default\n");
        return 1;
    }
    if (config.flash_decode_min_seq > 64) {
        std::printf("FAIL: flash_decode_min_seq=%u; turns starting below it keep the slow kernel\n",
                    config.flash_decode_min_seq);
        return 1;
    }
    std::printf("PASS: flash decode from position %u\n", config.flash_decode_min_seq);
    return 0;
}
