// H.264 con NVENC y su MP4, sin modelo (VideoH264Test):
// - RGB → NV12: blanco, negro, gris y los primarios de BT.709;
// - un vídeo que se mueve: un cuadro por muestra, el primero clave, y uno clave cada dos segundos;
// - el MP4: las cajas encajan, stsz suma lo que mide mdat y stco apunta a él.
// Sale con 77 (saltada) si la tarjeta no tiene codificador. Con una ruta, deja allí el vídeo.
//
//     test_video_h264 [salida.mp4]
#include "video_h264.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

using namespace helios;

namespace {

void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }

// Las cajas de [from, to) por su nombre; entra en las que solo contienen otras.
void walk(const std::vector<uint8_t>& file, size_t from, size_t to, std::map<std::string, std::pair<size_t, size_t>>& boxes) {
    while (from < to) {
        require(from + 8 <= to, "caja cortada");
        const size_t size = be32(&file[from]);
        const std::string type(reinterpret_cast<const char*>(&file[from + 4]), 4);
        require(size >= 8 && from + size <= to, "la caja " + type + " se sale de la suya");
        boxes[type] = {from + 8, from + size};
        for (const char* parent : {"moov", "trak", "mdia", "minf", "stbl"}) if (type == parent) walk(file, from + 8, from + size, boxes);
        from += size;
    }
}

void check_color() {
    struct Case { uint8_t rgb[3]; int y, cb, cr; };
    for (const Case& c : {Case{{0, 0, 0}, 16, 128, 128}, {{255, 255, 255}, 235, 128, 128}, {{128, 128, 128}, 126, 128, 128},
                          {{255, 0, 0}, 63, 102, 240}, {{0, 255, 0}, 173, 42, 26}, {{0, 0, 255}, 32, 240, 118}}) {
        uint8_t rgb[12], nv12[6];
        for (int i = 0; i < 12; ++i) rgb[i] = c.rgb[i % 3];
        rgb_to_nv12(rgb, 2, 2, nv12, 2, 2);
        for (int i = 0; i < 4; ++i) require(std::abs(nv12[i] - c.y) <= 1, "luma");
        require(std::abs(nv12[4] - c.cb) <= 1 && std::abs(nv12[5] - c.cr) <= 1, "croma");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        check_color();
        cudaSetDevice(0);
        const uint32_t W = 320, H = 192, frames = 40, fps = 16;
        std::unique_ptr<H264Encoder> encoder;
        try {
            encoder = std::make_unique<H264Encoder>(W, H, fps);
        } catch (const std::exception& e) {
            std::printf("SALTADA: %s\n", e.what());
            return 77;
        }
        std::vector<uint8_t> rgb(size_t(W) * H * 3);
        for (uint32_t f = 0; f < frames; ++f) {
            for (uint32_t y = 0; y < H; ++y)
                for (uint32_t x = 0; x < W; ++x) {
                    uint8_t* p = &rgb[(size_t(y) * W + x) * 3];
                    const bool ball = (int(x) - int(20 + 7 * f)) * (int(x) - int(20 + 7 * f)) + (int(y) - 96) * (int(y) - 96) < 400;
                    p[0] = ball ? 230 : uint8_t(x * 200 / W);
                    p[1] = ball ? 60 : uint8_t(y * 200 / H);
                    p[2] = ball ? 40 : 90;
                }
            encoder->add(rgb);
        }
        const H264Track track = encoder->finish();
        require(track.samples.size() == frames && track.keyframe.size() == frames, "un cuadro por muestra");
        for (uint32_t f = 0; f < frames; ++f) require(track.keyframe[f] == (f % (2 * fps) == 0), "cuadros clave");

        const std::vector<uint8_t> file = mux_mp4(track);
        std::map<std::string, std::pair<size_t, size_t>> boxes;
        walk(file, 0, file.size(), boxes);
        for (const char* type : {"ftyp", "moov", "mvhd", "tkhd", "mdhd", "hdlr", "stsd", "stts", "stss", "stsc", "stsz", "stco", "mdat"})
            require(boxes.count(type), std::string("falta la caja ") + type);
        const auto mdat = boxes["mdat"];
        const uint8_t* sizes = &file[boxes["stsz"].first];
        require(be32(sizes + 8) == frames, "stsz");
        size_t total = 0;
        for (uint32_t f = 0; f < frames; ++f) total += be32(sizes + 12 + 4 * f);
        require(total == mdat.second - mdat.first, "stsz no suma lo que mide mdat");
        require(be32(&file[boxes["stco"].first + 8]) == mdat.first, "stco no apunta a los datos");
        require(boxes["moov"].first < mdat.first, "el índice tiene que ir delante");
        if (argc > 1) std::ofstream(argv[1], std::ios::binary).write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
        std::printf("PASS: %u cuadros, %zu bytes\n", frames, file.size());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
