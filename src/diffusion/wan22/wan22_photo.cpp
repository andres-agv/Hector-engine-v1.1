#include "wan22_photo.hpp"

#include "gemma4_vision_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace helios {

std::pair<uint32_t, uint32_t> wan22_size_for(const Wan22Photo& photo, uint64_t area, uint32_t multiple, uint32_t width, uint32_t height) {
    if (width && height) return {width, height};
    if (!photo.width || !photo.height || !multiple) throw std::runtime_error("la foto está vacía");
    const double aspect = std::clamp(double(photo.height) / photo.width, 1.0 / 3, 3.0);
    const auto snap = [&](double side) { return std::max(uint32_t(std::lround(side)) / multiple, 1u) * multiple; };
    if (width) return {width, snap(width * aspect)};
    if (height) return {snap(height / aspect), height};
    return {snap(std::sqrt(area / aspect)), snap(std::sqrt(area * aspect))};
}

std::vector<float> wan22_fit_photo(const Wan22Photo& photo, uint32_t width, uint32_t height) {
    if (!photo.width || !photo.height || photo.rgb.size() != size_t(photo.width) * photo.height * 3) throw std::runtime_error("la foto no cuadra con su tamaño");
    if (!width || !height) throw std::runtime_error("vídeo demasiado pequeño");
    // El mayor rectángulo de esa proporción que cabe en la foto, centrado.
    uint32_t w = photo.width, h = photo.height;
    if (uint64_t(w) * height > uint64_t(h) * width) w = std::max<uint32_t>(uint32_t((uint64_t(h) * width + height / 2) / height), 1);
    else h = std::max<uint32_t>(uint32_t((uint64_t(w) * height + width / 2) / width), 1);
    w = std::min(w, photo.width);
    h = std::min(h, photo.height);
    const uint32_t x0 = (photo.width - w) / 2, y0 = (photo.height - h) / 2;
    std::vector<uint8_t> cut(size_t(w) * h * 3), fitted;
    for (uint32_t y = 0; y < h; ++y) std::copy_n(photo.rgb.data() + (size_t(y0 + y) * photo.width + x0) * 3, size_t(w) * 3, cut.data() + size_t(y) * w * 3);
    Gemma4RgbView view;
    view.data = cut.data();
    view.width = w;
    view.height = h;
    if (!resize_rgb_lanczos(view, width, height, fitted)) throw std::runtime_error("no se pudo redimensionar la foto");
    const size_t plane = size_t(width) * height;
    std::vector<float> out(3 * plane);
    for (size_t p = 0; p < plane; ++p)
        for (size_t c = 0; c < 3; ++c) out[c * plane + p] = fitted[3 * p + c] / 127.5f - 1.0f;
    return out;
}

}  // namespace helios
