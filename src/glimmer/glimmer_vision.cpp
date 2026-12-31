// La torre de visión de Muse Glimmer. Ver glimmer_vision.hpp.

#include "glimmer_vision.hpp"
#include "kernels.hpp"
#include "kernels_glimmer.hpp"
#include "kernels_wan22.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace helios {
namespace {

constexpr uint32_t kHead = 128;        // el ancho de cabeza del kernel de atención
constexpr uint32_t kMlpRows = 4096;    // la MLP va por tandas: su capa oculta es seis veces más ancha
constexpr float kMlpScale = 1.0f / 16; // lo que sale de la última MLP no cabe en FP16

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("la torre de visión, ") + what + ": " + cudaGetErrorString(error));
}

template <typename T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t count) {
        if (cudaMalloc(&data, count * sizeof(T)) != cudaSuccess) {
            data = nullptr;
            throw std::runtime_error("no queda memoria en la tarjeta para mirar la imagen");
        }
    }
    explicit Device(const std::vector<T>& host) : Device(host.size()) {
        check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "subir datos");
    }
    ~Device() { if (data) cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// El grupo de tensores que se sube de una vez: vision.embed, vision.layerN, vision.merger o vision.ln_post.
std::string group_of(const std::string& name) { return name.substr(0, name.find('.', 7)); }
size_t aligned(size_t bytes) { return (bytes + 255) & ~size_t(255); }

}  // namespace

bool GlimmerVisionConfig::read(const ModelConfig& c) {
    if (c.get<std::string>("vision_family", "") != "muse_glimmer") return false;
    const auto number = [&](const char* key) { return uint32_t(c.get<int64_t>(key, 0)); };
    depth = number("vision_depth");
    hidden = number("vision_hidden");
    heads = number("vision_heads");
    inner = number("vision_intermediate");
    patch = number("vision_patch");
    frames = number("vision_temporal_patch");
    merge = number("vision_merge");
    grid = number("vision_grid");
    projection = number("vision_projection");
    out_hidden = number("vision_out_hidden");
    max_tokens = number("vision_max_image_tokens");
    position_offset = int32_t(number("vision_rope_offset"));
    layer_types = c.get<std::string>("vision_layer_types", "");
    eps = float(c.get<double>("vision_norm_eps", 0.0));
    theta = float(c.get<double>("vision_rope_theta", 0.0));
    image_token = int32_t(c.get<int64_t>("image_token_id", -1));
    start_token = int32_t(c.get<int64_t>("image_start_token_id", -1));
    end_token = int32_t(c.get<int64_t>("image_end_token_id", -1));
    if (!depth || layer_types.size() != depth || layer_types.find_first_not_of("wg") != std::string::npos || !heads || hidden % heads ||
        (hidden / heads) % 4 || hidden / heads > kHead || !inner || !patch || !frames || !merge || !grid || !projection || !out_hidden || !max_tokens ||
        eps <= 0 || theta <= 0 || image_token < 0 || start_token < 0 || end_token < 0 ||
        c.get<std::string>("vision_output_norm", "") != "rms_unscaled" || c.get<std::string>("vision_resample", "") != "lanczos" ||
        c.get<double>("vision_mean", 0.0) != 0.5 || c.get<double>("vision_std", 0.0) != 0.5) {
        throw std::runtime_error("Glimmer: la visión del HNF no es válida");
    }
    if (const char* limit = getenv("HELIOS_VISION_MAX_PARCHES")) {
        const int wanted = std::atoi(limit);
        if (wanted > 0) max_tokens = std::clamp(uint32_t(wanted) / (merge * merge), 1u, max_tokens);
    }
    return true;
}

uint64_t GlimmerVisionConfig::working_bytes() const {
    const uint64_t n = uint64_t(max_tokens) * merge * merge, padded = uint64_t(heads) * kHead;
    // El residuo, dos de su ancho, cuatro de cabezas, la MLP por tandas; y de pesos, la capa comprimida y su matriz mayor.
    return n * hidden * (sizeof(float) + 2 * sizeof(half)) + 4 * n * padded * sizeof(half) +
           std::min<uint64_t>(n, kMlpRows) * inner * sizeof(half) + 2 * uint64_t(inner) * hidden * 2 + (64u << 20);
}

void glimmer_vision_grid(uint32_t width, uint32_t height, const GlimmerVisionConfig& c, uint32_t& rows, uint32_t& columns) {
    const double side = c.patch * c.merge;
    double h = height / side, w = width / side;
    const double ratio = w / h;
    if (h * w > c.max_tokens) {
        h = std::sqrt(c.max_tokens / ratio);
        w = h * ratio;
    }
    // De las cuatro rejillas vecinas que caben, la de proporción más parecida. Si empatan (una foto cuadrada), la mayor;
    // transformers se queda con una cualquiera.
    rows = columns = 0;
    double best = 0;
    for (const double r : {std::ceil(h), std::floor(h)})
        for (const double k : {std::ceil(w), std::floor(w)}) {
            if (r < 1 || k < 1 || r * k > c.max_tokens) continue;
            const double off = std::fabs(r / k - double(height) / width);
            if (rows && off >= best) continue;
            best = off;
            rows = uint32_t(r);
            columns = uint32_t(k);
        }
    if (!rows) {   // una tira tan larga que no cabe con un token de lado
        rows = std::clamp(uint32_t(std::lround(h)), 1u, c.max_tokens);
        columns = std::clamp(uint32_t(std::lround(w)), 1u, c.max_tokens / rows);
    }
}

GlimmerVisionInput glimmer_vision_prepare(const Gemma4RgbView& image, const GlimmerVisionConfig& c) {
    if (!image.data || !image.width || !image.height) throw std::runtime_error("imagen vacía");
    GlimmerVisionInput out;
    glimmer_vision_grid(image.width, image.height, c, out.rows, out.columns);
    out.rows *= c.merge;
    out.columns *= c.merge;
    const uint32_t P = c.patch, height = out.rows * P, width = out.columns * P;
    std::vector<uint8_t> resized;
    if (!resize_rgb_lanczos(image, width, height, resized)) throw std::runtime_error("no pude redimensionar la imagen");
    out.values.resize(size_t(out.rows) * out.columns * c.patch_values());
    half table[256];
    for (int v = 0; v < 256; ++v) table[v] = __float2half((float(v) / 255.0f - 0.5f) / 0.5f);
    half* to = out.values.data();
    for (uint32_t row = 0; row < out.rows; ++row)
        for (uint32_t column = 0; column < out.columns; ++column)
            for (uint32_t frame = 0; frame < c.frames; ++frame)
                for (uint32_t channel = 0; channel < 3; ++channel)
                    for (uint32_t y = 0; y < P; ++y)
                        for (uint32_t x = 0; x < P; ++x)
                            *to++ = table[resized[(size_t(row * P + y) * width + column * P + x) * 3 + channel]];
    return out;
}

namespace {

// La posición aprendida de cada parche, [parches, ancho]. El parche i lee la tabla en (i / filas, i % filas): el modelo se
// entrenó así, con las dos coordenadas cambiadas. Fuera de la tabla vale cero.
std::vector<float> positions_of(const std::vector<half>& table, uint32_t side, uint32_t rows, uint32_t columns, uint32_t width) {
    struct Taps { int at[2]; float weight[2]; };
    const auto axis = [&](uint32_t size) {
        std::vector<Taps> taps(size);
        for (uint32_t i = 0; i < size; ++i) {
            const float s = (float(i) + 0.5f) * float(side) / float(size) - 0.5f, f = std::floor(s);
            for (int a = 0; a < 2; ++a) {
                const int at = int(f) + a;
                const bool inside = at >= 0 && at < int(side);
                taps[i].at[a] = inside ? at : 0;
                taps[i].weight[a] = inside ? 1.0f - std::fabs(s - float(at)) : 0.0f;
            }
        }
        return taps;
    };
    const std::vector<Taps> down = axis(columns), across = axis(rows);
    std::vector<float> out(size_t(rows) * columns * width, 0.0f), values(table.size());
    for (size_t i = 0; i < table.size(); ++i) values[i] = __half2float(table[i]);
    for (size_t i = 0; i < size_t(rows) * columns; ++i) {
        const Taps &d = down[i / rows], &a = across[i % rows];
        for (int j = 0; j < 4; ++j) {
            const float weight = d.weight[j / 2] * a.weight[j % 2];
            const float* from = values.data() + (size_t(d.at[j / 2]) * side + a.at[j % 2]) * width;
            for (uint32_t c = 0; weight != 0 && c < width; ++c) out[i * width + c] += weight * from[c];
        }
    }
    return out;
}

}  // namespace

std::vector<half> GlimmerVisionRunner::run(const GlimmerVisionInput& input, cudaStream_t stream) const {
    using namespace kernels;
    const GlimmerVisionConfig& c = config_;
    const uint32_t W = c.hidden, H = c.heads, D = W / H, M = c.merge, unit = M * M, n = input.rows * input.columns, tokens = n / unit;

    // Los parches van por ventanas (de la rejilla, por filas; dentro, también) para que cada una sea un tramo seguido.
    std::vector<int32_t> order, where(n);
    std::vector<uint32_t> windows{0};
    for (uint32_t top = 0; top < input.rows; top += c.grid)
        for (uint32_t left = 0; left < input.columns; left += c.grid) {
            for (uint32_t r = top; r < std::min(top + c.grid, input.rows); ++r)
                for (uint32_t k = left; k < std::min(left + c.grid, input.columns); ++k) order.push_back(int32_t(r * input.columns + k));
            windows.push_back(uint32_t(order.size()));
        }
    std::vector<int32_t> positions(size_t(n) * 2), merged(n);
    for (uint32_t i = 0; i < n; ++i) {
        where[size_t(order[i])] = int32_t(i);
        positions[2 * i] = order[i] % int32_t(input.columns) + c.position_offset;
        positions[2 * i + 1] = order[i] / int32_t(input.columns) + c.position_offset;
    }
    for (uint32_t i = 0; i < n; ++i) {   // los cuatro parches de cada token
        const uint32_t t = i / unit, sub = i % unit, across = input.columns / M;
        merged[i] = where[size_t(t / across * M + sub / M) * input.columns + t % across * M + sub % M];
    }

    // Los pesos pasan por una ventana de la tarjeta, un grupo cada vez.
    std::map<std::string, std::vector<const TensorEntry*>> groups;
    size_t window_bytes = 0;
    for (const TensorEntry& t : loader_.tensors())
        if (t.block == "vision") groups[group_of(t.name)].push_back(&t);
    for (const auto& [name, list] : groups) {
        size_t bytes = 0;
        for (const TensorEntry* t : list) bytes += aligned(t->size);
        window_bytes = std::max(window_bytes, bytes);
    }
    Device<uint8_t> weights(window_bytes);
    std::vector<uint8_t> host(window_bytes);
    std::map<std::string, std::pair<const TensorEntry*, const uint8_t*>> loaded;
    const auto load = [&](const std::string& group) {
        check(cudaStreamSynchronize(stream), "calcular");
        loaded.clear();
        size_t used = 0;
        for (const TensorEntry* t : groups[group]) {
            if (!loader_.read_tensor_data(*t, host.data() + used, t->size)) throw std::runtime_error("no pude leer " + t->name);
            loaded[t->name] = {t, weights.data + used};
            used += aligned(t->size);
        }
        if (used) check(cudaMemcpy(weights.data, host.data(), used, cudaMemcpyHostToDevice), "subir pesos");
    };
    const auto find = [&](const std::string& name) {
        const auto found = loaded.find(name);
        if (found == loaded.end()) throw std::runtime_error("al HNF le falta " + name);
        return found->second;
    };
    const auto plain = [&](const std::string& name) { return reinterpret_cast<const half*>(find(name).second); };

    const size_t dense_size = std::max({size_t(c.inner) * W, size_t(W) * c.patch_values(), size_t(c.projection) * W * unit,
                                        size_t(c.projection) * std::max(c.projection, c.out_hidden)});
    Device<half> dense(dense_size);
    // out[filas, outs] = scale · x[filas, ins] · pesoᵀ. El peso queda descomprimido en `dense`: vale para varias tandas.
    const auto matrix = [&](const std::string& name, uint32_t ins, uint32_t outs) {
        const auto [entry, data] = find(name);
        if (entry->dtype == "fp16") return reinterpret_cast<const half*>(data);
        const bool four = entry->dtype == "q4a_b32";
        if (!four && entry->dtype != "q8_b32") throw std::runtime_error(name + ": formato de visión desconocido");
        launch_glimmer_vision_dequant(data, four, dense.data, int(outs), int(ins), stream);
        return static_cast<const half*>(dense.data);
    };
    const auto multiply = [&](const half* x, const half* w, half* out, uint32_t rows, uint32_t ins, uint32_t outs) {
        launch_matmul_fp16_cublas(x, w, out, int(rows), int(ins), int(outs), stream);
    };

    Device<half> normed(size_t(n) * std::max(W, c.patch_values())), flat(size_t(n) * W);
    Device<half> q(size_t(n) * H * kHead), k(size_t(n) * H * kHead), v(size_t(n) * H * kHead), seen(size_t(n) * H * kHead);
    Device<half> wide(std::max(size_t(std::min(n, kMlpRows)) * c.inner, size_t(0)));
    Device<int32_t> d_positions(positions), d_order(order), d_merged(merged);
    std::vector<float> residual_host(size_t(n) * W);
    Device<float> residual(size_t(n) * W);

    const auto show = [&](int layer) {
        if (!on_layer) return;
        check(cudaMemcpy(residual_host.data(), residual.data, residual_host.size() * sizeof(float), cudaMemcpyDeviceToHost), "bajar el residuo");
        std::vector<float> rows(residual_host.size());
        for (uint32_t i = 0; i < n; ++i) std::copy_n(residual_host.data() + size_t(i) * W, W, rows.data() + size_t(order[i]) * W);
        on_layer(layer, rows);
    };

    load("vision.embed");
    check(cudaMemcpy(normed.data, input.values.data(), input.values.size() * sizeof(half), cudaMemcpyHostToDevice), "subir la imagen");
    multiply(normed.data, matrix("vision.embed.patch.weight", c.patch_values(), W), flat.data, n, c.patch_values(), W);
    launch_glimmer_vision_gather(flat.data, d_order.data, normed.data, int(n), int(W), 1, stream);
    {
        const auto [entry, unused] = find("vision.embed.position");
        std::vector<half> table(entry->size / sizeof(half)), first(size_t(n) * W);
        if (!loader_.read_tensor_data(*entry, table.data(), entry->size) || table.size() != size_t(c.grid) * c.grid * W)
            throw std::runtime_error("la tabla de posiciones de la visión no es la que se espera");
        check(cudaMemcpy(first.data(), normed.data, first.size() * sizeof(half), cudaMemcpyDeviceToHost), "bajar los parches");
        const std::vector<float> learned = positions_of(table, c.grid, input.rows, input.columns, W);
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t d = 0; d < W; ++d)
                residual_host[size_t(i) * W + d] = __half2float(first[size_t(i) * W + d]) + learned[size_t(order[i]) * W + d];
        check(cudaMemcpy(residual.data, residual_host.data(), residual_host.size() * sizeof(float), cudaMemcpyHostToDevice), "subir los parches");
    }
    launch_glimmer_vision_norm(residual.data, plain("vision.embed.ln_pre.weight"), plain("vision.embed.ln_pre.bias"), normed.data, int(n), int(W), c.eps, stream);
    launch_draft_widen(normed.data, residual.data, int(n), int(W), stream);
    show(-1);

    const float scale = 1.0f / std::sqrt(float(D));
    for (uint32_t l = 0; l < c.depth; ++l) {
        const std::string at = "vision.layer" + std::to_string(l) + ".";
        load("vision.layer" + std::to_string(l));
        launch_glimmer_vision_norm(residual.data, plain(at + "ln1.weight"), plain(at + "ln1.bias"), normed.data, int(n), int(W), c.eps, stream);
        const std::pair<const char*, half*> parts[] = {{"q_proj", q.data}, {"k_proj", k.data}, {"v_proj", v.data}};
        for (const auto& [name, out] : parts) {
            const std::string full = at + "attn." + name;
            multiply(normed.data, matrix(full + ".weight", W, W), flat.data, n, W, W);
            launch_glimmer_vision_heads(flat.data, plain(full + ".bias"), out == v.data ? nullptr : d_positions.data, out, int(n), int(H), int(D),
                                        c.theta, stream);
        }
        const std::vector<uint32_t> whole{0, n};
        const std::vector<uint32_t>& spans = c.layer_types[l] == 'g' ? whole : windows;
        for (size_t s = 0; s + 1 < spans.size(); ++s) {
            const size_t from = size_t(spans[s]) * H * kHead;
            const int rows = int(spans[s + 1] - spans[s]);
            if (!launch_attention_cross_flash_fp16(q.data + from, k.data + from, v.data + from, seen.data + from, rows, rows, int(H), int(kHead), scale, stream))
                throw std::runtime_error("esta tarjeta no puede con la atención de la visión");
        }
        launch_glimmer_vision_unpad(seen.data, flat.data, int(n), int(H), int(D), stream);
        multiply(flat.data, matrix(at + "attn.proj.weight", W, W), normed.data, n, W, W);
        launch_glimmer_vision_residual(residual.data, normed.data, plain(at + "attn.proj.bias"), int(n), int(W), 1.0f, stream);

        launch_glimmer_vision_norm(residual.data, plain(at + "ln2.weight"), plain(at + "ln2.bias"), normed.data, int(n), int(W), c.eps, stream);
        for (uint32_t first = 0; first < n; first += kMlpRows) {
            const uint32_t rows = std::min(kMlpRows, n - first);
            multiply(normed.data + size_t(first) * W, matrix(at + "mlp.fc1.weight", W, c.inner), wide.data, rows, W, c.inner);
            launch_glimmer_vision_bias_gelu(wide.data, plain(at + "mlp.fc1.bias"), int(rows), int(c.inner), stream);
            launch_matmul_fp16_cublas_scaled(wide.data, matrix(at + "mlp.fc2.weight", c.inner, W), flat.data, int(rows), int(c.inner), int(W), kMlpScale, stream);
            launch_glimmer_vision_residual(residual.data + size_t(first) * W, flat.data, plain(at + "mlp.fc2.bias"), int(rows), int(W), 1.0f / kMlpScale, stream);
        }
        show(int(l));
    }

    load("vision.ln_post");
    launch_glimmer_vision_norm(residual.data, plain("vision.ln_post.weight"), plain("vision.ln_post.bias"), normed.data, int(n), int(W), c.eps, stream);
    load("vision.merger");
    launch_glimmer_vision_gather(normed.data, d_merged.data, flat.data, int(tokens), int(W), int(unit), stream);
    const uint32_t P = c.projection;
    Device<half> first(size_t(tokens) * P), second(size_t(tokens) * P), out(size_t(tokens) * c.out_hidden);
    multiply(flat.data, matrix("vision.merger.fc1.weight", W * unit, P), first.data, tokens, W * unit, P);
    launch_glimmer_vision_bias_gelu(first.data, nullptr, int(tokens), int(P), stream);
    multiply(first.data, matrix("vision.merger.fc2.weight", P, P), second.data, tokens, P, P);
    launch_glimmer_vision_bias_gelu(second.data, nullptr, int(tokens), int(P), stream);
    multiply(second.data, matrix("vision.merger.proj.weight", P, c.out_hidden), out.data, tokens, P, c.out_hidden);
    check(cudaStreamSynchronize(stream), "terminar");
    std::vector<half> result(size_t(tokens) * c.out_hidden);
    check(cudaMemcpy(result.data(), out.data, result.size() * sizeof(half), cudaMemcpyDeviceToHost), "bajar los vectores");
    return result;
}

}  // namespace helios
