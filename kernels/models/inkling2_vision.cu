// kernels/models/inkling2_vision.cu
// ============================================================================
// La torre de visión de Inkling 2 (src/inkling2/inkling2_vision.hpp)
// ============================================================================
//
// Las lineales (cuBLAS), la LayerNorm y la atención completa son las de siempre (la de la torre de
// Gemma). Aquí van la preparación de la imagen en la CPU, el reparto de qkv en cabezas con la RoPE
// por pares, el sesgo con la GELU, el layer scale y el recorrido de la torre, que lee los pesos del
// fichero paso a paso como la de Qwen3.5.

#include "kernels.hpp"
#include "inkling2_vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <stdexcept>

namespace helios {

namespace {

constexpr int BLOCK = 256;
unsigned blocks_for(size_t count) { return unsigned((count + BLOCK - 1) / BLOCK); }

// x (+ sesgo si lo hay) y la GELU exacta si `gelu`.
__global__ void bias_gelu_kernel(half* __restrict__ x, const half* __restrict__ bias, size_t count, int dim, bool gelu) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = __half2float(x[i]) + (bias ? __half2float(bias[i % dim]) : 0.0f);
    if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.7071067812f));
    x[i] = __float2half(v);
}

// x += γ ⊙ y (layer scale).
__global__ void scaled_add_kernel(half* __restrict__ x, const half* __restrict__ y, const half* __restrict__ gamma,
                                  size_t count, int dim) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x[i] = __float2half(__half2float(x[i]) + __half2float(gamma[i % dim]) * __half2float(y[i]));
}

// qkv por token, [q | k | v] de [cabezas, dim] cada uno, a [cabezas, puestos, dim] con q y k girados.
// Pares intercalados (2p, 2p+1): los D/4 primeros con la columna, los siguientes con la fila, con
// frecuencias θ^(-j/(D/4)).
__global__ void split_rope_pairs_kernel(const half* __restrict__ qkv, const int32_t* __restrict__ positions,
                                        half* __restrict__ q, half* __restrict__ k, half* __restrict__ v,
                                        int tokens, int heads, int dim, float theta) {
    const int pairs = dim / 2, quarter = dim / 4;
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= size_t(tokens) * heads * pairs) return;
    const int p = int(at % pairs);
    const int head = int((at / pairs) % heads);
    const int token = int(at / (size_t(pairs) * heads));
    const bool by_column = p < quarter;
    const int j = by_column ? p : p - quarter;
    const float angle = float(positions[2 * token + (by_column ? 1 : 0)]) * powf(theta, -float(j) / float(quarter));
    const float c = cosf(angle), s = sinf(angle);
    const size_t out = (size_t(head) * tokens + token) * dim + 2 * p;
    const half* src = qkv + size_t(token) * 3 * heads * dim + size_t(head) * dim + 2 * p;
    half* const rotated[2] = {q, k};
    for (int part = 0; part < 2; ++part) {
        const half* in = src + size_t(part) * heads * dim;
        const float x0 = __half2float(in[0]), x1 = __half2float(in[1]);
        rotated[part][out] = __float2half(x0 * c - x1 * s);
        rotated[part][out + 1] = __float2half(x1 * c + x0 * s);
    }
    const half* in = src + size_t(2) * heads * dim;
    v[out] = in[0];
    v[out + 1] = in[1];
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("torre de Inkling 2, ") + what + ": " + cudaGetErrorString(error));
}

template <typename T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t count) {
        if (cudaMalloc(&data, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) {
            data = nullptr;
            throw std::runtime_error("torre de Inkling 2: sin memoria de GPU para mirar la imagen");
        }
    }
    ~Device() { if (data) cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

}  // namespace

bool Inkling2VisionConfig::read(const ModelConfig& config) {
    if (config.get<std::string>("vision_family", "") != "inkling2") return false;
    const auto number = [&](const char* key) { return uint32_t(config.get<int64_t>(key, 0)); };
    depth = number("vision_depth");
    hidden = number("vision_hidden");
    heads = number("vision_heads");
    intermediate = number("vision_intermediate");
    patch = number("vision_patch");
    merge = number("vision_merge");
    grid = number("vision_grid");
    projection = number("vision_projection");
    out_hidden = number("vision_out_hidden");
    eps = float(config.get<double>("vision_norm_eps", 1e-5));
    theta = float(config.get<double>("vision_rope_theta", 10000.0));
    image_token = int32_t(config.get<int64_t>("image_token_id", -1));
    if (const char* limit = getenv("HELIOS_VISION_MAX_PARCHES")) {
        const int requested = std::atoi(limit);
        if (requested > 0) max_patches = uint32_t(requested);
    }
    if (merge) max_patches -= max_patches % (merge * merge);
    return depth && hidden && heads && hidden % heads == 0 && (hidden / heads) % 4 == 0 && intermediate && patch &&
           merge && grid && projection && out_hidden && image_token >= 0 && max_patches >= merge * merge;
}

bool inkling2_vision_prepare(const Gemma4RgbView& image, const Inkling2VisionConfig& c, Inkling2VisionInput& out,
                             std::string* error) {
    if (!image.data || !image.width || !image.height) {
        if (error) *error = "imagen vacía";
        return false;
    }
    const uint32_t side = c.token_side(), P = c.patch, M = c.merge, PV = c.patch_values();
    const auto tokens_of = [&](uint32_t w, uint32_t h) { return size_t((h + side - 1) / side) * ((w + side - 1) / side); };
    // Si pasa del tope, se reduce conservando el aspecto hasta que quepa.
    uint32_t width = image.width, height = image.height;
    const size_t max_tokens = c.max_patches / (M * M);
    std::vector<uint8_t> resized;
    Gemma4RgbView view = image;
    if (tokens_of(width, height) > max_tokens) {
        double scale = std::sqrt(double(max_tokens) * side * side / (double(width) * height));
        do {
            width = std::max<uint32_t>(1, uint32_t(image.width * scale));
            height = std::max<uint32_t>(1, uint32_t(image.height * scale));
            scale *= 0.99;
        } while (tokens_of(width, height) > max_tokens);
        if (!resize_rgb_bicubic(image, width, height, resized)) {
            if (error) *error = "no pude reducir la imagen";
            return false;
        }
        view = Gemma4RgbView{resized.data(), width, height, 0};
    }
    const size_t stride = view.row_stride_bytes ? view.row_stride_bytes : size_t(width) * 3;
    const uint32_t R = (height + side - 1) / side, C = (width + side - 1) / side;
    const uint32_t n = R * C * M * M;
    out.grid = {R, C};
    out.width = width;
    out.height = height;
    out.values.assign(size_t(n + 1) * PV, __float2half(0.0f));
    out.positions.assign(size_t(n + 1) * 2, 0);
    // El relleno vale -1 en la escala 0-255, antes de normalizar.
    const float pad = (-1.0f / 255.0f - 0.5f) / 0.5f;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t token = i / (M * M), sub = i % (M * M);
        const uint32_t row = (token / C) * M + sub / M, column = (token % C) * M + sub % M;
        out.positions[2 * (i + 1)] = int32_t(row + 1);
        out.positions[2 * (i + 1) + 1] = int32_t(column + 1);
        half* dst = out.values.data() + size_t(i + 1) * PV;
        for (uint32_t y = 0; y < P; ++y)
            for (uint32_t x = 0; x < P; ++x) {
                const uint32_t py = row * P + y, px = column * P + x;
                for (uint32_t ch = 0; ch < 3; ++ch) {
                    const float v = py < height && px < width
                        ? (float(view.data[size_t(py) * stride + size_t(px) * 3 + ch]) / 255.0f - 0.5f) / 0.5f : pad;
                    dst[(y * P + x) * 3 + ch] = __float2half(v);
                }
            }
    }
    return true;
}

Inkling2VisionRunner::Inkling2VisionRunner(const HnfLoader& loader, const Inkling2VisionConfig& config)
    : loader_(loader), config_(config) {}

bool Inkling2VisionRunner::run(const Gemma4RgbView& image, half* output, Inkling2ImageGrid& grid, cudaStream_t stream,
                               std::string* error) {
    try {
        const Inkling2VisionConfig& c = config_;
        Inkling2VisionInput input;
        if (!inkling2_vision_prepare(image, c, input, error)) return false;
        grid = input.grid;
        const uint32_t M = c.merge, gh = grid.rows * M, gw = grid.columns * M, n = gh * gw + 1;
        const uint32_t W = c.hidden, H = c.heads, D = W / H, I = c.intermediate, PV = c.patch_values();
        const uint32_t tokens = grid.tokens(), MW = W * M * M;

        // La posición de cada puesto: la del CLS (su fila de parche es cero) y la interpolada de cada
        // parche (bilineal con align_corners=False y los bordes recortados), en FP32.
        const auto host_tensor = [&](const std::string& name) {
            const TensorEntry* entry = nullptr;
            for (const TensorEntry& e : loader_.tensors()) if (e.name == name) entry = &e;
            if (!entry) throw std::runtime_error("el HNF no trae " + name);
            std::vector<half> data(entry->size / sizeof(half));
            if (!loader_.read_tensor_data(*entry, data.data(), entry->size)) throw std::runtime_error("no leo " + name);
            return data;
        };
        std::vector<half> added(size_t(n) * W);
        {
            const std::vector<half> table = host_tensor("vision.embed.position");
            const std::vector<half> cls = host_tensor("vision.embed.class"), cls_pos = host_tensor("vision.embed.class_position");
            for (uint32_t d = 0; d < W; ++d) added[d] = __float2half(__half2float(cls[d]) + __half2float(cls_pos[d]));
            const uint32_t S = c.grid;
            const auto taps = [&](uint32_t index, uint32_t size, uint32_t tap[2], float weight[2]) {
                const float s = (float(index) + 0.5f) * float(S) / float(size) - 0.5f;
                const float f = std::floor(s);
                for (int a = 0; a < 2; ++a) tap[a] = uint32_t(std::min<float>(std::max<float>(f + float(a), 0.0f), float(S - 1)));
                weight[0] = 1.0f - (s - f);
                weight[1] = s - f;
            };
            std::vector<float> sum(W);
            for (uint32_t i = 1; i < n; ++i) {
                uint32_t rt[2], ct[2];
                float rw[2], cw[2];
                taps(uint32_t(input.positions[2 * i] - 1), gh, rt, rw);
                taps(uint32_t(input.positions[2 * i + 1] - 1), gw, ct, cw);
                std::fill(sum.begin(), sum.end(), 0.0f);
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b) {
                        const float weight = rw[a] * cw[b];
                        const half* src = table.data() + (size_t(rt[a]) * S + ct[b]) * W;
                        for (uint32_t d = 0; d < W; ++d) sum[d] += weight * __half2float(src[d]);
                    }
                for (uint32_t d = 0; d < W; ++d) added[size_t(i) * W + d] = __float2half(sum[d]);
            }
        }

        // Memoria de trabajo de esta imagen. Se suelta al salir.
        Device<half> d_values(size_t(n) * PV), x(size_t(n) * W), normed(size_t(n) * W), wide(size_t(n) * std::max(3 * W, I));
        Device<half> q(size_t(n) * W), k(size_t(n) * W), v(size_t(n) * W), attended(size_t(n) * W), temp(size_t(n) * W);
        Device<half> scores(size_t(H) * n * n), merged(size_t(tokens) * c.projection);
        Device<int32_t> d_positions(size_t(n) * 2), valid(size_t(n) * 2);
        check(cudaMemcpy(d_values.data, input.values.data(), input.values.size() * sizeof(half), cudaMemcpyHostToDevice), "subir parches");
        check(cudaMemcpy(temp.data, added.data(), added.size() * sizeof(half), cudaMemcpyHostToDevice), "subir posiciones");
        check(cudaMemcpy(d_positions.data, input.positions.data(), input.positions.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice), "subir posiciones de la RoPE");
        check(cudaMemset(valid.data, 0, size_t(n) * 2 * sizeof(int32_t)), "marcar puestos");

        // Los pesos pasan por una ventana de la tarjeta, un paso cada vez (vision.embed, vision.layerN,
        // vision.merger).
        size_t window_bytes = 0;
        std::map<std::string, size_t> group_bytes;
        for (const TensorEntry& entry : loader_.tensors()) {
            if (entry.block != "vision") continue;
            group_bytes[entry.name.substr(0, entry.name.find('.', 7))] += (entry.size + 15) & ~size_t(15);
        }
        for (const auto& [group, bytes] : group_bytes) window_bytes = std::max(window_bytes, bytes);
        Device<uint8_t> window(window_bytes);
        std::vector<uint8_t> host(window_bytes);
        std::map<std::string, const half*> loaded;
        const auto load = [&](const std::string& prefix) {
            check(cudaStreamSynchronize(stream), "esperar al paso anterior");
            loaded.clear();
            size_t used = 0;
            for (const TensorEntry& entry : loader_.tensors()) {
                if (entry.block != "vision" || entry.name.compare(0, prefix.size(), prefix) != 0) continue;
                if (!loader_.read_tensor_data(entry, host.data() + used, entry.size)) throw std::runtime_error("no leo " + entry.name);
                loaded[entry.name.substr(prefix.size())] = reinterpret_cast<const half*>(window.data + used);
                used += (entry.size + 15) & ~size_t(15);
            }
            if (used == 0) throw std::runtime_error("el HNF no trae " + prefix);
            check(cudaMemcpy(window.data, host.data(), used, cudaMemcpyHostToDevice), "subir pesos de la torre");
        };
        const auto weight = [&](const std::string& name) {
            const auto found = loaded.find(name);
            if (found == loaded.end()) throw std::runtime_error("falta el tensor de visión " + name);
            return found->second;
        };
        // salida[filas, outs] = entrada[filas, ins] · pesoᵀ (+ sesgo) y la GELU si `gelu`.
        const auto linear = [&](const half* in, const std::string& name, half* out, uint32_t rows, uint32_t ins, uint32_t outs,
                                bool bias, bool gelu) {
            kernels::launch_matmul_fp16_cublas(in, weight(name + ".weight"), out, int(rows), int(ins), int(outs), stream);
            if (bias || gelu) {
                bias_gelu_kernel<<<blocks_for(size_t(rows) * outs), BLOCK, 0, stream>>>(
                    out, bias ? weight(name + ".bias") : nullptr, size_t(rows) * outs, int(outs), gelu);
            }
        };

        load("vision.embed.");
        kernels::launch_matmul_fp16_cublas(d_values.data, weight("patch.weight"), x.data, int(n), int(PV), int(W), stream);
        kernels::launch_add_fp16(x.data, temp.data, x.data, size_t(n) * W, stream);
        kernels::launch_layernorm_fp16(x.data, weight("ln_pre.weight"), weight("ln_pre.bias"), normed.data, int(n), int(W),
                                       c.eps, stream);
        check(cudaMemcpyAsync(x.data, normed.data, size_t(n) * W * sizeof(half), cudaMemcpyDeviceToDevice, stream), "norma previa");

        const float scale = 1.0f / std::sqrt(float(D));
        for (uint32_t layer = 0; layer < c.depth; ++layer) {
            load("vision.layer" + std::to_string(layer) + ".");
            kernels::launch_layernorm_fp16(x.data, weight("ln1.weight"), weight("ln1.bias"), normed.data, int(n), int(W), c.eps, stream);
            linear(normed.data, "attn.qkv", wide.data, n, W, 3 * W, true, false);
            split_rope_pairs_kernel<<<blocks_for(size_t(n) * H * (D / 2)), BLOCK, 0, stream>>>(
                wide.data, d_positions.data, q.data, k.data, v.data, int(n), int(H), int(D), c.theta);
            if (!kernels::launch_gemma4_vision_attention_fp16(q.data, k.data, v.data, valid.data, scores.data, attended.data,
                                                              n, H, D, scale, stream)) {
                throw std::runtime_error("falló la atención de la torre");
            }
            kernels::launch_gemma4_vision_head_to_token_fp16(attended.data, temp.data, n, H, D, stream);
            linear(temp.data, "attn.proj", normed.data, n, W, W, true, false);
            scaled_add_kernel<<<blocks_for(size_t(n) * W), BLOCK, 0, stream>>>(x.data, normed.data, weight("ls1"), size_t(n) * W, int(W));
            kernels::launch_layernorm_fp16(x.data, weight("ln2.weight"), weight("ln2.bias"), normed.data, int(n), int(W), c.eps, stream);
            linear(normed.data, "mlp.fc1", wide.data, n, W, I, true, true);
            linear(wide.data, "mlp.fc2", temp.data, n, I, W, true, false);
            scaled_add_kernel<<<blocks_for(size_t(n) * W), BLOCK, 0, stream>>>(x.data, temp.data, weight("ls2"), size_t(n) * W, int(W));
        }

        // Sin el CLS, los cuatro parches de cada token van seguidos: juntarlos es leer la misma memoria
        // como [tokens, 4·ancho].
        load("vision.merger.");
        linear(x.data + W, "proj_in", merged.data, tokens, MW, c.projection, false, true);
        linear(merged.data, "proj_out", output, tokens, c.projection, c.out_hidden, false, false);
        check(cudaStreamSynchronize(stream), "terminar la torre");
        if (keep_output) {
            std::vector<half> raw(size_t(tokens) * c.out_hidden);
            check(cudaMemcpy(raw.data(), output, raw.size() * sizeof(half), cudaMemcpyDeviceToHost), "bajar la salida");
            last_output_.assign(raw.size(), 0.0f);
            for (size_t i = 0; i < raw.size(); ++i) last_output_[i] = __half2float(raw[i]);
        }
        return true;
    } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
    }
}

}  // namespace helios
