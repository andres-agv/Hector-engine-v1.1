// LoRA de Wan 2.2 sin el modelo: ficheros safetensors hechos aquí (nombres originales, de diffusers y de
// kohya), lo que se rechaza y por qué, y la op que las suma, contra la CPU.
#include "engine.hpp"
#include "kernels.hpp"
#include "optype.hpp"
#include "safetensors_write.hpp"
#include "wan22_lora.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>

using namespace helios;
using safetensors_test::T;
using safetensors_test::tensor;
using safetensors_test::stored;
namespace fs = std::filesystem;

namespace {

constexpr uint32_t D = 64, F = 160, L = 2;   // ancho, capa oculta de la MLP y bloques
fs::path folder;

void require(bool ok, const std::string& what) { if (!ok) throw std::runtime_error(what); }

std::string store(const std::string& name, const std::vector<T>& tensors, size_t cut = 0) { return safetensors_test::save((folder / name).string(), tensors, cut); }

void rejects(const std::string& what, const std::string& reason, const std::function<void()>& f) {
    try { f(); } catch (const std::exception& e) {
        require(std::string(e.what()).find(reason) != std::string::npos, what + ": otro motivo: " + e.what());
        std::printf("rechaza %s: %s\n", what.c_str(), e.what());
        return;
    }
    throw std::runtime_error("acepta " + what);
}

// Aplica una LoRA cargada a [M, K] y la compara con y + fuerza·alpha/rango·(x·downᵀ)·upᵀ en FP64.
void apply(Engine& engine, const Wan22LoraSet::Use& use, const T& down, const T& up, double factor) {
    const uint32_t M = 37, r = down.shape[0], K = down.shape[1], N = up.shape[0];
    T x = tensor("", "F16", {M, K}, 2), y = tensor("", "F16", {M, N}, 0.05f);   // pequeño: su redondeo no tapa la LoRA
    auto& tensors = engine.tensors();
    const auto put = [&](const char* name, const T& t) {
        std::vector<half> h(t.v.size());
        for (size_t i = 0; i < h.size(); ++i) h[i] = __float2half(t.v[i]);
        tensors.allocate_and_register(name, t.shape, dtype::FP16());
        cudaMemcpy(tensors.get(name)->ptr, h.data(), h.size() * 2, cudaMemcpyHostToDevice);
    };
    put("x", x); put("y", y);
    tensors.allocate_and_register("mid", {M, 64}, dtype::FP16());
    CommandBuffer cb;
    cb.add_op(OpTypeRegistry::instance().get_id("wan_lora"), "y").in({"x", use.down, use.up}).set("mid", std::string("mid")).set("factor", use.factor);
    engine.execute(cb);
    engine.sync();
    std::vector<half> got(y.v.size());
    cudaMemcpy(got.data(), tensors.get("y")->ptr, got.size() * 2, cudaMemcpyDeviceToHost);
    double diff = 0, norm = 0;
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<double> h(r, 0.0);
        for (uint32_t a = 0; a < r; ++a)
            for (uint32_t k = 0; k < K; ++k) h[a] += double(stored("F16", x.v[m * K + k])) * stored(down.dtype, down.v[a * K + k]);
        for (uint32_t n = 0; n < N; ++n) {
            double add = 0;
            for (uint32_t a = 0; a < r; ++a) add += h[a] * stored(up.dtype, up.v[n * r + a]);
            add *= factor;
            const double e = __half2float(got[m * N + n]) - (stored("F16", y.v[m * N + n]) + add);
            diff += e * e;
            norm += add * add;
        }
    }
    const double error = std::sqrt(diff / norm);
    std::printf("%s: %.2e de lo que suma la LoRA\n", use.down.c_str(), error);
    require(error < 5e-3, "la LoRA no suma lo que debe");
    for (const char* name : {"x", "y", "mid"}) tensors.remove(name);
}

}  // namespace

int main() {
    folder = fs::temp_directory_path() / ("wan22_lora_" + std::to_string(std::random_device{}()));
    fs::create_directories(folder);
    int result = 0;
    try {
        EngineConfig engine_config;
        engine_config.scratch_pool.pool_size_bytes = 0;
        engine_config.scratch_pool.auto_fraction = 0.0f;
        Engine engine(engine_config);
        kernels::register_all_kernels(engine);
        ModelConfig config;
        config.params["video_experts"] = std::string("dit_high,dit_low");
        config.params["dit_layers"] = int64_t(L);
        config.params["dit_heads"] = int64_t(4);
        config.params["dit_head_dim"] = int64_t(D / 4);
        config.params["dit_mlp_hidden"] = int64_t(F);

        // Nombres originales, BF16, sin alpha; `up` diminuto, como sale de entrenar.
        const std::string o = "diffusion_model.blocks.1.";
        const std::vector<T> high = {tensor(o + "self_attn.q.lora_A.weight", "BF16", {8, D}, 0.1f), tensor(o + "self_attn.q.lora_B.weight", "BF16", {D, 8}, 1e-5f),
                                     tensor(o + "ffn.0.lora_A.weight", "BF16", {4, D}, 0.1f), tensor(o + "ffn.0.lora_B.weight", "BF16", {F, 4}, 0.05f)};
        // kohya, FP16, con alpha.
        const std::string k = "lora_unet_blocks_0_";
        T alpha = tensor(k + "ffn_2.alpha", "F16", {}, 1);
        alpha.v[0] = 4;
        const std::vector<T> low = {tensor(k + "ffn_2.lora_down.weight", "F16", {16, F}, 0.1f), tensor(k + "ffn_2.lora_up.weight", "F16", {D, 16}, 0.03f), alpha};
        // diffusers, FP32, los dos modelos en uno.
        const std::vector<T> both = {tensor("transformer.blocks.1.attn1.to_q.lora_A.weight", "F32", {8, D}, 0.1f), tensor("transformer.blocks.1.attn1.to_q.lora_B.weight", "F32", {D, 8}, 0.05f),
                                     tensor("transformer_2.blocks.0.attn2.to_out.0.lora_A.weight", "F32", {8, D}, 0.1f), tensor("transformer_2.blocks.0.attn2.to_out.0.lora_B.weight", "F32", {D, 8}, 0.05f)};
        const std::string h = store("high.safetensors", high), l = store("low.safetensors", low), b = store("both.safetensors", both);

        Wan22LoraSet set;
        set.open(engine, config, {{h, l, 0.5f}, {b, "", -1.5f}});
        require(!set.empty() && set.max_rank() == 16, "rango máximo");
        require(set.uses(0, 1, "self.q").empty(), "se usa antes de cargarla");
        set.load(engine, 0);
        set.load(engine, 1);
        const auto q = set.uses(0, 1, "self.q"), up = set.uses(0, 1, "mlp_up"), down = set.uses(1, 0, "mlp_down"), out = set.uses(1, 0, "cross.o");
        require(q.size() == 2 && up.size() == 1 && down.size() == 1 && out.size() == 1, "no encuentra las matrices");
        require(set.uses(1, 1, "self.q").empty() && set.uses(0, 0, "self.q").empty() && set.uses(0, 1, "self.k").empty(), "matrices de más");
        require(q[0].down == "dit_high.block1.lora0.self.q.down", "nombre en el registro: " + q[0].down);
        apply(engine, up[0], high[2], high[3], 0.5);
        apply(engine, down[0], low[0], low[1], 0.5 * 4 / 16);
        apply(engine, q[1], both[0], both[1], -1.5);
        apply(engine, out[0], both[2], both[3], -1.5);
        {   // con `up` a 1e-5 lo que suma se pierde en el redondeo de y: se mira el factor guardado
            const TensorInfo* t = engine.tensors().get(q[0].up);
            for (size_t i = 0; i < t->numel(); ++i) {
                const float want = 0.5f * stored("BF16", high[1].v[i]), got = __half2float(static_cast<const half*>(t->allocation_ptr)[i]) * q[0].factor;
                require(std::fabs(want - got) <= 1e-8f, "un `up` diminuto pierde cifras");
            }
        }
        const size_t before = engine.tensors().count();
        set.open(engine, config, {{h, l, 1.0f}, {b, "", 1.0f}});
        require(set.loaded(0) && set.uses(0, 1, "mlp_up")[0].factor == 2 * up[0].factor, "cambiar la fuerza no debe releer los ficheros");
        set.open(engine, config, {{"-", l, 1.0f}});
        require(engine.tensors().count() == before - 10 && !set.loaded(0), "no suelta las LoRA de antes");
        set.load(engine, 0);
        set.load(engine, 1);
        require(set.uses(0, 1, "self.q").empty() && set.uses(1, 0, "mlp_down").size() == 1, "solo en un modelo");
        set.open(engine, config, {});
        require(set.empty() && engine.tensors().count() == before - 10, "sin LoRA no queda nada");

        const auto open = [&](const std::string& a, const std::string& c) { return [&, a, c] { set.open(engine, config, {{a, c, 1.0f}}); }; };
        rejects("un fichero que no está", "no se puede abrir", open(h + "x", l));
        rejects("un solo modelo sin decirlo", "hacen falta los dos", open(h, ""));
        rejects("los dos modelos y otro al lado", "va solo", open(b, l));
        rejects("un fichero cortado", "se sale del fichero", open(store("corta.safetensors", high, 100), l));
        rejects("otra cosa", "no es un safetensors", open([&] { const std::string p = (folder / "x").string(); std::ofstream(p) << "<html>no está aquí</html>"; return p; }(), l));
        rejects("otro ancho", "es de otro modelo", open(store("ancho.safetensors", {tensor(o + "self_attn.q.lora_A.weight", "F16", {8, D / 2}, 1), tensor(o + "self_attn.q.lora_B.weight", "F16", {D / 2, 8}, 1)}), l));
        rejects("un bloque que no hay", "toca el bloque 7", open(store("bloque.safetensors", {tensor("blocks.7.self_attn.q.lora_A.weight", "F16", {8, D}, 1), tensor("blocks.7.self_attn.q.lora_B.weight", "F16", {D, 8}, 1)}), l));
        rejects("media LoRA", "le falta la mitad", open(store("media.safetensors", {high[0]}), l));
        std::vector<T> more = high;
        more.push_back(tensor(o + "cross_attn.k_img.lora_A.weight", "F16", {8, D}, 1));
        rejects("una de imagen a vídeo", "no sé aplicar", open(store("i2v.safetensors", more), l));
        rejects("una fuerza sin sentido", "fuerza", [&] { set.open(engine, config, {{h, l, NAN}}); });
        std::vector<T> broken = high;
        broken[0].dtype = "F32";
        broken[0].v[3] = INFINITY;
        set.open(engine, config, {{store("inf.safetensors", broken), l, 1.0f}});
        rejects("valores infinitos", "valores no válidos", [&] { set.load(engine, 0); });
        set.open(engine, config, {});
        require(engine.tensors().count() == before - 10, "un fallo al cargar deja tensores sueltos");
        std::printf("PASS: LoRA de Wan 2.2\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        result = 1;
    }
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    return result;
}
