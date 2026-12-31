// Compara el borrador de Muse Glimmer 1.5 del motor con los volcados de tools/glimmer/glimmer_draft_ref.py.
//
//     glimmer_draft_dump <modelo.hnf> <carpeta de volcados de glimmer_ref.py, con borrador/ dentro>
//
// Su contexto son las capas de la referencia, no las del motor: lo que se aparta es solo del borrador. Da el error
// relativo del contexto, de cada capa del bloque y de la salida, y cuántas propuestas son las mismas.
#include "engine.hpp"
#include "glimmer_draft.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"
#include "npy.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <memory>

using namespace helios;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "uso: %s <modelo.hnf> <carpeta de volcados>\n", argv[0]);
        return 2;
    }
    try {
        const std::string ref = std::string(argv[2]) + "/", out = ref + "borrador/";
        const std::vector<int32_t> ids = Npy(ref + "input_ids.npy").ids(), anchors = Npy(out + "anclas.npy").ids();
        HnfLoader loader;
        if (!loader.open(argv[1])) throw std::runtime_error("no pude abrir el HNF");
        const GlimmerShape text = GlimmerShape::read(loader.config());
        const auto shape = DraftShape::read(loader, text);
        if (!shape) throw std::runtime_error("el HNF no trae borrador");
        EngineConfig config;
        cudaStreamCreate(&config.stream);
        Engine engine(config);
        kernels::register_all_kernels(engine);
        loader.set_tensor_filter([](const TensorEntry& t) { return t.name.find("text.layer") != 0; });
        if (!loader.load_block(BLOCK_TEXT_MODEL, engine) || !loader.load_block(BLOCK_DRAFT, engine)) throw std::runtime_error(loader.last_error());

        const uint32_t total = uint32_t(ids.size()), H = text.hidden, T = shape->block, n = uint32_t(shape->targets.size());
        engine.tensors().allocate_and_register(std::string(GlimmerModel::kCaptured) + "@", {total, n * H}, dtype::FP16());
        std::vector<__half> captured(size_t(total) * n * H);
        for (uint32_t s = 0; s < n; ++s) {
            const std::vector<float> layer = Npy(ref + "capa" + std::to_string(shape->targets[s]) + ".npy").floats(0, size_t(total) * H);
            for (uint32_t t = 0; t < total; ++t)
                for (uint32_t c = 0; c < H; ++c) captured[(size_t(t) * n + s) * H + c] = __float2half_rn(layer[size_t(t) * H + c]);
        }
        cudaMemcpy(engine.tensors().at(std::string(GlimmerModel::kCaptured) + "@").ptr, captured.data(), captured.size() * 2, cudaMemcpyHostToDevice);
        GlimmerDraft draft(*shape, text);
        draft.prepare(engine, nullptr, text.layers);
        draft.open_session("s");

        const auto fetch = [&](const char* name, size_t first, size_t count) {
            engine.sync();
            const TensorInfo& t = engine.tensors().at(name);
            std::vector<float> values(count);
            if (t.dtype == dtype::FP16()) {
                std::vector<__half> h(count);
                cudaMemcpy(h.data(), static_cast<__half*>(t.ptr) + first, count * 2, cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < count; ++i) values[i] = __half2float(h[i]);
            } else {
                cudaMemcpy(values.data(), static_cast<float*>(t.ptr) + first, count * 4, cudaMemcpyDeviceToHost);
            }
            return values;
        };
        std::vector<std::unique_ptr<Npy>> want;
        for (uint32_t l = 0; l < shape->layers; ++l) want.push_back(std::make_unique<Npy>(out + "capa" + std::to_string(l) + ".npy"));
        Npy want_context(out + "contexto.npy"), want_final(out + "final.npy");
        const std::vector<int32_t> paths = Npy(out + "propuestas.npy").ids();
        std::vector<Error> errors(shape->layers);
        Error context_error, final_error;
        size_t same = 0, first_same = 0, prefix = 0;
        uint32_t fed = 0;
        for (size_t b = 0; b < anchors.size(); ++b) {
            const uint32_t at = uint32_t(anchors[b]);
            while (fed < at) {
                const uint32_t rows = std::min(GlimmerDraft::kSlice, at - fed);
                engine.execute(draft.context(fed, rows));
                context_error.add(fetch(GlimmerDraft::kContext, 0, size_t(rows) * H), want_context.floats(size_t(fed) * H, size_t(rows) * H));
                for (uint32_t l = 0; l < shape->layers; ++l) engine.execute(draft.context_layer(l, rows, fed, "s"));
                fed += rows;
            }
            std::vector<int32_t> got(T - 1);
            draft.propose("s", at, ids[at], got.data());
            bool all = true;
            for (uint32_t t = 0; t + 1 < T; ++t) {
                const bool equal = got[t] == paths[b * (T - 1) + t];
                same += equal;
                first_same += equal && t == 0;
                all = all && equal;
                prefix += all;
            }
            engine.execute(draft.input());
            const size_t count = size_t(T) * H, start = b * count;
            for (uint32_t l = 0; l < shape->layers; ++l) {
                engine.execute(draft.block_layer(l, at, "s"));
                errors[l].add(fetch(GlimmerDraft::kHidden, 0, count), want[l]->floats(start, count));
            }
            engine.execute(draft.head());
            final_error.add(fetch(GlimmerDraft::kFinal, 0, count), want_final.floats(start, count));
        }
        std::printf("contexto %.4f\n", context_error.value());
        for (uint32_t l = 0; l < shape->layers; ++l) std::printf("capa %u %.4f\n", l, errors[l].value());
        const double blocks = double(anchors.size());
        std::printf("final %.4f\n%zu bloques: la misma primera propuesta en el %.1f %%, el %.1f %% de todas, %.1f seguidas de %u\n", final_error.value(),
                    anchors.size(), 100 * double(first_same) / blocks, 100 * double(same) / (blocks * (T - 1)), double(prefix) / blocks, T - 1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
