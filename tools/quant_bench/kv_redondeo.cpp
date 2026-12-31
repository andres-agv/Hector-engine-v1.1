// Cuánto cambia un modelo si el KV se guarda redondeado (kernels/attention/kv_round.cu), con el texto forzado.
//
//     kv_redondeo <modelo.hnf> <ids> <desde> [modo...]
//
// Lee los ids de uno en uno, como el decode, una vez con el KV en FP16 y otra por modo (hq8, fila8, hq4; «no» repite
// el FP16 y da el ruido propio del motor). Desde el puesto <desde>, por modo: KL(FP16 ‖ modo) media, el más probable
// igual, y cuánto sube la pérdida del token siguiente de verdad, con su error típico. La referencia se queda en RAM
// en FP16: 2 bytes por puesto y token del vocabulario. ARGMAX_CTX, la ventana (por defecto, los ids).
#include "inference_session.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

// Pasa los logits a log-probabilidades en su sitio.
void log_softmax(std::vector<float>& x) {
    const float top = *std::max_element(x.begin(), x.end());
    double sum = 0.0;
    for (float& v : x) { v -= top; sum += std::exp(v); }
    const float norm = float(std::log(sum));
    for (float& v : x) v -= norm;
}

struct Stats {
    double sum = 0.0, squares = 0.0;
    size_t n = 0;
    void add(double x) { sum += x; squares += x * x; ++n; }
    double mean() const { return n ? sum / n : 0.0; }
    double error() const { return n > 1 ? std::sqrt(std::max(0.0, squares / n - mean() * mean()) / (n - 1)) : 0.0; }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "uso: kv_redondeo <modelo.hnf> <ids> <desde> <modo...>\n"); return 1; }
    std::vector<int32_t> ids;
    std::ifstream in(argv[2]);
    for (std::string token; std::getline(in, token, ',');) ids.push_back(std::stoi(token));
    const uint32_t from = uint32_t(std::atoi(argv[3]));
    if (ids.size() < size_t(from) + 2) { std::fprintf(stderr, "faltan ids\n"); return 1; }

    helios::InferenceSession::Config config;
    config.hnf_path = argv[1];
    config.max_seq_len = std::getenv("ARGMAX_CTX") ? uint32_t(std::atoi(std::getenv("ARGMAX_CTX"))) : uint32_t(ids.size() + 16);
    config.temperature = 0.0f;
    helios::kernels::set_kv_round(helios::kernels::KvRound::Off);
    helios::InferenceSession session;
    std::string error;
    if (!session.load(config, &error)) { std::fprintf(stderr, "no carga: %s\n", error.c_str()); return 1; }

    std::vector<half> reference;
    size_t vocab = 0;
    Stats base_loss;
    std::vector<double> losses;
    std::vector<float> row;
    session.argmax_each(ids, from, [&](uint32_t i, const std::vector<float>& logits) {
        row = logits;
        log_softmax(row);
        if (!vocab) { vocab = row.size(); reference.reserve(vocab * (ids.size() - from)); }
        for (float v : row) reference.push_back(__float2half(std::max(v, -65504.0f)));
        const double loss = i + 1 < ids.size() ? -row[ids[i + 1]] : 0.0;
        losses.push_back(loss);
        if (i + 1 < ids.size()) base_loss.add(loss);
    });
    std::printf("FP16: %zu puestos de %zu, perdida %.4f\n", ids.size() - from, ids.size(), base_loss.mean());
    std::fflush(stdout);

    for (int a = 4; a < argc; ++a) {
        helios::kernels::set_kv_round(helios::kernels::kv_round_mode(argv[a]));
        Stats kl, same, change;
        session.argmax_each(ids, from, [&](uint32_t i, const std::vector<float>& logits) {
            row = logits;
            log_softmax(row);
            const half* ref = reference.data() + size_t(i - from) * vocab;
            double sum = 0.0;
            size_t best_ref = 0, best = 0;
            float top_ref = -INFINITY;
            for (size_t v = 0; v < vocab; ++v) {
                const float r = __half2float(ref[v]);
                if (r > -30.0f) sum += std::exp(double(r)) * (r - row[v]);
                if (r > top_ref) { top_ref = r; best_ref = v; }
                if (row[v] > row[best]) best = v;
            }
            kl.add(sum);
            // Un empate en FP16 no es un cambio de palabra.
            same.add(best == best_ref || __half2float(ref[best]) == top_ref ? 1.0 : 0.0);
            if (i + 1 < ids.size()) change.add(-row[ids[i + 1]] - losses[i - from]);
        });
        std::printf("%-6s KL %.6f +- %.6f | mismo mas probable %.2f %% | perdida %+.5f +- %.5f\n", argv[a], kl.mean(), kl.error(),
                    100.0 * same.mean(), change.mean(), change.error());
        std::fflush(stdout);
    }
    return 0;
}
