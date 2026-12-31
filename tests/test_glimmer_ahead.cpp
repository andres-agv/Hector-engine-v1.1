// GlimmerAheadTest: con el borrador de Muse Glimmer, los logits de cada puesto son los de siempre.
//
// Una sesión lee de uno en uno un texto que ha escrito el propio modelo, así que unas propuestas del borrador coinciden
// con él (y ese puesto sale de un paso anterior) y otras no (y hay que volver atrás). Calcular 16 puestos de golpe
// redondea distinto que de uno en uno; para distinguirlo de un puesto o una K/V equivocados se mide también lo que
// cambia el texto con un token cambiado de cada 16: el borrador tiene que quedar muy por debajo.
//
// Uso: test_glimmer_ahead <glimmer.hnf>   (el sintético de tools/glimmer/glimmer_sintetico.py, que lleva borrador)
#include "inference_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using helios::InferenceSession;

namespace {

using Rows = std::vector<std::vector<float>>;

void load(InferenceSession& session, const char* path, bool draft) {
#ifdef _WIN32
    _putenv_s("HELIOS_BORRADOR", draft ? "si" : "no");
#else
    setenv("HELIOS_BORRADOR", draft ? "si" : "no", 1);
#endif
    InferenceSession::Config config;
    config.hnf_path = path;
    config.max_seq_len = 256;
    config.temperature = 0.0f;
    std::string error;
    if (!session.load(config, &error)) throw std::runtime_error(error);
}

Rows logits(InferenceSession& session, const std::vector<int32_t>& ids) {
    Rows rows;
    session.argmax_each(ids, 0, [&](uint32_t, const std::vector<float>& row) { rows.push_back(row); });
    return rows;
}

// Diferencia relativa de los logits: la media y la del peor puesto.
std::pair<double, double> compare(const Rows& a, const Rows& b) {
    double sum = 0, worst = 0;
    for (size_t r = 0; r < a.size(); ++r) {
        double difference = 0, total = 0;
        for (size_t i = 0; i < a[r].size(); ++i) {
            difference += std::pow(double(a[r][i]) - b[r][i], 2);
            total += std::pow(double(a[r][i]), 2);
        }
        const double relative = std::sqrt(difference / total);
        if (!std::isfinite(relative)) return {HUGE_VAL, HUGE_VAL};
        sum += relative;
        worst = std::max(worst, relative);
    }
    return {sum / double(a.size()), worst};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        std::vector<int32_t> ids = {200000, 1234, 777, 4321};
        Rows with;
        {
            InferenceSession session;
            load(session, argv[1], true);
            while (ids.size() < 100) ids.push_back(session.argmax_each(ids).back());
            with = logits(session, ids);
        }
        InferenceSession session;
        load(session, argv[1], false);
        const Rows without = logits(session, ids);
        std::vector<int32_t> other = ids;
        for (size_t i = 8; i < other.size(); i += 16) other[i] = 5000 + int32_t(i);
        const auto draft = compare(without, with), changed = compare(without, logits(session, other));
        size_t differ = 0;
        for (size_t r = 0; r < with.size(); ++r) differ += with[r] != without[r];
        std::printf("con el borrador, los logits se apartan %.4f de media y %.4f en el peor puesto; con un token cambiado de cada 16, %.4f de media "
                    "(%zu de %zu puestos no son idénticos)\n", draft.first, draft.second, changed.first, differ, with.size());
        // Si no hubiera borrador, los dos caminos serían el mismo y la prueba no diría nada.
        return differ && draft.first < changed.first / 4 && draft.second < changed.first ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
