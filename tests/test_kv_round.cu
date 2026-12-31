// El redondeo del KV (kernels/attention/kv_round.cu) contra la cuantización HQ8 del conversor (src/hqs/hq8.rs) hecha en
// la CPU, por las dos escrituras del KV: solo cambian las filas nuevas, también al dar la vuelta al anillo, y apagado
// no cambia nada.
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace helios::kernels;

namespace {

std::mt19937 rng(5);

// Como una K de verdad: cada grupo con su escala y algún valor muy por encima del resto.
std::vector<half> sample(size_t n) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = __float2half(normal(rng) * (1.0f + float(i / 32 % 5)) * (i % 97 ? 1.0f : 12.0f));
    return v;
}

float half_at_least(float x) {
    unsigned short bits = __half_as_ushort(__float2half_rn(x));
    if (__half2float(__ushort_as_half(bits)) < x) ++bits;
    return __half2float(__ushort_as_half(bits));
}

void reference(half* x, int n, int group, float limit) {
    std::vector<float> ideal;
    for (int g = 0; g < n; g += group) {
        float top = 0.0f;
        for (int i = g; i < std::min(n, g + group); ++i) top = std::max(top, std::fabs(__half2float(x[i])));
        ideal.push_back(top / limit);
    }
    const float d = half_at_least(*std::max_element(ideal.begin(), ideal.end()));
    for (int i = 0; i < n; ++i) {
        const float q = std::min(255.0f, std::max(1.0f, std::ceil(ideal[i / group] / d * 255.0f)));
        const float step = ideal.size() == 1 ? d : d * q / 255.0f;
        x[i] = __float2half_rn(std::min(limit, std::max(-limit, std::round(__half2float(x[i]) / step))) * step);
    }
}

double error(const std::vector<half>& a, const std::vector<half>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = __half2float(a[i]), y = __half2float(b[i]);
        num += (x - y) * (x - y);
        den += y * y;
    }
    return std::sqrt(num / den);
}

bool run(const char* mode, int heads, int dim, int rows, int slots, int position, bool device_position) {
    const size_t row = size_t(heads) * dim;
    const std::vector<half> k = sample(rows * row), v = sample(rows * row), old = sample(slots * row);
    half *dk, *dv, *ck, *cv;
    int32_t* dp;
    cudaMalloc(&dk, k.size() * 2); cudaMalloc(&dv, v.size() * 2);
    cudaMalloc(&ck, old.size() * 2); cudaMalloc(&cv, old.size() * 2); cudaMalloc(&dp, 4);
    cudaMemcpy(dk, k.data(), k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ck, old.data(), old.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(cv, old.data(), old.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dp, &position, 4, cudaMemcpyHostToDevice);
    const KvRound m = kv_round_mode(mode);
    set_kv_round(m);
    if (device_position) launch_kv_cache_update_dp(dk, dv, ck, cv, 1, rows, heads, dim, slots, dp, nullptr);
    else launch_kv_cache_update(dk, dv, ck, cv, 1, rows, heads, dim, slots, position, nullptr);
    std::vector<half> gk(old.size()), gv(old.size());
    cudaMemcpy(gk.data(), ck, gk.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(gv.data(), cv, gv.size() * 2, cudaMemcpyDeviceToHost);
    const bool failed = cudaGetLastError() != cudaSuccess;
    for (void* p : {(void*)dk, (void*)dv, (void*)ck, (void*)cv, (void*)dp}) cudaFree(p);

    size_t different = 0, stale = 0;
    double worst = 0.0;
    for (int which = 0; which < 2; ++which) {
        const std::vector<half>& source = which ? v : k;
        const std::vector<half>& got = which ? gv : gk;
        std::vector<half> want = old;
        for (int r = 0; r < rows; ++r) {
            half* to = want.data() + size_t((position + r) % slots) * row;
            std::copy_n(source.data() + r * row, row, to);
            if (m == KvRound::Off) continue;
            const int chunk = m == KvRound::Row8 ? dim : 256;
            for (int c = 0; c < int(row); c += chunk) {
                reference(to + c, std::min(chunk, int(row) - c), m == KvRound::Row8 ? dim : 32, m == KvRound::Hq4 ? 7.0f : 127.0f);
            }
        }
        for (int s = 0; s < slots; ++s) {
            const bool fresh = (s - position % slots + slots) % slots < rows;
            for (size_t i = s * row; i < (s + 1) * row; ++i) {
                if (__half_as_ushort(want[i]) != __half_as_ushort(got[i])) ++(fresh ? different : stale);
            }
        }
        worst = std::max(worst, error(got, want));
    }
    const bool ok = !failed && stale == 0 && different == 0;
    std::printf("%-5s %d x %d, %d filas en %d de %d%s: %zu distintos, error %.1e, filas ajenas %zu %s\n", mode, heads, dim,
                rows, position, slots, device_position ? " (GPU)" : "", different, worst, stale, ok ? "" : "FALLO");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    for (const char* mode : {"no", "hq8", "fila8", "hq4"}) {
        for (const bool device_position : {false, true}) {
            ok &= run(mode, 4, 256, 37, 64, 11, device_position);    // Qwen3.5
            ok &= run(mode, 2, 128, 1, 64, 63, device_position);     // cabezas de 128: dos por superbloque
            ok &= run(mode, 1, 512, 20, 48, 40, device_position);    // Gemma global, dando la vuelta al anillo
            ok &= run(mode, 3, 128, 5, 16, 2, device_position);      // superbloque final a medias
        }
    }
    std::printf(ok ? "PASS\n" : "FALLO\n");
    return ok ? 0 : 1;
}
