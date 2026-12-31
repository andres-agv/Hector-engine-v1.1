// kernels/matmul/hqs_tune.cu
// ============================================================================
// AUTOAJUSTE DE LOS GEMV HQS — cronómetro, decisiones y su fichero
// ============================================================================

#include "hqs_tune.hpp"
#include "platform.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace helios {
namespace kernels {

// ============================================================================
// AUTO-TUNE BENCHMARK (local copy to keep TU independent)
// ============================================================================

float benchmark_compact_kernel(
    void(*launcher)(const half*, const uint8_t*, half*, int, int, cudaStream_t),
    const half* input, const uint8_t* weights, half* output,
    int K, int N, cudaStream_t stream
) {
    for (int i = 0; i < 3; i++) launcher(input, weights, output, K, N, stream);
    cudaStreamSynchronize(stream);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    for (int i = 0; i < 10; i++) launcher(input, weights, output, K, N, stream);
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / 10.0f;
}

// La clave (tune_key) está en hqs_tune.hpp.
std::unordered_map<uint64_t, int> s_tune_cache_hq41;
std::unordered_map<uint64_t, int> s_tune_cache_hq51;
std::unordered_map<uint64_t, int> s_tune_cache_hq42;
std::unordered_map<uint64_t, int> s_tune_cache_hq52;
std::unordered_map<std::string, std::unordered_map<uint64_t,int>> s_tune_cache_v3;
std::unordered_map<uint64_t, int> s_tune_cache_hq44;
std::unordered_map<uint64_t, int> s_tune_cache_hq8;

// ----------------------------------------------------------------------------
// Sidecar del auto-tune: ~/.helios/tune.cache (o $HELIOS_HOME/.helios)
// ----------------------------------------------------------------------------
// El benchmark del primer uso decide A/B/C por forma, y entre candidatas
// empatadas el ganador depende del ruido del cronómetro: el mismo binario
// podía elegir distinto en cada arranque. B y C comparten WARPS_PER_ROW=2
// (mismo árbol de reducción, bits idénticos), pero A parte la suma distinto:
// un cruce A<->B/C cambia la trayectoria greedy certificada. El sidecar
// persiste la primera decisión por forma y por GPU; borrar el fichero fuerza
// re-tune. HELIOS_TUNE_NOCACHE=1 desactiva lectura y escritura. Cada GPU tiene
// sus secciones en el fichero: con dos tarjetas ninguna borra lo de la otra.

static PerDevice<bool> s_tune_sidecar_loaded;
static std::string s_tune_sidecar_tail_device;  // GPU de la ultima seccion del fichero
static std::string s_tune_sidecar_path;

static std::string tune_device_name() {
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return "unknown";
    return prop.name;
}

void tune_sidecar_load_once() {
    bool& loaded_here = s_tune_sidecar_loaded.current();
    if (loaded_here) return;
    loaded_here = true;
    if (getenv("HELIOS_TUNE_NOCACHE")) return;
    // Misma semántica que helios_chat: HELIOS_HOME es el directorio de perfil
    // completo; sin él, ~/.helios.
    const char* custom = getenv("HELIOS_HOME");
    std::string dir;
    if (custom && *custom) {
        dir = custom;
    } else {
        const std::string home = platform::home_dir();
        if (home.empty()) return;
        dir = home + "/.helios";
    }
    platform::make_dir(dir, 0700);  // que ya exista es lo normal
    s_tune_sidecar_path = dir + "/tune.cache";
    FILE* f = fopen(s_tune_sidecar_path.c_str(), "r");
    if (!f) return;
    const std::string device = tune_device_name();
    bool device_ok = false;
    int loaded = 0;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') {
            // Cabecera "# helios tune.cache v1 <GPU>": solo cuentan las
            // secciones de esta GPU.
            device_ok = strstr(line, device.c_str()) != nullptr;
            std::string tail(line);
            while (!tail.empty() && tail.back() == '\n') tail.pop_back();
            s_tune_sidecar_tail_device = tail;
            continue;
        }
        if (!device_ok) continue;
        char fmt[16]; int K, N; char choice;
        if (sscanf(line, "%15s %d %d %c", fmt, &K, &N, &choice) != 4) continue;
        int best = choice - 'A';
        // hq44 has four candidates; the older formats keep A-C.
        const int variants = strcmp(fmt, HQ44_TUNE_TAG) == 0 ? HQ44_TUNE_VARIANTS :
                             strcmp(fmt, HQ8_TUNE_TAG) == 0 ? HQ8_TUNE_VARIANTS : 3;
        if (best < 0 || best >= variants) continue;
        uint64_t key = tune_key(K, N);
        if      (strcmp(fmt, "hq41") == 0) s_tune_cache_hq41[key] = best;
        else if (strcmp(fmt, "hq51") == 0) s_tune_cache_hq51[key] = best;
        else if (strcmp(fmt, "hq42") == 0) s_tune_cache_hq42[key] = best;
        else if (strcmp(fmt, "hq52") == 0) s_tune_cache_hq52[key] = best;
        else if (strcmp(fmt,"hq33_g16")==0 || strcmp(fmt,"hq33_g32")==0 ||
                 strcmp(fmt,"hq43_g16")==0 || strcmp(fmt,"hq43_g32")==0 ||
                 strcmp(fmt,"hq53_g16")==0 || strcmp(fmt,"hq53_g32")==0)
            s_tune_cache_v3[fmt][key] = best;
        else if (strcmp(fmt, HQ44_TUNE_TAG) == 0) s_tune_cache_hq44[key] = best;
        else if (strcmp(fmt, HQ8_TUNE_TAG) == 0) s_tune_cache_hq8[key] = best;
        loaded++;
    }
    fclose(f);
    if (getenv("HELIOS_TUNE_DEBUG"))
        fprintf(stderr, "[tune] sidecar: %d decisiones cargadas de %s\n",
                loaded, s_tune_sidecar_path.c_str());
}

void tune_sidecar_append(const char* fmt, int K, int N, int best) {
    if (s_tune_sidecar_path.empty() || getenv("HELIOS_TUNE_NOCACHE")) return;
    FILE* f = fopen(s_tune_sidecar_path.c_str(), "a");
    if (!f) return;
    const std::string header = "# helios tune.cache v1 " + tune_device_name();
    if (s_tune_sidecar_tail_device != header) {
        fprintf(f, "%s\n", header.c_str());
        s_tune_sidecar_tail_device = header;
    }
    fprintf(f, "%s %d %d %c\n", fmt, K, N, (char)('A' + best));
    fclose(f);
}

// Decode GEMVs stream weights from DRAM, but a single MLP matrix (~35 MB) fits in
// L2 (48 MB on the 4070 Ti), so a hot-cache benchmark picks the wrong layout.
// Evict L2 before each timed launch and time only the kernel.
float benchmark_cold_l2(
    void(*launcher)(const half*, const uint8_t*, half*, int, int, cudaStream_t),
    const half* input, const uint8_t* weights, half* output, int K, int N, cudaStream_t stream
) {
    struct Flush { void* data = nullptr; size_t bytes = 0; };
    static PerDevice<Flush> flushes;
    Flush& current = flushes.current();
    void*& flush = current.data;
    size_t& flush_bytes = current.bytes;
    if (!flush) {
        int device = 0, l2 = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device);
        flush_bytes = size_t(l2 > 0 ? l2 : (48 << 20)) * 2;
        if (cudaMalloc(&flush, flush_bytes) != cudaSuccess) { flush = nullptr; flush_bytes = 0; }
    }
    if (!flush) return benchmark_compact_kernel(launcher, input, weights, output, K, N, stream);
    for (int i = 0; i < 3; i++) launcher(input, weights, output, K, N, stream);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float total = 0;
    for (int i = 0; i < 10; i++) {
        cudaMemsetAsync(flush, i, flush_bytes, stream);
        cudaEventRecord(start, stream);
        launcher(input, weights, output, K, N, stream);
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        total += ms;
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return total / 10.0f;
}

} // namespace kernels
} // namespace helios
