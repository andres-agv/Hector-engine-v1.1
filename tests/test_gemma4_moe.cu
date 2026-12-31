#include "kernels.hpp"
#include "hqs_v4_gemv.cuh"
#include "moe_prefill_stage.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace helios::kernels;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << std::endl;
        std::exit(1);
    }
}

void cuda_require(cudaError_t error, const std::string& where) {
    require(error == cudaSuccess, where + ": " + cudaGetErrorString(error));
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    cuda_require(cudaMalloc(&device, host.size() * sizeof(T)), "cudaMalloc");
    cuda_require(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return device;
}

template <typename T>
T* device_array(size_t count) {
    T* device = nullptr;
    cuda_require(cudaMalloc(&device, count * sizeof(T)), "cudaMalloc");
    return device;
}

template <typename T>
std::vector<T> download(const T* device, size_t count) {
    cuda_require(cudaDeviceSynchronize(), "synchronize");
    std::vector<T> host(count);
    cuda_require(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
}

std::vector<half> halves(const std::vector<float>& values) {
    std::vector<half> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = __float2half(values[i]);
    return result;
}

std::vector<float> floats(const std::vector<half>& values) {
    std::vector<float> result(values.size());
    for (size_t i = 0; i < values.size(); ++i) result[i] = __half2float(values[i]);
    return result;
}

template <typename T>
std::vector<T> read(std::ifstream& file, size_t count) {
    std::vector<T> values(count);
    file.read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    require(bool(file), "fixture truncado");
    return values;
}

double relative_error(const std::vector<float>& got, const std::vector<float>& want) {
    require(got.size() == want.size(), "tamaños distintos");
    double difference = 0, reference = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        difference += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        reference += double(want[i]) * want[i];
    }
    return std::sqrt(difference / reference);
}

// Probabilidades iguales: gana el id menor, también cuando el empate cruza el puesto k.
void test_ties_use_the_lowest_id() {
    const std::vector<float> logits{1, 3, 3, 0, 3, 3};
    const std::vector<half> scale = halves({1, 1, 1, 1, 1, 1});
    float* dl = upload(logits);
    half* ds = upload(scale);
    int32_t* di = nullptr;
    float* dw = nullptr;
    cuda_require(cudaMalloc(&di, 3 * sizeof(int32_t)), "indices");
    cuda_require(cudaMalloc(&dw, 3 * sizeof(float)), "weights");
    launch_moe_route(dl, ds, di, dw, 1, 6, 3, 0);
    const auto indices = download(di, 3);
    const auto weights = download(dw, 3);
    require(indices[0] == 1 && indices[1] == 2 && indices[2] == 4, "regla de empates");
    for (float weight : weights) require(std::fabs(weight - 1.0f / 3.0f) < 1e-6f, "pesos renormalizados");
    for (void* p : {static_cast<void*>(dl), static_cast<void*>(ds), static_cast<void*>(di), static_cast<void*>(dw)}) {
        cudaFree(p);
    }
}

void test_reference(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "no abro " + path);
    const auto head = read<int32_t>(file, 6);
    require(head[0] == 0x4D4F4531, "magic del fixture");
    const int L = head[1], E = head[2], K = head[3], H = head[4], I = head[5];
    const auto want_indices = read<int32_t>(file, size_t(L) * K);
    const auto residual = read<float>(file, size_t(L) * H);
    const auto router_scale = read<float>(file, H);
    const auto proj = read<float>(file, size_t(E) * H);
    const auto expert_scale = read<float>(file, E);
    const auto input = read<float>(file, size_t(L) * H);
    const auto gate_up = read<float>(file, size_t(E) * 2 * I * H);
    const auto down = read<float>(file, size_t(E) * H * I);
    const auto want_logits = read<float>(file, size_t(L) * E);
    const auto want_weights = read<float>(file, size_t(L) * K);
    const auto want_output = read<float>(file, size_t(L) * H);

    // Lo que hace Gemma4TextRouter antes de elegir, con los kernels que ya existen.
    half* dresidual = upload(halves(residual));
    float* dscaled = nullptr, *dlogits = nullptr;
    cuda_require(cudaMalloc(&dscaled, size_t(L) * H * sizeof(float)), "scaled");
    cuda_require(cudaMalloc(&dlogits, size_t(L) * E * sizeof(float)), "logits");
    half* dscale = upload(halves(router_scale));
    launch_moe_router_input(dresidual, dscale, dscaled, L, H, 1e-6f, std::pow(float(H), -0.5f), 0);
    half* dproj = upload(halves(proj));
    launch_moe_logits(dscaled, dproj, dlogits, L, E, H, 0);
    const double logits_error = relative_error(download(dlogits, size_t(L) * E), want_logits);
    std::cout << "  logits: error relativo " << logits_error << std::endl;
    require(logits_error < 2e-3, "logits del router");

    half* dexpert_scale = upload(halves(expert_scale));
    int32_t* dindices = nullptr;
    float* dweights = nullptr;
    cuda_require(cudaMalloc(&dindices, size_t(L) * K * sizeof(int32_t)), "indices");
    cuda_require(cudaMalloc(&dweights, size_t(L) * K * sizeof(float)), "weights");
    launch_moe_route(dlogits, dexpert_scale, dindices, dweights, L, E, K, 0);
    const auto indices = download(dindices, size_t(L) * K);
    for (size_t i = 0; i < indices.size(); ++i) require(indices[i] == want_indices[i], "expertos elegidos");
    const double weights_error = relative_error(download(dweights, size_t(L) * K), want_weights);
    std::cout << "  pesos: error relativo " << weights_error << std::endl;
    require(weights_error < 2e-3, "pesos del router");

    // Con los pesos exactos: así el error que se mide es solo el de los expertos.
    float* dexact = upload(want_weights);
    half* dinput = upload(halves(input));
    half* dgate_up = upload(halves(gate_up));
    half* ddown = upload(halves(down));
    half* doutput = nullptr;
    cuda_require(cudaMalloc(&doutput, size_t(L) * H * sizeof(half)), "output");
    cudaStream_t stream;
    cuda_require(cudaStreamCreate(&stream), "stream");
    run_moe_experts_reference(dinput, dindices, dexact, dgate_up, MoeWeights::FP16, ddown, MoeWeights::FP16, doutput, L, E, K, H, I, I, stream);
    const double output_error = relative_error(floats(download(doutput, size_t(L) * H)), want_output);
    std::cout << "  expertos: error relativo " << output_error << std::endl;
    require(output_error < 2e-3, "salida de los expertos");
    cudaStreamDestroy(stream);
}

// El grafo se graba una vez y solo cambian los datos: si el kernel siguiera a los
// argumentos capturados, las repeticiones no coincidirían con la referencia.
void test_graph_replay_follows_the_router(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "no abro " + path);
    const auto head = read<int32_t>(file, 6);
    const int L = head[1], E = head[2], K = head[3], H = head[4], I = head[5];
    read<int32_t>(file, size_t(L) * K);
    read<float>(file, size_t(L) * H);
    read<float>(file, H);
    read<float>(file, size_t(E) * H);
    const auto expert_scale = read<float>(file, E);
    const auto input = read<float>(file, size_t(L) * H);
    const auto gate_up = read<float>(file, size_t(E) * 2 * I * H);
    const auto down = read<float>(file, size_t(E) * H * I);

    half* dscale = upload(halves(expert_scale));
    half* dgate_up = upload(halves(gate_up));
    half* ddown = upload(halves(down));
    float* dlogits = device_array<float>(E);
    half* dinput = device_array<half>(H);
    int32_t* dindices = device_array<int32_t>(K);
    float* dweights = device_array<float>(K);
    half* s1 = device_array<half>(size_t(K) * 2 * I);
    half* s2 = device_array<half>(size_t(K) * I);
    half* s3 = device_array<half>(size_t(K) * H);
    half* doutput = device_array<half>(H);
    half* dreference = device_array<half>(H);

    cudaStream_t stream, capture;
    cuda_require(cudaStreamCreate(&stream), "stream");
    cuda_require(cudaStreamCreate(&capture), "capture stream");
    cuda_require(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal), "begin capture");
    launch_moe_route(dlogits, dscale, dindices, dweights, 1, E, K, capture);
    launch_moe_experts_decode(dinput, dindices, dweights, dgate_up, MoeWeights::FP16, ddown, MoeWeights::FP16, s1, s2, s3, doutput,
                              K, H, I, I, capture);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_require(cudaStreamEndCapture(capture, &graph), "end capture");
    cuda_require(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    std::vector<std::vector<int32_t>> seen;
    for (int token = 0; token < L; ++token) {
        std::vector<float> logits(E);
        for (int e = 0; e < E; ++e) logits[e] = std::sin(float(e * (token + 3)) * 0.7f) * 4.0f;
        const std::vector<half> row = halves(std::vector<float>(input.begin() + size_t(token) * H,
                                                                input.begin() + size_t(token + 1) * H));
        cuda_require(cudaMemcpy(dlogits, logits.data(), E * sizeof(float), cudaMemcpyHostToDevice), "logits");
        cuda_require(cudaMemcpy(dinput, row.data(), H * sizeof(half), cudaMemcpyHostToDevice), "input");
        cuda_require(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_require(cudaStreamSynchronize(stream), "graph sync");
        seen.push_back(download(dindices, K));
        const auto got = floats(download(doutput, H));
        run_moe_experts_reference(dinput, dindices, dweights, dgate_up, MoeWeights::FP16, ddown, MoeWeights::FP16, dreference, 1, E, K, H, I, I, stream);
        const double error = relative_error(got, floats(download(dreference, H)));
        require(error < 1e-3, "replay frente a la referencia, token " + std::to_string(token));
    }
    bool changed = false;
    for (size_t i = 1; i < seen.size(); ++i) changed = changed || seen[i] != seen[0];
    require(changed, "la prueba debe cambiar de expertos entre repeticiones");
    std::cout << "  replay: " << seen.size() << " tokens con expertos distintos en un grafo grabado" << std::endl;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(capture);
    cudaStreamDestroy(stream);
}

// Superbloques HQ44 al azar, con la cola de down llena de pesos no nulos: solo el
// cero de la entrada puede anular esas columnas.
std::vector<uint8_t> random_hq44(std::mt19937& rng, size_t blocks) {
    std::vector<uint8_t> bytes(blocks * hqs_v4::BLOCK_BYTES);
    for (uint8_t& byte : bytes) byte = uint8_t(rng());
    const uint16_t d = __half_as_ushort(__float2half(0.002f));
    const uint16_t dmin = __half_as_ushort(__float2half(0.003f));
    for (size_t block = 0; block < blocks; ++block) {
        std::memcpy(&bytes[block * hqs_v4::BLOCK_BYTES], &d, sizeof(d));
        std::memcpy(&bytes[block * hqs_v4::BLOCK_BYTES + 2], &dmin, sizeof(dmin));
    }
    return bytes;
}

// El enrutador softmax con los 256 expertos y top-8 del Qwen (un warp por token) contra la CPU: los
// mismos ids, en el mismo orden, y los mismos pesos salvo el redondeo de la suma. Con empates sembrados.
void test_route_256_matches_the_cpu() {
    constexpr int L = 5, E = 256, K = 8;
    std::mt19937 rng(5);
    std::vector<float> logits(size_t(L) * E), scale(E);
    for (float& v : logits) v = float(int(rng() % 4001) - 2000) * 1.0e-3f;
    for (float& v : scale) v = 0.5f + float(rng() % 100) * 0.01f;
    for (int t = 0; t < L; ++t) logits[size_t(t) * E + 200] = logits[size_t(t) * E + 17] = 3.0f;   // empate
    float* dlogits = upload(logits);
    half* dscale = upload(halves(scale));
    int32_t* dindices = device_array<int32_t>(size_t(L) * K);
    float* dweights = device_array<float>(size_t(L) * K);
    launch_moe_route(dlogits, dscale, dindices, dweights, L, E, K, nullptr);
    const auto ids = download(dindices, size_t(L) * K);
    const auto got = download(dweights, size_t(L) * K);
    const auto scales = floats(halves(scale));
    for (int t = 0; t < L; ++t) {
        const float* row = logits.data() + size_t(t) * E;
        const float top = *std::max_element(row, row + E);
        std::vector<std::pair<float, int>> p(E);
        double sum = 0.0;
        for (int e = 0; e < E; ++e) { p[e] = {std::exp(row[e] - top), e}; sum += p[e].first; }
        std::stable_sort(p.begin(), p.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double kept = 0.0;
        for (int k = 0; k < K; ++k) kept += p[k].first / sum;
        for (int k = 0; k < K; ++k) {
            require(ids[size_t(t) * K + k] == p[k].second, "id del puesto " + std::to_string(k));
            const double want = p[k].first / sum / kept * scales[p[k].second];
            require(std::abs(got[size_t(t) * K + k] - want) < 1e-5 * std::max(1.0, std::abs(want)), "peso del puesto " + std::to_string(k));
        }
    }
    std::cout << "  enrutador de 256 expertos y top-8: igual que la CPU" << std::endl;
}

// El experto compartido de Qwen con su puerta: dense = expertos + σ(puerta · x) · dense, contra la CPU,
// con el ancho del Qwen4 (2048, camino vectorizado) y uno impar (de uno en uno).
void test_gated_shared_matches_the_cpu() {
    for (const int H : {2048, 1001}) {
        constexpr int L = 3;
        std::mt19937 rng(H);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> x(size_t(L) * H), gate(H), experts(size_t(L) * H), dense(size_t(L) * H);
        for (float& v : x) v = dist(rng);
        for (float& v : gate) v = dist(rng) * 0.05f;
        for (float& v : experts) v = dist(rng);
        for (float& v : dense) v = dist(rng);
        half* dx = upload(halves(x));
        half* dg = upload(halves(gate));
        half* de = upload(halves(experts));
        half* dd = upload(halves(dense));
        launch_moe_add_gated_shared(dx, dg, de, dd, L, H, nullptr);
        const auto got = floats(download(dd, size_t(L) * H));
        const auto hx = floats(halves(x)), hg = floats(halves(gate)), he = floats(halves(experts)), hd = floats(halves(dense));
        for (int t = 0; t < L; ++t) {
            double dot = 0.0;
            for (int c = 0; c < H; ++c) dot += double(hx[size_t(t) * H + c]) * hg[c];
            const double open = 1.0 / (1.0 + std::exp(-dot));
            for (int c = 0; c < H; ++c) {
                const double want = he[size_t(t) * H + c] + open * hd[size_t(t) * H + c];
                require(std::abs(got[size_t(t) * H + c] - want) < 2e-3 + 2e-3 * std::abs(want),
                        "compartido con puerta, H = " + std::to_string(H));
            }
        }
    }
    std::cout << "  experto compartido con puerta: igual que la CPU" << std::endl;
}

void test_nan_logits_keep_valid_ids() {
    constexpr int E = 16, K = 4;
    const std::vector<float> nans(E, std::nanf(""));
    const std::vector<float> scale(E, 1.0f);
    float* dlogits = upload(nans);
    half* dscale = upload(halves(scale));
    int32_t* dindices = device_array<int32_t>(K);
    float* dweights = device_array<float>(K);
    launch_moe_route(dlogits, dscale, dindices, dweights, 1, E, K, nullptr);
    for (int32_t id : download(dindices, K)) require(id >= 0 && id < E, "id válido con logits NaN");
    std::cout << "  logits NaN: ids validos" << std::endl;
}

// I = 176 (P = 256: down de un superbloque por fila) y el de Qwen 3.6 y MiniCPM5, I = P = 512. Con
// H = 512, gate_up (dos superbloques) y down van por el GEMV de filas cortas (hqs_v4_short.cuh), que
// suma los superbloques de una fila en otro orden que el de un warp por fila: se compara con tolerancia.
template <int I, int P>
void test_hq44_decode_follows_the_indices() {
    constexpr int E = 12, K = 4, H = 512;
    constexpr int warps = 1, rows_per_block = 8, unroll = 4;
    std::mt19937 rng(11);
    const size_t gate_up_stride = size_t(2) * I * (H / 256) * hqs_v4::BLOCK_BYTES;
    const size_t down_stride = size_t(H) * (P / 256) * hqs_v4::BLOCK_BYTES;
    uint8_t* dgate_up = upload(random_hq44(rng, size_t(E) * 2 * I * (H / 256)));
    uint8_t* ddown = upload(random_hq44(rng, size_t(E) * H * (P / 256)));

    std::vector<float> row(H);
    for (float& value : row) value = float(int(rng() % 2001) - 1000) * 1.0e-3f;
    half* dinput = upload(halves(row));
    int32_t* dindices = device_array<int32_t>(K);
    float* dweights = device_array<float>(K);
    half* s1 = device_array<half>(size_t(K) * 2 * I);
    half* s2 = device_array<half>(size_t(K) * P);
    half* s3 = device_array<half>(size_t(K) * H);
    half* doutput = device_array<half>(H);
    half* projected = device_array<half>(2 * I);
    half* activated = device_array<half>(P);
    half* expert_row = device_array<half>(H);

    cudaStream_t stream, capture;
    cuda_require(cudaStreamCreate(&stream), "stream");
    cuda_require(cudaStreamCreate(&capture), "capture stream");
    cuda_require(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal), "begin capture");
    launch_moe_experts_decode(dinput, dindices, dweights, dgate_up, MoeWeights::HQ44, ddown, MoeWeights::HQ44, s1, s2, s3, doutput,
                              K, H, I, P, capture);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_require(cudaStreamEndCapture(capture, &graph), "end capture");
    cuda_require(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    const std::vector<std::vector<int32_t>> choices{{0, 3, 7, 11}, {11, 2, 5, 1}, {4, 9, 0, 6}};
    const std::vector<float> weights{0.4f, 0.3f, 0.2f, 0.1f};
    cuda_require(cudaMemcpy(dweights, weights.data(), K * sizeof(float), cudaMemcpyHostToDevice), "weights");
    for (const auto& ids : choices) {
        cuda_require(cudaMemcpy(dindices, ids.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice), "indices");
        cuda_require(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_require(cudaStreamSynchronize(stream), "graph sync");
        const auto hidden = download(s2, size_t(K) * P);
        for (int k = 0; k < K; ++k) {
            for (int c = I; c < P; ++c) {
                require(__half_as_ushort(hidden[size_t(k) * P + c]) == 0, "cola de relleno a cero");
            }
        }

        // La misma cuenta con el GEMV sin indexar, un experto cada vez.
        std::vector<float> want(H, 0.0f);
        for (int k = 0; k < K; ++k) {
            hqs_v4::launch_gemv2<warps, rows_per_block, unroll>(
                dinput, dgate_up + ids[k] * gate_up_stride, projected, H, 2 * I, stream);
            launch_moe_gate_up_mul(projected, activated, 1, I, P, stream);
            hqs_v4::launch_gemv2<warps, rows_per_block, unroll>(
                activated, ddown + ids[k] * down_stride, expert_row, P, H, stream);
            const auto got_row = floats(download(s3 + size_t(k) * H, H));
            const auto want_row = floats(download(expert_row, H));
            require(relative_error(got_row, want_row) < 2e-3, "fila del experto " + std::to_string(ids[k]));
            for (int c = 0; c < H; ++c) want[c] += want_row[c] * weights[k];
        }
        require(relative_error(floats(download(doutput, H)), want) < 1e-3, "suma ponderada HQ44");
    }
    std::cout << "  HQ44, I = " << I << ": " << choices.size() << " repeticiones iguales al GEMV por experto" << std::endl;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(capture);
    cudaStreamDestroy(stream);
}

// Superbloques HQ52 al azar con un paso pequeño: 2 bytes de paso, 20 de pasos de
// grupo de 5 bits y 160 de códigos.
std::vector<uint8_t> random_hq52(std::mt19937& rng, size_t blocks) {
    std::vector<uint8_t> bytes(blocks * helios::hqs::HQ52_BLOCK_SIZE);
    for (uint8_t& byte : bytes) byte = uint8_t(rng());
    const uint16_t step = __half_as_ushort(__float2half(0.004f));
    for (size_t block = 0; block < blocks; ++block) {
        std::memcpy(&bytes[block * helios::hqs::HQ52_BLOCK_SIZE], &step, sizeof(step));
    }
    return bytes;
}

// Lo que pedía el 26B en 8 GB: gate_up en HQ44 y down en HQ52. El decode, grabado en un
// grafo, da las mismas filas que el GEMV HQ52 de siempre, y la tanda (GEMV con pocas
// filas por experto, descuantizar y GEMM con muchas) da lo mismo que el decode.
void test_hq52_down_next_to_hq44() {
    constexpr int E = 12, K = 4, H = 512, I = 176, P = 256, L = 16;
    std::mt19937 rng(23);
    const size_t gate_up_stride = size_t(2) * I * (H / 256) * hqs_v4::BLOCK_BYTES;
    const size_t down_stride = size_t(H) * (P / 256) * helios::hqs::HQ52_BLOCK_SIZE;
    uint8_t* dgate_up = upload(random_hq44(rng, size_t(E) * 2 * I * (H / 256)));
    uint8_t* ddown = upload(random_hq52(rng, size_t(E) * H * (P / 256)));

    std::vector<float> rows(size_t(L) * H);
    for (float& value : rows) value = float(int(rng() % 2001) - 1000) * 1.0e-3f;
    half* dinputs = upload(halves(rows));
    int32_t* dindices = device_array<int32_t>(K);
    float* dweights = device_array<float>(K);
    half* s1 = device_array<half>(size_t(K) * 2 * I);
    half* s2 = device_array<half>(size_t(K) * P);
    half* s3 = device_array<half>(size_t(K) * H);
    half* doutput = device_array<half>(H);
    half* projected = device_array<half>(2 * I);
    half* activated = device_array<half>(P);
    half* expert_row = device_array<half>(H);

    cudaStream_t stream, capture;
    cuda_require(cudaStreamCreate(&stream), "stream");
    cuda_require(cudaStreamCreate(&capture), "capture stream");
    cuda_require(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal), "begin capture");
    launch_moe_experts_decode(dinputs, dindices, dweights, dgate_up, MoeWeights::HQ44, ddown, MoeWeights::HQ52,
                              s1, s2, s3, doutput, K, H, I, P, capture);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_require(cudaStreamEndCapture(capture, &graph), "end capture");
    cuda_require(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    const std::vector<std::vector<int32_t>> choices{{0, 3, 7, 11}, {11, 2, 5, 1}};
    const std::vector<float> weights{0.4f, 0.3f, 0.2f, 0.1f};
    cuda_require(cudaMemcpy(dweights, weights.data(), K * sizeof(float), cudaMemcpyHostToDevice), "weights");
    for (const auto& ids : choices) {
        cuda_require(cudaMemcpy(dindices, ids.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice), "indices");
        cuda_require(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_require(cudaStreamSynchronize(stream), "graph sync");
        for (int k = 0; k < K; ++k) {
            hqs_v4::launch_gemv2<1, 8, 4>(dinputs, dgate_up + ids[k] * gate_up_stride, projected, H, 2 * I, stream);
            launch_moe_gate_up_mul(projected, activated, 1, I, P, stream);
            launch_matmul_hq52(activated, ddown + ids[k] * down_stride, expert_row, 1, P, H, stream);
            require(floats(download(s3 + size_t(k) * H, H)) == floats(download(expert_row, H)),
                    "fila HQ52 del experto " + std::to_string(ids[k]));
        }
    }

    // Entrada sin alinear a 16 bytes: el GEMV indexado la lee half a half, con los mismos bits.
    const std::vector<int32_t> one{5};
    cuda_require(cudaMemcpy(dindices, one.data(), sizeof(int32_t), cudaMemcpyHostToDevice), "indices");
    launch_gemv_hq52_indexed(dinputs + 1, dindices, ddown, s3, down_stride, 0, 1, P, H, stream);
    // El GEMV de siempre pide la entrada alineada: se le da una copia de los mismos valores.
    half* aligned = device_array<half>(P);
    cuda_require(cudaMemcpy(aligned, dinputs + 1, P * sizeof(half), cudaMemcpyDeviceToDevice), "copia alineada");
    launch_matmul_hq52(aligned, ddown + 5 * down_stride, expert_row, 1, P, H, stream);
    require(floats(download(s3, H)) == floats(download(expert_row, H)), "HQ52 con la entrada sin alinear");

    // La tanda: los expertos 0, 1 y 2 salen en los 16 tokens (GEMM) y el resto en uno o dos (GEMV).
    std::vector<int32_t> batch_ids;
    std::vector<float> batch_weights;
    for (int t = 0; t < L; ++t) {
        for (int32_t id : {3 + t % 9, 0, 1, 2}) batch_ids.push_back(id);
        for (float w : weights) batch_weights.push_back(w);
    }
    int32_t* dbatch_ids = upload(batch_ids);
    float* dbatch_weights = upload(batch_weights);
    half* dbatch = device_array<half>(size_t(L) * H);
    run_moe_experts_reference(dinputs, dbatch_ids, dbatch_weights, dgate_up, MoeWeights::HQ44, ddown,
                              MoeWeights::HQ52, dbatch, L, E, K, H, I, P, stream);
    const auto batch = floats(download(dbatch, size_t(L) * H));
    double worst = 0.0;
    for (int t = 0; t < L; ++t) {
        launch_moe_experts_decode(dinputs + size_t(t) * H, dbatch_ids + size_t(t) * K, dbatch_weights + size_t(t) * K,
                                  dgate_up, MoeWeights::HQ44, ddown, MoeWeights::HQ52, s1, s2, s3, doutput,
                                  K, H, I, P, stream);
        const std::vector<float> want(batch.begin() + size_t(t) * H, batch.begin() + size_t(t + 1) * H);
        worst = std::max(worst, relative_error(floats(download(doutput, H)), want));
    }
    require(worst < 2e-3, "tanda HQ52 frente al decode: " + std::to_string(worst));
    std::cout << "  HQ52: filas identicas al GEMV de siempre; tanda frente a decode " << worst << std::endl;
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(capture);
    cudaStreamDestroy(stream);
}

// Ocupa su stream un rato: la subida de la prueba de abajo llega tarde a propósito.
__global__ void spin_kernel(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
}

// La capa en dos pasadas (launch_moe_experts_split, kernels/moe/moe_split.cu): los puestos que ya estaban
// en VRAM primero y, tras esperar al evento de la subida, los que faltaban. Tiene que dar lo mismo, bit a
// bit, que la pasada única con todo en VRAM. Los expertos «que faltan» llegan a su hueco por otro stream
// mientras tanto, como hace la caché con la subida solapada (expert_cache_policy.cpp).
void test_split_matches_one_pass() {
    constexpr int E = 12, K = 4, H = 512, I = 176, P = 256;
    std::mt19937 rng(31);
    const size_t gate_up_stride = size_t(2) * I * (H / 256) * hqs_v4::BLOCK_BYTES;
    const size_t down_stride = size_t(H) * (P / 256) * helios::hqs::HQ52_BLOCK_SIZE;
    const std::vector<uint8_t> gate_up = random_hq44(rng, size_t(E) * 2 * I * (H / 256));
    const std::vector<uint8_t> down = random_hq52(rng, size_t(E) * H * (P / 256));
    uint8_t* dgate_up = upload(gate_up);
    uint8_t* ddown = upload(down);
    std::vector<int32_t> identity(E);
    for (int e = 0; e < E; ++e) identity[size_t(e)] = e;
    int32_t* dmap = upload(identity);
    MoeExpertCache all;
    all.slot_map = dmap;
    all.gate_up = dgate_up;
    all.down = ddown;
    all.settled = true;

    std::vector<float> row(H);
    for (float& value : row) value = float(int(rng() % 2001) - 1000) * 1.0e-3f;
    half* dinput = upload(halves(row));
    const std::vector<float> weights{0.4f, 0.3f, 0.2f, 0.1f};
    float* dweights = upload(weights);
    int32_t* dindices = device_array<int32_t>(K);
    half* s1 = device_array<half>(size_t(K) * 2 * I);
    half* s2 = device_array<half>(size_t(K) * P);
    half* s3 = device_array<half>(size_t(K) * H);
    half* want = device_array<half>(H);
    half* got = device_array<half>(H);
    // Una copia de los expertos donde los que «faltan» empiezan a cero y llegan por up.
    uint8_t* cache_gate_up = device_array<uint8_t>(gate_up.size());
    uint8_t* cache_down = device_array<uint8_t>(down.size());
    MoeExpertCache split = all;
    split.gate_up = cache_gate_up;
    split.down = cache_down;

    cudaStream_t stream, up;
    cudaEvent_t ready;
    cuda_require(cudaStreamCreate(&stream), "stream");
    cuda_require(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "stream de subida");
    cuda_require(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "evento");
    const std::vector<int32_t> ids{9, 2, 6, 0};
    cuda_require(cudaMemcpy(dindices, ids.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice), "indices");
    launch_moe_experts_decode(dinput, dindices, dweights, dgate_up, MoeWeights::HQ44, ddown, MoeWeights::HQ52,
                              s1, s2, s3, want, K, H, I, P, stream, {}, &all);
    const auto expected = floats(download(want, H));
    int cases = 0;
    for (const std::vector<int>& missing : std::vector<std::vector<int>>{{}, {0}, {1, 3}, {0, 1, 2, 3}, {2}}) {
        MoeFetchResult fetched;
        cuda_require(cudaMemcpy(cache_gate_up, dgate_up, gate_up.size(), cudaMemcpyDeviceToDevice), "copia gate_up");
        cuda_require(cudaMemcpy(cache_down, ddown, down.size(), cudaMemcpyDeviceToDevice), "copia down");
        // La subida empieza tarde (unos 50 ms): sin la espera al evento, la segunda pasada leería ceros.
        spin_kernel<<<1, 1, 0, up>>>(80'000'000LL);
        for (int k : missing) {
            fetched.missing[k] = 1;
            const size_t e = size_t(ids[size_t(k)]);
            cuda_require(cudaMemset(cache_gate_up + e * gate_up_stride, 0, gate_up_stride), "vaciar gate_up");
            cuda_require(cudaMemset(cache_down + e * down_stride, 0, down_stride), "vaciar down");
            cuda_require(cudaMemcpyAsync(cache_gate_up + e * gate_up_stride, dgate_up + e * gate_up_stride, gate_up_stride,
                                         cudaMemcpyDeviceToDevice, up), "subir gate_up");
            cuda_require(cudaMemcpyAsync(cache_down + e * down_stride, ddown + e * down_stride, down_stride,
                                         cudaMemcpyDeviceToDevice, up), "subir down");
        }
        cuda_require(cudaEventRecord(ready, up), "marcar la subida");
        fetched.ready = ready;
        launch_moe_experts_split(dinput, ids.data(), fetched, dweights, cache_gate_up, MoeWeights::HQ44, cache_down,
                                 MoeWeights::HQ52, s1, s2, s3, got, K, H, I, P, stream, {}, split, {});
        require(floats(download(got, H)) == expected,
                "dos pasadas con " + std::to_string(missing.size()) + " puestos subiendo: otro resultado");
        ++cases;
    }
    std::cout << "  dos pasadas: " << cases << " repartos, iguales bit a bit a la pasada unica" << std::endl;
    cudaEventDestroy(ready);
    cudaStreamDestroy(up);
    cudaStreamDestroy(stream);
}

// El prefill con caché: los expertos que no están en VRAM pasan por un búfer de la tarjeta
// (kernels/moe/moe_prefill_stage.cu) en vez de leerse de la RAM desde el kernel. Tiene que dar lo mismo, bit a
// bit, que con todos en VRAM y que leyéndolos de la RAM. Faltan 32, el doble de los sitios del búfer, así
// que cada sitio se reutiliza; uno de ellos sale en todos los tokens (GEMM) y los demás en uno o dos (GEMV).
void test_prefill_stage_matches() {
    constexpr int E = 40, K = 4, L = 32, H = 512, I = 176, P = 256, SLOTS = 8;
    std::mt19937 rng(47);
    const size_t gate_up_stride = size_t(2) * I * (H / 256) * hqs_v4::BLOCK_BYTES;
    const size_t down_stride = size_t(H) * (P / 256) * helios::hqs::HQ52_BLOCK_SIZE;
    const std::vector<uint8_t> gate_up = random_hq44(rng, size_t(E) * 2 * I * (H / 256));
    const std::vector<uint8_t> down = random_hq52(rng, size_t(E) * H * (P / 256));
    uint8_t* dgate_up = upload(gate_up);
    uint8_t* ddown = upload(down);
    // Uno de cada cinco en VRAM; los demás, seguidos en RAM anclada, como la reserva.
    uint8_t* cache_gate_up = device_array<uint8_t>(SLOTS * gate_up_stride);
    uint8_t* cache_down = device_array<uint8_t>(SLOTS * down_stride);
    void* host_gate_up = nullptr;
    void* host_down = nullptr;
    cuda_require(cudaHostAlloc(&host_gate_up, (E - SLOTS) * gate_up_stride, cudaHostAllocMapped), "anclar gate_up");
    cuda_require(cudaHostAlloc(&host_down, (E - SLOTS) * down_stride, cudaHostAllocMapped), "anclar down");
    std::vector<int32_t> map(E);
    int slot = 0, place = 0;
    for (int e = 0; e < E; ++e) {
        if (e % 5 == 0) {
            cuda_require(cudaMemcpy(cache_gate_up + slot * gate_up_stride, gate_up.data() + e * gate_up_stride,
                                    gate_up_stride, cudaMemcpyHostToDevice), "hueco gate_up");
            cuda_require(cudaMemcpy(cache_down + slot * down_stride, down.data() + e * down_stride, down_stride,
                                    cudaMemcpyHostToDevice), "hueco down");
            map[size_t(e)] = slot++;
        } else {
            std::memcpy(static_cast<uint8_t*>(host_gate_up) + place * gate_up_stride, gate_up.data() + e * gate_up_stride,
                        gate_up_stride);
            std::memcpy(static_cast<uint8_t*>(host_down) + place * down_stride, down.data() + e * down_stride, down_stride);
            map[size_t(e)] = -1 - place++;
        }
    }
    MoeExpertCache cache;
    cache.slot_map = upload(map);
    cache.gate_up = cache_gate_up;
    cache.down = cache_down;

    std::vector<float> rows(size_t(L) * H);
    for (float& value : rows) value = float(int(rng() % 2001) - 1000) * 1.0e-3f;
    half* dinput = upload(halves(rows));
    std::vector<int32_t> ids;
    std::vector<float> weights;
    for (int t = 0; t < L; ++t) {
        for (int32_t id : {0, 1, 2 + t % 19, 21 + (t * 7) % 19}) ids.push_back(id);
        for (float w : {0.4f, 0.3f, 0.2f, 0.1f}) weights.push_back(w);
    }
    int32_t* dids = upload(ids);
    float* dweights = upload(weights);
    half* dout = device_array<half>(size_t(L) * H);
    cudaStream_t stream;
    cuda_require(cudaStreamCreate(&stream), "stream");
    const auto run = [&](const void* all_gate_up, const void* all_down, const MoeExpertCache* with) {
        run_moe_experts_reference(dinput, dids, dweights, all_gate_up, MoeWeights::HQ44, all_down, MoeWeights::HQ52, dout,
                                  L, E, K, H, I, P, stream, {}, with);
        return floats(download(dout, size_t(L) * H));
    };
    const auto expected = run(dgate_up, ddown, nullptr);
    require(run(host_gate_up, host_down, &cache) == expected, "prefill leyendo de la RAM: otro resultado");
    set_moe_prefill_stage(cache.slot_map, true);
    require(moe_prefill_stage_registered(cache.slot_map), "el búfer del prefill no quedó registrado");
    for (int repeat = 0; repeat < 3; ++repeat) {
        require(run(host_gate_up, host_down, &cache) == expected, "prefill por el búfer de VRAM: otro resultado");
    }
    set_moe_prefill_stage(cache.slot_map, false);
    std::cout << "  prefill con " << E - SLOTS << " expertos por el bufer de VRAM: igual bit a bit" << std::endl;
    cudaStreamDestroy(stream);
    cudaFreeHost(host_gate_up);
    cudaFreeHost(host_down);
}

}  // namespace

int main(int argc, char** argv) {
    require(argc == 2, "uso: test_gemma4_moe fixture.bin");
    test_ties_use_the_lowest_id();
    test_reference(argv[1]);
    test_graph_replay_follows_the_router(argv[1]);
    test_nan_logits_keep_valid_ids();
    test_route_256_matches_the_cpu();
    test_gated_shared_matches_the_cpu();
    test_hq44_decode_follows_the_indices<176, 256>();
    test_hq44_decode_follows_the_indices<512, 512>();
    test_hq52_down_next_to_hq44();
    test_split_matches_one_pass();
    test_prefill_stage_matches();
    std::cout << "Gemma 4 MoE OK" << std::endl;
    return 0;
}
