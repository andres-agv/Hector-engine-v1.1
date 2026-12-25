#include "imagen.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cola.hpp"
#include "engine.hpp"
#include "flux2_pipeline.hpp"
#include "hnf_loader.hpp"
#include "kernels.hpp"
#include "qimage21_pipeline.hpp"
#include "qimage2512_pipeline.hpp"
#include "registro.hpp"
#include "salida.hpp"

namespace helios::runtime {

// Tope de una imagen pedida: 4 megapíxeles (2048²). Más arriba, el VAE no cabe ni en 16 GB.
constexpr uint64_t kMaxPixeles = 4ull * 1024 * 1024;

// --------------------------------------------------------------------------
// MODO IMAGEN. Si el HNF declara `image_family` (FLUX.2, hex-image), el
// runtime no carga un modelo de chat: anuncia `ready` con `kind: "image"` y
// atiende peticiones `image`. Las fotos de referencia (editar) llegan con los
// mismos `attachment` de siempre; la imagen vuelve como su espejo: una línea
// `image_result` con la geometría y, pegados detrás, los bytes RGB8 y un salto.
// Los pesos se cargan con la primera imagen, no al arrancar: así `ready` sale
// en un segundo y la primera imagen paga la carga.
// --------------------------------------------------------------------------

FamiliaVisual familia_visual(const std::string& hnf) {
    helios::HnfLoader loader;
    if (!loader.open(hnf)) return {};
    return {loader.config().get<std::string>("image_family", ""), loader.config().get<std::string>("video_family", "")};
}

// Un pipeline de imagen u otro, con la misma petición.
struct PipelineImagen {
    std::string familia;
    helios::Flux2Pipeline flux;
    helios::QImage21Pipeline qimage;
    helios::QImage2512Pipeline qimage2512;
    helios::ModelConfig config;
};

std::string json_imagen_error(const std::string& rid, const std::string& code, const std::string& msg) {
    return "{\"type\":\"error\",\"request_id\":\"" + json_escape(rid) + "\",\"code\":\"" + json_escape(code) +
           "\",\"message\":\"" + json_escape(msg) + "\",\"model_state\":{\"cache_position_before\":0," +
           "\"cache_position\":0,\"max_seq_len\":0}}";
}

int modo_imagen(const std::string& hnf, const std::string& familia) {
    using namespace helios;
    PipelineImagen p;
    p.familia = familia;
    EngineConfig engine_config;
    engine_config.scratch_pool.pool_size_bytes = 0;    // cada pieza reserva lo suyo y lo suelta
    engine_config.scratch_pool.auto_fraction = 0.0f;
    std::unique_ptr<Engine> engine;
    uint32_t multiplo = 16, pasos = 0;
    bool pasos_fijos = false;
    try {
        engine = std::make_unique<Engine>(engine_config);
        kernels::register_all_kernels(*engine);
        HnfLoader loader;
        if (!loader.open(hnf)) throw std::runtime_error("no abro " + hnf + ": " + loader.last_error());
        p.config = loader.config();
        if (familia == "flux2") {
            p.flux.open(*engine, hnf);
            pasos = uint32_t(p.config.get<int64_t>("image_default_steps", 4));
        } else if (familia == "qimage21") {
            p.qimage.open(*engine, hnf);
            multiplo = uint32_t(p.config.get<int64_t>("image_size_multiple", 32));
            pasos = uint32_t(QImage21Dit::sigmas(p.config).size() - 1);
            pasos_fijos = true;   // los sigmas del Turbo vienen fijos en el HNF
        } else if (familia == "qimage2512") {
            p.qimage2512.open(*engine, hnf);
            multiplo = uint32_t(p.config.get<int64_t>("image_size_multiple", 16));
            pasos = uint32_t(QImage2512Dit::sigmas(p.config).size() - 1);
            pasos_fijos = true;   // los sigmas de Lightning, y sus tablas de modulación, vienen fijos en el HNF
        } else {
            throw std::runtime_error("familia de imagen desconocida: " + familia);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[runtime] no pude abrir el modelo de imagen: %s\n", e.what());
        emit_load_failed(e.what());
        return 1;
    }
    const uint32_t lado = uint32_t(p.config.get<int64_t>("image_output_resolution", 1024));
    emit("{\"type\":\"ready\",\"protocol\":2,\"model\":{\"kind\":\"image\",\"architecture\":\"" + json_escape(familia) +
         "\",\"max_seq_len\":0,\"multimodal\":false,\"vision_dropped\":false,\"vision_adapter\":null,"
         "\"chat_template_bytes\":0,\"bos_token\":null,\"eos_token\":null,\"thinking\":null,\"tools\":null,"
         "\"image\":{\"default_width\":" + std::to_string(lado) + ",\"default_height\":" + std::to_string(lado) +
         ",\"size_multiple\":" + std::to_string(multiplo) + ",\"max_pixels\":" + std::to_string(kMaxPixeles) +
         ",\"default_steps\":" + std::to_string(pasos) + ",\"steps_fixed\":" + (pasos_fijos ? "true" : "false") +
         ",\"references\":" + (familia == "qimage2512" ? "false" : "true") +
         ",\"alpha\":" + (familia == "qimage21" ? "true" : "false") + "}}}");

    std::thread lector(hilo_lector);
    while (!g_cerrar.load()) {
        Peticion q;
        bool hay = false;
        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            if (!g_cola.empty()) { q = g_cola.front(); g_cola.pop_front(); hay = true; }
        }
        if (!hay) {
            if (g_stdin_cerrado.load()) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        if (g_apagar_ya.load() && q.tipo != "shutdown") {
            emit(json_imagen_error(q.id, "shutting_down", "el runtime se está apagando"));
            continue;
        }
        if (q.tipo == "shutdown") {
            emit_result(q.id, true, 0, 0, 0);
            g_cerrar.store(true);
            break;
        }
        if (q.tipo == "status" || q.tipo == "reset") { emit_result(q.id, true, 0, 0, 0); continue; }
        if (q.tipo == "turn") {
            emit(json_imagen_error(q.id, "not_text_model", "este runtime tiene un modelo de imagen: pide `image`"));
            continue;
        }
        if (q.tipo == "chat_template") {
            emit(json_imagen_error(q.id, "no_chat_template", "un modelo de imagen no trae plantilla de chat"));
            continue;
        }
        if (q.tipo != "image") {
            emit(json_imagen_error(q.id, "unknown_request", "tipo no soportado: " + q.tipo));
            continue;
        }

        const auto num = [&](const char* k, double def) { const auto* v = q.doc.get(k); return v ? v->num(def) : def; };
        const std::string prompt = q.doc.get("prompt") ? q.doc.get("prompt")->str() : "";
        const double w = num("width", 0), h = num("height", 0), steps = num("steps", 0);
        if (w < 0 || h < 0 || steps < 0 || steps > 100 || w != std::floor(w) || h != std::floor(h)) {
            emit(json_imagen_error(q.id, "invalid_size", "ancho, alto o pasos fuera de rango"));
            continue;
        }
        const uint32_t ancho = uint32_t(w), alto = uint32_t(h);
        if ((ancho && ancho % multiplo) || (alto && alto % multiplo) || (ancho && ancho < 256) || (alto && alto < 256) ||
            uint64_t(ancho ? ancho : lado) * (alto ? alto : lado) > kMaxPixeles) {
            emit(json_imagen_error(q.id, "invalid_size", "el ancho y el alto van de 256 en adelante, en múltiplos de " +
                                                         std::to_string(multiplo) + " y hasta " +
                                                         std::to_string(kMaxPixeles / 1000000) + " megapíxeles"));
            continue;
        }
        // Sin semilla, una cualquiera: se devuelve para poder repetir la imagen.
        uint64_t semilla = 0;
        if (const auto* v = q.doc.get("seed")) semilla = uint64_t(v->num(0));
        else semilla = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) % 4294967296ull;

        std::vector<std::string> ids_usados;
        std::vector<Adjunto> fotos;
        bool adjunto_malo = false;
        if (const auto* arr = q.doc.get("attachment_ids"); arr && arr->is_array()) {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            for (const auto& v : *arr->array) {
                auto it = g_adjuntos.find(v.str());
                if (it == g_adjuntos.end() || it->second.audio) { adjunto_malo = true; break; }
                fotos.push_back(it->second);
                ids_usados.push_back(v.str());
            }
        }
        if (!adjunto_malo && familia == "qimage2512" && !fotos.empty()) {
            emit(json_imagen_error(q.id, "references_unsupported", "este modelo solo genera desde texto: no admite fotos de referencia"));
            continue;
        }
        if (adjunto_malo) {
            emit(json_imagen_error(q.id, "unknown_attachment", "adjunto inexistente, ya consumido o que no es una imagen"));
            continue;
        }
        // Las referencias sin el relleno de fila (stride) que pueda traer el adjunto. RGBA8: hex-image
        // recibe el alfa aparte (su VAE lo lee); FLUX.2 se queda con los tres canales, como el
        // convert("RGB") de diffusers.
        const auto rgb_de = [](const Adjunto& a) {
            const uint32_t bpp = a.alfa ? 4 : 3;
            std::vector<uint8_t> rgb(size_t(a.width) * a.height * 3);
            for (uint32_t y = 0; y < a.height; ++y)
                for (uint32_t x = 0; x < a.width; ++x)
                    std::copy_n(a.pixels.data() + size_t(y) * a.stride + size_t(x) * bpp, 3, rgb.data() + (size_t(y) * a.width + x) * 3);
            return rgb;
        };
        const auto alfa_de = [](const Adjunto& a) {
            std::vector<uint8_t> alfa;
            if (!a.alfa) return alfa;
            alfa.resize(size_t(a.width) * a.height);
            for (uint32_t y = 0; y < a.height; ++y)
                for (uint32_t x = 0; x < a.width; ++x) alfa[size_t(y) * a.width + x] = a.pixels[size_t(y) * a.stride + size_t(x) * 4 + 3];
            return alfa;
        };
        // `alpha: true`: la imagen vuelve en RGBA8 (FLUX.2, opaca). Sin él, RGB8 como siempre.
        const bool con_alfa = q.doc.get("alpha") && q.doc.get("alpha")->boo(false);

        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            g_cancelar.store(g_apagar_ya.load());   // apagando: la imagen nace cancelada
            g_turno_activo = q.id;
        }
        const auto progreso = [&](const char* fase, uint32_t hecho, uint32_t total) {
            emit("{\"type\":\"progress\",\"request_id\":\"" + json_escape(q.id) + "\",\"phase\":\"" + fase +
                 "\",\"step\":" + std::to_string(hecho) + ",\"steps\":" + std::to_string(total) + "}");
            return !g_cancelar.load();
        };
        const auto t0 = std::chrono::steady_clock::now();
        std::string error_code, error_msg, cabecera;
        std::vector<uint8_t> rgb, alfa;
        bool cancelada = false, transparente = false;
        try {
            uint32_t iw = 0, ih = 0, ip = 0, cargas = 0;
            double enc = 0, ref = 0, den = 0, dec = 0;
            uint64_t desbordado = 0;
            if (familia == "flux2") {
                Flux2Request r;
                r.prompt = prompt;
                r.width = ancho;
                r.height = alto;
                r.steps = uint32_t(steps);
                r.seed = semilla;
                for (const Adjunto& a : fotos) r.references.push_back({a.width, a.height, rgb_de(a)});
                r.progress = progreso;
                Flux2Image img = p.flux.generate(*engine, r);
                iw = img.width; ih = img.height; ip = img.steps; cargas = img.loads;
                enc = img.encode_ms; ref = img.reference_ms; den = img.denoise_ms; dec = img.decode_ms;
                desbordado = img.spilled_bytes;
                rgb = std::move(img.rgb);
            } else {
                QImage21Request r;
                r.prompt = prompt;
                r.width = ancho;
                r.height = alto;
                r.seed = semilla;
                for (const Adjunto& a : fotos) r.references.push_back({a.width, a.height, rgb_de(a), alfa_de(a)});
                r.progress = progreso;
                QImage21Image img = familia == "qimage2512" ? p.qimage2512.generate(*engine, r) : p.qimage.generate(*engine, r);
                transparente = img.transparent;
                alfa = std::move(img.alpha);
                iw = img.width; ih = img.height; ip = img.steps; cargas = img.loads;
                enc = img.encode_ms; ref = img.reference_ms; den = img.denoise_ms; dec = img.decode_ms;
                desbordado = img.spilled_bytes;
                rgb = std::move(img.rgb);
            }
            if (con_alfa) {
                std::vector<uint8_t> rgba(size_t(iw) * ih * 4);
                for (size_t i = 0; i < size_t(iw) * ih; ++i) {
                    std::copy_n(rgb.data() + 3 * i, 3, rgba.data() + 4 * i);
                    rgba[4 * i + 3] = alfa.empty() ? 255 : alfa[i];
                }
                rgb.swap(rgba);
            }
            const double total = ms_desde(t0);
            cabecera = "{\"type\":\"image_result\",\"request_id\":\"" + json_escape(q.id) + "\",\"width\":" + std::to_string(iw) +
                       ",\"height\":" + std::to_string(ih) + ",\"kind\":\"" + (con_alfa ? "rgba8" : "rgb8") +
                       "\",\"stride\":" + std::to_string(size_t(iw) * (con_alfa ? 4 : 3)) +
                       ",\"transparent\":" + (transparente ? "true" : "false") +
                       ",\"bytes\":" + std::to_string(rgb.size()) + ",\"seed\":" + std::to_string(semilla) +
                       ",\"steps\":" + std::to_string(ip) + ",\"references\":" + std::to_string(fotos.size()) +
                       ",\"timings\":{\"encode_ms\":" + std::to_string(enc) + ",\"reference_ms\":" + std::to_string(ref) +
                       ",\"denoise_ms\":" + std::to_string(den) + ",\"decode_ms\":" + std::to_string(dec) +
                       ",\"total_ms\":" + std::to_string(total) + "},\"loads\":" + std::to_string(cargas) +
                       ",\"spilled_mib\":" + std::to_string(desbordado >> 20) + "}";
            std::fprintf(stderr, "[imagen] id=%.16s %ux%u pasos=%u semilla=%llu referencias=%zu total=%.0f ms (prompt %.0f, "
                         "referencias %.0f, DiT %.0f, VAE %.0f) cargas=%u desbordado=%llu MiB\n", q.id.c_str(), iw, ih, ip,
                         (unsigned long long)semilla, fotos.size(), total, enc, ref, den, dec, cargas,
                         (unsigned long long)(desbordado >> 20));
        } catch (const ImageCancelled&) {
            cancelada = true;
        } catch (const std::exception& e) {
            error_msg = e.what();
            error_code = error_msg.find("no cabe") != std::string::npos ? "insufficient_vram" : "image_failed";
            std::fprintf(stderr, "[imagen] id=%.16s error: %s\n", q.id.c_str(), e.what());
        }
        std::deque<CancelPend> pendientes;
        {
            std::lock_guard<std::mutex> l(g_cola_mtx);
            pendientes.swap(g_cancel_pend);
            g_turno_activo.clear();
            // Las referencias se consumen solo si la imagen salió: si no, se puede reintentar.
            if (!cancelada && error_code.empty())
                for (const auto& id : ids_usados) g_adjuntos.erase(id);
        }
        for (const auto& c : pendientes) emit_result(c.id, cancelada && c.objetivo == q.id, 0, 0, 0);
        if (cancelada) emit(json_imagen_error(q.id, "cancelled", "imagen cancelada"));
        else if (!error_code.empty()) emit(json_imagen_error(q.id, error_code, error_msg));
        else emitir_imagen(cabecera, rgb);
    }
    g_cerrar.store(true);
    if (lector.joinable()) lector.join();
    std::fprintf(stderr, "[runtime] fin\n");
    return 0;
}

}  // namespace helios::runtime
