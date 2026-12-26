#include "video.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include "cola.hpp"
#include "engine.hpp"
#include "kernels.hpp"
#include "registro.hpp"
#include "salida.hpp"
#include "wan22_pipeline.hpp"

namespace helios::runtime {

// --------------------------------------------------------------------------
// MODO VÍDEO. Si el HNF declara `video_family` (Wan 2.2), el runtime anuncia
// `ready` con `kind: "video"` y atiende peticiones `video`, como el modo
// imagen con las suyas. El MP4 vuelve igual: una línea `video_result` y,
// pegados detrás, sus bytes y un salto. Los pesos se leen con el primer vídeo.
//
// Un paso del modelo dura hasta un minuto, así que el progreso y la
// cancelación van por bloque (cuarenta por paso), no por paso.
// --------------------------------------------------------------------------

namespace {

constexpr uint32_t kMinLado = 192;            // el más pequeño probado
constexpr uint64_t kMaxPixeles = 1280ull * 720;   // para lo que está entrenado el modelo
constexpr size_t kMaxLoras = 8;

struct Limites {
    uint32_t ancho = 0, alto = 0, cuadros = 0, fps = 0, multiplo = 16, salto = 4, pasos = 0;
    bool foto = false;   // I2V: cada vídeo parte de una
};

struct PeticionMala {
    std::string codigo, mensaje;
};

void error_video(const std::string& id, const std::string& codigo, const std::string& mensaje) {
    emit_error(id, codigo, mensaje, 0, 0, 0);
}

// Un entero de la petición, o `def` si no viene. Lo que no lo sea no se redondea: se rechaza.
uint64_t entero(const mj::Value& doc, const char* clave, uint64_t def, double tope, const char* codigo) {
    const mj::Value* v = doc.get(clave);
    if (!v || v->type == mj::Value::Type::Null) return def;
    const double n = v->num(-1);
    if (!std::isfinite(n) || n < 0 || n > tope || n != std::floor(n))
        throw PeticionMala{codigo, std::string("`") + clave + "` no es un entero entre 0 y " + std::to_string(uint64_t(tope))};
    return uint64_t(n);
}

std::vector<Wan22LoraSpec> loras_de(const mj::Value& doc) {
    std::vector<Wan22LoraSpec> out;
    const mj::Value* lista = doc.get("loras");
    if (!lista || lista->type == mj::Value::Type::Null) return out;
    if (!lista->is_array()) throw PeticionMala{"invalid_lora", "`loras` es una lista"};
    if (lista->array->size() > kMaxLoras) throw PeticionMala{"invalid_lora", "como mucho, " + std::to_string(kMaxLoras) + " LoRA por vídeo"};
    for (const mj::Value& v : *lista->array) {
        Wan22LoraSpec s;
        for (const auto& [clave, destino] : {std::pair<const char*, std::string*>{"high", &s.high}, {"low", &s.low}}) {
            const mj::Value* ruta = v.get(clave);
            if (!ruta || ruta->type == mj::Value::Type::Null) continue;
            if (ruta->type != mj::Value::Type::String) throw PeticionMala{"invalid_lora", std::string("`") + clave + "` es la ruta de un fichero"};
            *destino = ruta->str();
        }
        if (const mj::Value* fuerza = v.get("strength")) s.strength = float(fuerza->num(NAN));   // el motor rechaza lo que no sea un número
        if (s.high.empty()) throw PeticionMala{"invalid_lora", "cada LoRA lleva `high` (y `low`, si va en dos ficheros)"};
        out.push_back(s);
    }
    return out;
}

// La foto de la petición; su id queda en `usada`, para soltarla si el vídeo sale.
Wan22Photo foto_de(const mj::Value& doc, const Limites& lim, std::string& usada) {
    const auto* fotos = doc.get("attachment_ids");
    const size_t hay = fotos && fotos->is_array() ? fotos->array->size() : 0;
    if (!lim.foto) {
        if (hay) throw PeticionMala{"references_unsupported", "este modelo solo genera desde texto: no admite fotos"};
        return {};
    }
    if (hay != 1) throw PeticionMala{"photo_required", "este modelo parte de una foto: `attachment_ids` lleva una, y han llegado " + std::to_string(hay)};
    std::lock_guard<std::mutex> l(g_cola_mtx);
    usada = (*fotos->array)[0].str();
    const auto it = g_adjuntos.find(usada);
    if (it == g_adjuntos.end() || it->second.audio)
        throw PeticionMala{"unknown_attachment", "adjunto inexistente, ya consumido o que no es una imagen"};
    return {it->second.width, it->second.height, rgb_sobre_blanco(it->second)};
}

Wan22Request leer_peticion(const mj::Value& doc, const Limites& lim, std::string& foto_usada) {
    Wan22Request r;
    r.prompt = doc.get("prompt") ? doc.get("prompt")->str() : "";
    if (r.prompt.find_first_not_of(" \t\r\n") == std::string::npos) throw PeticionMala{"invalid_request", "falta `prompt`"};
    r.photo = foto_de(doc, lim, foto_usada);
    const char* talla = "invalid_size";
    r.width = uint32_t(entero(doc, "width", 0, 1 << 16, talla));
    r.height = uint32_t(entero(doc, "height", 0, 1 << 16, talla));
    r.frames = uint32_t(entero(doc, "frames", 0, 1 << 16, talla));
    // Con foto, lo que falte sale de su proporción.
    if (lim.foto) std::tie(r.width, r.height) = wan22_size_for(r.photo, uint64_t(lim.ancho) * lim.alto, lim.multiplo, r.width, r.height);
    if (!r.width) r.width = lim.ancho;
    if (!r.height) r.height = lim.alto;
    if (!r.frames) r.frames = lim.cuadros;
    if (r.width % lim.multiplo || r.height % lim.multiplo || r.width < kMinLado || r.height < kMinLado ||
        uint64_t(r.width) * r.height > kMaxPixeles)
        throw PeticionMala{talla, "el ancho y el alto van de " + std::to_string(kMinLado) + " en adelante, en múltiplos de " +
                                  std::to_string(lim.multiplo) + ", y entre los dos hasta " + std::to_string(kMaxPixeles) + " píxeles (1280×720)"};
    if ((r.frames - 1) % lim.salto || r.frames < 1 + lim.salto || r.frames > lim.cuadros)
        throw PeticionMala{talla, "los cuadros son " + std::to_string(lim.salto) + "n + 1, de " + std::to_string(1 + lim.salto) + " a " +
                                  std::to_string(lim.cuadros)};
    r.quality = uint32_t(entero(doc, "quality", r.quality, 51, "invalid_request"));
    // Sin semilla, una cualquiera: se devuelve para poder repetir el vídeo.
    r.seed = entero(doc, "seed", uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) % 4294967296ull,
                    9007199254740991.0, "invalid_request");
    r.loras = loras_de(doc);
    return r;
}

std::string codigo_de(const std::string& mensaje) {
    if (mensaje.find("no hay RAM") != std::string::npos) return "insufficient_ram";
    return mensaje.find("no cabe") != std::string::npos ? "insufficient_vram" : "video_failed";
}

std::string numero(double v) { return std::to_string(v); }

void anunciar(const std::string& familia, const Limites& lim) {
    emit("{\"type\":\"ready\",\"protocol\":2,\"model\":{\"kind\":\"video\",\"architecture\":\"" + json_escape(familia) +
         "\",\"max_seq_len\":0,\"multimodal\":false,\"vision_dropped\":false,\"vision_adapter\":null,"
         "\"chat_template_bytes\":0,\"bos_token\":null,\"eos_token\":null,\"thinking\":null,\"tools\":null,"
         "\"video\":{\"default_width\":" + std::to_string(lim.ancho) + ",\"default_height\":" + std::to_string(lim.alto) +
         ",\"default_frames\":" + std::to_string(lim.cuadros) + ",\"fps\":" + std::to_string(lim.fps) +
         ",\"size_multiple\":" + std::to_string(lim.multiplo) + ",\"min_size\":" + std::to_string(kMinLado) +
         ",\"max_pixels\":" + std::to_string(kMaxPixeles) + ",\"frames_multiple\":" + std::to_string(lim.salto) +
         ",\"max_frames\":" + std::to_string(lim.cuadros) + ",\"default_steps\":" + std::to_string(lim.pasos) +
         ",\"steps_fixed\":true,\"references\":" + (lim.foto ? "true" : "false") + ",\"photo_required\":" + (lim.foto ? "true" : "false") + ",\"loras\":true,\"max_loras\":" + std::to_string(kMaxLoras) + "}}}");
}

void atender_video(Engine& engine, Wan22Pipeline& pipeline, const Peticion& q, const Limites& lim) {
    Wan22Request r;
    std::string foto_usada;
    try {
        r = leer_peticion(q.doc, lim, foto_usada);
    } catch (const PeticionMala& mala) {
        error_video(q.id, mala.codigo, mala.mensaje);
        return;
    }
    {
        std::lock_guard<std::mutex> l(g_cola_mtx);
        g_cancelar.store(g_apagar_ya.load());   // apagando: el vídeo nace cancelado
        g_turno_activo = q.id;
    }
    // `fraction`: lo hecho de la fase, de 0 a 1.
    const auto progreso = [&](const char* fase, uint32_t paso, uint32_t pasos, double hecho) {
        emit("{\"type\":\"progress\",\"request_id\":\"" + json_escape(q.id) + "\",\"phase\":\"" + fase + "\",\"step\":" +
             std::to_string(paso) + ",\"steps\":" + std::to_string(pasos) + ",\"fraction\":" + numero(hecho) + "}");
        return !g_cancelar.load();
    };
    r.progress = [&](const char* fase, uint32_t hecho, uint32_t total) { return progreso(fase, hecho, total, double(hecho) / total); };
    r.on_block = [&](uint32_t hecho, uint32_t total) {
        const uint32_t por_paso = total / lim.pasos;
        // El último de cada paso lo cuenta el propio paso.
        return hecho % por_paso ? progreso("denoise", hecho / por_paso, lim.pasos, double(hecho) / total) : !g_cancelar.load();
    };

    const auto t0 = std::chrono::steady_clock::now();
    std::string error_code, error_msg, cabecera;
    Wan22Video v;
    bool cancelado = false;
    try {
        v = pipeline.generate(engine, r);
        const double total = ms_desde(t0);
        cabecera = "{\"type\":\"video_result\",\"request_id\":\"" + json_escape(q.id) + "\",\"kind\":\"mp4\",\"width\":" +
                   std::to_string(v.width) + ",\"height\":" + std::to_string(v.height) + ",\"frames\":" + std::to_string(v.frames) +
                   ",\"fps\":" + std::to_string(v.fps) + ",\"bytes\":" + std::to_string(v.mp4.size()) + ",\"seed\":" +
                   std::to_string(r.seed) + ",\"steps\":" + std::to_string(v.steps) + ",\"loras\":" + std::to_string(r.loras.size()) +
                   ",\"timings\":{\"photo_ms\":" + numero(v.photo_ms) + ",\"encode_ms\":" + numero(v.encode_ms) + ",\"load_ms\":" + numero(v.load_ms) + ",\"denoise_ms\":" +
                   numero(v.steps_ms) + ",\"decode_ms\":" + numero(v.decode_ms) + ",\"total_ms\":" + numero(total) +
                   "},\"spilled_mib\":" + std::to_string(v.spilled_bytes >> 20) + "}";
        std::fprintf(stderr, "[vídeo] id=%.16s %ux%u cuadros=%u semilla=%llu lora=%zu total=%.0f ms (foto %.0f, prompt %.0f, carga %.0f, DiT %.0f, "
                     "VAE %.0f) desbordado=%llu MiB\n", q.id.c_str(), v.width, v.height, v.frames, (unsigned long long)r.seed,
                     r.loras.size(), total, v.photo_ms, v.encode_ms, v.load_ms, v.steps_ms, v.decode_ms, (unsigned long long)(v.spilled_bytes >> 20));
    } catch (const ImageCancelled&) {
        cancelado = true;
    } catch (const Wan22LoraError& e) {
        error_code = "invalid_lora";
        error_msg = e.what();
    } catch (const std::exception& e) {
        error_msg = e.what();
        error_code = codigo_de(error_msg);
    }
    if (!error_code.empty()) std::fprintf(stderr, "[vídeo] id=%.16s error: %s\n", q.id.c_str(), error_msg.c_str());
    std::deque<CancelPend> pendientes;
    {
        std::lock_guard<std::mutex> l(g_cola_mtx);
        pendientes.swap(g_cancel_pend);
        g_turno_activo.clear();
        // La foto se consume solo si el vídeo salió: si no, se puede reintentar.
        if (!cancelado && error_code.empty() && !foto_usada.empty()) g_adjuntos.erase(foto_usada);
    }
    for (const auto& c : pendientes) emit_result(c.id, cancelado && c.objetivo == q.id, 0, 0, 0);
    if (cancelado) error_video(q.id, "cancelled", "vídeo cancelado");
    else if (!error_code.empty()) error_video(q.id, error_code, error_msg);
    else emitir_imagen(cabecera, v.mp4);
}

}  // namespace

int modo_video(const std::string& hnf, const std::string& familia) {
    EngineConfig engine_config;
    engine_config.scratch_pool.pool_size_bytes = 0;    // cada pieza reserva lo suyo y lo suelta
    engine_config.scratch_pool.auto_fraction = 0.0f;
    std::unique_ptr<Engine> engine;
    Wan22Pipeline pipeline;
    Limites lim;
    try {
        if (familia != "wan22") throw std::runtime_error("familia de vídeo desconocida: " + familia);
        engine = std::make_unique<Engine>(engine_config);
        kernels::register_all_kernels(*engine);
        pipeline.open(*engine, hnf);
        const auto de = [&](const char* clave, uint32_t def) { return uint32_t(pipeline.config().get<int64_t>(clave, def)); };
        lim.ancho = de("video_default_width", 832);
        lim.alto = de("video_default_height", 480);
        lim.cuadros = de("video_default_frames", 81);
        lim.fps = de("video_fps", 16);
        lim.multiplo = de("video_size_multiple", 16);
        lim.foto = pipeline.from_photo();
        lim.salto = pipeline.frames_multiple();
        lim.pasos = uint32_t(Wan22Dit::sigmas(pipeline.config()).size() - 1);
        if (!lim.multiplo || !lim.salto || !lim.pasos) throw std::runtime_error("el HNF de vídeo no declara bien su tamaño o sus pasos");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[runtime] no pude abrir el modelo de vídeo: %s\n", e.what());
        emit_load_failed(e.what());
        return 1;
    }
    anunciar(familia, lim);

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
        if (q.tipo == "shutdown") {
            emit_result(q.id, true, 0, 0, 0);
            g_cerrar.store(true);
        } else if (g_apagar_ya.load()) error_video(q.id, "shutting_down", "el runtime se está apagando");
        else if (q.tipo == "status" || q.tipo == "reset") emit_result(q.id, true, 0, 0, 0);
        else if (q.tipo == "turn") error_video(q.id, "not_text_model", "este runtime tiene un modelo de vídeo: pide `video`");
        else if (q.tipo == "chat_template") error_video(q.id, "no_chat_template", "un modelo de vídeo no trae plantilla de chat");
        else if (q.tipo == "video") atender_video(*engine, pipeline, q, lim);
        else error_video(q.id, "unknown_request", "tipo no soportado: " + q.tipo);
    }
    g_cerrar.store(true);
    if (lector.joinable()) lector.join();
    std::fprintf(stderr, "[runtime] fin\n");
    return 0;
}

}  // namespace helios::runtime
