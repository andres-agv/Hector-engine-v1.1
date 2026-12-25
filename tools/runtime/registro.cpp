#include "registro.hpp"

#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace helios::runtime {

// --------------------------------------------------------------------------
// Registro: una línea por turno en stderr, con el tiempo desglosado.
//
// El cliente recibe prefill_ms y decode_ms en `completed`, pero quien lo usa suele
// guardar solo la suma, y los turnos de las sesiones auxiliares no los guarda nadie.
// Sin esta línea, un turno lento no se puede explicar después: no se sabe si esperó
// detrás de otro, si releyó contexto o si generó despacio.
//   espera   en la cola del runtime, detrás de la petición anterior
//   cola     dentro de run_turn, hasta tener los buffers de trabajo
//   anillos  guardar y devolver el KV de la sesión principal (sesiones que lo toman prestado)
//   total    desde que se sacó de la cola hasta terminar
//   expertos_de_RAM  expertos que el decode leyó de la RAM por no estar en VRAM
//
// Si el turno relee 64 tokens o más de los que ya tenía, otra línea, [prompt], dice en qué puesto cambió lo que
// mandó el cliente y el texto de antes y de ahora ahí. Lleva trozos de la conversación:
// HELIOS_REGISTRO_PROMPT=0 la quita.
// --------------------------------------------------------------------------

double ms_desde(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

void apuntar_peticion(const std::string& sesion, const std::string& id, const char* fin,
                      double espera_ms, double anillos_ms, double total_ms,
                      const InferenceSession::TurnStats& st, uint64_t expertos_de_ram) {
    char hora[16] = "";
    const std::time_t ahora = std::time(nullptr);
    std::tm local {};
#ifdef _WIN32
    if (localtime_s(&local, &ahora) == 0) std::strftime(hora, sizeof hora, "%H:%M:%S", &local);
#else
    if (localtime_r(&ahora, &local)) std::strftime(hora, sizeof hora, "%H:%M:%S", &local);
#endif
    std::fprintf(stderr,
                 "[petición] %s sesión=%s id=%.16s fin=%s espera=%.0f ms cola=%.0f ms anillos=%.0f ms "
                 "lectura=%u tok (%u reusados) %.0f ms generación=%u tok (%u pensando) %.0f ms %.1f tok/s "
                 "primer_token=%.0f ms total=%.0f ms expertos_de_RAM=%llu kv=%u->%u\n",
                 hora, sesion.c_str(), id.c_str(), fin, espera_ms, st.queue_ms, anillos_ms,
                 st.prefill_tokens, st.prefill_reused, st.prefill_ms,
                 st.generated_tokens, st.thinking_tokens, st.decode_ms,
                 st.decode_ms > 0 ? st.generated_tokens * 1000.0 / st.decode_ms : 0.0,
                 st.first_token_ms, total_ms, static_cast<unsigned long long>(expertos_de_ram),
                 st.cache_position_before, st.cache_position);
    const char* prompt_env = std::getenv("HELIOS_REGISTRO_PROMPT");
    if (!st.prompt_change.empty() && !(prompt_env && *prompt_env == '0')) {
        std::fprintf(stderr, "[prompt] %s sesión=%s id=%.16s %s\n", hora, sesion.c_str(), id.c_str(), st.prompt_change.c_str());
    }
}

}  // namespace helios::runtime
