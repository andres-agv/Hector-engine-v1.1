#pragma once

// El estado de una conversación que depende de la familia del modelo, y cómo se da un paso del
// grafo sobre él. InferenceSession::Impl lleva lo común (los tokens que hay en el KV, las anclas,
// el muestreo, el turno) y le pide a esto lo demás sin preguntar qué modelo es.
//
// Hoy hay cuatro:
//   session_state_plain.cpp    KV normal y, si las hay, capas lineales (familia Qwen3.5)
//   session_state_gemma4.cpp   Gemma 4: anillos en las capas deslizantes
//   session_state_inkling2.cpp Inkling 2: su propio paso (Inkling2Model), K/V y convoluciones
//   session_state_glimmer.cpp  Muse Glimmer: su propio paso (GlimmerModel), con anillos
// Todos menos Inkling 2 funcionan con el modelo en una GPU o repartido en dos; esa parte, común, la
// lleva GraphSessionState (session_state_graph.cpp). Un modelo con otro estado implementa
// SessionState en vez de añadir ramas a la sesión.

#include "engine.hpp"
#include "gemma4_split.hpp"
#include "graph_builder.hpp"
#include "hnf_loader.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace helios {

class ExpertCache;
class GlimmerDraft;
class GlimmerModel;
class Inkling2Model;

// Lo que el estado necesita del modelo cargado (Model::Impl), sin depender de él.
struct SessionModel {
    Engine& engine;
    HnfLoader& loader;
    GraphBuilder& gb;
    const ModelConfig& model_config;
    const ArchDescriptor& arch;
    bool use_cuda_graphs = true;
    // Con el modelo repartido, la segunda GPU lleva las capas [split_boundary, N).
    Engine* secondary_engine = nullptr;
    GraphBuilder* secondary_gb = nullptr;
    Gemma4SplitForward* split = nullptr;
    uint32_t split_boundary = 0;
    // La tanda más grande que empuja un prefill (max_prefill_tanda): decide el anillo de Gemma.
    uint32_t max_prefill = 0;
    // Inkling 2: el modelo (su paso y sus búferes, compartidos por las sesiones).
    Inkling2Model* inkling = nullptr;
    const GlimmerModel* glimmer = nullptr;   // y Muse Glimmer
    GlimmerDraft* draft = nullptr;           // su borrador, si va
};

class SessionState {
public:
    struct Init {
        std::string prefix;          // prefijo de los tensores de esta sesión en el motor
        uint32_t max_seq_len = 0;
        SessionState* ring_owner = nullptr;   // sesión cuyos anillos se toman prestados
    };
    struct GraphStats {
        uint32_t captures = 0, replays = 0, fallbacks = 0;
        uint32_t rounds = 0, ahead = 0;   // con borrador: pasos de varios tokens, y tokens que salieron ya comprobados
    };

    virtual ~SessionState() = default;

    // Reserva el estado (en attach) y lo suelta (al cerrar la sesión, con el motor parado).
    virtual bool allocate(const Init& init, std::string* error) = 0;
    virtual void release() = 0;

    virtual uint32_t position() const = 0;
    virtual void advance(uint32_t n) = 0;
    virtual bool can_rewind(uint32_t p) const = 0;
    // Vuelve al puesto `p` o, si el estado no se deshace, a su copia más cercana por debajo.
    // Devuelve dónde ha quedado, o nada si no se puede y hay que vaciar.
    virtual std::optional<uint32_t> rewind(uint32_t p) = 0;
    virtual void reset() = 0;

    // Copias de un estado recurrente para poder rebobinar. Sin él, no hace nada.
    virtual bool keeps_snapshots() const { return false; }
    virtual void snapshot(bool anchor) { (void)anchor; }
    // Que el ancla de `position` no se desaloje (ver LinearState::keep).
    virtual void keep_snapshot(uint32_t position) { (void)position; }

    // Un paso del grafo con los tokens que ya están en `input_tokens`, desde el puesto `pos`:
    // el decode de uno (con grafo CUDA si se puede) o el prefill de `n`. Deja los logits del
    // último en logits().
    virtual void decode(uint32_t pos) = 0;
    virtual void prefill(uint32_t pos, uint32_t n) = 0;
    // Lo mismo que `decode`, sabiendo cuál es el token. Quien lleva un borrador comprueba varios en un paso; si el token
    // es el que había propuesto para ese puesto, sus logits ya están y no calcula nada.
    virtual void step(uint32_t pos, int32_t token) { (void)token; decode(pos); }
    // Los logits del último token del último paso: FP16, uno por palabra del vocabulario.
    virtual TensorInfo* logits() = 0;
    // Tras un prefill o al vaciar: el decode reconstruye sus vistas y su grafo.
    virtual void invalidate_graphs() = 0;
    // Vuelve a intentar el grafo CUDA aunque haya fallado antes, y pone a cero las cuentas.
    virtual void retry_graphs() = 0;
    virtual void sync() = 0;

    // Anillos prestados de otra sesión (Gemma 4, sesión auxiliar).
    virtual bool borrows_rings() const { return false; }
    virtual bool save_rings() { return false; }
    virtual bool restore_rings() { return false; }

    const GraphStats& graph_stats() const { return stats_; }

protected:
    GraphStats stats_;
};

// Lo común a los estados que corren sobre GraphBuilder: el decode con grafo CUDA y el reparto
// entre dos GPU. Cada familia dice cómo se construye su paso y lleva sus cachés.
class GraphSessionState : public SessionState {
public:
    explicit GraphSessionState(const SessionModel& model) : m_(model) {}

    void decode(uint32_t pos) override;
    void prefill(uint32_t pos, uint32_t n) override;
    void invalidate_graphs() override;
    void retry_graphs() override;
    void sync() override;
    TensorInfo* logits() override { return m_.gb.get_logits(m_.engine); }

protected:
    // El paso de `seq` tokens desde `pos` con el modelo en una GPU.
    virtual CommandBuffer build(uint32_t seq, uint32_t pos) = 0;
    // Y repartido: entrada y primeras capas, las de la segunda GPU, y la cabeza.
    virtual void build_split(uint32_t seq, uint32_t pos, CommandBuffer& first, CommandBuffer& rest,
                             CommandBuffer& head) = 0;
    // Antes de cada paso: lo que la caché necesita saber de él.
    virtual void before_step(uint32_t pos, uint32_t n) { (void)pos; (void)n; }
    // Ejecuta `f` con la segunda GPU activa y vuelve a la principal.
    template <typename F>
    void on_secondary(F&& f) {
        m_.secondary_engine->activate();
        f(*m_.secondary_engine);
        m_.engine.activate();
    }

    SessionModel m_;
    std::string prefix_;
    uint32_t max_seq_len_ = 0;

private:
    CommandBuffer decode_cb_, decode_rest_, decode_head_;
    bool decode_built_ = false;
    bool graph_unavailable_ = false;
};

// Elige el estado de la familia del modelo.
std::unique_ptr<SessionState> make_plain_session_state(const SessionModel& model);
std::unique_ptr<SessionState> make_gemma4_session_state(const SessionModel& model);
std::unique_ptr<SessionState> make_inkling2_session_state(const SessionModel& model);
std::unique_ptr<SessionState> make_glimmer_session_state(const SessionModel& model);

}  // namespace helios
