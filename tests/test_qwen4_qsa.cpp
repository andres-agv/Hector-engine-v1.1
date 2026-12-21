// El indexador QSA del Qwen4 por las sesiones (Qwen4QsaTest), con el sintético de presupuesto 64:
//
//     tools/qwen4/qwen4_sintetico.py <carpeta> --tokenizer <Qwen4 real> --presupuesto 64
//     hnf10 convert --model <carpeta> --out <hnf>            (Hector-convert-v10)
//
// Con 64 el indexador elige desde los 68 tokens, así que prompts de unos cientos de tokens ya van
// con atención dispersa. Contra la referencia de transformers se compara con qwen35_dump (los
// logits de cada paso al 0,1 %, como sin QSA); esto mira lo que solo pasa en una sesión:
//
// - El decode en CUDA Graph lee la posición de la GPU: mismo texto que sin grafo.
// - Rebobinar no deja nada viejo: volver al principio de un turno después de otro más largo, que
//   escribió claves del indexador y grupos más allá, da lo mismo que volver sin ese turno en medio.
// - El QSA hace algo: sin él (HELIOS_QSA=no) el texto es otro.
// - Soltar los turnos antiguos (lo que hace Hex con el contexto lleno) reaprovecha las
//   instrucciones del principio: su copia del estado lineal no se desaloja aunque detrás
//   haya pasado una conversación entera.
//
//     test_qwen4_qsa <sintético con presupuesto 64>
#include "inference_session.hpp"
#include "platform.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using helios::InferenceSession;

namespace {

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

struct Reply {
    std::string text;
    InferenceSession::TurnStats stats;
};

InferenceSession::GenConfig config(int tokens) {
    InferenceSession::GenConfig c;
    c.temperature = 0;
    c.max_visible_tokens = tokens;
    c.max_thinking_tokens = 0;
    c.preformatted = true;
    c.reuse_prefix = true;
    c.close_turn = false;
    return c;
}

Reply run(InferenceSession& s, const std::string& prompt, int tokens) {
    Reply r;
    std::atomic<bool> cancel{false};
    InferenceSession::FinishReason reason;
    std::string code, error;
    require(s.run_turn({{"user", prompt}}, {}, config(tokens), [&](const std::string& v) { r.text += v; }, {}, {},
                       cancel, &r.stats, &reason, &code, &error),
            "turno: " + code + " " + error);
    return r;
}

std::string turn(const std::string& user) {
    return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
}

std::string body(const char* what, int lines) {
    std::string text;
    for (int i = 0; i < lines; ++i) text += std::string(what) + " number " + std::to_string(i) + " is ready.\n";
    return text;
}

std::shared_ptr<helios::Model> load(const char* path, bool graphs) {
    helios::Model::Config c;
    c.hnf_path = path;
    c.max_seq_len = 4096;
    c.use_cuda_graphs = graphs;
    std::string error;
    auto model = helios::Model::load(c, &error);
    require(bool(model), "carga: " + error);
    return model;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "uso: test_qwen4_qsa <sintético del Qwen4 con presupuesto 64>\n";
        return 2;
    }
    try {
        const std::string system = "<|im_start|>system\nYou read reports and answer briefly.<|im_end|>\n";
        const std::string first = system + turn(body("Report", 24) + "Summarise the reports.");
        const std::string longer = system + turn(body("Invoice", 60) + "List the invoices.");
        const std::string second = system + turn(body("Ticket", 24) + "Which tickets are open?");

        auto model = load(argv[1], true);
        InferenceSession s;
        std::string error;
        require(s.attach(model, &error), "attach: " + error);

        // Volver al principio del turno sin nada en medio…
        const Reply a = run(s, first, 24);
        require(a.stats.prefill_tokens > 200, "el prompt tiene que pasar de largo el presupuesto de 64");
        const Reply direct = run(s, second, 48);
        require(direct.stats.prefill_reused > 0, "el segundo turno no reaprovechó nada");
        // …y con un turno más largo en medio, que deja claves y grupos más allá.
        s.reset();
        run(s, first, 24);
        run(s, longer, 24);
        const Reply after = run(s, second, 48);
        require(after.stats.prefill_reused == direct.stats.prefill_reused,
                "con un turno largo en medio reaprovecha " + std::to_string(after.stats.prefill_reused) + " en vez de " +
                    std::to_string(direct.stats.prefill_reused));
        require(after.text == direct.text, "con un turno largo en medio el texto cambia: '" + direct.text + "' / '" +
                                               after.text + "'");

        // Una conversación larga, y después solo las instrucciones y el último mensaje: tiene
        // que volver al final de las instrucciones, no a cero (antes su copia ya se había
        // desalojado tras unos pocos turnos y se leía todo otra vez).
        s.reset();
        const uint32_t system_len = run(s, system, 1).stats.prefill_tokens;
        s.reset();
        std::string history = system;
        for (int i = 0; i < 8; ++i) {
            const std::string ask = turn(body(("Item " + std::to_string(i)).c_str(), 6) + "Summarise.");
            history += ask + run(s, history + ask, 16).text + "<|im_end|>\n";
        }
        const Reply trimmed = run(s, system + turn(body("Ticket", 6) + "Which tickets are open?"), 16);
        require(trimmed.stats.prefill_reused == system_len,
                "tras soltar los turnos antiguos reaprovecha " + std::to_string(trimmed.stats.prefill_reused) +
                    " en vez de las " + std::to_string(system_len) + " de las instrucciones");

        // Sin CUDA Graph, el mismo texto.
        s.reset();
        const Reply graphs = run(s, first, 64);
        auto plain_model = load(argv[1], false);
        InferenceSession plain;
        require(plain.attach(plain_model, &error), "attach sin grafo: " + error);
        const Reply no_graphs = run(plain, first, 64);
        require(graphs.text == no_graphs.text, "con y sin CUDA Graph, otro texto");

        // Sin QSA, otro texto.
        helios::platform::set_env("HELIOS_QSA", "no");
        auto full_model = load(argv[1], true);
        helios::platform::unset_env("HELIOS_QSA");
        InferenceSession full;
        require(full.attach(full_model, &error), "attach sin QSA: " + error);
        const Reply everything = run(full, first, 64);
        require(everything.text != graphs.text, "sin QSA sale el mismo texto: el indexador no está eligiendo");

        std::cout << "PASS Qwen4QsaTest: rebobinar tras un turno largo (" << direct.stats.prefill_reused
                  << " reaprovechados), instrucciones tras soltar turnos (" << system_len
                  << "), CUDA Graph y QSA activo\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL Qwen4QsaTest: " << e.what() << std::endl;
        return 1;
    }
}
