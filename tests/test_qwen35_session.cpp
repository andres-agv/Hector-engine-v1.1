// Regresión con un modelo real de la familia Qwen3.5. Ejecutar las suites de GPU de una en una.
#include "inference_session.hpp"
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

using helios::InferenceSession;
using Clock = std::chrono::steady_clock;
static void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
struct Reply {
    InferenceSession::TurnStats stats;
    InferenceSession::FinishReason reason;
    std::string text;
    double wall_ms;
};
static InferenceSession::GenConfig config() {
    InferenceSession::GenConfig c;
    c.temperature = 0; c.max_visible_tokens = 16; c.max_thinking_tokens = 0;
    c.preformatted = true; c.reuse_prefix = true; c.close_turn = false;
    return c;
}
static Reply run(InferenceSession& s, const std::string& prompt,
                 std::atomic<bool>& cancel, InferenceSession::GenConfig gen = config(),
                 const InferenceSession::PrefillProgressCallback& progress = {},
                 const InferenceSession::PrefillCallback& prefill = {},
                 const InferenceSession::TextCallback& text = {}) {
    Reply r;
    std::string code = "stale", error = "stale";
    const auto start = Clock::now();
    const bool ok = s.run_turn({{"user", prompt}}, {}, gen,
        [&](const std::string& v) { r.text += v; if (text) text(v); }, {}, prefill,
        cancel, &r.stats, &r.reason, &code, &error, progress);
    require(ok, "run: " + code + " " + error);
    r.wall_ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    require(code.empty() && error.empty(), "stale error survived successful call");
    require(r.stats.cache_position == s.cache_position(), "reported KV differs from session");
    std::cout << "result reason=" << InferenceSession::finish_reason_name(r.reason)
              << " prefill=" << r.stats.prefill_tokens << " cache=" << r.stats.cache_position
              << " before=" << r.stats.cache_position_before << " wall_ms=" << r.wall_ms
              << " queue_ms=" << r.stats.queue_ms << " ttft=" << r.stats.first_token_ms << std::endl;
    return r;
}
static void cancelled(const Reply& r) {
    require(r.reason == InferenceSession::FinishReason::Cancelled, "cancel ignored");
    require(r.text.empty() && r.stats.generated_tokens == 0, "cancelled prefill generated output");
    require(r.stats.first_token_ms == -1, "cancelled prefill reported a first token");
}

// Qwen3.5: cancelar no puede dejar a medias el estado recurrente de las capas lineales.
// Una caché se rebobina moviendo la posición; aquí hay que restaurar la copia del principio
// del turno. Cada caso cancela, repite el turno de antes y exige el mismo texto que la
// primera vez, que es lo que delataría un estado mal restaurado.
//
// En CTest como Qwen35SessionTest, con el HNF de HELIOS_TEST_QWEN35_HNF; sin él se salta.
static std::string chatml(const std::string& user) {
    return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
}
// El final del prompt que pone la plantilla de Qwen 3.5 y 3.6 sin pensar.
static std::string no_thinking(const std::string& user) {
    return chatml(user) + "<think>\n\n</think>\n\n";
}
int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "Usage: test_qwen35_session model.hnf\n"; return 2; }
    try {
        helios::Model::Config c; c.hnf_path = argv[1]; c.max_seq_len = 16384;
        std::string error;
        auto model = helios::Model::load(c, &error);
        require(bool(model), "load: " + error);
        InferenceSession main, small;
        require(main.attach(model, &error), "attach main: " + error);
        require(small.attach(model, &error, 128), "attach small: " + error);
        const auto short_prompt = chatml("Explain in detail how an operating system schedules processes.");
        std::string body;
        for (int i = 0; i < 400; ++i) body += "The server logs network, memory, disk and active connection events.\n";
        const auto long_prompt = chatml(body + "Explain the report.");

        // Antes de empezar: no se toca nada.
        std::atomic<bool> stop{true};
        auto early = run(main, long_prompt, stop);
        cancelled(early);
        require(early.stats.prefill_tokens == 0 && main.cache_position() == 0, "early cancel executed prefill");

        stop = false;
        const auto baseline = run(main, short_prompt, stop);
        require(!baseline.text.empty(), "missing baseline text");
        const auto before = main.cache_position();

        // Con la sesión poblada y cancelado de antemano: sigue igual.
        stop = true;
        cancelled(run(main, long_prompt, stop));
        require(main.cache_position() == before, "pre-cancel changed a populated session");

        // A mitad del prefill de un turno que continúa la conversación: la primera tanda ya
        // ha pasado por las capas lineales y ha movido su estado. Hay que volver al de antes.
        auto incremental = config(); incremental.preformatted = false;
        incremental.reuse_prefix = false; incremental.close_turn = true;
        stop = false;
        uint32_t first_chunk = 0;
        auto partial = run(main, body, stop, incremental,
            [&](uint32_t done, uint32_t total, double) {
                require(total > done, "the long turn fitted in one chunk: nothing to cancel");
                if (!first_chunk) first_chunk = done;
                stop = true;
            });
        cancelled(partial);
        require(first_chunk > 0 && partial.stats.prefill_tokens == first_chunk && main.cache_position() == before,
                "partial prefill was not rolled back to the start of the turn");
        stop = false;
        require(run(main, short_prompt, stop).text == baseline.text, "retry after a cancelled prefill changed text");

        // Lo mismo, y en vez de repetir se sigue la conversación: el turno siguiente tiene
        // que salir como en una sesión que nunca vio el turno cancelado.
        const auto follow = chatml("Explain in detail how an operating system schedules processes.") + baseline.text +
                            "<|im_end|>\n" + chatml("Now summarise that in one sentence.");
        stop = false;
        const auto expected_follow = run(main, follow, stop);
        main.reset();
        require(run(main, short_prompt, stop).text == baseline.text, "baseline is not reproducible after reset");
        stop = false; first_chunk = 0;
        cancelled(run(main, body, stop, incremental,
            [&](uint32_t done, uint32_t, double) { if (!first_chunk) first_chunk = done; stop = true; }));
        stop = false;
        require(run(main, follow, stop).text == expected_follow.text, "a cancelled turn leaked into the next one");

        // En el último aviso de progreso y en el aviso final de prefill.
        for (int phase = 0; phase < 2; ++phase) {
            main.reset(); stop = false;
            auto last = run(main, short_prompt, stop, config(),
                [&](uint32_t done, uint32_t total, double) { if (!phase && done == total) stop = true; },
                [&](uint32_t, double) { if (phase) stop = true; });
            cancelled(last);
            require(main.cache_position() == 0, "last-boundary cancellation retained input");
            stop = false;
            require(run(main, short_prompt, stop).text == baseline.text, "retry after last-boundary cancel changed text");
        }

        // Durante el decode: lo emitido se queda escrito y repetir da lo mismo.
        main.reset(); stop = false;
        int fragments = 0;
        auto decoded = run(main, short_prompt, stop, config(), {}, {},
            [&](const std::string&) { if (++fragments == 4) stop = true; });
        require(decoded.reason == InferenceSession::FinishReason::Cancelled &&
                decoded.stats.generated_tokens > 0 && !decoded.text.empty(), "decode cancellation failed");
        stop = false;
        require(run(main, short_prompt, stop).text == baseline.text, "decode cancel/retry changed text");

        // Reaprovechar el KV con la plantilla del modelo, que quita el pensamiento de los
        // turnos ya contestados: el prompt siguiente coincide con el KV hasta la marca
        // `<think>` del anterior y ahí se aparta. El estado de las capas lineales solo vuelve
        // a puestos donde tiene copia, así que cada caso exige el puesto exacto al que se
        // vuelve.
        //
        // El texto solo se compara entre caminos que hacen las mismas cuentas: partir el
        // prefill en otras tandas cambia el redondeo, y con dos tokens casi empatados basta
        // para cambiar la respuesta (medido: «Cat, Dog» en una tanda, «Dog, Cat» en dos).
        const auto fresh = [&](const std::string& prompt, InferenceSession::GenConfig gen) {
            main.reset(); stop = false;
            return run(main, prompt, stop, gen);
        };
        const std::string colours = "Name three colours, separated by commas.";
        // Lo que ocupa el prompt hasta la marca: el mismo prompt sin el final de la plantilla.
        const uint32_t think_at = fresh(chatml(colours), config()).stats.prefill_tokens;

        // El turno siguiente vuelve a la marca del anterior, no al principio.
        const auto first = fresh(no_thinking(colours), config());
        const auto next_prompt = chatml(colours) + first.text + "<|im_end|>\n" + no_thinking("And three animals?");
        const auto next = run(main, next_prompt, stop);
        require(next.stats.prefill_reused == think_at, "next turn reused " +
                std::to_string(next.stats.prefill_reused) + " tokens instead of " + std::to_string(think_at));
        require(!next.text.empty(), "next turn produced no text");

        // Pensando, el prompt acaba en `<think>\n` y lo que sigue en el KV es razonamiento,
        // que la plantilla tampoco reenvía: el historial lleva solo la respuesta.
        auto thinking = config(); thinking.thinking_open = true; thinking.max_thinking_tokens = 64;
        (void)fresh(chatml(colours) + "<think>\n", thinking);
        const auto after_thinking = chatml(colours) + "Red, blue, green.<|im_end|>\n" +
                                    chatml("And three animals?") + "<think>\n";
        const auto thought = run(main, after_thinking, stop, thinking);
        require(thought.stats.prefill_reused == think_at, "turn after thinking reused " +
                std::to_string(thought.stats.prefill_reused) + " tokens instead of " + std::to_string(think_at));

        // Regenerar: el mismo prompt otra vez vuelve a la copia de la marca y repite las
        // mismas tandas desde ahí, así que el texto tiene que salir idéntico.
        const auto again_first = fresh(no_thinking(colours), config());
        const auto again = run(main, no_thinking(colours), stop);
        require(again.stats.prefill_reused == think_at, "regenerating reused " +
                std::to_string(again.stats.prefill_reused) + " tokens instead of " + std::to_string(think_at));
        require(again.text == again_first.text, "regenerating from the thinking anchor changed the text");

        // Seguir una respuesta cortada por longitud: el prompt trae todo lo dicho y el motor
        // vuelve un solo token atrás, a la copia de antes del último. Cortar en 24 y seguir
        // otros 24 tiene que dar lo mismo que pedir 48 de una vez.
        auto cut = config(); cut.max_visible_tokens = 24;
        auto whole = config(); whole.max_visible_tokens = 48;
        const auto count_prompt = no_thinking("Count from 1 to 60, separated by commas.");
        const auto at_once = fresh(count_prompt, whole);
        const auto part = fresh(count_prompt, cut);
        require(part.reason == InferenceSession::FinishReason::MaxTokens, "the count was not cut by length");
        const auto continued = run(main, count_prompt + part.text, stop, cut);
        require(continued.stats.prefill_tokens == 1 && continued.stats.prefill_reused == part.stats.cache_position - 1,
                "continuing reprocessed " + std::to_string(continued.stats.prefill_tokens) + " tokens");
        require(part.text + continued.text == at_once.text, "cutting and continuing differs from one longer answer");

        // Las mismas instrucciones con otro mensaje (lo que hace el extractor de memoria de
        // Hex en su sesión de fondo): el prefill deja copia al empezar cada turno, así que
        // el siguiente vuelve al principio del mensaje y no a cero.
        const std::string instructions = "<|im_start|>system\nList the facts the person states "
                                         "about themselves. Answer with JSON only.<|im_end|>\n";
        const uint32_t instructions_len = fresh(instructions, cut).stats.prefill_tokens;
        fresh(instructions + no_thinking("My sister is called Lucia."), cut);
        const auto other = run(main, instructions + no_thinking("My dog is called Byte."), stop, cut);
        require(other.stats.prefill_reused == instructions_len, "another message after the same instructions reused " +
                std::to_string(other.stats.prefill_reused) + " tokens instead of " + std::to_string(instructions_len));

        // Cuando formatea el motor sin presupuesto de pensamiento, el prompt es el de la
        // plantilla del modelo con `enable_thinking=false`: los mismos tokens y, con las
        // mismas tandas, el mismo texto.
        auto by_engine = config(); by_engine.preformatted = false; by_engine.reuse_prefix = false;
        const auto formatted = fresh(colours, by_engine);
        const auto templated = fresh(no_thinking(colours), config());
        require(formatted.stats.prefill_tokens == templated.stats.prefill_tokens,
                "engine format has " + std::to_string(formatted.stats.prefill_tokens) +
                " tokens, the template " + std::to_string(templated.stats.prefill_tokens));
        require(formatted.text == templated.text, "engine format answers differently from the template");

        // Contexto agotado en una sesión pequeña.
        auto limited = config(); limited.max_visible_tokens = 256;
        auto full = run(small, short_prompt, stop, limited);
        require(full.reason == InferenceSession::FinishReason::ContextFull, "context exhaustion was not distinguished from stop");

        // El presupuesto de pensamiento se agota al borde del contexto: la frase de cierre ya
        // no cabe. Tiene que acabar como contexto lleno sin escribir más allá del final (antes
        // el KV recortaba la posición en silencio y las escrituras pisaban el principio).
        const std::string proof = chatml("Prove in full detail that there are infinitely many primes.") + "<think>\n";
        small.reset();
        auto probe = config(); probe.thinking_open = true; probe.max_thinking_tokens = 1; probe.max_visible_tokens = 1;
        const uint32_t proof_len = run(small, proof, stop, probe).stats.prefill_tokens;
        require(proof_len + 40 < 128, "the thinking prompt leaves no room in the small session");
        small.reset();
        auto edge = config(); edge.thinking_open = true; edge.max_visible_tokens = 256;
        edge.max_thinking_tokens = static_cast<int>(128 - proof_len - 10);
        const auto at_edge = run(small, proof, stop, edge);
        require(at_edge.reason == InferenceSession::FinishReason::ContextFull, "thinking cut at the edge did not end as context full");
        require(at_edge.stats.cache_position < 128, "the thinking cut ran past the end of the context");
        std::cout << "PASS qwen35 session: before work, populated session, prefill rollback, next turn after a "
                     "cancelled one, last chunk, final callback, decode retry, reuse with the model's template, engine format "
                     "and context exhaustion\n";
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << std::endl; return 1; }
}
