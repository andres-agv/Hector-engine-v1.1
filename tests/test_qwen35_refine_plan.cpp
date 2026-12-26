// Lo que qwen35_refine comprueba antes de empezar: qué matrices va a refinar y que la copia en curso las declara todas.
#include "qwen35_refine/pesos.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

using namespace helios;
using namespace helios::qwen35_refine;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FALLO %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static void add(hnf10::Contents& c, const std::string& part, const std::string& dtype, uint64_t block, uint32_t experts = 0) {
    hnf10::Tensor t;
    t.name = "text." + part + ".weight";
    t.dtype = dtype;
    t.shape = experts ? std::vector<uint32_t>{experts, 4, 256} : std::vector<uint32_t>{4, 256};
    t.experts = experts;
    t.logical_last = 256;
    t.size = (experts ? experts : 1) * 4 * block;
    c.tensors.push_back(t);
}

static std::string refused(const Plan& plan, const hnf10::Contents& edited, bool attention) {
    try { check_plan(plan, edited, attention); } catch (const std::exception& e) { return e.what(); }
    return {};
}

int main() {
    hnf10::Contents c;
    add(c, "layer0.mlp.gate", "hq31_g16", 120);
    add(c, "layer0.mlp.down", "hq43_g32", 136);
    add(c, "layer0.lin.qkv", "hq44", 152);
    add(c, "layer1.attn.q_proj", "hq44", 152);
    add(c, "layer1.moe.experts.gate_up", "hq44", 152, 2);
    add(c, "layer1.moe.experts.down", "hq52", 184, 2);
    add(c, "layer2.moe.experts.gate_up", "hq52", 184, 2);
    add(c, "layer2.moe.experts.down", "hq44", 152, 2);   // sin su gate_up no se refina
    add(c, "lm_head", "hq44", 152);

    const Plan mlp = plan_refine(c, 3, false), all = plan_refine(c, 3, true);
    CHECK((mlp.names == std::vector<std::string>{"text.layer0.mlp.gate.weight", "text.layer1.moe.experts.gate_up.weight"}));
    CHECK((mlp.skipped == std::map<std::string, uint32_t>{{"hq43_g32", 1}, {"hq44", 1}, {"hq52", 2}}));
    CHECK(all.names.size() == 4);
    CHECK(plan_refine(c, 1, true).names.size() == 2);

    // Con `--touch .m` vale sin atención y se rechaza con ella; con todo declarado, vale.
    hnf10::Contents edited;
    edited.touched = mlp.names;
    CHECK(refused(mlp, edited, false).empty());
    const std::string error = refused(all, edited, true);
    CHECK(error.find("2 de las 4") != std::string::npos && error.find("text.layer0.lin.qkv.weight") != std::string::npos &&
          error.find(".m,.attn.,.lin.") != std::string::npos);
    edited.touched = all.names;
    CHECK(refused(all, edited, true).empty());

    // Todo en un formato que no se refina: se dice, en vez de terminar sin haber hecho nada.
    hnf10::Contents other;
    add(other, "layer0.mlp.gate", "hq43_g32", 136);
    CHECK(refused(plan_refine(other, 1, false), edited, false).find("1 en hq43_g32") != std::string::npos);

    std::printf(failures ? "FAILED (%d)\n" : "OK\n", failures);
    return failures ? 1 : 0;
}
