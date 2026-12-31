// LoRA de la cabeza: la que viaja en el HNF (Hector-convert-v10/docs/HNFV10.md §28) y las sueltas, en carpetas
// de adaptador PEFT.
//
// Corrige qué palabra se elige, no lo que calculan las capas: logits += up · (down · x), con x la misma
// entrada de la cabeza. Va aparte de los pesos: sin ella, el modelo es el de siempre. La usa el Qwen4 para no
// escribir palabras sueltas en chino. La del HNF se carga sola; las sueltas se suman a ella.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace helios {

class Engine;
class HnfLoader;

// Una LoRA en RAM, con la escala ya puesta en `up`.
struct HeadLora {
    std::string name;
    bool from_hnf = false;
    uint32_t rank = 0, width = 0, vocab = 0;
    std::vector<uint16_t> down;  // [rango, ancho] FP16
    std::vector<uint16_t> up;    // [rango, vocabulario] FP16: traspuesta, se lee por filas
};

// Lo que se anuncia de cada una.
struct LoraInfo {
    std::string name;
    bool from_hnf = false;
    uint32_t rank = 0;
};

// Los tensores que deja en el motor, con el prefijo del modelo («text»).
std::string head_lora_down(const std::string& prefix);   // [rango, ancho] FP16
std::string head_lora_up(const std::string& prefix);     // [rango, vocabulario] FP16
std::string head_lora_mid(const std::string& prefix);    // [filas, rango] FP32, de trabajo

// Las sueltas: cada ruta es una carpeta con adapter_config.json y adapter_model.safetensors. Se llama antes de
// cargar los pesos, para negarse pronto. Lanza std::runtime_error si alguna toca algo más que la cabeza,
// usa algo que aquí no se aplica o no es de este modelo.
std::vector<HeadLora> read_peft_loras(const std::vector<std::string>& folders, const HnfLoader& loader);

// Sube la del HNF, si trae una y no se ha apagado (HELIOS_LORA=no), y las sueltas al motor que tiene la
// cabeza, juntas: sus rangos van seguidos y la operación es una. Devuelve las que quedan puestas.
std::vector<LoraInfo> load_head_loras(const HnfLoader& loader, std::vector<HeadLora> loose, Engine& engine, const std::string& prefix);

}  // namespace helios
