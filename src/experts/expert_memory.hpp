// src/experts/expert_memory.hpp
// Lo que cada modo de los expertos (host_ram.hpp) va a pedir de RAM para un modelo dado.
#pragma once

#include "hnf_loader.hpp"
#include "host_ram.hpp"

namespace helios {

// RAM que la carga del texto va a anclar en cada modo de los expertos (host_ram.hpp).
// `base`: las tablas de embeddings de solo consulta, más el mayor de esos tensores, que
// pasa por un búfer normal antes de anclarse; con HELIOS_EMBED_MMAP y un driver que lea
// memoria paginable no se ancla nada (son páginas del fichero bajo demanda). `full`: la
// copia completa de los expertos y su búfer de paso. `reserve`: la reserva con `slots`
// huecos (uno libre para los intercambios) y el búfer de 64 MiB con que se lee del fichero.
// `ring`: el anillo del modo mapeo, los que no están en VRAM de la capa más grande, y el
// mismo búfer de paso. `disk_min`: en modo disco, los de una capa en cada tarjeta y unos sitios de sobra.
ExpertMemoryNeeds expert_memory_needs(const HnfLoader& loader, uint32_t slots, uint32_t experts,
                                      uint32_t top_k, bool split);

}  // namespace helios
