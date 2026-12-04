// La comprobación de RAM antes de anclar (src/host_ram.hpp).
//
// Sin argumentos: la consulta al sistema y la regla de "cabe o no cabe".
// Con un HNF: el modelo se niega a cargar, con un mensaje claro y sin tocar la
// GPU, cuando la RAM disponible (simulada con HELIOS_RAM_DISPONIBLE_MB) no da
// para lo que tendría que anclar.
//
// uso: test_host_ram [modelo.hnf]

#include "host_ram.hpp"
#include "inference_session.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace helios;

static void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char** argv) {
    try {
        const uint64_t real = platform::available_ram_bytes();
        std::cout << "RAM disponible: " << (real >> 20) << " MiB" << std::endl;
        require(real > (64ull << 20), "el sistema no dice cuánta RAM hay disponible");
        require(real < (1ull << 50), "RAM disponible absurda");

        // Con 10 GiB disponibles y 2 de margen caben 8 GiB justos, no más.
        platform::set_env("HELIOS_RAM_DISPONIBLE_MB", "10240");
        platform::set_env("HELIOS_RAM_RESERVA_MB", "2048");
        require(host_ram_available() == (10240ull << 20), "no se respeta HELIOS_RAM_DISPONIBLE_MB");
        require(host_ram_fits(0), "cero bytes no caben");
        require(host_ram_fits(8192ull << 20), "8 GiB deberían caber en 10 con 2 de margen");
        require(!host_ram_fits((8192ull << 20) + 1), "cabe más de lo disponible menos el margen");
        // Con menos RAM que margen no cabe nada, y la resta no da la vuelta.
        platform::set_env("HELIOS_RAM_DISPONIBLE_MB", "1024");
        require(!host_ram_fits(1), "cabe algo con menos RAM que margen");
        platform::set_env("HELIOS_RAM_RESERVA_MB", "0");
        require(host_ram_fits(1024ull << 20) && !host_ram_fits((1024ull << 20) + 1), "margen 0 mal aplicado");

        if (argc >= 2) {
            // Un equipo con 64 MiB libres: las tablas de embeddings del modelo no caben.
            platform::set_env("HELIOS_RAM_DISPONIBLE_MB", "64");
            Model::Config config;
            config.hnf_path = argv[1];
            config.max_seq_len = 4096;
            std::string error;
            const auto model = Model::load(config, &error);
            std::cout << "carga sin RAM: " << (model ? "cargó" : error) << std::endl;
            require(!model, "el modelo cargó sin RAM para lo que ancla");
            require(error.find("no hay RAM suficiente") != std::string::npos, "el error no habla de la RAM: " + error);
        }
        std::cout << "host_ram: OK" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FALLO: " << e.what() << std::endl;
        return 1;
    }
}
