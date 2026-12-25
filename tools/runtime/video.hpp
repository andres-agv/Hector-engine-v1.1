// Modo vídeo de helios_runtime: HNF con `video_family` (Wan 2.2).
#pragma once

#include <string>

namespace helios::runtime {

// Anuncia `ready` con `kind: "video"` y atiende peticiones `video` hasta el fin.
int modo_video(const std::string& hnf, const std::string& familia);

}  // namespace helios::runtime
