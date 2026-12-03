// Única unidad que compila stb_image (third_party/stb_image.h, dominio público /
// MIT, fijado al commit 1da9ade de nothings/stb, v2.34). Solo PNG y JPEG, solo
// desde memoria: helios_server decodifica lo que llega por la API.
// CMake la compila sin avisos; el código es de terceros y no se toca.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS 8192
#define STBI_NO_FAILURE_STRINGS

#include "../third_party/stb_image.h"
