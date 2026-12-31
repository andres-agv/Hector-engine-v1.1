#include "video_h264.hpp"

#include "../../third_party/nvEncodeAPI.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace helios {
namespace {

// Una biblioteca del driver, abierta para siempre.
void* driver_symbol(const char* library, const char* symbol) {
#ifdef _WIN32
    HMODULE handle = LoadLibraryExA(library, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return handle ? reinterpret_cast<void*>(GetProcAddress(handle, symbol)) : nullptr;
#else
    void* handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
    return handle ? dlsym(handle, symbol) : nullptr;
#endif
}

#ifdef _WIN32
constexpr const char* kEncodeLibrary = "nvEncodeAPI64.dll";
constexpr const char* kCudaLibrary = "nvcuda.dll";
#else
constexpr const char* kEncodeLibrary = "libnvidia-encode.so.1";
constexpr const char* kCudaLibrary = "libcuda.so.1";
#endif

// Los NAL de un flujo con códigos de inicio (00 00 01 o 00 00 00 01).
std::vector<std::pair<const uint8_t*, size_t>> split_nals(const uint8_t* data, size_t size) {
    std::vector<size_t> starts;   // el primer byte de cada NAL
    for (size_t i = 0; i + 3 <= size; ++i)
        if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) { starts.push_back(i + 3); i += 2; }
    std::vector<std::pair<const uint8_t*, size_t>> out;
    for (size_t n = 0; n < starts.size(); ++n) {
        size_t end = n + 1 < starts.size() ? starts[n + 1] - 3 : size;
        while (end > starts[n] && data[end - 1] == 0) --end;   // el cero de un código de cuatro bytes, o relleno
        if (end > starts[n]) out.push_back({data + starts[n], end - starts[n]});
    }
    return out;
}

}  // namespace

void rgb_to_nv12(const uint8_t* rgb, uint32_t width, uint32_t height, uint8_t* luma, uint32_t pitch, uint32_t rows) {
    // BT.709 de rango limitado: Y 16-235, Cb y Cr 16-240.
    constexpr float kr = 0.2126f, kb = 0.0722f, kg = 1.0f - kr - kb;
    const auto byte = [](float v) { return uint8_t(std::clamp(v + 0.5f, 0.0f, 255.0f)); };
    uint8_t* chroma = luma + size_t(pitch) * rows;
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x) {
            const uint8_t* p = rgb + (size_t(y) * width + x) * 3;
            luma[size_t(y) * pitch + x] = byte(16.0f + (kr * p[0] + kg * p[1] + kb * p[2]) * (219.0f / 255.0f));
        }
    // El croma, la media de cada cuadrado de 2×2.
    for (uint32_t y = 0; y + 1 < height; y += 2)
        for (uint32_t x = 0; x + 1 < width; x += 2) {
            float r = 0, g = 0, b = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint8_t* p = rgb + (size_t(y + k / 2) * width + x + k % 2) * 3;
                r += p[0]; g += p[1]; b += p[2];
            }
            r /= 4; g /= 4; b /= 4;
            const float l = kr * r + kg * g + kb * b;
            uint8_t* out = chroma + size_t(y / 2) * pitch + x;
            out[0] = byte(128.0f + (b - l) / (2 * (1 - kb)) * (224.0f / 255.0f));
            out[1] = byte(128.0f + (r - l) / (2 * (1 - kr)) * (224.0f / 255.0f));
        }
}

struct H264Encoder::State {
    NV_ENCODE_API_FUNCTION_LIST api{};
    void* session = nullptr;
    NV_ENC_INPUT_PTR input = nullptr;
    NV_ENC_OUTPUT_PTR output = nullptr;
    H264Track track;
    uint32_t frames = 0;

    void check(NVENCSTATUS status, const char* what) const {
        if (status == NV_ENC_SUCCESS) return;
        std::string detail;
        if (session && api.nvEncGetLastErrorString) {
            const char* text = api.nvEncGetLastErrorString(session);
            if (text && *text) detail = std::string(": ") + text;
        }
        throw std::runtime_error(std::string("NVENC, ") + what + " (" + std::to_string(int(status)) + ")" + detail);
    }

    ~State() {
        if (!session) return;
        if (input) api.nvEncDestroyInputBuffer(session, input);
        if (output) api.nvEncDestroyBitstreamBuffer(session, output);
        api.nvEncDestroyEncoder(session);
    }
};

H264Encoder::H264Encoder(uint32_t width, uint32_t height, uint32_t fps, uint32_t quality) : state_(new State) {
    if (!width || !height || width % 2 || height % 2 || !fps) throw std::runtime_error("vídeo H.264: tamaño par y ritmo mayor que 0");
    State& s = *state_;
    s.track.width = width;
    s.track.height = height;
    s.track.fps = fps;
    using CurrentContext = int (*)(void**);
    using MaxVersion = NVENCSTATUS(NVENCAPI*)(uint32_t*);
    using CreateInstance = NVENCSTATUS(NVENCAPI*)(NV_ENCODE_API_FUNCTION_LIST*);
    const auto current = reinterpret_cast<CurrentContext>(driver_symbol(kCudaLibrary, "cuCtxGetCurrent"));
    const auto supported = reinterpret_cast<MaxVersion>(driver_symbol(kEncodeLibrary, "NvEncodeAPIGetMaxSupportedVersion"));
    const auto create = reinterpret_cast<CreateInstance>(driver_symbol(kEncodeLibrary, "NvEncodeAPICreateInstance"));
    void* context = nullptr;
    if (!current || current(&context) != 0 || !context) throw std::runtime_error("vídeo H.264: no hay contexto CUDA");
    if (!supported || !create) throw std::runtime_error(std::string("vídeo H.264: el driver no trae NVENC (") + kEncodeLibrary + ")");
    uint32_t version = 0;
    s.check(supported(&version), "versión");
    if (version < ((NVENCAPI_MAJOR_VERSION << 4) | NVENCAPI_MINOR_VERSION)) throw std::runtime_error("vídeo H.264: el driver es demasiado antiguo para NVENC");
    s.api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    s.check(create(&s.api), "abrir");

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
    open.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    open.device = context;
    open.apiVersion = NVENCAPI_VERSION;
    s.check(s.api.nvEncOpenEncodeSessionEx(&open, &s.session), "abrir sesión (¿esta tarjeta tiene codificador?)");

    NV_ENC_PRESET_CONFIG preset{};
    preset.version = NV_ENC_PRESET_CONFIG_VER;
    preset.presetCfg.version = NV_ENC_CONFIG_VER;
    s.check(s.api.nvEncGetEncodePresetConfigEx(s.session, NV_ENC_CODEC_H264_GUID, NV_ENC_PRESET_P6_GUID, NV_ENC_TUNING_INFO_HIGH_QUALITY, &preset),
            "ajustes");
    NV_ENC_CONFIG config = preset.presetCfg;
    config.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
    config.gopLength = 2 * fps;
    config.frameIntervalP = 1;   // sin cuadros B: cada cuadro sale en cuanto entra
    config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    config.rcParams.averageBitRate = config.rcParams.maxBitRate = 0;   // manda la calidad
    config.rcParams.vbvBufferSize = 0;
    config.rcParams.targetQuality = uint8_t(quality);
    config.rcParams.enableLookahead = 0;
    NV_ENC_CONFIG_H264& h264 = config.encodeCodecConfig.h264Config;
    h264.idrPeriod = config.gopLength;
    h264.repeatSPSPPS = 0;   // van una vez, en la cabecera del MP4
    h264.chromaFormatIDC = 1;
    NV_ENC_CONFIG_H264_VUI_PARAMETERS& vui = h264.h264VUIParameters;
    vui.videoSignalTypePresentFlag = vui.colourDescriptionPresentFlag = 1;
    vui.videoFormat = NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
    vui.videoFullRangeFlag = 0;
    vui.colourPrimaries = NV_ENC_VUI_COLOR_PRIMARIES_BT709;
    vui.transferCharacteristics = NV_ENC_VUI_TRANSFER_CHARACTERISTIC_BT709;
    vui.colourMatrix = NV_ENC_VUI_MATRIX_COEFFS_BT709;

    NV_ENC_INITIALIZE_PARAMS init{};
    init.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init.encodeGUID = NV_ENC_CODEC_H264_GUID;
    init.presetGUID = NV_ENC_PRESET_P6_GUID;
    init.tuningInfo = NV_ENC_TUNING_INFO_HIGH_QUALITY;
    init.encodeWidth = init.darWidth = init.maxEncodeWidth = width;
    init.encodeHeight = init.darHeight = init.maxEncodeHeight = height;
    init.frameRateNum = fps;
    init.frameRateDen = 1;
    init.enablePTD = 1;
    init.encodeConfig = &config;
    s.check(s.api.nvEncInitializeEncoder(s.session, &init), "preparar");

    NV_ENC_CREATE_INPUT_BUFFER in{};
    in.version = NV_ENC_CREATE_INPUT_BUFFER_VER;
    in.width = width;
    in.height = height;
    in.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    s.check(s.api.nvEncCreateInputBuffer(s.session, &in), "búfer de entrada");
    s.input = in.inputBuffer;
    NV_ENC_CREATE_BITSTREAM_BUFFER out{};
    out.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    s.check(s.api.nvEncCreateBitstreamBuffer(s.session, &out), "búfer de salida");
    s.output = out.bitstreamBuffer;

    uint8_t header[1024];
    uint32_t used = 0;
    NV_ENC_SEQUENCE_PARAM_PAYLOAD payload{};
    payload.version = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
    payload.spsppsBuffer = header;
    payload.inBufferSize = sizeof(header);
    payload.outSPSPPSPayloadSize = &used;
    s.check(s.api.nvEncGetSequenceParams(s.session, &payload), "cabecera");
    for (const auto& [nal, size] : split_nals(header, used)) {
        const int type = nal[0] & 31;
        if (type == 7) s.track.sps.assign(nal, nal + size);
        if (type == 8) s.track.pps.assign(nal, nal + size);
    }
    if (s.track.sps.size() < 4 || s.track.pps.empty()) throw std::runtime_error("NVENC no dio la cabecera H.264");
}

H264Encoder::~H264Encoder() = default;

void H264Encoder::add(const std::vector<uint8_t>& rgb) {
    if (!state_) throw std::runtime_error("vídeo H.264: la pista ya está cerrada");
    State& s = *state_;
    const uint32_t W = s.track.width, H = s.track.height;
    if (rgb.size() != size_t(W) * H * 3) throw std::runtime_error("vídeo H.264: cuadro de otro tamaño");
    NV_ENC_LOCK_INPUT_BUFFER lock{};
    lock.version = NV_ENC_LOCK_INPUT_BUFFER_VER;
    lock.inputBuffer = s.input;
    s.check(s.api.nvEncLockInputBuffer(s.session, &lock), "abrir entrada");
    rgb_to_nv12(rgb.data(), W, H, static_cast<uint8_t*>(lock.bufferDataPtr), lock.pitch, H);
    s.check(s.api.nvEncUnlockInputBuffer(s.session, s.input), "cerrar entrada");

    NV_ENC_PIC_PARAMS picture{};
    picture.version = NV_ENC_PIC_PARAMS_VER;
    picture.inputBuffer = s.input;
    picture.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
    picture.inputWidth = W;
    picture.inputHeight = H;
    picture.inputPitch = lock.pitch;
    picture.outputBitstream = s.output;
    picture.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    picture.inputTimeStamp = s.frames++;
    s.check(s.api.nvEncEncodePicture(s.session, &picture), "codificar");

    NV_ENC_LOCK_BITSTREAM bits{};
    bits.version = NV_ENC_LOCK_BITSTREAM_VER;
    bits.outputBitstream = s.output;
    s.check(s.api.nvEncLockBitstream(s.session, &bits), "leer salida");
    std::vector<uint8_t> sample;
    for (const auto& [nal, size] : split_nals(static_cast<const uint8_t*>(bits.bitstreamBufferPtr), bits.bitstreamSizeInBytes)) {
        const int type = nal[0] & 31;
        if (type == 7 || type == 8 || type == 9) continue;   // SPS y PPS van en la cabecera; el separador sobra
        for (int shift = 24; shift >= 0; shift -= 8) sample.push_back(uint8_t(size >> shift));
        sample.insert(sample.end(), nal, nal + size);
    }
    s.track.keyframe.push_back(bits.pictureType == NV_ENC_PIC_TYPE_IDR);
    s.check(s.api.nvEncUnlockBitstream(s.session, s.output), "soltar salida");
    if (sample.empty()) throw std::runtime_error("NVENC no devolvió el cuadro");
    s.track.samples.push_back(std::move(sample));
}

H264Track H264Encoder::finish() {
    if (!state_) throw std::runtime_error("vídeo H.264: la pista ya está cerrada");
    H264Track track = std::move(state_->track);
    state_.reset();
    return track;
}

namespace {

// Cajas de MP4 (ISO 14496-12/14/15): tamaño, tipo y contenido, en big-endian.
struct Box {
    std::vector<uint8_t> data;
    Box& u8(uint32_t v) { data.push_back(uint8_t(v)); return *this; }
    Box& u16(uint32_t v) { return u8(v >> 8).u8(v); }
    Box& u32(uint32_t v) { return u16(v >> 16).u16(v); }
    Box& zeros(size_t n) { data.insert(data.end(), n, 0); return *this; }
    Box& text(const char* t) { data.insert(data.end(), t, t + std::strlen(t)); return *this; }
    Box& bytes(const std::vector<uint8_t>& v) { data.insert(data.end(), v.begin(), v.end()); return *this; }
    Box& box(const char* type, const Box& inner) { return u32(uint32_t(inner.data.size() + 8)).text(type).bytes(inner.data); }
    Box& matrix() { return u32(0x10000).zeros(12).u32(0x10000).zeros(12).u32(0x40000000); }
};

}  // namespace

std::vector<uint8_t> mux_mp4(const H264Track& track) {
    const uint32_t count = uint32_t(track.samples.size());
    if (!count || track.keyframe.size() != count || track.sps.size() < 4 || track.pps.empty()) throw std::runtime_error("MP4: la pista está vacía");
    constexpr uint32_t kTick = 1000;   // unidades por cuadro
    const uint32_t scale = track.fps * kTick, duration = count * kTick;
    uint64_t media = 0;
    for (const auto& s : track.samples) media += s.size();
    if (media > 0xF0000000ull) throw std::runtime_error("MP4: vídeo demasiado grande");

    Box avcc;
    avcc.u8(1).u8(track.sps[1]).u8(track.sps[2]).u8(track.sps[3]).u8(0xFF).u8(0xE1).u16(uint32_t(track.sps.size())).bytes(track.sps)
        .u8(1).u16(uint32_t(track.pps.size())).bytes(track.pps);
    // Los perfiles altos llevan además el formato de color: 4:2:0 y 8 bits, sin SPS de extensión.
    if (track.sps[1] >= 100) avcc.u8(0xFD).u8(0xF8).u8(0xF8).u8(0);
    Box colr;
    colr.text("nclx").u16(1).u16(1).u16(1).u8(0);   // BT.709, rango limitado
    Box avc1;
    avc1.zeros(6).u16(1).zeros(16).u16(track.width).u16(track.height).u32(0x480000).u32(0x480000).u32(0).u16(1).zeros(32).u16(24).u16(0xFFFF)
        .box("avcC", avcc).box("colr", colr);
    Box stsd, stts, stss, stsc, stsz;
    stsd.u32(0).u32(1).box("avc1", avc1);
    stts.u32(0).u32(1).u32(count).u32(kTick);
    stss.u32(0).u32(uint32_t(std::count(track.keyframe.begin(), track.keyframe.end(), true)));
    for (uint32_t i = 0; i < count; ++i) if (track.keyframe[i]) stss.u32(i + 1);
    stsc.u32(0).u32(1).u32(1).u32(count).u32(1);   // todos los cuadros en un solo trozo
    stsz.u32(0).u32(0).u32(count);
    for (const auto& s : track.samples) stsz.u32(uint32_t(s.size()));

    Box ftyp;
    ftyp.text("isom").u32(0x200).text("isom").text("iso2").text("avc1").text("mp41");
    // El índice dice dónde empiezan los datos, y eso depende de lo que mide el índice: dos vueltas.
    const auto index = [&](uint32_t media_at) {
        Box stco, stbl, url, dref, dinf, vmhd, minf, hdlr, mdhd, mdia, tkhd, trak, mvhd, moov;
        stco.u32(0).u32(1).u32(media_at);
        stbl.box("stsd", stsd).box("stts", stts).box("stss", stss).box("stsc", stsc).box("stsz", stsz).box("stco", stco);
        url.u32(1);
        dref.u32(0).u32(1).box("url ", url);
        dinf.box("dref", dref);
        vmhd.u32(1).zeros(8);
        minf.box("vmhd", vmhd).box("dinf", dinf).box("stbl", stbl);
        hdlr.u32(0).u32(0).text("vide").zeros(12).text("video").u8(0);
        mdhd.u32(0).u32(0).u32(0).u32(scale).u32(duration).u16(0x55C4).u16(0);   // idioma «und»
        mdia.box("mdhd", mdhd).box("hdlr", hdlr).box("minf", minf);
        tkhd.u32(3).u32(0).u32(0).u32(1).u32(0).u32(duration).zeros(16).matrix().u32(track.width << 16).u32(track.height << 16);
        trak.box("tkhd", tkhd).box("mdia", mdia);
        mvhd.u32(0).u32(0).u32(0).u32(scale).u32(duration).u32(0x10000).u16(0x100).zeros(10).matrix().zeros(24).u32(2);
        moov.box("mvhd", mvhd).box("trak", trak);
        Box out;
        out.box("ftyp", ftyp).box("moov", moov);
        return out;
    };
    Box file = index(uint32_t(index(0).data.size() + 8));
    file.data.reserve(file.data.size() + 8 + media);
    file.u32(uint32_t(media + 8)).text("mdat");
    for (const auto& s : track.samples) file.bytes(s);
    return file.data;
}

}  // namespace helios
