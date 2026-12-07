// Carpeta del ejecutable y la ventana propia de la página tras un doble clic.
#include "servidor.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#ifdef _WIN32
#  include <shellapi.h>
#endif

namespace helios::server {

// Carpeta del ejecutable: ahí se busca `models` cuando no se dice otra cosa.
std::filesystem::path executable_dir() {
#ifdef _WIN32
    wchar_t path[32768];
    const DWORD length = GetModuleFileNameW(nullptr, path, 32768);
    if (length > 0 && length < 32768) return std::filesystem::path(path).parent_path();
#else
    std::error_code ec;
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) return self.parent_path();
#endif
    return std::filesystem::current_path();
}

// Tras un doble clic la página se abre en una ventana propia: Edge (o Chrome) en modo
// aplicación, sin pestañas ni barra de direcciones, con su propio perfil para que sea un
// proceso aparte. Cerrar esa ventana apaga el servidor. Si no hay ninguno de los dos se
// abre el navegador por defecto. Solo en Windows: en Linux lo hará el lanzador del paquete.
#ifdef _WIN32
namespace {

std::wstring app_browser() {
    for (const wchar_t* name : {L"msedge.exe", L"chrome.exe"}) {
        const std::wstring key = std::wstring(L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\") + name;
        for (const HKEY root : {HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER}) {
            wchar_t path[1024];
            DWORD size = sizeof(path);
            if (RegGetValueW(root, key.c_str(), nullptr, RRF_RT_REG_SZ, nullptr, path, &size) == ERROR_SUCCESS &&
                GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES)
                return path;
        }
    }
    return {};
}

}  // namespace
#endif

void open_window(const std::string& url) {
#ifdef _WIN32
    std::thread([url] {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));   // que el servidor ya escuche
        const std::wstring browser = app_browser();
        wchar_t local[1024];
        const DWORD length = GetEnvironmentVariableW(L"LOCALAPPDATA", local, 1024);
        if (!browser.empty() && length > 0 && length < 1024) {
            const std::wstring wide_url(url.begin(), url.end());
            std::wstring command = L"\"" + browser + L"\" --app=" + wide_url + L" --user-data-dir=\"" + local +
                                   L"\\Helios\\ventana\" --no-first-run --no-default-browser-check --disable-extensions --window-size=1180,860";
            STARTUPINFOW startup{};
            startup.cb = sizeof(startup);
            PROCESS_INFORMATION process{};
            if (CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &startup, &process)) {
                CloseHandle(process.hThread);
                const auto opened = std::chrono::steady_clock::now();
                WaitForSingleObject(process.hProcess, INFINITE);
                CloseHandle(process.hProcess);
                // Si sale enseguida es que ya había una ventana de antes y se la ha pasado a
                // ella: no es que el usuario haya cerrado.
                if (std::chrono::steady_clock::now() - opened > std::chrono::seconds(5)) {
                    std::cerr << "[server] ventana cerrada: se apaga el servidor" << std::endl;
                    ExitProcess(0);
                }
                return;
            }
        }
        ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }).detach();
#else
    (void)url;
#endif
}

}  // namespace helios::server
