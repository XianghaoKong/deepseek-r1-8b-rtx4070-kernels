#pragma once
#include <dxgi1_4.h>
#include <wrl/client.h>
#pragma push_macro("DEPRECATED")
#undef DEPRECATED
#include <nvml.h>
#pragma pop_macro("DEPRECATED")
#include <cstdint>
#include <cwchar>
#include <fstream>
#include <stdexcept>
#include <string>

// Only instantiated in the dedicated memory runs.
class VramSamples {
    using GetMemory = nvmlReturn_t (*)(nvmlDevice_t, nvmlMemory_t *);
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
    HMODULE nvml = nullptr;
    nvmlDevice_t device = nullptr;
    GetMemory get_memory = nullptr;
    std::ofstream out;
public:
    explicit VramSamples(const std::string &name) : out(name + "-memory.csv") {
        if (!out) throw std::runtime_error("cannot open memory CSV");
        Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
        if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
            for (UINT i = 0; ; i++) {
                Microsoft::WRL::ComPtr<IDXGIAdapter1> candidate;
                if (FAILED(factory->EnumAdapters1(i, &candidate))) break;
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(candidate->GetDesc1(&desc)) && desc.VendorId == 0x10de &&
                        std::wcsstr(desc.Description, L"RTX 4070") && SUCCEEDED(candidate.As(&adapter))) break;
            }
        }
        nvml = LoadLibraryW(L"nvml.dll");
        if (nvml) {
            auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(GetProcAddress(nvml, "nvmlInit_v2"));
            auto handle = reinterpret_cast<decltype(&nvmlDeviceGetHandleByIndex_v2)>(GetProcAddress(nvml, "nvmlDeviceGetHandleByIndex_v2"));
            if (init && handle && init() == NVML_SUCCESS && handle(0, &device) == NVML_SUCCESS)
                get_memory = reinterpret_cast<GetMemory>(GetProcAddress(nvml, "nvmlDeviceGetMemoryInfo"));
        }
        out << "stage,step,process_local_bytes,process_nonlocal_bytes,adapter_used_bytes\n";
    }
    void sample(const char *stage, int step=0) {
        DXGI_QUERY_VIDEO_MEMORY_INFO local{}, shared{};
        nvmlMemory_t card{};
        const bool local_ok = adapter && SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local));
        const bool shared_ok = adapter && SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared));
        const bool card_ok = get_memory && get_memory(device, &card) == NVML_SUCCESS;
        if (!local_ok && !card_ok) throw std::runtime_error("no usable VRAM counter");
        out << stage << ',' << step << ',';
        if (local_ok) out << local.CurrentUsage;
        out << ',';
        if (shared_ok) out << shared.CurrentUsage;
        out << ',';
        if (card_ok) out << card.used;
        out << '\n';
        if (!out) throw std::runtime_error("memory CSV write failed");
    }
    ~VramSamples() {
        if (nvml) {
            auto end = reinterpret_cast<decltype(&nvmlShutdown)>(GetProcAddress(nvml, "nvmlShutdown"));
            if (end && device) end();
            FreeLibrary(nvml);
        }
    }
};
