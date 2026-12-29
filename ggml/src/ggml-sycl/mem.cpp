#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>
#endif

#include <cstdint>
#include <iostream>
#include <vector>

#include "base.hpp"
#include "mem.hpp"
#include "ggml-impl.h"  // GGML_LOG_WARN (Fix 1: non-fatal memory-query fallback)

const char * mem_api_int2str(int mem_api) {
    if (mem_api == MEMORY_API_TYPE_SYCL) {
        return "SYCL API";
    } else if (mem_api == MEMORY_API_TYPE_LEVEL_ZERO) {
        return "Level Zero API";
    } else {
        return "Unknown";
    }
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
/*
* Depend on to call zesInit(0) before any other Level Zero API calls, otherwise the Level Zero API calls may fail.
*/
static bool query_free_memory_by_ze(sycl::device dev, size_t & free_bytes, size_t & total_bytes) {
    GGML_SYCL_DEBUG("[SYCL] call %s: Querying free memory using Level Zero API.\n", __func__);

    free_bytes  = 0;
    total_bytes = 0;

    uint32_t module_count = 0;

#if defined(SYCL_EXT_ONEAPI_BACKEND_LEVEL_ZERO)
    constexpr sycl::backend kL0Backend = sycl::backend::ext_oneapi_level_zero;
#else
    constexpr sycl::backend kL0Backend = sycl::backend::level_zero;
#endif

    try {

        if (dev.get_platform().get_backend() != kL0Backend) {
            GGML_SYCL_DEBUG("Device backend is not Level Zero.\n");
            return false;
        }

        ze_device_handle_t ze_dev = sycl::get_native<kL0Backend>(dev);
        if (ze_dev == nullptr) {
            GGML_SYCL_DEBUG("Level Zero device handle is null.\n");
            return false;
        }

        ze_result_t r = zesDeviceEnumMemoryModules(ze_dev, &module_count, nullptr);
        // Fix 1 (llama.cpp #28515, Xe2 Battlemage B65 / Linux `xe` KMD): Sysman is
        // lazily initialised by the driver.  A first enumeration may come back
        // ZE_RESULT_ERROR_UNINITIALIZED on BMG even after a successful zesInit(0)
        // at backend init.  Retry once in-process rather than reporting 0 bytes.
        if (r == ZE_RESULT_ERROR_UNINITIALIZED) {
            (void) zesInit(0);
            r = zesDeviceEnumMemoryModules(ze_dev, &module_count, nullptr);
        }
        if (r != ZE_RESULT_SUCCESS || module_count == 0) {
            GGML_SYCL_DEBUG("Failed to enumerate Level Zero memory modules (ze_result=%d).\n", (int) r);
            return false;
        }

        std::vector<zes_mem_handle_t> modules(module_count);
        r = zesDeviceEnumMemoryModules(ze_dev, &module_count, modules.data());
        if (r != ZE_RESULT_SUCCESS || module_count == 0) {
            GGML_SYCL_DEBUG("Failed to enumerate Level Zero memory modules.\n");
            return false;
        }

        // Sysman lists the memory modules of all tiles of a multi-tile card (PVC) for each tile device.
        // Count only the modules of this tile.
        ze_device_properties_t dev_props = {};
        dev_props.stype                  = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        uint32_t sub_device_count        = 0;
        const bool is_leaf_device = zeDeviceGetProperties(ze_dev, &dev_props) == ZE_RESULT_SUCCESS &&
                                    zeDeviceGetSubDevices(ze_dev, &sub_device_count, nullptr) == ZE_RESULT_SUCCESS &&
                                    sub_device_count == 0;

        for (uint32_t i = 0; i < module_count; ++i) {
            if (is_leaf_device) {
                zes_mem_properties_t mem_props = {};
                mem_props.stype                = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
                if (zesMemoryGetProperties(modules[i], &mem_props) == ZE_RESULT_SUCCESS && mem_props.onSubdevice &&
                    mem_props.subdeviceId != dev_props.subdeviceId) {
                    continue;
                }
            }

            zes_mem_state_t state = {};
            state.stype           = ZES_STRUCTURE_TYPE_MEM_STATE;
            state.pNext           = nullptr;

            r = zesMemoryGetState(modules[i], &state);
            if (r != ZE_RESULT_SUCCESS) {
                continue;
            }

            free_bytes += state.free;
            total_bytes += state.size;
        }

        if (total_bytes == 0) {
            GGML_SYCL_DEBUG("Level Zero memory query returned zero total bytes.\n");
            return false;
        }
        return total_bytes >= free_bytes;

    } catch (const sycl::exception & e) {
        GGML_SYCL_DEBUG("Level Zero memory query failed: %s\n", e.what());
        return false;
    }
}
#endif

static bool get_memory_size_by_sycl_api(sycl::device dev, size_t & free_bytes, size_t & total_bytes) {
    GGML_SYCL_DEBUG("[SYCL] call %s: Querying free memory using SYCL API.\n", __func__);
    // Fix 1: a throwing global_mem_size query must not escape as an uncaught
    // sycl::exception (the old code called get_info outside any try block).
    try {
        total_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    } catch (const sycl::exception & e) {
        GGML_LOG_WARN("%s: sycl::info::device::global_mem_size failed (%s); keeping previous total\n",
                      __func__, e.what());
        return false;
    }
    if (total_bytes == 0) {
        GGML_LOG_WARN("%s: SYCL reported global_mem_size=0 on %s\n", __func__,
                      dev.get_info<sycl::info::device::name>().c_str());
        return false;
    }

#if (defined(__SYCL_COMPILER_VERSION) && __SYCL_COMPILER_VERSION >= 20221105)
    if (dev.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            GGML_SYCL_DEBUG("Querying free memory using SYCL aspect::ext_intel_free_memory.\n");
            free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
            if (free_bytes > total_bytes) {
                free_bytes = total_bytes;
            }
            return true;
        } catch (const sycl::exception & e) {
            // Fix 1: on the Linux `xe` KMD for Battlemage, the free-memory
            // aspect is advertised but the query can throw.  Degrade to a
            // warning + assumption-free fallback, never an abort.
            GGML_LOG_WARN("%s: ext_intel_free_memory query failed (%s); assuming free=total\n",
                          __func__, e.what());
            return false;
        }
    } else {
        GGML_SYCL_DEBUG(
            "Device does not support SYCL aspect::ext_intel_free_memory.\n");
    }
#else
    GGML_SYCL_DEBUG("SYCL Compiler version is older than 20221105.\n");
#endif
    return false;
}

bool get_memory_size(sycl::device dev, size_t & free_bytes, size_t & total_bytes, MemoryAPIType api_type) {
    // Fix 1: always initialise the outputs.  The old chain could leave
    // free_bytes at whatever the caller passed in when every query failed.
    free_bytes  = 0;
    total_bytes = 0;

    GGML_SYCL_DEBUG("[%s]GPU Name:          %s\n", __func__,
        dev.get_info<sycl::info::device::name>().c_str());
    GGML_SYCL_DEBUG("[%s]GPU Vendor:        %s\n", __func__,
        dev.get_info<sycl::info::device::vendor>().c_str());

    if (api_type == MEMORY_API_TYPE_LEVEL_ZERO) {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_SYCL_DEBUG("[%s] Querying free memory using Level Zero API.\n", __func__);
        if (query_free_memory_by_ze(dev, free_bytes, total_bytes)) {
            return true;
        }
        //fallback to SYCL API if Level Zero API fails
        GGML_SYCL_DEBUG("[%s] Falling back to SYCL API for memory query.\n", __func__);
#endif
    }

    //MEMORY_API_TYPE_SYCL
    if(get_memory_size_by_sycl_api(dev, free_bytes, total_bytes)){
        return true;
    }

    // Fix 1 (llama.cpp #28515): on Battlemage B65 (32 GB) under the Linux `xe`
    // KMD, Sysman may expose no memory modules and ext_intel_free_memory may be
    // unavailable.  global_mem_size is then the only sane number we have.  Use
    // it as the conservative free estimate and WARN, so the backend reports a
    // usable device instead of returning 0 / aborting in
    // ggml_backend_sycl_get_device_memory().
    if (total_bytes == 0) {
        try {
            total_bytes = dev.get_info<sycl::info::device::global_mem_size>();
        } catch (const sycl::exception &) {
            total_bytes = 0;
        }
    }
    if (total_bytes == 0) {
        GGML_LOG_WARN("%s: cannot determine device memory size (%s); reporting 0/0 without aborting\n",
                      __func__, mem_api_int2str((int) api_type));
        free_bytes = 0;
        return true;
    }
    GGML_LOG_WARN("%s: %s and ext_intel_free_memory unavailable; assuming free=total=%zu bytes\n",
                  __func__, mem_api_int2str((int) api_type), total_bytes);
    free_bytes = total_bytes;

    return true;
}
