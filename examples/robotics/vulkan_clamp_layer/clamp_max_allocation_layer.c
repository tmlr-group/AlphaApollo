// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TMLR Group
//
// VK_LAYER_ALPHAAPOLLO_clamp_max_allocation: a Vulkan layer that changes one reported limit.
//
// Isaac Sim 5.1 (Kit 107.3) derives a renderer memory-pool budget from
// maxMemoryAllocationSize. Some drivers report UINT64_MAX there; the budget then wraps to 0
// and Kit crashes in librtx.scenedb right after "app ready". This layer lowers
// maxMemoryAllocationSize in VkPhysicalDeviceMaintenance3Properties and
// VkPhysicalDeviceVulkan11Properties, as returned by vkGetPhysicalDeviceProperties2[KHR],
// to ALPHAAPOLLO_VK_MAX_ALLOC bytes (default 0xffe00000) when the driver reports more. The value
// is a positive byte count written only with decimal digits, or 0x followed by hexadecimal
// digits; anything else (a sign, spaces, a suffix such as "4G", zero or overflow) keeps the
// default. Extensions, features, memory heaps and device creation pass through unchanged.
//
// The loader enables it only for processes with ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1 (see the
// manifest). Build (install.sh does this):
//   gcc -O2 -shared -fPIC -o libVkLayer_alphaapollo_clamp_max_allocation.so clamp_max_allocation_layer.c -lpthread
//
// Thread safety: each live instance/device owns its dispatch record until vkDestroy*; the lists
// are only read or updated under one mutex, lookups return copies, and destroy unlinks before
// invoking downstream callbacks so concurrent or reentrant destruction cannot race.
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))
#define DEFAULT_LIMIT 0xffe00000ull

typedef struct InstanceRecord {
    void *key;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetPhysicalDeviceProperties2 properties2;
    PFN_vkGetPhysicalDeviceProperties2 properties2_khr;
    struct InstanceRecord *next;
} InstanceRecord;

typedef struct DeviceRecord {
    void *key;
    PFN_vkGetDeviceProcAddr gdpa;
    struct DeviceRecord *next;
} DeviceRecord;

static InstanceRecord *instances;
static DeviceRecord *devices;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

// The loader shares one dispatch key within each instance/device object family.
static void *dispatch_key(const void *handle) {
    return handle ? *(void *const *)handle : NULL;
}

static int find_instance(const void *handle, InstanceRecord *out) {
    void *key = dispatch_key(handle);
    int found = 0;
    if (!key) return 0;
    pthread_mutex_lock(&lock);
    for (InstanceRecord *record = instances; record; record = record->next)
        if (record->key == key) { *out = *record; found = 1; break; }
    pthread_mutex_unlock(&lock);
    return found;
}

static int find_device(const void *handle, DeviceRecord *out) {
    void *key = dispatch_key(handle);
    int found = 0;
    if (!key) return 0;
    pthread_mutex_lock(&lock);
    for (DeviceRecord *record = devices; record; record = record->next)
        if (record->key == key) { *out = *record; found = 1; break; }
    pthread_mutex_unlock(&lock);
    return found;
}

static VkDeviceSize limit(void) {
    const char *value = getenv("ALPHAAPOLLO_VK_MAX_ALLOC");
    if (!value || !*value) return DEFAULT_LIMIT;
    int base = 10;
    const char *digits = value;
    if (value[0] == '0' && (value[1] == 'x' || value[1] == 'X')) {
        base = 16;
        digits = value + 2;
    }
    // Only digits of the chosen base: no sign, spaces or suffix ("-1", " 5", "+5", "4G"), and
    // "010" is ten, not octal eight.
    if (!*digits) return DEFAULT_LIMIT;
    for (const char *c = digits; *c; c++) {
        if (base == 10 ? (*c < '0' || *c > '9')
                       : !((*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'f') ||
                           (*c >= 'A' && *c <= 'F')))
            return DEFAULT_LIMIT;
    }
    int saved_errno = errno;
    errno = 0;
    unsigned long long parsed = strtoull(digits, NULL, base);
    int failed = errno != 0 || parsed == 0;
    errno = saved_errno;
    return failed ? DEFAULT_LIMIT : (VkDeviceSize)parsed;
}

static void clamp(void *next) {
    VkDeviceSize bound = limit();
    for (VkBaseOutStructure *s = next; s; s = s->pNext) {
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES) {
            VkPhysicalDeviceMaintenance3Properties *p = (void *)s;
            if (p->maxMemoryAllocationSize > bound) p->maxMemoryAllocationSize = bound;
        } else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES) {
            VkPhysicalDeviceVulkan11Properties *p = (void *)s;
            if (p->maxMemoryAllocationSize > bound) p->maxMemoryAllocationSize = bound;
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties2(
    VkPhysicalDevice device, VkPhysicalDeviceProperties2 *properties) {
    InstanceRecord record;
    if (!properties || !find_instance(device, &record) || !record.properties2) return;
    record.properties2(device, properties);
    clamp(properties->pNext);
}

static VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice device, VkPhysicalDeviceProperties2 *properties) {
    InstanceRecord record;
    if (!properties || !find_instance(device, &record)) return;
    PFN_vkGetPhysicalDeviceProperties2 next =
        record.properties2_khr ? record.properties2_khr : record.properties2;
    if (!next) return;
    next(device, properties);
    clamp(properties->pNext);
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(
    const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator, VkInstance *out) {
    if (!info || !out) return VK_ERROR_INITIALIZATION_FAILED;
    VkLayerInstanceCreateInfo *link = (VkLayerInstanceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerInstanceCreateInfo *)link->pNext;
    if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    if (!gipa) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkCreateInstance next = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!next) return VK_ERROR_INITIALIZATION_FAILED;
    InstanceRecord *record = calloc(1, sizeof(*record));
    if (!record) { *out = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    VkResult result = next(info, allocator, out);
    if (result != VK_SUCCESS) { free(record); return result; }
    record->key = dispatch_key(*out);
    record->instance = *out;
    record->gipa = gipa;
    record->properties2 =
        (PFN_vkGetPhysicalDeviceProperties2)gipa(*out, "vkGetPhysicalDeviceProperties2");
    record->properties2_khr =
        (PFN_vkGetPhysicalDeviceProperties2)gipa(*out, "vkGetPhysicalDeviceProperties2KHR");
    pthread_mutex_lock(&lock);
    record->next = instances;
    instances = record;
    pthread_mutex_unlock(&lock);
    return result;
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice physical,
                                                   const VkDeviceCreateInfo *info,
                                                   const VkAllocationCallbacks *allocator,
                                                   VkDevice *out) {
    // Device creation is passed through unchanged; the layer only records the next
    // vkGetDeviceProcAddr so that device functions resolve past it.
    if (!info || !out) return VK_ERROR_INITIALIZATION_FAILED;
    VkLayerDeviceCreateInfo *link = (VkLayerDeviceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerDeviceCreateInfo *)link->pNext;
    if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    InstanceRecord instance;
    if (!gipa || !gdpa || !find_instance(physical, &instance))
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkCreateDevice next =
        (PFN_vkCreateDevice)gipa(instance.instance, "vkCreateDevice");
    if (!next) return VK_ERROR_INITIALIZATION_FAILED;
    DeviceRecord *record = calloc(1, sizeof(*record));
    if (!record) { *out = VK_NULL_HANDLE; return VK_ERROR_OUT_OF_HOST_MEMORY; }
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    VkResult result = next(physical, info, allocator, out);
    if (result != VK_SUCCESS) { free(record); return result; }
    record->key = dispatch_key(*out);
    record->gdpa = gdpa;
    pthread_mutex_lock(&lock);
    record->next = devices;
    devices = record;
    pthread_mutex_unlock(&lock);
    return result;
}

static VKAPI_ATTR void VKAPI_CALL DestroyInstance(
    VkInstance instance, const VkAllocationCallbacks *allocator) {
    // Unlink before calling down: destruction can reenter and reuse the key.
    void *key = dispatch_key(instance);
    if (!key) return;
    InstanceRecord *removed = NULL;
    pthread_mutex_lock(&lock);
    for (InstanceRecord **entry = &instances; *entry; entry = &(*entry)->next) {
        if ((*entry)->key == key) {
            removed = *entry;
            *entry = removed->next;
            break;
        }
    }
    pthread_mutex_unlock(&lock);
    if (!removed) return;
    PFN_vkDestroyInstance next =
        (PFN_vkDestroyInstance)removed->gipa(instance, "vkDestroyInstance");
    if (next) next(instance, allocator);
    free(removed);
}

static VKAPI_ATTR void VKAPI_CALL DestroyDevice(
    VkDevice device, const VkAllocationCallbacks *allocator) {
    // Never hold our lock across downstream callbacks.
    void *key = dispatch_key(device);
    if (!key) return;
    DeviceRecord *removed = NULL;
    pthread_mutex_lock(&lock);
    for (DeviceRecord **entry = &devices; *entry; entry = &(*entry)->next) {
        if ((*entry)->key == key) {
            removed = *entry;
            *entry = removed->next;
            break;
        }
    }
    pthread_mutex_unlock(&lock);
    if (!removed) return;
    PFN_vkDestroyDevice next =
        (PFN_vkDestroyDevice)removed->gdpa(device, "vkDestroyDevice");
    if (next) next(device, allocator);
    free(removed);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance, const char *);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice, const char *);

static PFN_vkVoidFunction intercept(const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)GetInstanceProcAddr;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)GetDeviceProcAddr;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)CreateInstance;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)CreateDevice;
    if (!strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)DestroyInstance;
    if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)DestroyDevice;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2"))
        return (PFN_vkVoidFunction)GetPhysicalDeviceProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2KHR"))
        return (PFN_vkVoidFunction)GetPhysicalDeviceProperties2KHR;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance,
                                                                    const char *name) {
    if (!name) return NULL;
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)GetInstanceProcAddr;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)CreateInstance;
    InstanceRecord record;
    if (!find_instance(instance, &record)) return NULL;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2") && !record.properties2) return NULL;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2KHR") &&
        !record.properties2_khr && !record.properties2) return NULL;
    PFN_vkVoidFunction own = intercept(name);
    if (own) return own;
    return record.gipa(instance, name);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device,
                                                                  const char *name) {
    DeviceRecord record;
    if (!name || !find_device(device, &record)) return NULL;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)GetDeviceProcAddr;
    if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)DestroyDevice;
    return record.gdpa(device, name);
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *version) {
    if (!version) return VK_ERROR_INITIALIZATION_FAILED;
    if (version->loaderLayerInterfaceVersion > 2) version->loaderLayerInterfaceVersion = 2;
    version->pfnGetInstanceProcAddr = GetInstanceProcAddr;
    version->pfnGetDeviceProcAddr = GetDeviceProcAddr;
    version->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                      const char *name) {
    return GetInstanceProcAddr(instance, name);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device,
                                                                    const char *name) {
    return GetDeviceProcAddr(device, name);
}
