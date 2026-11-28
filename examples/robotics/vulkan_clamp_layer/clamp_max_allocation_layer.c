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
// to ALPHAAPOLLO_VK_MAX_ALLOC bytes (default 0xffe00000) when the driver reports more.
// Extensions, features, memory heaps and device creation pass through unchanged.
//
// The loader enables it only for processes with ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1 (see the
// manifest). Build: gcc -O2 -shared -fPIC -o libVkLayer_alphaapollo_clamp_max_allocation.so \
//   clamp_max_allocation_layer.c -lpthread
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))
#define MAX_HANDLES 256
#define DEFAULT_LIMIT 0xffe00000ull

typedef struct {
    void *key;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetPhysicalDeviceProperties2 properties2;
    PFN_vkGetPhysicalDeviceProperties2 properties2_khr;
} InstanceRecord;

typedef struct {
    void *key;
    PFN_vkGetDeviceProcAddr gdpa;
} DeviceRecord;

static InstanceRecord instances[MAX_HANDLES];
static int instance_count;
static DeviceRecord devices[MAX_HANDLES];
static int device_count;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void *dispatch_key(const void *handle) { return *(void *const *)handle; }

static InstanceRecord *find_instance(const void *handle) {
    void *key = dispatch_key(handle);
    InstanceRecord *found = NULL;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < instance_count; i++)
        if (instances[i].key == key) found = &instances[i];
    // A physical device need not share its instance's dispatch key: use the newest instance.
    if (!found && instance_count > 0) found = &instances[instance_count - 1];
    pthread_mutex_unlock(&lock);
    return found;
}

static DeviceRecord *find_device(const void *handle) {
    void *key = dispatch_key(handle);
    DeviceRecord *found = NULL;
    pthread_mutex_lock(&lock);
    for (int i = 0; i < device_count; i++)
        if (devices[i].key == key) found = &devices[i];
    pthread_mutex_unlock(&lock);
    return found;
}

static VkDeviceSize limit(void) {
    const char *value = getenv("ALPHAAPOLLO_VK_MAX_ALLOC");
    if (!value || !*value) return DEFAULT_LIMIT;
    VkDeviceSize parsed = strtoull(value, NULL, 0);
    return parsed ? parsed : DEFAULT_LIMIT;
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
    find_instance(device)->properties2(device, properties);
    clamp(properties->pNext);
}

static VKAPI_ATTR void VKAPI_CALL GetPhysicalDeviceProperties2KHR(
    VkPhysicalDevice device, VkPhysicalDeviceProperties2 *properties) {
    InstanceRecord *record = find_instance(device);
    (record->properties2_khr ? record->properties2_khr : record->properties2)(device, properties);
    clamp(properties->pNext);
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(
    const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator, VkInstance *out) {
    VkLayerInstanceCreateInfo *link = (VkLayerInstanceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerInstanceCreateInfo *)link->pNext;
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    PFN_vkCreateInstance next = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkResult result = next(info, allocator, out);
    if (result != VK_SUCCESS) return result;
    pthread_mutex_lock(&lock);
    if (instance_count < MAX_HANDLES) {
        InstanceRecord *record = &instances[instance_count++];
        record->key = dispatch_key(*out);
        record->instance = *out;
        record->gipa = gipa;
        record->properties2 =
            (PFN_vkGetPhysicalDeviceProperties2)gipa(*out, "vkGetPhysicalDeviceProperties2");
        record->properties2_khr =
            (PFN_vkGetPhysicalDeviceProperties2)gipa(*out, "vkGetPhysicalDeviceProperties2KHR");
    }
    pthread_mutex_unlock(&lock);
    return result;
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice physical,
                                                   const VkDeviceCreateInfo *info,
                                                   const VkAllocationCallbacks *allocator,
                                                   VkDevice *out) {
    // Device creation is passed through unchanged; the layer only records the next
    // vkGetDeviceProcAddr so that device functions resolve past it.
    VkLayerDeviceCreateInfo *link = (VkLayerDeviceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerDeviceCreateInfo *)link->pNext;
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    InstanceRecord *record = find_instance(physical);
    PFN_vkCreateDevice next =
        (PFN_vkCreateDevice)gipa(record ? record->instance : VK_NULL_HANDLE, "vkCreateDevice");
    VkResult result = next(physical, info, allocator, out);
    if (result != VK_SUCCESS) return result;
    pthread_mutex_lock(&lock);
    if (device_count < MAX_HANDLES) {
        devices[device_count].key = dispatch_key(*out);
        devices[device_count].gdpa = gdpa;
        device_count++;
    }
    pthread_mutex_unlock(&lock);
    return result;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance, const char *);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice, const char *);

static PFN_vkVoidFunction intercept(const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)GetInstanceProcAddr;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)GetDeviceProcAddr;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)CreateInstance;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)CreateDevice;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2"))
        return (PFN_vkVoidFunction)GetPhysicalDeviceProperties2;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2KHR"))
        return (PFN_vkVoidFunction)GetPhysicalDeviceProperties2KHR;
    return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance,
                                                                    const char *name) {
    PFN_vkVoidFunction own = intercept(name);
    if (own) return own;
    if (!instance) return NULL;
    InstanceRecord *record = find_instance(instance);
    return record ? record->gipa(instance, name) : NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device,
                                                                  const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)GetDeviceProcAddr;
    DeviceRecord *record = find_device(device);
    return record ? record->gdpa(device, name) : NULL;
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *version) {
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
