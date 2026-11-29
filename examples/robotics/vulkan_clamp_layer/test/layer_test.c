// SPDX-License-Identifier: Apache-2.0
// Regression harness for the clamp layer (fake next layer, in process):
// 1. an old handle stays usable after 300 newer handles are created and destroyed;
// 2. every create reaches a destroy in the next layer;
// 3. ALPHAAPOLLO_VK_MAX_ALLOC accepts only decimal digits or 0x + hex digits;
// 4. (second layer build, calloc routed to test_calloc) a handle whose record cannot be
//    allocated fails cleanly with VK_ERROR_OUT_OF_HOST_MEMORY without leaking a downstream handle.
#define _POSIX_C_SOURCE 200809L
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Fault hook for the layer built with -Dcalloc=test_calloc (exported with -rdynamic).
int calloc_fails;
void *test_calloc(size_t count, size_t size) {
    return calloc_fails ? NULL : calloc(count, size);
}

struct obj { void *disp; };
static int instance_creates, instance_destroys, device_creates, device_destroys, props_calls;
static void VKAPI_CALL next_props2(VkPhysicalDevice d, VkPhysicalDeviceProperties2 *p) {
    (void)d;
    props_calls++;
    p->properties.limits.maxImageDimension2D = 32768;
    for (VkBaseOutStructure *s = p->pNext; s; s = s->pNext)
        if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES)
            ((VkPhysicalDeviceMaintenance3Properties *)s)->maxMemoryAllocationSize = UINT64_MAX;
}
static VkResult VKAPI_CALL next_create_instance(const VkInstanceCreateInfo *i,
                                                const VkAllocationCallbacks *a, VkInstance *o) {
    (void)i; (void)a;
    struct obj *x = malloc(sizeof *x);
    if (!x) return VK_ERROR_OUT_OF_HOST_MEMORY;
    x->disp = x;
    *o = (VkInstance)x;
    instance_creates++;
    return VK_SUCCESS;
}
static void VKAPI_CALL next_destroy_instance(VkInstance i, const VkAllocationCallbacks *a) {
    (void)a; instance_destroys++; free((void *)i);
}
static VkResult VKAPI_CALL next_create_device(VkPhysicalDevice p, const VkDeviceCreateInfo *i,
                                              const VkAllocationCallbacks *a, VkDevice *o) {
    (void)p; (void)i; (void)a;
    struct obj *x = malloc(sizeof *x);
    if (!x) return VK_ERROR_OUT_OF_HOST_MEMORY;
    x->disp = x;
    *o = (VkDevice)x;
    device_creates++;
    return VK_SUCCESS;
}
static void VKAPI_CALL next_destroy_device(VkDevice d, const VkAllocationCallbacks *a) {
    (void)a; device_destroys++; free((void *)d);
}
static void VKAPI_CALL next_queue_submit(void) {}
static PFN_vkVoidFunction VKAPI_CALL next_gipa(VkInstance i, const char *n) {
    (void)i;
    if (!strcmp(n, "vkCreateInstance")) return (PFN_vkVoidFunction)next_create_instance;
    if (!strcmp(n, "vkDestroyInstance")) return (PFN_vkVoidFunction)next_destroy_instance;
    if (!strcmp(n, "vkCreateDevice")) return (PFN_vkVoidFunction)next_create_device;
    if (!strcmp(n, "vkGetPhysicalDeviceProperties2")) return (PFN_vkVoidFunction)next_props2;
    if (!strcmp(n, "vkGetPhysicalDeviceProperties2KHR")) return (PFN_vkVoidFunction)next_props2;
    return NULL;
}
static PFN_vkVoidFunction VKAPI_CALL next_gdpa(VkDevice d, const char *n) {
    (void)d;
    if (!strcmp(n, "vkDestroyDevice")) return (PFN_vkVoidFunction)next_destroy_device;
    if (!strcmp(n, "vkQueueSubmit")) return (PFN_vkVoidFunction)next_queue_submit;
    return NULL;
}

static PFN_vkGetInstanceProcAddr gipa;
static PFN_vkGetDeviceProcAddr gdpa;
static int fails;
#define CHECK(c) do { if (!(c)) { printf("FAIL %d: %s\n", __LINE__, #c); fails++; } } while (0)

static uint64_t max_alloc(VkInstance instance, VkPhysicalDevice physical, uint32_t *dim);
static VkResult last_result;
static VkInstance create_instance(void) {
    VkLayerInstanceLink link = {
        .pNext = NULL,
        .pfnNextGetInstanceProcAddr = next_gipa,
        .pfnNextGetPhysicalDeviceProcAddr = NULL,
    };
    VkLayerInstanceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
        .pNext = NULL,
        .function = VK_LAYER_LINK_INFO,
        .u.pLayerInfo = &link,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = &info,
    };
    VkInstance instance = VK_NULL_HANDLE;
    last_result = ((PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance"))(&ici, NULL, &instance);
    return instance;
}
static VkDevice create_device(VkInstance instance, VkPhysicalDevice physical) {
    VkLayerDeviceLink link = {
        .pNext = NULL,
        .pfnNextGetInstanceProcAddr = next_gipa,
        .pfnNextGetDeviceProcAddr = next_gdpa,
    };
    VkLayerDeviceCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
        .pNext = NULL,
        .function = VK_LAYER_LINK_INFO,
        .u.pLayerInfo = &link,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &info,
    };
    VkDevice device = VK_NULL_HANDLE;
    last_result =
        ((PFN_vkCreateDevice)gipa(instance, "vkCreateDevice"))(physical, &dci, NULL, &device);
    return device;
}
static void open_layer(const char *path) {
    void *layer = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!layer) { printf("dlopen: %s\n", dlerror()); exit(2); }
    VkNegotiateLayerInterface ni = {
        .sType = LAYER_NEGOTIATE_INTERFACE_STRUCT,
        .pNext = NULL,
        .loaderLayerInterfaceVersion = 2,
    };
    PFN_vkNegotiateLoaderLayerInterfaceVersion negotiate = NULL;
    *(void **)&negotiate = dlsym(layer, "vkNegotiateLoaderLayerInterfaceVersion");
    if (!negotiate) { printf("dlsym: %s\n", dlerror()); exit(2); }
    negotiate(&ni);
    gipa = ni.pfnGetInstanceProcAddr;
    gdpa = ni.pfnGetDeviceProcAddr;
}
static void destroy_both(VkInstance instance, VkDevice device) {
    if (device) ((PFN_vkDestroyDevice)gdpa(device, "vkDestroyDevice"))(device, NULL);
    ((PFN_vkDestroyInstance)gipa(instance, "vkDestroyInstance"))(instance, NULL);
}

// 4: allocation failure on first instance, first device, and 17th instance fails cleanly.
static void out_of_memory(void) {
    instance_creates = instance_destroys = device_creates = device_destroys = 0;
    calloc_fails = 1;
    VkInstance refused = create_instance();
    calloc_fails = 0;
    CHECK(last_result == VK_ERROR_OUT_OF_HOST_MEMORY && refused == VK_NULL_HANDLE);
    CHECK(instance_creates == 0 && instance_destroys == 0);

    VkInstance first = create_instance();
    CHECK(last_result == VK_SUCCESS && first != VK_NULL_HANDLE);
    struct obj physical = {*(void **)first};
    calloc_fails = 1;
    VkDevice refused_device = create_device(first, (VkPhysicalDevice)&physical);
    calloc_fails = 0;
    CHECK(last_result == VK_ERROR_OUT_OF_HOST_MEMORY && refused_device == VK_NULL_HANDLE);
    CHECK(device_creates == 0 && device_destroys == 0);

    VkInstance kept[15];
    for (int i = 0; i < 15; i++) kept[i] = create_instance();
    calloc_fails = 1;
    VkInstance seventeenth = create_instance();
    calloc_fails = 0;
    CHECK(last_result == VK_ERROR_OUT_OF_HOST_MEMORY && seventeenth == VK_NULL_HANDLE);
    for (int i = 0; i < 15; i++) destroy_both(kept[i], VK_NULL_HANDLE);
    uint32_t dim = 0;
    CHECK(max_alloc(first, (VkPhysicalDevice)&physical, &dim) == 0xffe00000ull && dim == 32768);
    destroy_both(first, VK_NULL_HANDLE);
    CHECK(instance_creates == instance_destroys && device_creates == device_destroys);
    printf("out of memory: instances %d/%d, devices %d/%d\n", instance_creates,
           instance_destroys, device_creates, device_destroys);
}
static uint64_t max_alloc(VkInstance instance, VkPhysicalDevice physical, uint32_t *dim) {
    VkPhysicalDeviceMaintenance3Properties m3 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 p = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &m3,
    };
    ((PFN_vkGetPhysicalDeviceProperties2)gipa(instance, "vkGetPhysicalDeviceProperties2"))(
        physical, &p);
    if (dim) *dim = p.properties.limits.maxImageDimension2D;
    return m3.maxMemoryAllocationSize;
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    open_layer(argv[1]);

    // 1-2: oldest instance and device outlive 300 newer ones.
    VkInstance oldest = create_instance();
    struct obj physical = {*(void **)oldest};  // a physical device of the oldest instance
    VkDevice oldest_device = create_device(oldest, (VkPhysicalDevice)&physical);
    VkInstance newer[300];
    VkDevice newer_devices[300];
    for (int i = 0; i < 300; i++) {
        newer[i] = create_instance();
        struct obj newer_physical = {*(void **)newer[i]};
        newer_devices[i] = create_device(newer[i], (VkPhysicalDevice)&newer_physical);
    }
    for (int i = 0; i < 300; i++) {
        ((PFN_vkDestroyDevice)gdpa(newer_devices[i], "vkDestroyDevice"))(newer_devices[i], NULL);
        ((PFN_vkDestroyInstance)gipa(newer[i], "vkDestroyInstance"))(newer[i], NULL);
    }
    int before = props_calls;
    uint32_t dim = 0;
    CHECK(max_alloc(oldest, (VkPhysicalDevice)&physical, &dim) == 0xffe00000ull);
    CHECK(props_calls == before + 1 && dim == 32768);  // the driver answered, not zeros
    CHECK(gdpa(oldest_device, "vkQueueSubmit") == (PFN_vkVoidFunction)next_queue_submit);

    // 3: the limit's format.
    struct { const char *value; uint64_t expected; } cases[] = {
        {"0x80000000", 0x80000000ull}, {"2147483648", 2147483648ull}, {"010", 10},
        {"-1", 0xffe00000ull}, {"+5", 0xffe00000ull}, {" 5", 0xffe00000ull},
        {"4G", 0xffe00000ull}, {"0x", 0xffe00000ull}, {"0", 0xffe00000ull},
        {"0x1g", 0xffe00000ull}, {"99999999999999999999999", 0xffe00000ull},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        setenv("ALPHAAPOLLO_VK_MAX_ALLOC", cases[i].value, 1);
        uint64_t got = max_alloc(oldest, (VkPhysicalDevice)&physical, NULL);
        if (got != cases[i].expected) {
            printf("FAIL limit %s -> 0x%llx\n", cases[i].value, (unsigned long long)got);
            fails++;
        }
    }
    unsetenv("ALPHAAPOLLO_VK_MAX_ALLOC");

    ((PFN_vkDestroyDevice)gdpa(oldest_device, "vkDestroyDevice"))(oldest_device, NULL);
    ((PFN_vkDestroyInstance)gipa(oldest, "vkDestroyInstance"))(oldest, NULL);
    CHECK(instance_creates == 301 && instance_destroys == 301);
    CHECK(device_creates == 301 && device_destroys == 301);
    printf("handles: instances %d/%d, devices %d/%d\n", instance_creates, instance_destroys,
           device_creates, device_destroys);
    if (argc > 2) {
        open_layer(argv[2]);
        out_of_memory();
    }
    printf("%s: %d failures\n", fails ? "FAIL" : "OK", fails);
    return fails != 0;
}
