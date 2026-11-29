/* CPU-only loader-chain regression; it never loads a Vulkan driver. */
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

static atomic_int fail_allocation, allocations;
void *tracked_calloc(size_t count, size_t size) {
    if (atomic_exchange(&fail_allocation, 0)) return NULL;
    void *p = calloc(count, size);
    if (p) atomic_fetch_add(&allocations, 1);
    return p;
}
void tracked_free(void *p) {
    if (p) atomic_fetch_sub(&allocations, 1);
    free(p);
}
#define calloc tracked_calloc
#define free tracked_free
#include ALPHAAPOLLO_LAYER_SOURCE
#undef calloc
#undef free

typedef struct { void *dispatch; int key, owner; } Fake;
static Fake fake_instances[1024], fake_devices[4096];
static atomic_int instance_creates, device_creates, instance_destroys, device_destroys;
static atomic_int bad_routes, property_calls, fail_instance, fail_device;
static int reenter_instance, reenter_device;
static void *replacement_key;
static VkInstance replacement_instance, replacement_parent;
static VkDevice replacement_device;
static VkResult make_instance(int owner, VkInstance *out);
static VkResult make_device(VkInstance instance, Fake *physical, VkDevice *out);
static Fake physical_for(VkInstance instance);
static void VKAPI_CALL ordinary_command(void) {}
static void VKAPI_CALL fake_destroy_instance(VkInstance h, const VkAllocationCallbacks *a) {
    (void)a;
    if (reenter_instance) {
        reenter_instance = 0;
        assert(vkGetInstanceProcAddr(h, "vkCreateDevice") == NULL);
        replacement_key = ((Fake *)h)->dispatch;
        ((Fake *)h)->dispatch = NULL;
        assert(make_instance(2, &replacement_instance) == VK_SUCCESS);
        replacement_key = NULL;
    }
    ((Fake *)h)->dispatch = NULL; atomic_fetch_add(&instance_destroys, 1);
}
static void VKAPI_CALL fake_destroy_device(VkDevice h, const VkAllocationCallbacks *a) {
    (void)a;
    if (reenter_device) {
        reenter_device = 0;
        assert(vkGetDeviceProcAddr(h, "vkGetDeviceQueue") == NULL);
        replacement_key = ((Fake *)h)->dispatch;
        ((Fake *)h)->dispatch = NULL;
        Fake physical = physical_for(replacement_parent);
        assert(make_device(replacement_parent, &physical, &replacement_device) == VK_SUCCESS);
        replacement_key = NULL;
    }
    ((Fake *)h)->dispatch = NULL; atomic_fetch_add(&device_destroys, 1);
}
static VkResult fake_create_instance(int owner, VkInstance *out) {
    if (atomic_exchange(&fail_instance, 0)) return VK_ERROR_INITIALIZATION_FAILED;
    int index = atomic_fetch_add(&instance_creates, 1);
    assert(index < 1024);
    Fake *h = &fake_instances[index];
    h->dispatch = replacement_key ? replacement_key : &h->key;
    h->owner = owner; *out = (VkInstance)h;
    return VK_SUCCESS;
}
static VkResult fake_create_device(int owner, VkPhysicalDevice physical, VkDevice *out) {
    if (((Fake *)physical)->owner != owner) {
        atomic_fetch_add(&bad_routes, 1); return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (atomic_exchange(&fail_device, 0)) return VK_ERROR_INITIALIZATION_FAILED;
    int index = atomic_fetch_add(&device_creates, 1);
    assert(index < 4096);
    Fake *h = &fake_devices[index];
    h->dispatch = replacement_key ? replacement_key : &h->key;
    h->owner = owner; *out = (VkDevice)h;
    return VK_SUCCESS;
}
#define PROVIDER(N) \
static VkResult VKAPI_CALL ci##N(const VkInstanceCreateInfo *i, const VkAllocationCallbacks *a, VkInstance *o) { \
    (void)i; (void)a; return fake_create_instance(N, o); } \
static VkResult VKAPI_CALL cd##N(VkPhysicalDevice p, const VkDeviceCreateInfo *i, const VkAllocationCallbacks *a, VkDevice *o) { \
    (void)i; (void)a; return fake_create_device(N, p, o); } \
static void VKAPI_CALL prop##N(VkPhysicalDevice p, VkPhysicalDeviceProperties2 *o) { \
    (void)o; if (((Fake *)p)->owner != N) atomic_fetch_add(&bad_routes, 1); atomic_fetch_add(&property_calls, 1); } \
static PFN_vkVoidFunction VKAPI_CALL gdpa##N(VkDevice d, const char *name) { \
    assert(((Fake *)d)->owner == N); \
    return !strcmp(name, "vkDestroyDevice") ? (PFN_vkVoidFunction)fake_destroy_device : ordinary_command; } \
static PFN_vkVoidFunction VKAPI_CALL gipa##N(VkInstance i, const char *name) { \
    if (i) assert(((Fake *)i)->owner == N); \
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)ci##N; \
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)cd##N; \
    if (!strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)fake_destroy_instance; \
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2") || !strcmp(name, "vkGetPhysicalDeviceProperties2KHR")) return (PFN_vkVoidFunction)prop##N; \
    return ordinary_command; }
PROVIDER(1)
PROVIDER(2)

static VkResult make_instance(int owner, VkInstance *out) {
    VkLayerInstanceLink link = {.pfnNextGetInstanceProcAddr = owner == 1 ? gipa1 : gipa2};
    VkLayerInstanceCreateInfo loader = {.sType = VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO,
        .function = VK_LAYER_LINK_INFO, .u.pLayerInfo = &link};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pNext = &loader};
    return ((PFN_vkCreateInstance)vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"))(&info, NULL, out);
}
static Fake physical_for(VkInstance instance) {
    Fake *parent = (Fake *)instance;
    return (Fake){.dispatch = parent->dispatch, .owner = parent->owner};
}
static VkResult make_device(VkInstance instance, Fake *physical, VkDevice *out) {
    int owner = ((Fake *)instance)->owner;
    VkLayerDeviceLink link = {.pfnNextGetInstanceProcAddr = owner == 1 ? gipa1 : gipa2,
        .pfnNextGetDeviceProcAddr = owner == 1 ? gdpa1 : gdpa2};
    VkLayerDeviceCreateInfo loader = {.sType = VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO,
        .function = VK_LAYER_LINK_INFO, .u.pLayerInfo = &link};
    VkDeviceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &loader};
    return ((PFN_vkCreateDevice)vkGetInstanceProcAddr(instance, "vkCreateDevice"))((VkPhysicalDevice)physical, &info, NULL, out);
}
static void release_device(VkDevice device) {
    assert(vkGetDeviceProcAddr(device, "vkGetDeviceQueue") == ordinary_command);
    PFN_vkDestroyDevice destroy = (PFN_vkDestroyDevice)vkGetDeviceProcAddr(device, "vkDestroyDevice");
    assert(destroy); destroy(device, NULL);
}
static void release_instance(VkInstance instance) {
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(instance, "vkDestroyInstance");
    assert(destroy); destroy(instance, NULL);
}
static void lifecycle(void) {
    for (int i = 0; i < 300; ++i) {
        VkInstance instance; assert(make_instance(1, &instance) == VK_SUCCESS);
        Fake physical = physical_for(instance); VkDevice device;
        assert(make_device(instance, &physical, &device) == VK_SUCCESS);
        release_device(device); release_instance(instance);
    }
    assert(instance_creates == 300 && instance_destroys == 300);
    assert(device_creates == 300 && device_destroys == 300 && allocations == 0);
}
static void capacity(void) {
    VkInstance instance; assert(make_instance(1, &instance) == VK_SUCCESS);
    Fake physical = physical_for(instance); VkDevice live[300];
    for (int i = 0; i < 300; ++i) assert(make_device(instance, &physical, &live[i]) == VK_SUCCESS);
    for (int i = 0; i < 300; ++i) release_device(live[i]);
    release_instance(instance); assert(allocations == 0);
}
static void allocation_failure(void) {
    VkInstance instance = VK_NULL_HANDLE;
    fail_allocation = 1;
    assert(make_instance(1, &instance) == VK_ERROR_OUT_OF_HOST_MEMORY);
    assert(instance == VK_NULL_HANDLE && instance_creates == 0 && allocations == 0);
    assert(make_instance(1, &instance) == VK_SUCCESS);
    Fake physical = physical_for(instance); VkDevice device = VK_NULL_HANDLE;
    fail_allocation = 1;
    assert(make_device(instance, &physical, &device) == VK_ERROR_OUT_OF_HOST_MEMORY);
    assert(device == VK_NULL_HANDLE && device_creates == 0 && allocations == 1);
    fail_device = 1;
    assert(make_device(instance, &physical, &device) == VK_ERROR_INITIALIZATION_FAILED);
    assert(device_creates == 0 && allocations == 1);
    release_instance(instance); assert(allocations == 0);
    fail_instance = 1;
    assert(make_instance(1, &instance) == VK_ERROR_INITIALIZATION_FAILED);
    assert(allocations == 0);
}
static void routing(void) {
    VkInstance one, two; assert(make_instance(1, &one) == VK_SUCCESS);
    assert(make_instance(2, &two) == VK_SUCCESS);
    Fake p1 = physical_for(one), p2 = physical_for(two); VkDevice d1, d2;
    assert(make_device(one, &p1, &d1) == VK_SUCCESS);
    assert(make_device(two, &p2, &d2) == VK_SUCCESS);
    Fake unknown = {.owner = 1}; unknown.dispatch = &unknown.key;
    int before = device_creates;
    VkDevice unregistered = VK_NULL_HANDLE;
    assert(make_device(one, &unknown, &unregistered) == VK_ERROR_INITIALIZATION_FAILED);
    assert(device_creates == before && bad_routes == 0);
    assert(vkGetInstanceProcAddr((VkInstance)&unknown, "vkCreateDevice") == NULL);
    assert(vkGetInstanceProcAddr((VkInstance)&unknown, "vkDestroyInstance") == NULL);
    assert(vkGetDeviceProcAddr((VkDevice)&unknown, "vkGetDeviceQueue") == NULL);
    VkPhysicalDeviceProperties2 properties = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    ((PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(one, "vkGetPhysicalDeviceProperties2"))((VkPhysicalDevice)&unknown, &properties);
    assert(property_calls == 0 && bad_routes == 0);
    release_device(d1); release_device(d2); release_instance(one); release_instance(two);
    assert(allocations == 0);
}
static void clamp_limits(void) {
    VkInstance instance; assert(make_instance(1, &instance) == VK_SUCCESS);
    Fake physical = physical_for(instance);
    VkPhysicalDeviceVulkan11Properties v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, .subgroupSize = 13, .maxMemoryAllocationSize = UINT64_MAX};
    VkPhysicalDeviceMaintenance3Properties m3 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES, .pNext = &v11, .maxPerSetDescriptors = 77, .maxMemoryAllocationSize = UINT64_MAX};
    VkPhysicalDeviceProperties2 properties = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &m3};
    VkPhysicalDeviceVulkan11Properties expected11 = v11; expected11.maxMemoryAllocationSize = DEFAULT_LIMIT;
    VkPhysicalDeviceMaintenance3Properties expected3 = m3; expected3.maxMemoryAllocationSize = DEFAULT_LIMIT;
    unsetenv("ALPHAAPOLLO_VK_MAX_ALLOC");
    ((PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"))((VkPhysicalDevice)&physical, &properties);
    assert(!memcmp(&v11, &expected11, sizeof(v11)) && !memcmp(&m3, &expected3, sizeof(m3)));
    setenv("ALPHAAPOLLO_VK_MAX_ALLOC", "0x1000", 1); m3.maxMemoryAllocationSize = 32; v11.maxMemoryAllocationSize = 99999;
    ((PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2KHR"))((VkPhysicalDevice)&physical, &properties);
    assert(m3.maxMemoryAllocationSize == 32 && v11.maxMemoryAllocationSize == 4096);
    struct { const char *value; uint64_t expected; } format_cases[] = {
        {"0x80000000", 0x80000000ull}, {"2147483648", 2147483648ull}, {"010", 10},
        {"-1", DEFAULT_LIMIT}, {"+5", DEFAULT_LIMIT}, {" 5", DEFAULT_LIMIT},
        {"4G", DEFAULT_LIMIT}, {"0x", DEFAULT_LIMIT}, {"0", DEFAULT_LIMIT},
        {"0x1g", DEFAULT_LIMIT}, {"99999999999999999999999", DEFAULT_LIMIT},
    };
    PFN_vkGetPhysicalDeviceProperties2 get_props2 =
        (PFN_vkGetPhysicalDeviceProperties2)vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2");
    for (size_t i = 0; i < sizeof(format_cases) / sizeof(format_cases[0]); ++i) {
        setenv("ALPHAAPOLLO_VK_MAX_ALLOC", format_cases[i].value, 1);
        m3.maxMemoryAllocationSize = UINT64_MAX;
        v11.maxMemoryAllocationSize = UINT64_MAX;
        get_props2((VkPhysicalDevice)&physical, &properties);
        assert(m3.maxMemoryAllocationSize == format_cases[i].expected);
        assert(v11.maxMemoryAllocationSize == format_cases[i].expected);
    }
    unsetenv("ALPHAAPOLLO_VK_MAX_ALLOC");
    assert(property_calls == 2 + (int)(sizeof(format_cases) / sizeof(format_cases[0])));
    release_instance(instance); assert(allocations == 0);
}
static void *thread_devices(void *arg) {
    VkInstance instance = arg; Fake physical = physical_for(instance);
    for (int i = 0; i < 75; ++i) { VkDevice d; assert(make_device(instance, &physical, &d) == VK_SUCCESS); release_device(d); }
    return NULL;
}
static void parallel(void) {
    VkInstance instance; assert(make_instance(1, &instance) == VK_SUCCESS);
    pthread_t threads[4];
    for (int i = 0; i < 4; ++i) assert(pthread_create(&threads[i], NULL, thread_devices, instance) == 0);
    for (int i = 0; i < 4; ++i) assert(pthread_join(threads[i], NULL) == 0);
    release_instance(instance);
    assert(device_creates == 300 && device_destroys == 300 && allocations == 0);
}
static void reentrant_destroy(void) {
    VkInstance original;
    assert(make_instance(1, &original) == VK_SUCCESS);
    void *original_key = ((Fake *)original)->dispatch;
    reenter_instance = 1;
    release_instance(original);
    assert(((Fake *)replacement_instance)->dispatch == original_key);
    assert(vkGetInstanceProcAddr(replacement_instance, "vkEnumeratePhysicalDevices") == ordinary_command);
    assert(allocations == 1);
    replacement_parent = replacement_instance;
    Fake physical = physical_for(replacement_parent);
    VkDevice device;
    assert(make_device(replacement_parent, &physical, &device) == VK_SUCCESS);
    original_key = ((Fake *)device)->dispatch;
    reenter_device = 1;
    release_device(device);
    assert(((Fake *)replacement_device)->dispatch == original_key);
    assert(vkGetDeviceProcAddr(replacement_device, "vkGetDeviceQueue") == ordinary_command);
    assert(allocations == 2);
    release_device(replacement_device);
    release_instance(replacement_parent);
    assert(allocations == 0 && instance_destroys == 2 && device_destroys == 2);
}
int main(int argc, char **argv) {
    assert(argc == 2);
    if (!strcmp(argv[1], "lifecycle")) lifecycle();
    else if (!strcmp(argv[1], "capacity")) capacity();
    else if (!strcmp(argv[1], "allocation_failure")) allocation_failure();
    else if (!strcmp(argv[1], "routing")) routing();
    else if (!strcmp(argv[1], "clamp")) clamp_limits();
    else if (!strcmp(argv[1], "parallel")) parallel();
    else if (!strcmp(argv[1], "reentrant_destroy")) reentrant_destroy();
    else return 2;
    printf("%s passed; no Vulkan driver or GPU executed\n", argv[1]);
    return 0;
}
