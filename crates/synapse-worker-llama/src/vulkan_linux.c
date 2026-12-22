/* Forwards the Vulkan functions that ggml-vulkan calls by name to
 * libvulkan.so.1, which is opened on first use. Defining them in the program
 * lets the linker drop its load-time dependency on the Vulkan loader, so the
 * worker starts on computers that don't have one. ggml-vulkan fetches every
 * other function through vkGetInstanceProcAddr.
 *
 * LOAD checks that libvulkan.so.1 is there and has these functions before it
 * touches the llama backend. */
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan_core.h>

/* Hidden: if the program exported these names, libvulkan.so.1 or a driver
 * could bind its own calls to them. */
#define HIDDEN __attribute__((visibility("hidden")))

static PFN_vkGetInstanceProcAddr get_instance_proc_addr;
static PFN_vkGetPhysicalDeviceFeatures2 get_physical_device_features2;
static PFN_vkCmdCopyBuffer cmd_copy_buffer;
static pthread_once_t resolved = PTHREAD_ONCE_INIT;

static void *function(void *loader, const char *name) {
  void *address = dlsym(loader, name);
  if (!address) {
    fprintf(stderr, "libvulkan.so.1 has no function %s\n", name);
    abort();
  }
  return address;
}

static void resolve(void) {
  void *loader = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!loader) {
    fprintf(stderr, "cannot load libvulkan.so.1: %s\n", dlerror());
    abort();
  }
  get_instance_proc_addr =
      (PFN_vkGetInstanceProcAddr)function(loader, "vkGetInstanceProcAddr");
  get_physical_device_features2 = (PFN_vkGetPhysicalDeviceFeatures2)function(
      loader, "vkGetPhysicalDeviceFeatures2");
  cmd_copy_buffer = (PFN_vkCmdCopyBuffer)function(loader, "vkCmdCopyBuffer");
}

HIDDEN VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *name) {
  pthread_once(&resolved, resolve);
  return get_instance_proc_addr(instance, name);
}

HIDDEN VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice device, VkPhysicalDeviceFeatures2 *features) {
  pthread_once(&resolved, resolve);
  get_physical_device_features2(device, features);
}

HIDDEN VKAPI_ATTR void VKAPI_CALL
vkCmdCopyBuffer(VkCommandBuffer commands, VkBuffer source, VkBuffer destination,
                uint32_t region_count, const VkBufferCopy *regions) {
  pthread_once(&resolved, resolve);
  cmd_copy_buffer(commands, source, destination, region_count, regions);
}
