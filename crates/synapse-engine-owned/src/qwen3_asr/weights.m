#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <stdint.h>
#include <sys/sysctl.h>
#include <unistd.h>

// Copies weights from their files into private GPU memory, one window at a
// time. A loader belongs to one thread: while one of them waits for its copy,
// the others read on.
@interface WeightLoader : NSObject {
@public
    id<MTLCommandQueue> queue;
    id<MTLBuffer> window;
}
@end
@implementation WeightLoader
@end

void *synapse_asr_loader_new(size_t window) {
    @autoreleasepool {
        WeightLoader *loader = [WeightLoader new];
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        loader->queue = [device newCommandQueue];
        loader->window = [device newBufferWithLength:window options:MTLResourceStorageModeShared];
        if (!loader->queue || !loader->window) return NULL;
        return (__bridge_retained void *)loader;
    }
}

// Returns 0, the error number of a failed read, or -1 when the GPU failed.
int synapse_asr_loader_copy(void *raw, int file, int64_t start, size_t size, void *target, size_t offset) {
    @autoreleasepool {
        WeightLoader *loader = (__bridge WeightLoader *)raw;
        for (size_t done = 0; done < size;) {
            ssize_t count = pread(file, (char *)loader->window.contents + done, size - done, start + (off_t)done);
            if (count < 0 && errno == EINTR) continue;
            if (count < 0) return errno;
            if (count == 0) return EIO; // The file is shorter than its header says.
            done += (size_t)count;
        }
        id<MTLCommandBuffer> command = [loader->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        if (!blit) return -1;
        [blit copyFromBuffer:loader->window sourceOffset:0
                    toBuffer:(__bridge id<MTLBuffer>)target destinationOffset:offset size:size];
        [blit endEncoding];
        [command commit];
        [command waitUntilCompleted];
        return command.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}

// macOS takes the memory of a resting model away from the GPU after a few
// seconds. The next recording then waits 20 to 30 ms for each GB before the GPU
// starts. A request to keep the memory there wears off, so it is repeated while
// the model is loaded.
@interface WeightHold : NSObject {
@public
    dispatch_source_t timer;
}
@end
@implementation WeightHold
- (void)dealloc {
    if (timer) dispatch_source_cancel(timer);
}
@end

// Other programs need the memory more than the next recording needs its start.
static bool memory_is_short(void) {
    int level = 1; // 1 is normal, 2 a warning, 4 critical.
    size_t size = sizeof(level);
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, NULL, 0) == 0 && level > 1;
}

// Holds the buffers until the returned object is freed. Without the system's
// support, the object does nothing.
void *synapse_asr_hold_new(void *const *buffers, size_t count) {
    @autoreleasepool {
        WeightHold *hold = [WeightHold new];
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> set = [MTLCreateSystemDefaultDevice()
                newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:NULL];
            if (set) {
                for (size_t i = 0; i < count; ++i) [set addAllocation:(__bridge id<MTLBuffer>)buffers[i]];
                [set commit];
                hold->timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
                    dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
                dispatch_source_set_timer(hold->timer, DISPATCH_TIME_NOW, NSEC_PER_SEC, NSEC_PER_SEC / 4);
                dispatch_source_set_event_handler(hold->timer, ^{
                    if (!memory_is_short()) [set requestResidency];
                });
                dispatch_source_set_cancel_handler(hold->timer, ^{
                    [set endResidency];
                });
                dispatch_resume(hold->timer);
            }
        }
        return (__bridge_retained void *)hold;
    }
}
