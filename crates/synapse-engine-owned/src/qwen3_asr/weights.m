#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <stdint.h>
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
