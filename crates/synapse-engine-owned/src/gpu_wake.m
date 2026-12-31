#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdatomic.h>
#include <time.h>

// Counts without an end that a compiler could foresee, and keeps the result, so
// that the loop isn't removed.
static NSString *const source = @"#include <metal_stdlib>\n"
    "kernel void count_up(device float *out [[buffer(0)]], constant uint &rounds [[buffer(1)]],\n"
    "                     uint index [[thread_position_in_grid]]) {\n"
    "    float value = index;\n"
    "    for (uint i = 0; i < rounds; ++i) value = metal::fma(value, 1.0001f, 0.5f);\n"
    "    out[index] = value;\n"
    "}\n";
// About 0.3 ms on an M5, which is also how long other work waits at most when
// the counting ends.
static const uint32_t ROUNDS = 20000;
static const NSUInteger THREADS = 32;

static _Atomic uint64_t deadline;
static atomic_bool counting;

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static id<MTLCommandBuffer> start(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel, id<MTLBuffer> out) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:kernel];
    [encoder setBuffer:out offset:0 atIndex:0];
    [encoder setBytes:&ROUNDS length:sizeof(ROUNDS) atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(THREADS, 1, 1)];
    [encoder endEncoding];
    [command commit];
    return command;
}

static id<MTLComputePipelineState> build_kernel(id<MTLDevice> device) {
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:NULL];
    id<MTLFunction> function = [library newFunctionWithName:@"count_up"];
    return function ? [device newComputePipelineStateWithFunction:function error:NULL] : nil;
}

// For a test: without the kernel, nothing is woken and nothing else tells it.
bool synapse_gpu_wake_can_count(void) {
    @autoreleasepool { return build_kernel(MTLCreateSystemDefaultDevice()) != nil; }
}

static void count(void) {
    static id<MTLCommandQueue> queue;
    static id<MTLComputePipelineState> kernel;
    static id<MTLBuffer> out;
    if (!kernel) {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        out = [device newBufferWithLength:THREADS * sizeof(float) options:MTLResourceStorageModePrivate];
        kernel = build_kernel(device);
    }
    if (!kernel || !queue || !out) return;
    // Two at a time, so that the GPU never waits for the next one.
    id<MTLCommandBuffer> running = start(queue, kernel, out);
    while (now() < atomic_load(&deadline)) {
        @autoreleasepool {
            id<MTLCommandBuffer> next = start(queue, kernel, out);
            [running waitUntilCompleted];
            running = next;
        }
    }
}

// Keeps one group of GPU threads counting for this time.
void synapse_gpu_wake(uint64_t nanoseconds) {
    @autoreleasepool {
        if (NSProcessInfo.processInfo.lowPowerModeEnabled) return;
        atomic_store(&deadline, now() + nanoseconds);
        if (atomic_exchange(&counting, true)) return;
        static dispatch_queue_t worker;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            worker = dispatch_queue_create("synapse.gpu-wake",
                dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
        });
        dispatch_async(worker, ^{
            @autoreleasepool { count(); }
            atomic_store(&counting, false);
        });
    }
}

// Real work begins, which the counting would slow down.
void synapse_gpu_wake_end(void) { atomic_store(&deadline, 0); }
