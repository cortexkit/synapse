#import "mpsgraph_runtime.h"
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <stdlib.h>
#include <string.h>
#include <time.h>

BOOL synapse_mps_runtime_init(SynapseMpsRuntimeContext *context) {
    if (context == NULL) return NO;
    context->device = MTLCreateSystemDefaultDevice();
    context->queue = [context->device newCommandQueue];
    context->plans = [[NSMutableDictionary alloc] init];
    context->static_buffers = [[NSMutableDictionary alloc] init];
    if (context->device == nil || context->queue == nil ||
        context->plans == nil || context->static_buffers == nil) {
        synapse_mps_runtime_release(context, NULL);
        return NO;
    }
    return YES;
}

void synapse_mps_runtime_release(SynapseMpsRuntimeContext *context, SynapseMpsPlanFree free_plan) {
    if (context == NULL) return;
    if (free_plan != NULL) {
        for (NSValue *value in context->plans.allValues) free_plan(value.pointerValue);
    }
    [context->static_buffers release];
    [context->resident_weights release];
    [context->plans release];
    [context->queue release];
    [context->device release];
    context->static_buffers = nil;
    context->resident_weights = nil;
    context->plans = nil;
    context->queue = nil;
    context->device = nil;
}

void *synapse_mps_cached_plan(SynapseMpsRuntimeContext *context, NSString *key) {
    return [[context->plans objectForKey:key] pointerValue];
}

void synapse_mps_cache_plan(SynapseMpsRuntimeContext *context, NSString *key, void *plan) {
    [context->plans setObject:[NSValue valueWithPointer:plan] forKey:key];
}

uint64_t synapse_mps_sweep_plans(SynapseMpsRuntimeContext *context, uint64_t eager_limit,
                                 double cutoff_ms, SynapseMpsPlanLastUse activity,
                                 SynapseMpsPlanFree free_plan) {
    uint64_t removed = 0;
    for (NSString *key in context->plans.allKeys) {
        void *plan = synapse_mps_cached_plan(context, key);
        SynapseMpsPlanActivity last = activity(plan);
        if (last.sequence > eager_limit && last.last_use_ms <= cutoff_ms) {
            [context->plans removeObjectForKey:key];
            free_plan(plan);
            ++removed;
        }
    }
    return removed;
}

BOOL synapse_mps_has_plan_for_sequence(SynapseMpsRuntimeContext *context, uint64_t sequence,
                                       SynapseMpsPlanLastUse activity) {
    for (NSValue *plan in context->plans.objectEnumerator) {
        if (activity(plan.pointerValue).sequence == sequence) return YES;
    }
    return NO;
}

id<MTLBuffer> synapse_mps_uncached_buffer(
    SynapseMpsRuntimeContext *context,
    const void *values,
    NSUInteger byte_count
) {
    if (context == NULL || values == NULL || byte_count == 0) return nil;
    return [context->device newBufferWithBytes:values
                                       length:byte_count
                                      options:MTLResourceStorageModeShared];
}

id<MTLBuffer> synapse_mps_cached_static_buffer(
    SynapseMpsRuntimeContext *context,
    const void *values,
    NSUInteger byte_count
) {
    if (context == NULL || values == NULL || byte_count == 0) return nil;
    NSString *key = [NSString stringWithFormat:@"%p:%llu", values, (unsigned long long)byte_count];
    id<MTLBuffer> buffer = [context->static_buffers objectForKey:key];
    if (buffer == nil) {
        buffer = synapse_mps_uncached_buffer(context, values, byte_count);
        if (buffer != nil) {
            [context->static_buffers setObject:buffer forKey:key];
            [buffer release];
            buffer = [context->static_buffers objectForKey:key];
        }
    }
    return buffer;
}

const void *synapse_mps_upload_weight(SynapseMpsRuntimeContext *context, const void *values,
                                      NSUInteger byte_count) {
    id<MTLBuffer> buffer = synapse_mps_uncached_buffer(context, values, byte_count);
    if (buffer == nil) return NULL;
    if (context->resident_weights == nil) {
        context->resident_weights = [[NSMutableArray alloc] init];
        if (context->resident_weights == nil) {
            [buffer release];
            return NULL;
        }
    }
    [context->resident_weights addObject:buffer];
    [buffer release];
    return buffer;
}

id<MTLBuffer> synapse_mps_weight_buffer(SynapseMpsRuntimeContext *context, const void *values,
                                        NSUInteger byte_count) {
    // Resident weights are bound before the first graph runs. Their handles are
    // borrowed from this context, not derived from freed host addresses.
    if (context->resident_weights != nil) return (id<MTLBuffer>)values;
    return synapse_mps_cached_static_buffer(context, values, byte_count);
}

static const float MASKED = -10000.0f;

static void write_key_mask(float *row, const uint8_t *keys, uint64_t seq) {
    for (uint64_t key = 0; key < seq; key++) row[key] = keys[key] == 0 ? MASKED : 0.0f;
}

id<MTLBuffer> synapse_mps_key_mask_buffer(id<MTLDevice> device, const uint8_t *keys,
                                          uint64_t batch, uint64_t seq) {
    id<MTLBuffer> buffer = [device newBufferWithLength:(NSUInteger)(batch * seq * sizeof(float))
                                               options:MTLResourceStorageModeShared];
    if (buffer != nil) write_key_mask(buffer.contents, keys, batch * seq);
    return buffer;
}

id<MTLBuffer> synapse_mps_window_mask_buffer(id<MTLDevice> device, const uint8_t *keys,
                                             uint64_t batch, uint64_t seq,
                                             uint64_t before, uint64_t after) {
    float *visible = malloc((size_t)seq * sizeof(float));
    id<MTLBuffer> buffer = [device newBufferWithLength:(NSUInteger)(batch * seq * seq * sizeof(float))
                                               options:MTLResourceStorageModeShared];
    if (visible == NULL || buffer == nil) {
        free(visible);
        [buffer release];
        return nil;
    }
    float *row = buffer.contents;
    for (uint64_t item = 0; item < batch; item++) {
        write_key_mask(visible, keys + item * seq, seq);
        for (uint64_t query = 0; query < seq; query++, row += seq) {
            const uint64_t first = query > before ? query - before : 0;
            const uint64_t end = MIN(seq, query + after + 1);
            memset_pattern4(row, &MASKED, (size_t)first * sizeof(float));
            memcpy(row + first, visible + first, (size_t)(end - first) * sizeof(float));
            memset_pattern4(row + end, &MASKED, (size_t)(seq - end) * sizeof(float));
        }
    }
    free(visible);
    return buffer;
}

BOOL synapse_mps_add_feed(
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    MPSGraphTensor *tensor,
    MPSShape *shape,
    id<MTLBuffer> buffer,
    MPSDataType data_type
) {
    if (feeds == nil || tensor == nil || shape == nil || buffer == nil) return NO;
    MPSGraphTensorData *data = [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer
                                                                      shape:shape
                                                                   dataType:data_type];
    if (data == nil) return NO;
    [feeds setObject:data forKey:tensor];
    [data release];
    return YES;
}

MPSGraphExecutable *synapse_mps_prepare_executable(
    MPSGraph *graph,
    id<MTLDevice> device,
    MPSGraphTensor *output,
    NSDictionary<MPSGraphTensor *, MPSGraphShapedType *> *shaped_feeds,
    int32_t optimization_level,
    const char *package_path,
    BOOL load_package,
    BOOL append_package,
    double *prepare_wall_s,
    double *specialize_wall_s,
    double *serialize_wall_s,
    NSArray<MPSGraphTensor *> **feed_tensors
) {
    if (graph == nil || device == nil || output == nil || feed_tensors == NULL ||
        (load_package && package_path == NULL) || (!load_package && shaped_feeds == nil)) return nil;
    double ignored_prepare = 0.0;
    double ignored_specialize = 0.0;
    double ignored_serialize = 0.0;
    prepare_wall_s = prepare_wall_s ?: &ignored_prepare;
    specialize_wall_s = specialize_wall_s ?: &ignored_specialize;
    serialize_wall_s = serialize_wall_s ?: &ignored_serialize;
    *prepare_wall_s = 0.0;
    *specialize_wall_s = 0.0;
    *serialize_wall_s = 0.0;

    MPSGraphCompilationDescriptor *descriptor = [[MPSGraphCompilationDescriptor alloc] init];
    descriptor.optimizationLevel = optimization_level == 0
        ? MPSGraphOptimizationLevel0
        : MPSGraphOptimizationLevel1;
    descriptor.waitForCompilationCompletion = YES;
    NSTimeInterval started = [NSDate timeIntervalSinceReferenceDate];
    MPSGraphExecutable *executable = nil;
    NSString *path = package_path == NULL ? nil : [NSString stringWithUTF8String:package_path];
    if (load_package) {
        executable = [[MPSGraphExecutable alloc]
            initWithMPSGraphPackageAtURL:[NSURL fileURLWithPath:path]
            compilationDescriptor:descriptor];
    } else {
        MPSGraphDevice *graph_device = [MPSGraphDevice deviceWithMTLDevice:device];
        executable = [[graph compileWithDevice:graph_device
                                         feeds:shaped_feeds
                                 targetTensors:@[ output ]
                              targetOperations:nil
                         compilationDescriptor:descriptor] retain];
        if (executable != nil) {
            NSMutableArray<MPSGraphType *> *input_types =
                [NSMutableArray arrayWithCapacity:executable.feedTensors.count];
            for (MPSGraphTensor *tensor in executable.feedTensors) {
                MPSGraphShapedType *type = [shaped_feeds objectForKey:tensor];
                if (type == nil) {
                    for (MPSGraphTensor *placeholder in shaped_feeds) {
                        if ([placeholder.operation.name isEqualToString:tensor.operation.name]) {
                            type = [shaped_feeds objectForKey:placeholder];
                            break;
                        }
                    }
                }
                if (type == nil) {
                    [descriptor release];
                    [executable release];
                    return nil;
                }
                [input_types addObject:type];
            }
            NSTimeInterval specialize_started = [NSDate timeIntervalSinceReferenceDate];
            [executable specializeWithDevice:graph_device
                                  inputTypes:input_types
                       compilationDescriptor:descriptor];
            *specialize_wall_s = [NSDate timeIntervalSinceReferenceDate] - specialize_started;
        }
    }
    *prepare_wall_s = [NSDate timeIntervalSinceReferenceDate] - started;
    [descriptor release];
    if (executable == nil) return nil;
    executable.options = MPSGraphOptionsSynchronizeResults;
    NSArray<MPSGraphTensor *> *inputs = executable.feedTensors;
    *feed_tensors = [(inputs.count > 0 ? inputs : graph.placeholderTensors) retain];
    if (!load_package && path != nil) {
        MPSGraphExecutableSerializationDescriptor *serialization =
            [[MPSGraphExecutableSerializationDescriptor alloc] init];
        serialization.append = append_package;
        started = [NSDate timeIntervalSinceReferenceDate];
        [executable serializeToMPSGraphPackageAtURL:[NSURL fileURLWithPath:path]
                                         descriptor:serialization];
        *serialize_wall_s = [NSDate timeIntervalSinceReferenceDate] - started;
        [serialization release];
    }
    return executable;
}

MPSGraphExecutable *synapse_mps_explicit_executable(
    MPSGraph *graph,
    id<MTLDevice> device,
    MPSGraphTensor *output,
    const char *package_path,
    NSArray<MPSGraphTensor *> **feed_tensors
) {
    MPSGraphCompilationDescriptor *descriptor = [[MPSGraphCompilationDescriptor alloc] init];
    descriptor.optimizationLevel = MPSGraphOptimizationLevel0;
    descriptor.waitForCompilationCompletion = YES;
    MPSGraphExecutable *executable = nil;
    NSString *path = package_path == NULL ? nil : [NSString stringWithUTF8String:package_path];
    if (path != nil && [[NSFileManager defaultManager] fileExistsAtPath:path]) {
        executable = [[MPSGraphExecutable alloc]
            initWithMPSGraphPackageAtURL:[NSURL fileURLWithPath:path]
            compilationDescriptor:descriptor];
    } else {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds =
            [[NSMutableDictionary alloc] initWithCapacity:graph.placeholderTensors.count];
        for (MPSGraphTensor *tensor in graph.placeholderTensors) {
            MPSGraphShapedType *type = [[MPSGraphShapedType alloc]
                initWithShape:tensor.shape
                dataType:tensor.dataType];
            [feeds setObject:type forKey:tensor];
            [type release];
        }
        MPSGraphDevice *graph_device = [MPSGraphDevice deviceWithMTLDevice:device];
        executable = [[graph compileWithDevice:graph_device
                                         feeds:feeds
                                 targetTensors:@[ output ]
                              targetOperations:nil
                         compilationDescriptor:descriptor] retain];
        NSMutableArray<MPSGraphType *> *input_types =
            [NSMutableArray arrayWithCapacity:executable.feedTensors.count];
        for (MPSGraphTensor *tensor in executable.feedTensors) {
            MPSGraphShapedType *type = [feeds objectForKey:tensor];
            if (type == nil) {
                for (MPSGraphTensor *placeholder in feeds) {
                    if ([placeholder.operation.name isEqualToString:tensor.operation.name]) {
                        type = [feeds objectForKey:placeholder];
                        break;
                    }
                }
            }
            if (type == nil) {
                [feeds release];
                [descriptor release];
                [executable release];
                return nil;
            }
            [input_types addObject:type];
        }
        [executable specializeWithDevice:graph_device
                              inputTypes:input_types
                   compilationDescriptor:descriptor];
        [feeds release];
        if (executable != nil && path != nil) {
            MPSGraphExecutableSerializationDescriptor *serialization =
                [[MPSGraphExecutableSerializationDescriptor alloc] init];
            serialization.append = NO;
            [executable serializeToMPSGraphPackageAtURL:[NSURL fileURLWithPath:path]
                                             descriptor:serialization];
            [serialization release];
        }
    }
    [descriptor release];
    if (executable != nil) {
        executable.options = MPSGraphOptionsSynchronizeResults;
        NSArray<MPSGraphTensor *> *inputs = executable.feedTensors;
        *feed_tensors = [(inputs.count > 0 ? inputs : graph.placeholderTensors) retain];
    }
    return executable;
}

NSArray<MPSGraphTensorData *> *synapse_mps_executable_inputs(
    NSArray<MPSGraphTensor *> *feed_tensors,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds
) {
    NSMutableArray<MPSGraphTensorData *> *inputs =
        [NSMutableArray arrayWithCapacity:feed_tensors.count];
    for (MPSGraphTensor *tensor in feed_tensors) {
        MPSGraphTensorData *data = [feeds objectForKey:tensor];
        if (data == nil) {
            for (MPSGraphTensor *placeholder in feeds) {
                if ([placeholder.operation.name isEqualToString:tensor.operation.name]) {
                    data = [feeds objectForKey:placeholder];
                    break;
                }
            }
        }
        if (data == nil) return nil;
        [inputs addObject:data];
    }
    return inputs;
}

bool synapse_mps_handles_large_attention(void) {
    if (@available(macOS 26.0, *)) return true;
    return false;
}

BOOL synapse_mps_gpu_profile_enabled(void) {
    const char *value = getenv("SYNAPSE_EMBED_PROFILE_GPU");
    return value != NULL && value[0] != '\0' && strcmp(value, "0") != 0;
}

double synapse_mps_now_ms(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return (double)time.tv_sec * 1000.0 + (double)time.tv_nsec / 1e6;
}

static MPSGraphTensorData *synapse_mps_checked(MPSGraphTensorData *result, NSError *gpu_error, NSString **failure) {
    if (gpu_error == nil) return result;
    if (failure != NULL) *failure = [NSString stringWithFormat:@"the GPU reported an error: %@", gpu_error.localizedDescription];
    return nil;
}

MPSGraphTensorData *synapse_mps_run_executable(
    SynapseMpsRuntimeContext *context,
    MPSGraphExecutable *executable,
    NSArray<MPSGraphTensorData *> *inputs,
    SynapseMpsRunTiming *timing,
    NSString **failure
) {
    if (context == NULL || executable == nil || inputs == nil) return nil;
    const double started = synapse_mps_now_ms();
    if (timing != NULL) {
        timing->encode_ms = -1.0;
        timing->gpu_ms = -1.0;
        timing->command_buffers = 0;
    }
    if (timing == NULL || !synapse_mps_gpu_profile_enabled()) {
        __block NSError *gpu_error = nil;
        MPSGraphExecutableExecutionDescriptor *descriptor = [[MPSGraphExecutableExecutionDescriptor alloc] init];
        descriptor.waitUntilCompleted = YES;
        descriptor.completionHandler = ^(NSArray<MPSGraphTensorData *> *results, NSError *error) {
            (void)results;
            if (error != nil && gpu_error == nil) gpu_error = [error retain];
        };
        MPSGraphTensorData *result = [[executable runWithMTLCommandQueue:context->queue
                                                             inputsArray:inputs
                                                            resultsArray:nil
                                                     executionDescriptor:descriptor] firstObject];
        [descriptor release];
        if (timing != NULL) timing->run_ms = synapse_mps_now_ms() - started;
        return synapse_mps_checked(result, [gpu_error autorelease], failure);
    }
    // Profiling path. MPSGraph may commit the root command buffer and continue on
    // a fresh one while encoding; the first and last root buffers bound the GPU
    // span, and the queue executes them in order.
    MPSCommandBuffer *command_buffer = [MPSCommandBuffer commandBufferFromCommandQueue:context->queue];
    id<MTLCommandBuffer> first = [command_buffer.rootCommandBuffer retain];
    NSArray<MPSGraphTensorData *> *results = [executable encodeToCommandBuffer:command_buffer
                                                                  inputsArray:inputs
                                                                 resultsArray:nil
                                                          executionDescriptor:nil];
    const double encoded = synapse_mps_now_ms();
    id<MTLCommandBuffer> last = [command_buffer.rootCommandBuffer retain];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
    [first waitUntilCompleted];
    timing->run_ms = synapse_mps_now_ms() - started;
    timing->encode_ms = encoded - started;
    timing->gpu_ms = (last.GPUEndTime - first.GPUStartTime) * 1000.0;
    timing->command_buffers = first == last ? 1 : 2;
    NSError *gpu_error = [[(first.error ?: last.error) retain] autorelease];
    [first release];
    [last release];
    return synapse_mps_checked([results firstObject], gpu_error, failure);
}
