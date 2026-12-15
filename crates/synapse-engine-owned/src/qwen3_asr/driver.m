#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Match PREFILL_CHUNK and the largest template in decoder.metal.
#define ASR_BATCH 16

typedef struct {
    uint32_t hidden, intermediate, query_heads, kv_heads, head_dim, layers, vocab;
    float epsilon;
} AsrDimensions;

// Match the upload order in model.rs. Each layer has seven Q8 projections
// followed by four f16 norms; final norm, head and embedding follow all layers.
enum {
    Q, K, V, O, GATE, UP, DOWN, INPUT_NORM, POST_NORM, Q_NORM, K_NORM, LAYER_WEIGHTS
};

@interface AsrWeights : NSObject {
@public
    AsrDimensions d;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSMutableArray<id<MTLBuffer>> *weights;
    id<MTLComputePipelineState> rms, qkv, qk, attention, projection, residual, mlp, head, gather;
    uint64_t weight_bytes, device_bytes_before;
}
@end
@implementation AsrWeights
@end

@interface AsrRequest : NSObject {
@public
    AsrWeights *model;
    uint32_t capacity, position, batch_capacity;
    NSMutableArray<id<MTLBuffer>> *keys, *values;
    id<MTLBuffer> rows, next, norm, query, key, context, scores, mlp_out, logits, last_norm;
}
@end
@implementation AsrRequest
@end

static _Thread_local char last_error[1024];

static int fail(NSString *message) {
    snprintf(last_error, sizeof(last_error), "%s", message.UTF8String ?: "Metal ASR error");
    return -1;
}

const char *synapse_qwen3_asr_error(void) { return last_error; }

uint64_t synapse_qwen3_asr_rss(void) {
    mach_task_basic_info_data_t info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) {
        return UINT64_MAX;
    }
    return info.resident_size;
}

void *synapse_qwen3_asr_load(const AsrDimensions *dimensions, const uint8_t *library_bytes, size_t length) {
    @autoreleasepool {
        @try {
            AsrWeights *model = [AsrWeights new];
            model->d = *dimensions;
            model->device = MTLCreateSystemDefaultDevice();
            model->device_bytes_before = model->device.currentAllocatedSize;
            model->queue = [model->device newCommandQueue];
            model->weights = [NSMutableArray new];
            if (model->queue == nil) {
                fail(@"no Metal command queue for Qwen3-ASR");
                return NULL;
            }
            NSError *error = nil;
            dispatch_data_t data = dispatch_data_create(library_bytes, length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            id<MTLLibrary> library = [model->device newLibraryWithData:data error:&error];
            if (library == nil) {
                fail(error.localizedDescription ?: @"failed to load Qwen3-ASR metallib");
                return NULL;
            }
            NSArray<NSString *> *names = @[@"asr_rmsnorm", @"asr_qkv_matvec_batch", @"asr_qk_norm_rope",
                @"asr_attention", @"asr_matvec_residual_batch", @"asr_residual_rmsnorm",
                @"asr_gate_up_swiglu_batch", @"asr_lm_head", @"asr_gather"];
            id<MTLComputePipelineState> __strong *slots[] = {&model->rms, &model->qkv, &model->qk,
                &model->attention, &model->projection, &model->residual, &model->mlp, &model->head, &model->gather};
            for (NSUInteger i = 0; i < names.count; ++i) {
                id<MTLFunction> function = [library newFunctionWithName:names[i]];
                *slots[i] = function == nil ? nil : [model->device newComputePipelineStateWithFunction:function error:&error];
                if (*slots[i] == nil || (*slots[i]).threadExecutionWidth != 32) {
                    fail(error.localizedDescription ?: [NSString stringWithFormat:@"unavailable Qwen3-ASR kernel %@", names[i]]);
                    return NULL;
                }
            }
            return (__bridge_retained void *)model;
        } @catch (NSException *exception) {
            fail(exception.reason);
            return NULL;
        }
    }
}

static BOOL complete(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fail(command.error.localizedDescription ?: @"Qwen3-ASR Metal command did not complete");
        return NO;
    }
    return YES;
}

int synapse_qwen3_asr_upload(void *raw, size_t total, size_t offset, const uint8_t *bytes, size_t size) {
    @autoreleasepool {
        @try {
            AsrWeights *model = (__bridge AsrWeights *)raw;
            if (offset == 0) {
                id<MTLBuffer> weight = [model->device newBufferWithLength:total options:MTLResourceStorageModePrivate];
                if (weight == nil) return fail(@"failed to allocate Qwen3-ASR Metal tensor");
                [model->weights addObject:weight];
                model->weight_bytes += weight.allocatedSize;
            }
            id<MTLBuffer> weight = model->weights.lastObject;
            id<MTLBuffer> staging = [model->device newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> command = [model->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            if (staging == nil || blit == nil) return fail(@"failed to stage Qwen3-ASR Metal tensor");
            [blit copyFromBuffer:staging sourceOffset:0 toBuffer:weight destinationOffset:offset size:size];
            [blit endEncoding];
            return complete(command) ? 0 : -1;
        } @catch (NSException *exception) {
            return fail(exception.reason);
        }
    }
}

void synapse_qwen3_asr_device_bytes(void *raw, uint64_t *before, uint64_t *after, uint64_t *weights) {
    AsrWeights *model = (__bridge AsrWeights *)raw;
    *before = model->device_bytes_before;
    *after = model->device.currentAllocatedSize;
    *weights = model->weight_bytes;
}

void synapse_qwen3_asr_free(void *raw) {
    @autoreleasepool { (void)CFBridgingRelease(raw); }
}

static id<MTLBuffer> temporary(AsrWeights *model, size_t bytes) {
    return [model->device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

void *synapse_qwen3_asr_request(void *raw, uint32_t capacity, uint32_t batch_capacity) {
    @autoreleasepool {
        @try {
            AsrWeights *model = (__bridge AsrWeights *)raw;
            AsrDimensions d = model->d;
            if (model->weights.count != (size_t)d.layers * LAYER_WEIGHTS + 3 ||
                capacity == 0 || batch_capacity == 0 || batch_capacity > ASR_BATCH) {
                fail(@"invalid Qwen3-ASR request dimensions or missing weights");
                return NULL;
            }
            AsrRequest *r = [AsrRequest new];
            r->model = model;
            r->capacity = capacity;
            r->batch_capacity = batch_capacity;
            r->keys = [NSMutableArray new];
            r->values = [NSMutableArray new];
            size_t cache_bytes = (size_t)capacity * d.kv_heads * d.head_dim * 2;
            for (uint32_t i = 0; i < d.layers; ++i) {
                id<MTLBuffer> keys = temporary(model, cache_bytes);
                id<MTLBuffer> values = temporary(model, cache_bytes);
                if (keys == nil || values == nil) {
                    fail(@"failed to allocate Qwen3-ASR KV buffers");
                    return NULL;
                }
                [r->keys addObject:keys];
                [r->values addObject:values];
            }
            size_t row_bytes = (size_t)batch_capacity * d.hidden * 2;
            size_t query_bytes = (size_t)batch_capacity * d.query_heads * d.head_dim * 2;
            r->rows = temporary(model, row_bytes);
            r->next = temporary(model, row_bytes);
            r->norm = temporary(model, row_bytes);
            r->query = temporary(model, query_bytes);
            r->key = temporary(model, (size_t)batch_capacity * d.kv_heads * d.head_dim * 2);
            r->context = temporary(model, query_bytes);
            r->scores = temporary(model, (size_t)batch_capacity * d.query_heads * capacity * sizeof(float));
            r->mlp_out = temporary(model, (size_t)batch_capacity * d.intermediate * 2);
            r->last_norm = temporary(model, d.hidden * 2);
            r->logits = [model->device newBufferWithLength:(size_t)d.vocab * sizeof(float) options:MTLResourceStorageModeShared];
            if (!r->rows || !r->next || !r->norm || !r->query || !r->key || !r->context ||
                !r->scores || !r->mlp_out || !r->last_norm || !r->logits) {
                fail(@"failed to allocate Qwen3-ASR activations");
                return NULL;
            }
            return (__bridge_retained void *)r;
        } @catch (NSException *exception) {
            fail(exception.reason);
            return NULL;
        }
    }
}

static id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> command, id<MTLComputePipelineState> kernel) {
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (encoder == nil) [NSException raise:NSInternalInconsistencyException format:@"no Qwen3-ASR compute encoder"];
    [encoder setComputePipelineState:kernel];
    return encoder;
}

static void dispatch(id<MTLComputeCommandEncoder> e, NSUInteger threads, NSUInteger group) {
    [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(threads, group), 1, 1)];
    [e endEncoding];
}

static void rmsnorm(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger offset,
                    id<MTLBuffer> output, NSUInteger out_offset, id<MTLBuffer> weight) {
    id<MTLComputeCommandEncoder> e = begin(command, r->model->rms);
    [e setBuffer:r->rows offset:offset atIndex:0];
    [e setBuffer:output offset:out_offset atIndex:1];
    [e setBuffer:weight offset:0 atIndex:2];
    struct { uint32_t width; float epsilon; } config = {r->model->d.hidden, r->model->d.epsilon};
    [e setBytes:&config length:sizeof(config) atIndex:3];
    dispatch(e, 32, 32);
}

static void qkv(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger layer, uint32_t batch) {
    AsrWeights *m = r->model;
    AsrDimensions d = m->d;
    NSUInteger w = layer * LAYER_WEIGHTS;
    uint32_t qw = d.query_heads * d.head_dim, kvw = d.kv_heads * d.head_dim;
    id<MTLComputeCommandEncoder> e = begin(command, m->qkv);
    [e setBuffer:r->norm offset:0 atIndex:0];
    [e setBuffer:r->query offset:0 atIndex:1];
    [e setBuffer:r->key offset:0 atIndex:2];
    [e setBuffer:r->values[layer] offset:0 atIndex:3];
    [e setBuffer:m->weights[w + Q] offset:0 atIndex:4];
    [e setBuffer:m->weights[w + K] offset:0 atIndex:5];
    [e setBuffer:m->weights[w + V] offset:0 atIndex:6];
    uint32_t config[] = {d.hidden, qw, kvw, d.head_dim, r->capacity, r->position, batch};
    [e setBytes:config length:sizeof(config) atIndex:7];
    dispatch(e, (qw + 2 * kvw) * 32, 256);
}

static void rotary(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger layer, uint32_t row,
                   id<MTLBuffer> cosines, id<MTLBuffer> sines) {
    AsrWeights *m = r->model;
    AsrDimensions d = m->d;
    NSUInteger w = layer * LAYER_WEIGHTS;
    NSUInteger head_offset = (NSUInteger)row * d.head_dim * 2;
    id<MTLComputeCommandEncoder> e = begin(command, m->qk);
    [e setBuffer:r->query offset:head_offset * d.query_heads atIndex:0];
    [e setBuffer:r->key offset:head_offset * d.kv_heads atIndex:1];
    [e setBuffer:m->weights[w + Q_NORM] offset:0 atIndex:2];
    [e setBuffer:m->weights[w + K_NORM] offset:0 atIndex:3];
    [e setBuffer:cosines offset:head_offset atIndex:4];
    [e setBuffer:sines offset:head_offset atIndex:5];
    [e setBuffer:r->keys[layer] offset:0 atIndex:6];
    struct { uint32_t query_heads, kv_heads, head_dim; float epsilon; uint32_t capacity, position; } config = {
        d.query_heads, d.kv_heads, d.head_dim, d.epsilon, r->capacity, r->position + row
    };
    [e setBytes:&config length:sizeof(config) atIndex:7];
    dispatch(e, d.query_heads * 32, 256);
}

static void attend(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger layer, uint32_t row) {
    AsrDimensions d = r->model->d;
    NSUInteger q_offset = (NSUInteger)row * d.head_dim * d.query_heads * 2;
    id<MTLComputeCommandEncoder> e = begin(command, r->model->attention);
    [e setBuffer:r->query offset:q_offset atIndex:0];
    [e setBuffer:r->keys[layer] offset:0 atIndex:1];
    [e setBuffer:r->values[layer] offset:0 atIndex:2];
    [e setBuffer:r->context offset:q_offset atIndex:3];
    [e setBuffer:r->scores offset:(NSUInteger)row * r->capacity * d.query_heads * sizeof(float) atIndex:4];
    uint32_t config[] = {d.query_heads, d.kv_heads, d.head_dim, r->capacity, r->position + row};
    [e setBytes:config length:sizeof(config) atIndex:5];
    dispatch(e, d.query_heads * 32, 256);
}

static void project(id<MTLCommandBuffer> command, AsrRequest *r, id<MTLBuffer> input,
                    id<MTLBuffer> residual, id<MTLBuffer> output, id<MTLBuffer> weight,
                    uint32_t input_width, BOOL add_residual, uint32_t batch) {
    id<MTLComputeCommandEncoder> e = begin(command, r->model->projection);
    [e setBuffer:input offset:0 atIndex:0];
    [e setBuffer:residual offset:0 atIndex:1];
    [e setBuffer:output offset:0 atIndex:2];
    [e setBuffer:weight offset:0 atIndex:3];
    uint32_t output_width = r->model->d.hidden;
    uint32_t config[] = {input_width, output_width, add_residual, batch};
    [e setBytes:config length:sizeof(config) atIndex:4];
    dispatch(e, ((output_width + 3) / 4) * 32, 256);
}

static void feed_forward(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger w, uint32_t batch) {
    AsrWeights *m = r->model;
    uint32_t hidden = m->d.hidden, intermediate = m->d.intermediate;
    for (uint32_t row = 0; row < batch; ++row) {
        NSUInteger offset = (NSUInteger)row * hidden * 2;
        id<MTLComputeCommandEncoder> e = begin(command, m->residual);
        [e setBuffer:r->next offset:offset atIndex:0];
        [e setBuffer:r->rows offset:offset atIndex:1];
        [e setBuffer:r->norm offset:offset atIndex:2];
        [e setBuffer:m->weights[w + POST_NORM] offset:0 atIndex:3];
        struct { uint32_t width; float epsilon; } config = {hidden, m->d.epsilon};
        [e setBytes:&config length:sizeof(config) atIndex:4];
        dispatch(e, 32, 32);
    }
    id<MTLComputeCommandEncoder> e = begin(command, m->mlp);
    [e setBuffer:r->norm offset:0 atIndex:0];
    [e setBuffer:r->mlp_out offset:0 atIndex:1];
    [e setBuffer:m->weights[w + GATE] offset:0 atIndex:2];
    [e setBuffer:m->weights[w + UP] offset:0 atIndex:3];
    uint32_t config[] = {hidden, intermediate, 0, batch};
    [e setBytes:config length:sizeof(config) atIndex:4];
    dispatch(e, ((intermediate + 3) / 4) * 32, 256);
    project(command, r, r->mlp_out, r->next, r->rows, m->weights[w + DOWN], intermediate, YES, batch);
}

int synapse_qwen3_asr_forward(void *raw, const uint32_t *ids, const uint16_t *audio, uint32_t batch,
                            const uint16_t *cosines, const uint16_t *sines, int read_logits) {
    @autoreleasepool {
        @try {
            AsrRequest *r = (__bridge AsrRequest *)raw;
            AsrWeights *m = r->model;
            AsrDimensions d = m->d;
            if ((ids == NULL) == (audio == NULL) || batch == 0 || batch > ASR_BATCH ||
                r->position + batch > r->capacity || batch > r->batch_capacity) {
                return fail(@"invalid Qwen3-ASR input chunk");
            }
            size_t rope_bytes = (size_t)batch * d.head_dim * 2;
            id<MTLBuffer> cos_buffer = [m->device newBufferWithBytes:cosines length:rope_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> sin_buffer = [m->device newBufferWithBytes:sines length:rope_bytes options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> command = [m->queue commandBuffer];
            if (!cos_buffer || !sin_buffer || !command) return fail(@"failed to allocate Qwen3-ASR chunk buffers");
            NSUInteger tail = (NSUInteger)d.layers * LAYER_WEIGHTS;
            if (ids != NULL) {
                id<MTLComputeCommandEncoder> e = begin(command, m->gather);
                [e setBuffer:m->weights[tail + 2] offset:0 atIndex:0];
                [e setBytes:ids length:batch * sizeof(uint32_t) atIndex:1];
                [e setBuffer:r->rows offset:0 atIndex:2];
                [e setBytes:&d.hidden length:sizeof(d.hidden) atIndex:3];
                dispatch(e, (NSUInteger)batch * d.hidden, 256);
            } else {
                size_t bytes = (size_t)d.hidden * batch * 2;
                id<MTLBuffer> source = [m->device newBufferWithBytes:audio length:bytes options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
                if (!source || !blit) return fail(@"failed to stage Qwen3-ASR encoder vectors");
                [blit copyFromBuffer:source sourceOffset:0 toBuffer:r->rows destinationOffset:0 size:bytes];
                [blit endEncoding];
            }
            for (NSUInteger layer = 0; layer < d.layers; ++layer) {
                NSUInteger w = layer * LAYER_WEIGHTS;
                for (uint32_t row = 0; row < batch; ++row) {
                    NSUInteger offset = (NSUInteger)row * d.hidden * 2;
                    rmsnorm(command, r, offset, r->norm, offset, m->weights[w + INPUT_NORM]);
                }
                qkv(command, r, layer, batch);
                for (uint32_t row = 0; row < batch; ++row) rotary(command, r, layer, row, cos_buffer, sin_buffer);
                // Every position reads only the prefix through itself, even though
                // the later positions of this chunk have already written K and V.
                for (uint32_t row = 0; row < batch; ++row) attend(command, r, layer, row);
                project(command, r, r->context, r->rows, r->next, m->weights[w + O], d.query_heads * d.head_dim, NO, batch);
                feed_forward(command, r, w, batch);
            }
            if (read_logits) {
                rmsnorm(command, r, (NSUInteger)(batch - 1) * d.hidden * 2, r->last_norm, 0, m->weights[tail]);
                id<MTLComputeCommandEncoder> e = begin(command, m->head);
                [e setBuffer:r->last_norm offset:0 atIndex:0];
                [e setBuffer:r->logits offset:0 atIndex:1];
                [e setBuffer:m->weights[tail + 1] offset:0 atIndex:2];
                uint32_t widths[] = {d.hidden, d.vocab};
                [e setBytes:widths length:sizeof(widths) atIndex:3];
                dispatch(e, ((d.vocab + 3) / 4) * 32, 256);
            }
            if (!complete(command)) return -1;
            r->position += batch;
            return 0;
        } @catch (NSException *exception) {
            return fail(exception.reason);
        }
    }
}

const float *synapse_qwen3_asr_logits(void *raw) {
    AsrRequest *r = (__bridge AsrRequest *)raw;
    return r->logits.contents;
}
