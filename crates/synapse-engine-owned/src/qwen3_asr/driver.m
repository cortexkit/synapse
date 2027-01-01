#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

// Match PREFILL_CHUNK, the matvec templates, and the sizes in the Metal files.
#define ASR_BATCH 512
#define ASR_MATVEC_BATCH 16
#define ASR_PROJECTION_ROWS 32
#define ASR_TENSOR_ROWS 64
#define ASR_PROJECTION_COLS 64
#define ASR_PROJECTION_THREADS 128
#define ASR_NORM_THREADS 256
#define ASR_ATTENTION_KEYS 256
#define ASR_ATTENTION_ROWS 64
#define ASR_HEAD_DIM 128

typedef struct {
    uint32_t hidden, intermediate, query_heads, kv_heads, head_dim, layers, vocab;
    float epsilon;
} AsrDimensions;

typedef struct {
    uint32_t capacity, batch_capacity, prompt_length;
} AsrRequestDimensions;

// Match the order of the weights in model.rs. Each layer has seven Q8 projections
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
    id<MTLComputePipelineState> rms, qkv, qk, attention_partial, attention_combine;
    id<MTLComputePipelineState> projection, prefill, residual, mlp, head, gather;
    uint32_t prefill_rows;
    uint64_t weight_bytes, device_bytes_before;
}
@end
@implementation AsrWeights
@end

@interface AsrRequest : NSObject {
@public
    AsrWeights *model;
    uint32_t capacity, position, batch_capacity, prompt_length;
    NSMutableArray<id<MTLBuffer>> *keys, *values;
    id<MTLBuffer> rows, next, norm, query, key, context, partials, mlp_out, prefill_gate, logits, last_norm;
    id<MTLBuffer> input, cosines, sines;
}
@end
@implementation AsrRequest
@end

// The keys and values of a prompt's first rows, kept after their request. For each
// layer the keys come first, then the values, both as rows of each head in turn.
@interface AsrPrefix : NSObject {
@public
    AsrWeights *model;
    uint32_t rows;
    id<MTLBuffer> cache;
}
@end
@implementation AsrPrefix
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

// From the M5 on, GPUs have matrix units of their own (family Apple10, which the
// SDK of an older Xcode doesn't name). Everywhere else, and whenever Metal
// refuses the library, the kernel from decoder.metal stays.
static void use_matrix_units(AsrWeights *model, const uint8_t *library_bytes, size_t length) {
    if (length == 0 || ![model->device supportsFamily:(MTLGPUFamily)1010]) return;
    if (@available(macOS 26.0, *)) {
        dispatch_data_t data = dispatch_data_create(library_bytes, length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> library = [model->device newLibraryWithData:data error:NULL];
        id<MTLFunction> function = [library newFunctionWithName:@"asr_prefill_project"];
        if (function == nil) return;
        id<MTLComputePipelineState> kernel = [model->device newComputePipelineStateWithFunction:function error:NULL];
        if (kernel == nil || kernel.maxTotalThreadsPerThreadgroup < ASR_PROJECTION_THREADS) return;
        model->prefill = kernel;
        model->prefill_rows = ASR_TENSOR_ROWS;
    }
}

void *synapse_qwen3_asr_load(const AsrDimensions *dimensions, const uint8_t *library_bytes, size_t length,
                           const uint8_t *tensor_bytes, size_t tensor_length) {
    @autoreleasepool {
        @try {
            AsrWeights *model = [AsrWeights new];
            model->d = *dimensions;
            if (model->d.head_dim != ASR_HEAD_DIM) {
                fail(@"unsupported Qwen3-ASR Metal attention head width");
                return NULL;
            }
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
                @"asr_attention_partial", @"asr_attention_combine", @"asr_matvec_residual_batch",
                @"asr_prefill_project", @"asr_residual_rmsnorm", @"asr_gate_up_swiglu_batch", @"asr_lm_head", @"asr_gather"];
            id<MTLComputePipelineState> __strong *slots[] = {&model->rms, &model->qkv, &model->qk,
                &model->attention_partial, &model->attention_combine, &model->projection, &model->prefill,
                &model->residual, &model->mlp, &model->head, &model->gather};
            for (NSUInteger i = 0; i < names.count; ++i) {
                id<MTLFunction> function = [library newFunctionWithName:names[i]];
                *slots[i] = function == nil ? nil : [model->device newComputePipelineStateWithFunction:function error:&error];
                if (*slots[i] == nil || (*slots[i]).threadExecutionWidth != 32) {
                    fail(error.localizedDescription ?: [NSString stringWithFormat:@"unavailable Qwen3-ASR kernel %@", names[i]]);
                    return NULL;
                }
            }
            model->prefill_rows = ASR_PROJECTION_ROWS;
            use_matrix_units(model, tensor_bytes, tensor_length);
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

// Adds the private buffer of the next weight. The model keeps it alive.
void *synapse_qwen3_asr_weight(void *raw, size_t size) {
    @autoreleasepool {
        @try {
            AsrWeights *model = (__bridge AsrWeights *)raw;
            id<MTLBuffer> weight = [model->device newBufferWithLength:size options:MTLResourceStorageModePrivate];
            if (weight == nil) {
                fail(@"failed to allocate Qwen3-ASR Metal tensor");
                return NULL;
            }
            [model->weights addObject:weight];
            model->weight_bytes += weight.allocatedSize;
            return (__bridge void *)weight;
        } @catch (NSException *exception) {
            fail(exception.reason);
            return NULL;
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

static uint32_t split_count(uint32_t positions) {
    return (positions - 1) / ASR_ATTENTION_KEYS + 1;
}

// Keep the planner and the allocator on the same buffer lengths. KV caches
// use one key and one value buffer per decoder layer; the rest are shared.
typedef struct {
    size_t cache, row, query, key, partials, mlp_out, prefill_gate;
    size_t last_norm, logits, input, rope;
} AsrRequestBytes;

static AsrRequestBytes request_bytes(AsrDimensions d, const AsrRequestDimensions *dims) {
    const size_t batch = dims->batch_capacity;
    const size_t row = batch * d.hidden * 2;
    // Prefill uses multiple rows of split states. Incremental steps may
    // need more splits, but only one row of them.
    const size_t partials = MAX(MIN(batch, ASR_ATTENTION_ROWS) * split_count(dims->prompt_length),
                                split_count(dims->capacity));
    return (AsrRequestBytes){
        .cache = (size_t)dims->capacity * d.kv_heads * d.head_dim * 2,
        .row = row,
        .query = batch * d.query_heads * d.head_dim * 2,
        .key = batch * d.kv_heads * d.head_dim * 2,
        .partials = partials * d.query_heads * (d.head_dim + 2) * sizeof(float),
        .mlp_out = batch * d.intermediate * 2,
        .prefill_gate = batch > ASR_MATVEC_BATCH ? batch * d.intermediate * sizeof(float) : 0,
        .last_norm = d.hidden * 2,
        .logits = (size_t)d.vocab * sizeof(float),
        .input = MAX(row, batch * sizeof(uint32_t)),
        .rope = batch * d.head_dim * 2,
    };
}

uint64_t synapse_qwen3_asr_request_bytes(const AsrDimensions *d, const AsrRequestDimensions *dims) {
    AsrRequestBytes b = request_bytes(*d, dims);
    return 2 * d->layers * b.cache + 3 * b.row + 2 * b.query + b.key + b.partials + b.mlp_out +
           b.prefill_gate + b.last_norm + b.logits + b.input + 2 * b.rope;
}

int synapse_qwen3_asr_validate_request(const AsrRequestDimensions *dims) {
    @autoreleasepool {
        if (dims->capacity == 0) {
            return fail(@"Qwen3-ASR KV capacity=0 must be positive");
        }
        if (dims->prompt_length == 0 || dims->prompt_length > dims->capacity) {
            return fail([NSString stringWithFormat:@"Qwen3-ASR prompt_length=%u must be in 1..%u (KV capacity)",
                         dims->prompt_length, dims->capacity]);
        }
        if (dims->batch_capacity == 0 || dims->batch_capacity > ASR_BATCH) {
            return fail([NSString stringWithFormat:@"Qwen3-ASR batch_capacity=%u must be in 1..%u",
                         dims->batch_capacity, (unsigned)ASR_BATCH]);
        }
        return 0;
    }
}

void *synapse_qwen3_asr_create_request(void *raw, const AsrRequestDimensions *dims) {
    @autoreleasepool {
        @try {
            if (synapse_qwen3_asr_validate_request(dims) != 0) return NULL;
            AsrWeights *model = (__bridge AsrWeights *)raw;
            AsrDimensions d = model->d;
            NSUInteger expected = (NSUInteger)d.layers * LAYER_WEIGHTS + 3;
            if (model->weights.count != expected) {
                fail([NSString stringWithFormat:@"Qwen3-ASR loaded %lu weight buffers, expected %lu",
                      (unsigned long)model->weights.count, (unsigned long)expected]);
                return NULL;
            }
            uint32_t capacity = dims->capacity, batch_capacity = dims->batch_capacity, prompt_length = dims->prompt_length;
            AsrRequest *r = [AsrRequest new];
            r->model = model;
            r->capacity = capacity;
            r->batch_capacity = batch_capacity;
            r->prompt_length = prompt_length;
            r->keys = [NSMutableArray new];
            r->values = [NSMutableArray new];
            AsrRequestBytes b = request_bytes(d, dims);
            for (uint32_t i = 0; i < d.layers; ++i) {
                id<MTLBuffer> keys = temporary(model, b.cache);
                id<MTLBuffer> values = temporary(model, b.cache);
                if (keys == nil || values == nil) {
                    fail(@"failed to allocate Qwen3-ASR KV buffers");
                    return NULL;
                }
                [r->keys addObject:keys];
                [r->values addObject:values];
            }
            r->rows = temporary(model, b.row);
            r->next = temporary(model, b.row);
            r->norm = temporary(model, b.row);
            r->query = temporary(model, b.query);
            r->key = temporary(model, b.key);
            r->context = temporary(model, b.query);
            r->partials = temporary(model, b.partials);
            r->mlp_out = temporary(model, b.mlp_out);
            if (b.prefill_gate) {
                r->prefill_gate = temporary(model, b.prefill_gate);
                if (!r->prefill_gate) {
                    fail(@"failed to allocate Qwen3-ASR prefill gate output");
                    return NULL;
                }
            }
            r->last_norm = temporary(model, b.last_norm);
            r->logits = [model->device newBufferWithLength:b.logits options:MTLResourceStorageModeShared];
            r->input = [model->device newBufferWithLength:b.input options:MTLResourceStorageModeShared];
            r->cosines = [model->device newBufferWithLength:b.rope options:MTLResourceStorageModeShared];
            r->sines = [model->device newBufferWithLength:b.rope options:MTLResourceStorageModeShared];
            if (!r->rows || !r->next || !r->norm || !r->query || !r->key || !r->context ||
                !r->partials || !r->mlp_out || !r->last_norm || !r->logits || !r->input || !r->cosines || !r->sines) {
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
                    id<MTLBuffer> output, id<MTLBuffer> weight, uint32_t batch) {
    id<MTLComputeCommandEncoder> e = begin(command, r->model->rms);
    [e setBuffer:r->rows offset:offset atIndex:0];
    [e setBuffer:output offset:0 atIndex:1];
    [e setBuffer:weight offset:0 atIndex:2];
    struct { uint32_t width; float epsilon; } config = {r->model->d.hidden, r->model->d.epsilon};
    [e setBytes:&config length:sizeof(config) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(ASR_NORM_THREADS, 1, 1)];
    [e endEncoding];
}

// Match PrefillOutput in prefill.metal.h.
typedef enum { STORE_HALF, STORE_VALUE, ADD_RESIDUAL, STORE_GATE, APPLY_SWIGLU } PrefillOutput;

static void prefill_project(id<MTLCommandBuffer> command, AsrRequest *r, id<MTLBuffer> input,
                            id<MTLBuffer> output, id<MTLBuffer> weight, id<MTLBuffer> residual,
                            uint32_t input_width, uint32_t output_width, uint32_t batch, PrefillOutput mode) {
    id<MTLComputeCommandEncoder> e = begin(command, r->model->prefill);
    [e setBuffer:input offset:0 atIndex:0];
    [e setBuffer:weight offset:0 atIndex:1];
    [e setBuffer:output offset:0 atIndex:2];
    [e setBuffer:residual offset:0 atIndex:3];
    [e setBuffer:r->prefill_gate offset:0 atIndex:4];
    uint32_t config[] = {input_width, output_width, batch, mode, r->model->d.head_dim, r->capacity, r->position};
    [e setBytes:config length:sizeof(config) atIndex:5];
    MTLSize groups = MTLSizeMake((output_width + ASR_PROJECTION_COLS - 1) / ASR_PROJECTION_COLS,
                                 (batch + r->model->prefill_rows - 1) / r->model->prefill_rows, 1);
    [e dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(ASR_PROJECTION_THREADS, 1, 1)];
    [e endEncoding];
}

static void qkv(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger layer, uint32_t batch) {
    AsrWeights *m = r->model;
    AsrDimensions d = m->d;
    NSUInteger w = layer * LAYER_WEIGHTS;
    uint32_t qw = d.query_heads * d.head_dim, kvw = d.kv_heads * d.head_dim;
    if (batch > ASR_MATVEC_BATCH) {
        prefill_project(command, r, r->norm, r->query, m->weights[w + Q], r->rows, d.hidden, qw, batch, STORE_HALF);
        prefill_project(command, r, r->norm, r->key, m->weights[w + K], r->rows, d.hidden, kvw, batch, STORE_HALF);
        prefill_project(command, r, r->norm, r->values[layer], m->weights[w + V], r->rows, d.hidden, kvw, batch, STORE_VALUE);
        return;
    }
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
    dispatch(e, (qw + 2 * kvw) / 4 * 32, 256);
}

static void rotary(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger layer, uint32_t batch) {
    AsrWeights *m = r->model;
    AsrDimensions d = m->d;
    NSUInteger w = layer * LAYER_WEIGHTS;
    id<MTLComputeCommandEncoder> e = begin(command, m->qk);
    [e setBuffer:r->query offset:0 atIndex:0];
    [e setBuffer:r->key offset:0 atIndex:1];
    [e setBuffer:m->weights[w + Q_NORM] offset:0 atIndex:2];
    [e setBuffer:m->weights[w + K_NORM] offset:0 atIndex:3];
    [e setBuffer:r->cosines offset:0 atIndex:4];
    [e setBuffer:r->sines offset:0 atIndex:5];
    [e setBuffer:r->keys[layer] offset:0 atIndex:6];
    struct { uint32_t query_heads, kv_heads, head_dim; float epsilon; uint32_t capacity, position; } config = {
        d.query_heads, d.kv_heads, d.head_dim, d.epsilon, r->capacity, r->position
    };
    [e setBytes:&config length:sizeof(config) atIndex:7];
    dispatch(e, batch * d.query_heads * 32, 256);
}

static void attend(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger layer, uint32_t batch) {
    AsrWeights *m = r->model;
    AsrDimensions d = m->d;
    for (uint32_t row = 0; row < batch; row += ASR_ATTENTION_ROWS) {
        uint32_t rows = MIN(batch - row, ASR_ATTENTION_ROWS);
        uint32_t splits = split_count(r->position + row + rows);
        uint32_t config[] = {d.query_heads, d.kv_heads, r->capacity, r->position, row, rows, splits};
        id<MTLComputeCommandEncoder> e = begin(command, m->attention_partial);
        [e setBuffer:r->query offset:0 atIndex:0];
        [e setBuffer:r->keys[layer] offset:0 atIndex:1];
        [e setBuffer:r->values[layer] offset:0 atIndex:2];
        [e setBuffer:r->partials offset:0 atIndex:3];
        [e setBytes:config length:sizeof(config) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(rows, d.query_heads, splits) threadsPerThreadgroup:MTLSizeMake(ASR_ATTENTION_KEYS, 1, 1)];
        [e endEncoding];

        e = begin(command, m->attention_combine);
        [e setBuffer:r->partials offset:0 atIndex:0];
        [e setBuffer:r->context offset:0 atIndex:1];
        [e setBytes:config length:sizeof(config) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(rows, d.query_heads, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [e endEncoding];
    }
}

static void project(id<MTLCommandBuffer> command, AsrRequest *r, id<MTLBuffer> input,
                    id<MTLBuffer> residual, id<MTLBuffer> output, id<MTLBuffer> weight,
                    uint32_t input_width, BOOL add_residual, uint32_t batch) {
    uint32_t output_width = r->model->d.hidden;
    if (batch > ASR_MATVEC_BATCH) {
        prefill_project(command, r, input, output, weight, residual, input_width, output_width,
                        batch, add_residual ? ADD_RESIDUAL : STORE_HALF);
        return;
    }
    id<MTLComputeCommandEncoder> e = begin(command, r->model->projection);
    [e setBuffer:input offset:0 atIndex:0];
    [e setBuffer:residual offset:0 atIndex:1];
    [e setBuffer:output offset:0 atIndex:2];
    [e setBuffer:weight offset:0 atIndex:3];
    uint32_t config[] = {input_width, output_width, add_residual, batch};
    [e setBytes:config length:sizeof(config) atIndex:4];
    dispatch(e, ((output_width + 3) / 4) * 32, 256);
}

static void feed_forward(id<MTLCommandBuffer> command, AsrRequest *r, NSUInteger w, uint32_t batch) {
    AsrWeights *m = r->model;
    uint32_t hidden = m->d.hidden, intermediate = m->d.intermediate;
    id<MTLComputeCommandEncoder> e = begin(command, m->residual);
    [e setBuffer:r->next offset:0 atIndex:0];
    [e setBuffer:r->rows offset:0 atIndex:1];
    [e setBuffer:r->norm offset:0 atIndex:2];
    [e setBuffer:m->weights[w + POST_NORM] offset:0 atIndex:3];
    struct { uint32_t width; float epsilon; } norm = {hidden, m->d.epsilon};
    [e setBytes:&norm length:sizeof(norm) atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(batch, 1, 1) threadsPerThreadgroup:MTLSizeMake(ASR_NORM_THREADS, 1, 1)];
    [e endEncoding];
    if (batch > ASR_MATVEC_BATCH) {
        prefill_project(command, r, r->norm, r->mlp_out, m->weights[w + GATE], r->rows, hidden, intermediate, batch, STORE_GATE);
        prefill_project(command, r, r->norm, r->mlp_out, m->weights[w + UP], r->rows, hidden, intermediate, batch, APPLY_SWIGLU);
    } else {
        e = begin(command, m->mlp);
        [e setBuffer:r->norm offset:0 atIndex:0];
        [e setBuffer:r->mlp_out offset:0 atIndex:1];
        [e setBuffer:m->weights[w + GATE] offset:0 atIndex:2];
        [e setBuffer:m->weights[w + UP] offset:0 atIndex:3];
        uint32_t config[] = {hidden, intermediate, 0, batch};
        [e setBytes:config length:sizeof(config) atIndex:4];
        dispatch(e, ((intermediate + 3) / 4) * 32, 256);
    }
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
                r->position + batch > r->capacity || batch > r->batch_capacity ||
                (batch > 1 && r->position + batch > r->prompt_length)) {
                return fail(@"invalid Qwen3-ASR input chunk");
            }
            size_t rope_bytes = (size_t)batch * d.head_dim * 2;
            // The previous forward call completed before these shared staging
            // buffers can be reused by the CPU.
            memcpy(r->cosines.contents, cosines, rope_bytes);
            memcpy(r->sines.contents, sines, rope_bytes);
            id<MTLCommandBuffer> command = [m->queue commandBuffer];
            if (!command) return fail(@"failed to allocate Qwen3-ASR command buffer");
            NSUInteger tail = (NSUInteger)d.layers * LAYER_WEIGHTS;
            if (ids != NULL) {
                memcpy(r->input.contents, ids, batch * sizeof(uint32_t));
                id<MTLComputeCommandEncoder> e = begin(command, m->gather);
                [e setBuffer:m->weights[tail + 2] offset:0 atIndex:0];
                [e setBuffer:r->input offset:0 atIndex:1];
                [e setBuffer:r->rows offset:0 atIndex:2];
                [e setBytes:&d.hidden length:sizeof(d.hidden) atIndex:3];
                dispatch(e, (NSUInteger)batch * d.hidden, 256);
            } else {
                size_t bytes = (size_t)d.hidden * batch * 2;
                memcpy(r->input.contents, audio, bytes);
                id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
                if (!blit) return fail(@"failed to stage Qwen3-ASR encoder vectors");
                [blit copyFromBuffer:r->input sourceOffset:0 toBuffer:r->rows destinationOffset:0 size:bytes];
                [blit endEncoding];
            }
            for (NSUInteger layer = 0; layer < d.layers; ++layer) {
                NSUInteger w = layer * LAYER_WEIGHTS;
                rmsnorm(command, r, 0, r->norm, m->weights[w + INPUT_NORM], batch);
                qkv(command, r, layer, batch);
                rotary(command, r, layer, batch);
                attend(command, r, layer, batch);
                project(command, r, r->context, r->rows, r->next, m->weights[w + O], d.query_heads * d.head_dim, NO, batch);
                feed_forward(command, r, w, batch);
            }
            if (read_logits) {
                rmsnorm(command, r, (NSUInteger)(batch - 1) * d.hidden * 2, r->last_norm, m->weights[tail], 1);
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

static size_t cached_row_bytes(AsrDimensions d) { return (size_t)d.head_dim * 2; }

uint64_t synapse_qwen3_asr_prefix_bytes(const AsrDimensions *d, uint32_t rows) {
    return 2ull * d->layers * d->kv_heads * rows * cached_row_bytes(*d);
}

// Copies the first `rows` rows of every cache, from a request to `p` or back. A
// request's rows of one head lie `capacity` rows apart, the kept ones `p->rows`.
static int copy_prefix(AsrRequest *r, AsrPrefix *p, uint32_t rows, BOOL keep) {
    AsrDimensions d = r->model->d;
    id<MTLCommandBuffer> command = [r->model->queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    if (!blit) return fail(@"failed to copy Qwen3-ASR KV rows");
    const size_t row = cached_row_bytes(d);
    size_t kept = 0;
    for (uint32_t layer = 0; layer < d.layers; ++layer) {
        for (id<MTLBuffer> cache in @[r->keys[layer], r->values[layer]]) {
            for (uint32_t head = 0; head < d.kv_heads; ++head, kept += p->rows * row) {
                const size_t own = (size_t)head * r->capacity * row;
                if (keep) {
                    [blit copyFromBuffer:cache sourceOffset:own toBuffer:p->cache destinationOffset:kept size:rows * row];
                } else {
                    [blit copyFromBuffer:p->cache sourceOffset:kept toBuffer:cache destinationOffset:own size:rows * row];
                }
            }
        }
    }
    [blit endEncoding];
    return complete(command) ? 0 : -1;
}

// Keeps the first `rows` rows that the request has calculated.
void *synapse_qwen3_asr_keep_prefix(void *raw, uint32_t rows) {
    @autoreleasepool {
        @try {
            AsrRequest *r = (__bridge AsrRequest *)raw;
            if (rows == 0 || rows > r->position) {
                fail(@"Qwen3-ASR keeps only rows that it has calculated");
                return NULL;
            }
            AsrPrefix *p = [AsrPrefix new];
            p->model = r->model;
            p->rows = rows;
            p->cache = temporary(r->model, synapse_qwen3_asr_prefix_bytes(&r->model->d, rows));
            if (p->cache == nil) {
                fail(@"failed to allocate the kept Qwen3-ASR prompt");
                return NULL;
            }
            return copy_prefix(r, p, rows, YES) == 0 ? (__bridge_retained void *)p : NULL;
        } @catch (NSException *exception) {
            fail(exception.reason);
            return NULL;
        }
    }
}

// Starts a new request with the first `rows` kept rows instead of calculating them.
int synapse_qwen3_asr_use_prefix(void *raw, void *raw_prefix, uint32_t rows) {
    @autoreleasepool {
        @try {
            AsrRequest *r = (__bridge AsrRequest *)raw;
            AsrPrefix *p = (__bridge AsrPrefix *)raw_prefix;
            if (r->position != 0 || p->model != r->model || rows > p->rows || rows >= r->prompt_length) {
                return fail(@"invalid kept Qwen3-ASR prompt");
            }
            if (copy_prefix(r, p, rows, NO) != 0) return -1;
            r->position = rows;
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
