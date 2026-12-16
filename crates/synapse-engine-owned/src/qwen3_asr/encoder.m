#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { MEL = 128, WINDOW = 100, AUDIO_ROWS = 13, CONV_BATCH = 16,
       QUERY_TILE = 128, CHANNELS = 480, HIDDEN = 1024, OUTPUT = 2048, HEADS = 16,
       HEAD_DIM = HIDDEN / HEADS };

@interface AudioPlan : NSObject
@property(nonatomic, strong) NSString *stage;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) NSMutableDictionary<NSString *, MPSGraphTensor *> *inputs;
@property(nonatomic, strong) NSMutableDictionary<NSString *, NSString *> *inputNames;
@property(nonatomic, strong) NSMutableSet<NSString *> *weightInputs;
@property(nonatomic, strong) NSArray<MPSGraphTensor *> *outputs;
@property(nonatomic, strong) MPSGraphExecutable *executable;
@end
@implementation AudioPlan
@end

@interface AudioEncoder : NSObject
@property(nonatomic, strong) id<MTLDevice> device;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@property(nonatomic, strong) NSMutableDictionary<NSString *, MPSGraphTensorData *> *weights;
@property(nonatomic, strong) NSMutableDictionary<NSString *, AudioPlan *> *plans;
@property(nonatomic, strong) MPSGraphTensorData *positions;
@property(nonatomic) uint64_t weightBytes;
@end
@implementation AudioEncoder
@end

@interface AudioRequest : NSObject
@property(nonatomic, strong) AudioEncoder *model;
@property(nonatomic, strong) MPSGraphTensorData *hidden;
@property(nonatomic, strong) MPSGraphTensorData *keyMask;
@property(nonatomic, strong) id<MTLBuffer> query, key, value, context, tileQuery, tileContext;
@property(nonatomic) NSUInteger rows, rung, tile;
@end
@implementation AudioRequest
@end

static _Thread_local char audioError[1024];

static id<MTLBuffer> buffer(AudioEncoder *model, NSUInteger size, MTLResourceOptions mode);
static void complete(id<MTLCommandBuffer> command, id<MTLBlitCommandEncoder> blit);

static int fail(NSException *exception) {
    snprintf(audioError, sizeof(audioError), "%s", exception.reason.UTF8String ?: "Qwen3-ASR audio graph failed");
    return -1;
}
const char *synapse_asr_encoder_error(void) { return audioError; }

static MPSGraphTensorData *tensor(AudioEncoder *model, const float *bytes, MPSShape *shape) {
    NSUInteger size = sizeof(float);
    for (NSNumber *n in shape) size *= n.unsignedIntegerValue;
    id<MTLBuffer> data = [model.device newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
    if (!data) [NSException raise:@"Qwen3-ASR" format:@"failed to allocate audio graph tensor %@", shape];
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:data shape:shape dataType:MPSDataTypeFloat32];
}

void *synapse_asr_encoder_new(void) {
    @autoreleasepool { @try {
        AudioEncoder *model = [AudioEncoder new];
        model.device = MTLCreateSystemDefaultDevice();
        model.queue = [model.device newCommandQueue];
        if (!model.queue) [NSException raise:@"Qwen3-ASR" format:@"no Metal audio command queue"];
        model.weights = [NSMutableDictionary new];
        model.plans = [NSMutableDictionary new];
        float positions[AUDIO_ROWS][HIDDEN];
        float increment = (float)(log(10000.0) / (HIDDEN / 2 - 1));
        for (NSUInteger row = 0; row < AUDIO_ROWS; ++row) {
            for (NSUInteger dim = 0; dim < HIDDEN / 2; ++dim) {
                float angle = (float)row * expf(-increment * (float)dim);
                positions[row][dim] = sinf(angle);
                positions[row][dim + HIDDEN / 2] = cosf(angle);
            }
        }
        model.positions = tensor(model, &positions[0][0], @[@(AUDIO_ROWS), @(HIDDEN)]);
        return (__bridge_retained void *)model;
    } @catch (NSException *exception) { fail(exception); return NULL; } }
}

int synapse_asr_encoder_weight(void *raw, const char *name, const uint8_t *bytes,
                               const uint32_t *dims, size_t rank) {
    @autoreleasepool { @try {
        AudioEncoder *model = (__bridge AudioEncoder *)raw;
        NSMutableArray *shape = [NSMutableArray arrayWithCapacity:rank];
        for (size_t i = 0; i < rank; ++i) [shape addObject:@(dims[i])];
        NSUInteger size = sizeof(uint16_t);
        for (size_t i = 0; i < rank; ++i) size *= dims[i];
        // A shared buffer keeps its CPU mapping resident. Persist only the
        // private Metal weight, releasing the CPU-visible staging copy here.
        id<MTLBuffer> weight = buffer(model, size, MTLResourceStorageModePrivate);
        id<MTLBuffer> staging = [model.device newBufferWithBytes:bytes length:size options:MTLResourceStorageModeShared];
        if (!staging) [NSException raise:@"Qwen3-ASR" format:@"failed to stage audio weight %s", name];
        id<MTLCommandBuffer> command = [model.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:weight destinationOffset:0 size:size];
        complete(command, blit);
        model.weights[@(name)] = [[MPSGraphTensorData alloc] initWithMTLBuffer:weight shape:shape dataType:MPSDataTypeFloat16];
        model.weightBytes += weight.allocatedSize;
        return 0;
    } @catch (NSException *exception) { return fail(exception); } }
}

uint64_t synapse_asr_encoder_weight_bytes(void *raw) {
    return ((__bridge AudioEncoder *)raw).weightBytes;
}
uint64_t synapse_asr_encoder_device_bytes(void) {
    @autoreleasepool { return MTLCreateSystemDefaultDevice().currentAllocatedSize; }
}

static AudioPlan *plan(NSString *stage) {
    AudioPlan *p = [AudioPlan new];
    p.stage = stage;
    p.graph = [MPSGraph new];
    p.inputs = [NSMutableDictionary new];
    p.inputNames = [NSMutableDictionary new];
    p.weightInputs = [NSMutableSet new];
    return p;
}
static MPSGraphTensor *input(AudioPlan *p, NSString *name, MPSShape *shape, MPSDataType type) {
    // The executable canonicalizes dots in operation names to underscores.
    // Give it an already canonical name and keep the parameter name separate.
    NSString *binding = [name stringByReplacingOccurrencesOfString:@"." withString:@"_"];
    if (p.inputNames[binding]) [NSException raise:@"Qwen3-ASR" format:@"duplicate audio binding %@", binding];
    MPSGraphTensor *t = [p.graph placeholderWithShape:shape dataType:type name:binding];
    p.inputs[name] = t;
    p.inputNames[binding] = name;
    return t;
}
static MPSGraphTensor *weight(AudioPlan *p, NSString *name, MPSShape *shape) {
    [p.weightInputs addObject:name];
    // Keep only private f16 weights resident. Every encoder activation and
    // reduction is f32; the decoder rounds audio vectors at its input boundary.
    return [p.graph castTensor:input(p, name, shape, MPSDataTypeFloat16) toType:MPSDataTypeFloat32 name:nil];
}
static MPSGraphTensor *scalar(MPSGraph *g, double x) {
    return [g constantWithScalar:x dataType:MPSDataTypeFloat32];
}
static MPSGraphTensor *add(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b) {
    return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
}
static MPSGraphTensor *mul(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b) {
    return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
}
static MPSGraphTensor *mm(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b) {
    return [g matrixMultiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
}
static MPSGraphTensor *reshape(MPSGraph *g, MPSGraphTensor *x, MPSShape *shape) {
    return [g reshapeTensor:x withShape:shape name:nil];
}
static void check_shape(MPSGraphTensor *tensor, MPSShape *shape, NSString *stage) {
    if (![tensor.shape isEqualToArray:shape])
        [NSException raise:@"Qwen3-ASR" format:@"%@ has shape %@, expected %@", stage, tensor.shape, shape];
}
static MPSGraphTensor *linear(AudioPlan *p, MPSGraphTensor *x, NSString *name,
                             NSUInteger in, NSUInteger out, BOOL bias) {
    MPSGraph *g = p.graph;
    MPSGraphTensor *w = weight(p, [name stringByAppendingString:@".weight"], @[@(out), @(in)]);
    x = mm(g, x, [g transposeTensor:w dimension:0 withDimension:1 name:nil]);
    if (bias) x = add(g, x, weight(p, [name stringByAppendingString:@".bias"], @[@(out)]));
    return x;
}
static MPSGraphTensor *norm(AudioPlan *p, MPSGraphTensor *x, NSString *name) {
    MPSGraph *g = p.graph;
    MPSGraphTensor *mean = [g meanOfTensor:x axes:@[@2] name:nil];
    x = [g subtractionWithPrimaryTensor:x secondaryTensor:mean name:nil];
    MPSGraphTensor *var = [g meanOfTensor:mul(g, x, x) axes:@[@2] name:nil];
    MPSGraphTensor *den = [g squareRootWithTensor:add(g, var, scalar(g, 1e-5)) name:nil];
    x = [g divisionWithPrimaryTensor:x secondaryTensor:den name:nil];
    x = mul(g, x, weight(p, [name stringByAppendingString:@".weight"], @[@(HIDDEN)]));
    return add(g, x, weight(p, [name stringByAppendingString:@".bias"], @[@(HIDDEN)]));
}
static MPSGraphTensor *gelu(MPSGraph *g, MPSGraphTensor *x) {
    MPSGraphTensor *erf = [g erfWithTensor:mul(g, x, scalar(g, M_SQRT1_2)) name:nil];
    return mul(g, mul(g, x, scalar(g, 0.5)), add(g, scalar(g, 1.0), erf));
}

static MPSGraphTensor *conv(AudioPlan *p, MPSGraphTensor *x, NSUInteger stage) {
    MPSGraph *g = p.graph;
    MPSGraphConvolution2DOpDescriptor *d = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:2 strideInY:2 dilationRateInX:1 dilationRateInY:1 groups:1
        paddingLeft:1 paddingRight:1 paddingTop:1 paddingBottom:1 paddingStyle:MPSGraphPaddingStyleExplicit
        dataLayout:MPSGraphTensorNamedDataLayoutNCHW weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    NSString *prefix = [NSString stringWithFormat:@"conv2d%lu", (unsigned long)stage];
    MPSGraphTensor *w = weight(p, [prefix stringByAppendingString:@".weight"], @[@(CHANNELS), @(stage == 1 ? 1 : CHANNELS), @3, @3]);
    MPSGraphTensor *b = weight(p, [prefix stringByAppendingString:@".bias"], @[@(CHANNELS)]);
    x = [g convolution2DWithSourceTensor:x weightsTensor:w descriptor:d name:nil];
    return gelu(g, add(g, x, reshape(g, b, @[@1, @(CHANNELS), @1, @1])));
}

static AudioPlan *subsample(NSUInteger count) {
    AudioPlan *p = plan(@"subsample");
    MPSGraph *g = p.graph;
    MPSGraphTensor *x = input(p, @"mel", @[@(count), @1, @(MEL), @(WINDOW)], MPSDataTypeFloat32);
    x = mul(g, conv(p, x, 1), input(p, @"conv1_mask", @[@1, @1, @1, @50], MPSDataTypeFloat32));
    x = mul(g, conv(p, x, 2), input(p, @"conv2_mask", @[@1, @1, @1, @25], MPSDataTypeFloat32));
    x = conv(p, x, 3);
    x = [g transposeTensor:x permutation:@[@0, @3, @1, @2] name:nil];
    x = reshape(g, x, @[@(count), @(AUDIO_ROWS), @(CHANNELS * (MEL / 8))]);
    x = linear(p, x, @"conv_out", CHANNELS * (MEL / 8), HIDDEN, NO);
    // Positions start at zero for every convolution window, not every attention segment.
    x = add(g, x, input(p, @"positions", @[@(AUDIO_ROWS), @(HIDDEN)], MPSDataTypeFloat32));
    p.outputs = @[reshape(g, x, @[@(count), @(AUDIO_ROWS), @(HIDDEN)])];
    return p;
}

static MPSGraphTensor *heads(AudioPlan *p, MPSGraphTensor *x, NSString *projection, NSUInteger rows) {
    MPSGraph *g = p.graph;
    x = linear(p, x, projection, HIDDEN, HIDDEN, YES);
    x = reshape(g, x, @[@(rows), @(HEADS), @(HEAD_DIM)]);
    NSString *outputName = [projection stringByReplacingOccurrencesOfString:@"." withString:@"_"];
    return [g transposeTensor:x dimension:0 withDimension:1 name:outputName];
}

static AudioPlan *qkv_plan(NSUInteger rows) {
    AudioPlan *p = plan(@"qkv");
    MPSGraphTensor *residual = input(p, @"hidden", @[@1, @(rows), @(HIDDEN)], MPSDataTypeFloat32);
    MPSGraphTensor *x = norm(p, residual, @"layer.self_attn_layer_norm");
    p.outputs = @[heads(p, x, @"layer.self_attn.q_proj", rows),
                  heads(p, x, @"layer.self_attn.k_proj", rows),
                  heads(p, x, @"layer.self_attn.v_proj", rows)];
    return p;
}

static AudioPlan *attention_plan(NSUInteger rows, NSUInteger tile) {
    AudioPlan *p = plan(@"attention");
    MPSGraph *g = p.graph;
    MPSShape *shape = @[@(HEADS), @(rows), @(HEAD_DIM)];
    MPSShape *tileShape = @[@(HEADS), @(tile), @(HEAD_DIM)];
    MPSShape *scoreShape = @[@(HEADS), @(tile), @(rows)];
    MPSGraphTensor *q = input(p, @"query", tileShape, MPSDataTypeFloat32);
    MPSGraphTensor *k = input(p, @"key", shape, MPSDataTypeFloat32);
    MPSGraphTensor *v = input(p, @"value", shape, MPSDataTypeFloat32);
    // Each query tile attends to the entire valid audio sequence. The eager
    // reference doesn't use the segmentation metadata passed to flash attention.
    // Scores occupy HEADS * tile * rows, never HEADS * rows * rows for long audio.
    MPSGraphTensor *kt = [g transposeTensor:k dimension:1 withDimension:2 name:nil];
    check_shape(kt, @[@(HEADS), @(HEAD_DIM), @(rows)], @"transposed attention keys");
    MPSGraphTensor *scores = mm(g, q, kt);
    check_shape(scores, scoreShape, @"attention scores");
    scores = mul(g, scores, scalar(g, 0.125));
    scores = add(g, scores, input(p, @"key_mask", @[@1, @1, @(rows)], MPSDataTypeFloat32));
    scores = reshape(g, scores, @[@(HEADS * tile), @(rows)]);
    MPSGraphTensor *probabilities = [g softMaxWithTensor:scores axis:1 name:nil];
    probabilities = reshape(g, probabilities, scoreShape);
    // MPSGraph does not always infer a result shape through the softmax and
    // batched matmul. The preallocated Metal destination has this exact layout.
    p.outputs = @[reshape(g, mm(g, probabilities, v), tileShape)];
    return p;
}

static AudioPlan *layer_tail(NSUInteger rows) {
    AudioPlan *p = plan(@"layer_tail");
    MPSGraph *g = p.graph;
    MPSGraphTensor *residual = input(p, @"hidden", @[@1, @(rows), @(HIDDEN)], MPSDataTypeFloat32);
    MPSGraphTensor *x = input(p, @"context", @[@(HEADS), @(rows), @(HEAD_DIM)], MPSDataTypeFloat32);
    x = [g transposeTensor:x dimension:0 withDimension:1 name:nil];
    x = reshape(g, x, @[@1, @(rows), @(HIDDEN)]);
    x = linear(p, x, @"layer.self_attn.out_proj", HIDDEN, HIDDEN, YES);
    residual = add(g, residual, x);
    x = norm(p, residual, @"layer.final_layer_norm");
    x = gelu(g, linear(p, x, @"layer.fc1", HIDDEN, 4096, YES));
    x = linear(p, x, @"layer.fc2", 4096, HIDDEN, YES);
    p.outputs = @[reshape(g, add(g, residual, x), @[@1, @(rows), @(HIDDEN)])];
    return p;
}

static AudioPlan *project(NSUInteger rows) {
    AudioPlan *p = plan(@"project");
    MPSGraph *g = p.graph;
    MPSGraphTensor *x = input(p, @"hidden", @[@1, @(rows), @(HIDDEN)], MPSDataTypeFloat32);
    x = norm(p, x, @"ln_post");
    x = gelu(g, linear(p, x, @"proj1", HIDDEN, HIDDEN, YES));
    p.outputs = @[reshape(g, linear(p, x, @"proj2", HIDDEN, OUTPUT, YES), @[@1, @(rows), @(OUTPUT)])];
    return p;
}

static NSString *weight_name(NSString *name, NSUInteger layer) {
    if (![name hasPrefix:@"layer."]) return name;
    return [NSString stringWithFormat:@"layers.%lu.%@", (unsigned long)layer, [name substringFromIndex:6]];
}

static NSString *parameter_name(AudioPlan *p, NSString *binding) {
    NSString *name = p.inputNames[binding];
    if (!name) [NSException raise:@"Qwen3-ASR" format:@"unknown audio graph feed %@", binding];
    return name;
}

static void check_static_outputs(AudioPlan *p) {
    for (MPSGraphTensor *output in p.outputs) {
        if (output.dataType != MPSDataTypeFloat32) [NSException raise:@"Qwen3-ASR" format:@"%@ graph output must be f32", p.stage];
        if (!output.shape.count) [NSException raise:@"Qwen3-ASR" format:@"%@ graph has no output shape", p.stage];
        for (NSNumber *n in output.shape) {
            if (n.integerValue <= 0) [NSException raise:@"Qwen3-ASR" format:@"%@ graph has non-static output %@", p.stage, output.shape];
        }
    }
}

// CPU-only binding check: build the real graphs without compiling or executing
// them, and resolve their feed names against the loader's f16 tensor inventory.
int synapse_asr_encoder_check_feeds(const uint8_t *inventory, size_t length) {
    @autoreleasepool { @try {
        NSDictionary *shapes = [NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:inventory length:length] options:0 error:NULL];
        NSMutableSet *resolved = [NSMutableSet new];
        for (AudioPlan *p in @[subsample(1), qkv_plan(16), attention_plan(16, 16), layer_tail(16), project(16)]) {
            check_static_outputs(p);
            for (NSString *parameter in p.inputs) {
                MPSGraphTensor *t = p.inputs[parameter];
                NSString *binding = [t.operation.name stringByReplacingOccurrencesOfString:@"." withString:@"_"];
                NSString *name = parameter_name(p, binding);
                if (![name isEqualToString:parameter]) [NSException raise:@"Qwen3-ASR" format:@"wrong binding for %@", parameter];
                BOOL isWeight = [p.weightInputs containsObject:name];
                if (t.dataType != (isWeight ? MPSDataTypeFloat16 : MPSDataTypeFloat32))
                    [NSException raise:@"Qwen3-ASR" format:@"unexpected audio graph input type for %@", name];
                if (!isWeight) continue;
                NSUInteger layers = [name hasPrefix:@"layer."] ? 24 : 1;
                for (NSUInteger layer = 0; layer < layers; ++layer) {
                    NSString *actual = weight_name(name, layer);
                    if (![shapes[actual] isEqualToArray:t.shape])
                        [NSException raise:@"Qwen3-ASR" format:@"no loaded tensor matches %@ with shape %@", actual, t.shape];
                    [resolved addObject:actual];
                }
            }
        }
        if (resolved.count != shapes.count) [NSException raise:@"Qwen3-ASR" format:@"unused audio weights in inventory"];
        return 0;
    } @catch (NSException *exception) { return fail(exception); } }
}

static MPSGraphTensorData *run(AudioEncoder *model, AudioPlan *p,
                              NSDictionary<NSString *, MPSGraphTensorData *> *dynamic,
                              NSUInteger layer, NSArray<MPSGraphTensorData *> *destinations) {
    NSMutableDictionary *values = [NSMutableDictionary new];
    for (NSString *name in p.inputs) {
        NSString *real = weight_name(name, layer);
        MPSGraphTensorData *value = dynamic[name] ?: model.weights[real];
        if (!value || ![value.shape isEqualToArray:p.inputs[name].shape] || value.dataType != p.inputs[name].dataType)
            [NSException raise:@"Qwen3-ASR" format:@"missing or invalid audio graph input %@", real];
        values[name] = value;
    }
    if (!p.executable) {
        check_static_outputs(p);
        NSMutableDictionary *types = [NSMutableDictionary new];
        for (NSString *name in p.inputs) {
            MPSGraphTensor *t = p.inputs[name];
            types[t] = [[MPSGraphShapedType alloc] initWithShape:t.shape dataType:t.dataType];
        }
        MPSGraphCompilationDescriptor *d = [MPSGraphCompilationDescriptor new];
        d.optimizationLevel = MPSGraphOptimizationLevel0;
        d.waitForCompilationCompletion = YES;
        MPSGraphDevice *device = [MPSGraphDevice deviceWithMTLDevice:model.device];
        p.executable = [p.graph compileWithDevice:device feeds:types targetTensors:p.outputs
                                 targetOperations:nil compilationDescriptor:d];
        NSMutableArray *orderedTypes = [NSMutableArray new];
        for (MPSGraphTensor *t in p.executable.feedTensors) {
            MPSGraphShapedType *type = types[t] ?: types[p.inputs[parameter_name(p, t.operation.name)]];
            if (!type) [NSException raise:@"Qwen3-ASR" format:@"unknown audio graph feed %@", t.operation.name];
            [orderedTypes addObject:type];
        }
        [p.executable specializeWithDevice:device inputTypes:orderedTypes compilationDescriptor:d];
        p.executable.options = MPSGraphOptionsSynchronizeResults;
    }
    NSMutableArray *feeds = [NSMutableArray new];
    for (MPSGraphTensor *t in p.executable.feedTensors) {
        MPSGraphTensorData *value = values[parameter_name(p, t.operation.name)];
        if (!value) [NSException raise:@"Qwen3-ASR" format:@"unknown audio graph feed %@", t.operation.name];
        [feeds addObject:value];
    }
    NSMutableArray *ordered = nil;
    if (destinations) {
        ordered = [NSMutableArray new];
        for (MPSGraphTensor *t in p.executable.targetTensors) {
            NSUInteger index = [p.outputs indexOfObject:t];
            if (index == NSNotFound)
                for (NSUInteger i = 0; i < p.outputs.count; ++i) {
                    if ([p.outputs[i].operation.name isEqualToString:t.operation.name]) { index = i; break; }
                }
            if (index == NSNotFound && destinations.count == 1) index = 0;
            if (index == NSNotFound) [NSException raise:@"Qwen3-ASR" format:@"unknown audio graph result %@", t.operation.name];
            [ordered addObject:destinations[index]];
        }
        if (ordered.count != destinations.count) [NSException raise:@"Qwen3-ASR" format:@"missing audio graph destinations"];
    }
    MPSGraphTensorData *result = [[p.executable runWithMTLCommandQueue:model.queue inputsArray:feeds
                                                               resultsArray:ordered executionDescriptor:nil] firstObject];
    if (!result) [NSException raise:@"Qwen3-ASR" format:@"audio graph returned no result"];
    return result;
}

static NSString *plan_key(NSString *stage, NSUInteger size) {
    return [NSString stringWithFormat:@"%@/%lu", stage, (unsigned long)size];
}

static NSUInteger subsample_batch(AudioEncoder *model, const float *mel, NSUInteger frames,
                                   NSUInteger first, NSUInteger count, float *hidden) {
    NSMutableData *packed = [NSMutableData dataWithLength:count * MEL * WINDOW * sizeof(float)];
    float *melOut = packed.mutableBytes;
    NSUInteger kept = 0;
    for (NSUInteger j = 0; j < count; ++j) {
        NSUInteger start = first + j * WINDOW;
        NSUInteger width = MIN(WINDOW, frames - start);
        NSUInteger block = j * MEL * WINDOW;
        for (NSUInteger t = 0; t < width; ++t) {
            for (NSUInteger f = 0; f < MEL; ++f) melOut[block + f * WINDOW + t] = mel[(start + t) * MEL + f];
        }
        kept += (width + 7) / 8;
    }
    // The reference pads chunks to the longest chunk in the utterance. When
    // there is only one short chunk, enforce that shorter convolution extent
    // between stages so padded outputs (including their biases) cannot leak in.
    NSUInteger extent = MIN(frames, WINDOW);
    float mask1[50], mask2[25];
    for (NSUInteger i = 0; i < 50; ++i) mask1[i] = i < (extent + 1) / 2;
    for (NSUInteger i = 0; i < 25; ++i) mask2[i] = i < (extent + 3) / 4;
    NSString *key = plan_key(@"subsample", count);
    AudioPlan *p = model.plans[key];
    if (!p) model.plans[key] = p = subsample(count);
    MPSGraphTensorData *data = run(model, p, @{
        @"mel": tensor(model, melOut, @[@(count), @1, @(MEL), @(WINDOW)]),
        @"positions": model.positions,
        @"conv1_mask": tensor(model, mask1, @[@1, @1, @1, @50]),
        @"conv2_mask": tensor(model, mask2, @[@1, @1, @1, @25]),
    }, 0, nil);
    // The only discarded rows are at the end of the last window.
    NSMutableData *readback = [NSMutableData dataWithLength:count * AUDIO_ROWS * HIDDEN * sizeof(float)];
    [data.mpsndarray readBytes:readback.mutableBytes strideBytes:NULL];
    memcpy(hidden, readback.bytes, kept * HIDDEN * sizeof(float));
    return kept;
}

static id<MTLBuffer> buffer(AudioEncoder *model, NSUInteger size, MTLResourceOptions mode) {
    id<MTLBuffer> result = [model.device newBufferWithLength:size options:mode];
    if (!result) [NSException raise:@"Qwen3-ASR" format:@"failed to allocate audio workspace"];
    return result;
}

static void complete(id<MTLCommandBuffer> command, id<MTLBlitCommandEncoder> blit) {
    if (!blit) [NSException raise:@"Qwen3-ASR" format:@"failed to create audio blit encoder"];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        [NSException raise:@"Qwen3-ASR" format:@"audio blit failed: %@", command.error];
}

static NSUInteger audio_rows(NSUInteger frames) {
    return frames / WINDOW * AUDIO_ROWS + (frames % WINDOW + 7) / 8;
}

static NSUInteger audio_rung(NSUInteger rows) {
    NSUInteger rung = 16;
    while (rung < rows) rung *= 2;
    return rung;
}

size_t synapse_asr_encoder_rung(size_t frames) {
    return audio_rung(audio_rows(frames));
}

uint64_t synapse_asr_encoder_explicit_bytes(size_t frames) {
    NSUInteger rows = audio_rows(frames), rung = audio_rung(rows);
    NSUInteger count = MIN(CONV_BATCH, (frames + WINDOW - 1) / WINDOW);
    // The GPU mel feed copies the packed host mel. The small mask sources are
    // stack arrays; the subsampled rows are read back through a host buffer.
    NSUInteger subsample = rung * HIDDEN + 2 * count * MEL * WINDOW + 50 + 25 + count * AUDIO_ROWS * HIDDEN;
    // Count the hidden buffer, four full-row buffers, the two attention tile
    // buffers, the key mask, and the projection's host readback.
    NSUInteger encoder = 5 * rung * HIDDEN + 2 * MIN(QUERY_TILE, rung) * HIDDEN + rung;
    NSUInteger output = (rung + rows) * OUTPUT;
    return MAX(subsample, encoder + output) * sizeof(float);
}

void *synapse_asr_encoder_begin(void *raw, const float *mel, size_t frames) {
    @autoreleasepool { @try {
        AudioRequest *request = [AudioRequest new];
        AudioEncoder *model = request.model = (__bridge AudioEncoder *)raw;
        request.rows = audio_rows(frames);
        NSUInteger rung = audio_rung(request.rows);
        request.rung = rung;
        request.tile = MIN(QUERY_TILE, rung);
        NSUInteger bytes = rung * HIDDEN * sizeof(float);
        NSUInteger tileBytes = request.tile * HIDDEN * sizeof(float);
        id<MTLBuffer> hidden = buffer(model, bytes, MTLResourceStorageModeShared);
        float *hiddenRows = hidden.contents;
        memset(hiddenRows, 0, bytes);
        NSUInteger written = 0;
        for (NSUInteger first = 0; first < frames;) {
            @autoreleasepool {
                NSUInteger count = MIN(CONV_BATCH, (frames - first + WINDOW - 1) / WINDOW);
                written += subsample_batch(model, mel, frames, first, count, hiddenRows + written * HIDDEN);
                first += count * WINDOW;
            }
        }
        if (written != request.rows) [NSException raise:@"Qwen3-ASR" format:@"unexpected audio convolution row count"];
        request.hidden = [[MPSGraphTensorData alloc] initWithMTLBuffer:hidden shape:@[@1, @(rung), @(HIDDEN)] dataType:MPSDataTypeFloat32];
        NSMutableData *mask = [NSMutableData dataWithLength:rung * sizeof(float)];
        float *keys = mask.mutableBytes;
        for (NSUInteger row = written; row < rung; ++row) keys[row] = -INFINITY;
        request.keyMask = tensor(model, keys, @[@1, @1, @(rung)]);
        request.query = buffer(model, bytes, MTLResourceStorageModePrivate);
        request.key = buffer(model, bytes, MTLResourceStorageModePrivate);
        request.value = buffer(model, bytes, MTLResourceStorageModePrivate);
        request.context = buffer(model, bytes, MTLResourceStorageModePrivate);
        request.tileQuery = buffer(model, tileBytes, MTLResourceStorageModePrivate);
        request.tileContext = buffer(model, tileBytes, MTLResourceStorageModePrivate);
        // Padded query rows past the last tile remain finite in later layers.
        id<MTLCommandBuffer> command = [model.queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
        [blit fillBuffer:request.context range:NSMakeRange(0, bytes) value:0];
        complete(command, blit);
        return (__bridge_retained void *)request;
    } @catch (NSException *exception) { fail(exception); return NULL; } }
}

static MPSGraphTensorData *head_tensor(id<MTLBuffer> buffer, NSUInteger rows) {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:@[@(HEADS), @(rows), @(HEAD_DIM)]
                                               dataType:MPSDataTypeFloat32];
}

static void copy_tile(AudioRequest *r, NSUInteger start, BOOL output) {
    id<MTLCommandBuffer> command = [r.model.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    const NSUInteger rowBytes = HEAD_DIM * sizeof(float);
    const NSUInteger tileBytes = r.tile * rowBytes;
    for (NSUInteger head = 0; head < HEADS; ++head) {
        NSUInteger source = (head * r.rung + start) * rowBytes;
        NSUInteger tile = head * tileBytes;
        if (output) [blit copyFromBuffer:r.tileContext sourceOffset:tile toBuffer:r.context destinationOffset:source size:tileBytes];
        else [blit copyFromBuffer:r.query sourceOffset:source toBuffer:r.tileQuery destinationOffset:tile size:tileBytes];
    }
    complete(command, blit);
}

int synapse_asr_encoder_layer(void *raw, size_t layer) {
    @autoreleasepool { @try {
        AudioRequest *request = (__bridge AudioRequest *)raw;
        AudioEncoder *model = request.model;
        NSUInteger rung = request.rung, tile = request.tile;
        NSString *qkvKey = plan_key(@"qkv", rung), *attnKey = plan_key(@"attn", rung), *tailKey = plan_key(@"tail", rung);
        AudioPlan *qkv = model.plans[qkvKey], *attention = model.plans[attnKey], *tail = model.plans[tailKey];
        if (!qkv) model.plans[qkvKey] = qkv = qkv_plan(rung);
        if (!attention) model.plans[attnKey] = attention = attention_plan(rung, tile);
        if (!tail) model.plans[tailKey] = tail = layer_tail(rung);
        MPSGraphTensorData *q = head_tensor(request.query, rung), *k = head_tensor(request.key, rung), *v = head_tensor(request.value, rung);
        run(model, qkv, @{@"hidden": request.hidden}, layer, @[q, k, v]);
        NSDictionary *feeds = @{@"query": head_tensor(request.tileQuery, tile), @"key": k, @"value": v, @"key_mask": request.keyMask};
        NSArray *target = @[head_tensor(request.tileContext, tile)];
        for (NSUInteger start = 0; start < request.rows; start += tile) {
            @autoreleasepool {
                copy_tile(request, start, NO);
                run(model, attention, feeds, layer, target);
                copy_tile(request, start, YES);
            }
        }
        request.hidden = run(model, tail, @{@"hidden": request.hidden, @"context": head_tensor(request.context, rung)}, layer, nil);
        return 0;
    } @catch (NSException *exception) { return fail(exception); } }
}

int synapse_asr_encoder_finish(void *raw, float *output, size_t rows) {
    @autoreleasepool { @try {
        AudioRequest *request = (__bridge AudioRequest *)raw;
        AudioEncoder *model = request.model;
        if (request.rows != rows) [NSException raise:@"Qwen3-ASR" format:@"encoder row count differs from audio span"];
        NSString *key = plan_key(@"project", request.rung);
        AudioPlan *p = model.plans[key];
        if (!p) model.plans[key] = p = project(request.rung);
        MPSGraphTensorData *data = run(model, p, @{@"hidden": request.hidden}, 0, nil);
        NSMutableData *readback = [NSMutableData dataWithLength:request.rung * OUTPUT * sizeof(float)];
        [data.mpsndarray readBytes:readback.mutableBytes strideBytes:NULL];
        memcpy(output, readback.bytes, rows * OUTPUT * sizeof(float));
        return 0;
    } @catch (NSException *exception) { return fail(exception); } }
}
