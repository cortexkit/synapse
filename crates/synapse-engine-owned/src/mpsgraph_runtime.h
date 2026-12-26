#ifndef SYNAPSE_MPSGRAPH_RUNTIME_H
#define SYNAPSE_MPSGRAPH_RUNTIME_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MPSGraph.h>
#import <MetalPerformanceShadersGraph/MPSGraphExecutable.h>

typedef struct SynapseMpsRuntimeContext {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    NSMutableDictionary<NSString *, NSValue *> *plans;
    NSMutableDictionary<NSString *, id<MTLBuffer>> *static_buffers;
    NSMutableArray<id<MTLBuffer>> *resident_weights;
} SynapseMpsRuntimeContext;

typedef void (*SynapseMpsPlanFree)(void *plan);
typedef struct SynapseMpsPlanActivity {
    uint64_t sequence;
    double last_use_ms;
} SynapseMpsPlanActivity;
typedef SynapseMpsPlanActivity (*SynapseMpsPlanLastUse)(void *plan);

BOOL synapse_mps_runtime_init(SynapseMpsRuntimeContext *context);
void synapse_mps_runtime_release(SynapseMpsRuntimeContext *context, SynapseMpsPlanFree free_plan);
void *synapse_mps_cached_plan(SynapseMpsRuntimeContext *context, NSString *key);
void synapse_mps_cache_plan(SynapseMpsRuntimeContext *context, NSString *key, void *plan);
uint64_t synapse_mps_sweep_plans(SynapseMpsRuntimeContext *context, uint64_t eager_limit,
                                 double cutoff_ms, SynapseMpsPlanLastUse activity,
                                 SynapseMpsPlanFree free_plan);
BOOL synapse_mps_has_plan_for_sequence(SynapseMpsRuntimeContext *context, uint64_t sequence,
                                       SynapseMpsPlanLastUse activity);
const void *synapse_mps_upload_weight(SynapseMpsRuntimeContext *context, const void *values,
                                      NSUInteger byte_count);
id<MTLBuffer> synapse_mps_weight_buffer(SynapseMpsRuntimeContext *context, const void *values,
                                        NSUInteger byte_count);

id<MTLBuffer> synapse_mps_uncached_buffer(
    SynapseMpsRuntimeContext *context,
    const void *values,
    NSUInteger byte_count
);
id<MTLBuffer> synapse_mps_cached_static_buffer(
    SynapseMpsRuntimeContext *context,
    const void *values,
    NSUInteger byte_count
);
// Additive attention masks: 0 where a query may look at a key, -10,000 elsewhere.
// `keys` has one byte per batch row and position, 0 for padding. The values are
// written straight into the shared buffer: for an 8,192-token text a mask over all
// queries and keys takes 256 MB, and a copy in host memory would double that.
//
// Shape [batch, 1, 1, seq]: every query may look at every key that isn't padding.
id<MTLBuffer> synapse_mps_key_mask_buffer(id<MTLDevice> device, const uint8_t *keys,
                                          uint64_t batch, uint64_t seq);
// Shape [batch, 1, seq, seq]: a query looks at no key further back than `before`
// positions, and at none further ahead than `after`.
id<MTLBuffer> synapse_mps_window_mask_buffer(id<MTLDevice> device, const uint8_t *keys,
                                             uint64_t batch, uint64_t seq,
                                             uint64_t before, uint64_t after);

BOOL synapse_mps_add_feed(
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    MPSGraphTensor *tensor,
    MPSShape *shape,
    id<MTLBuffer> buffer,
    MPSDataType data_type
);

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
);
MPSGraphExecutable *synapse_mps_explicit_executable(
    MPSGraph *graph,
    id<MTLDevice> device,
    MPSGraphTensor *output,
    const char *package_path,
    NSArray<MPSGraphTensor *> **feed_tensors
);
NSArray<MPSGraphTensorData *> *synapse_mps_executable_inputs(
    NSArray<MPSGraphTensor *> *feed_tensors,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds
);

// Wall-clock split of one executable run, in milliseconds. `encode_ms` and `gpu_ms`
// are -1 unless SYNAPSE_EMBED_PROFILE_GPU=1 selected the profiling run path.
typedef struct SynapseMpsRunTiming {
    double run_ms;
    double encode_ms;
    double gpu_ms;
    int32_t command_buffers;
} SynapseMpsRunTiming;

// Whether MPSGraph calculates an attention right whose score table is larger than
// 2 GB. On macOS 15 it returns wrong numbers and no error (measured on 15.8: right
// at 1.8 GB, wrong at 3.2 GB); on 26.7 and 27.3 it is right.
bool synapse_mps_handles_large_attention(void);

BOOL synapse_mps_gpu_profile_enabled(void);
double synapse_mps_now_ms(void);

// Runs `executable` to completion and returns its first result, or nil with the
// reason in `failure` if the GPU reported an error: MPSGraph then still returns a
// result, with whatever its memory held.
//
// The serving path is `runWithMTLCommandQueue`, which encodes, commits and waits
// inside one call. With SYNAPSE_EMBED_PROFILE_GPU=1 the same executable is
// instead encoded into an MPSCommandBuffer that this function commits and waits
// on, so CPU encode time and the GPU's own start/end timestamps can be reported
// separately. Both paths run the same compiled executable on the same inputs.
MPSGraphTensorData *synapse_mps_run_executable(
    SynapseMpsRuntimeContext *context,
    MPSGraphExecutable *executable,
    NSArray<MPSGraphTensorData *> *inputs,
    SynapseMpsRunTiming *timing,
    NSString **failure
);

#endif
