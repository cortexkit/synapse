#include "cuda_qwen3_asr_ops.cuh"
#include "cuda_qwen3_asr_encoder.cuh"
#include "cuda_qwen3_asr_decoder.cuh"

namespace synapse_cuda_asr {
struct Model {
    ParakeetAllocationMeter meter;
    Gpu gpu;
    AudioWeights audio;
    DecodeWeights text;
    std::unique_ptr<KeptRows> kept;
};

struct Request {
    Model &model;
    int mel_frames, prompt, capacity;
    std::unique_ptr<Encoder> encoder;
    std::unique_ptr<Decoder> decoder;
    DeviceAllocation<half> audio;

    Request(Model &m, int frames, int tokens, int prompt_len, int cap)
        : model(m), mel_frames(frames), prompt(prompt_len), capacity(cap), encoder(new Encoder(tokens)),
          audio(tokens * hidden) {}
};

thread_local std::string error;

template <class F>
int checked(F f) {
    try { f(); return 0; }
    catch (const std::exception &e) { error = e.what(); }
    catch (...) { error = "unknown CUDA ASR error"; }
    // CUDA would report the same error again at the next `finish`, and a request can
    // go on without what failed here.
    cudaGetLastError();
    return 1;
}
} // namespace synapse_cuda_asr

extern "C" {
const char *synapse_cuda_asr_error() { return synapse_cuda_asr::error.c_str(); }

int synapse_cuda_asr_load(const synapse_cuda_asr::HostTensor *q8, size_t q8_count,
                          const synapse_cuda_asr::HostTensor *f16, size_t f16_count,
                          synapse_cuda_asr::Model **out) {
    using namespace synapse_cuda_asr;
    return checked([&] {
        std::unique_ptr<Model> m(new Model);
        CountAllocations account(m->meter);
        Upload halves(m->gpu, f16, f16_count), blocks(m->gpu, q8, q8_count);
        m->audio.load(halves);
        m->text.load(blocks, halves);
        halves.finish();
        blocks.finish();
        *out = m.release();
    });
}

size_t synapse_cuda_asr_resident(const synapse_cuda_asr::Model *m) { return m->meter.live; }
size_t synapse_cuda_asr_peak(const synapse_cuda_asr::Request *r) { return r->model.meter.peak; }

int synapse_cuda_asr_workspace(int tokens, int prompt, int capacity, size_t *bytes) {
    using namespace synapse_cuda_asr;
    return checked([&] {
        // Run the allocation constructors with the meter only. The encoder
        // and decoder scratch never overlap, but encoded audio spans both.
        ParakeetAllocationMeter meter;
        CountAllocations plan(meter, true);
        synapse_cuda_asr::DeviceAllocation<half> audio(tokens * hidden);
        { Encoder encoder(tokens); }
        { Decoder decoder(prompt, capacity); }
        *bytes = meter.peak;
    });
}

int synapse_cuda_asr_free_bytes(const synapse_cuda_asr::Model *m, size_t *free) {
    return synapse_cuda_asr::checked([&] {
        m->gpu.bind();
        size_t total;
        FAMILY_CUDA_CHECK(cudaMemGetInfo(free, &total));
    });
}

void synapse_cuda_asr_unload(synapse_cuda_asr::Model *m) {
    cudaSetDevice(m->gpu.device);
    delete m;
}

int synapse_cuda_asr_begin(synapse_cuda_asr::Model *m, int frames, int tokens,
                           int prompt, int capacity, synapse_cuda_asr::Request **out) {
    using namespace synapse_cuda_asr;
    return checked([&] {
        m->gpu.bind();
        m->meter.begin_request();
        CountAllocations account(m->meter);
        *out = new Request(*m, frames, tokens, prompt, capacity);
    });
}

int synapse_cuda_asr_conv(synapse_cuda_asr::Request *r, const float *mel, int start, int count) {
    using namespace synapse_cuda_asr;
    return checked([&] {
        r->model.gpu.bind();
        int padded = std::min(r->mel_frames, conv_frames);
        int tokens_before = start / conv_frames * ceil_div(conv_frames, 8);
        r->encoder->convolution->run(r->model.gpu, r->model.audio, mel, count, padded,
            r->encoder->state.pointer + tokens_before * audio_width, r->encoder->expanded);
    });
}

int synapse_cuda_asr_encoder_layer(synapse_cuda_asr::Request *r, int layer) {
    return synapse_cuda_asr::checked([&] {
        r->model.gpu.bind();
        r->encoder->layer(r->model.gpu, r->model.audio.layers[layer]);
    });
}

int synapse_cuda_asr_encoder_finish(synapse_cuda_asr::Request *r, float *observe) {
    using namespace synapse_cuda_asr;
    return checked([&] {
        r->model.gpu.bind();
        r->encoder->finish(r->model.gpu, r->model.audio, r->audio.pointer, observe);
        r->encoder.reset();
        CountAllocations account(r->model.meter);
        r->decoder.reset(new Decoder(r->prompt, r->capacity));
    });
}

// Keeps the rows decoded so far for a later request, in place of those kept before.
int synapse_cuda_asr_keep(synapse_cuda_asr::Request *r) {
    using namespace synapse_cuda_asr;
    return checked([&] {
        Model &m = r->model;
        m.gpu.bind();
        m.kept.reset();
        CountAllocations account(m.meter);
        std::unique_ptr<KeptRows> kept(new KeptRows(r->decoder->position));
        r->decoder->keep(m.gpu, *kept);
        m.kept = std::move(kept);
    });
}

int synapse_cuda_asr_begin_with_kept(synapse_cuda_asr::Request *r) {
    return synapse_cuda_asr::checked([&] {
        r->model.gpu.bind();
        r->decoder->begin_with(r->model.gpu, *r->model.kept);
    });
}

int synapse_cuda_asr_forget(synapse_cuda_asr::Model *m) {
    return synapse_cuda_asr::checked([&] {
        m->gpu.bind();
        m->kept.reset();
    });
}

int synapse_cuda_asr_step(synapse_cuda_asr::Request *r, const uint32_t *ids, int count,
                          int span_start, int span_len, synapse_cuda_asr::Token *out) {
    return synapse_cuda_asr::checked([&] {
        r->model.gpu.bind();
        r->decoder->step(r->model.gpu, r->model.text, ids, count, r->audio.pointer,
                         span_start, span_len, out);
    });
}

void synapse_cuda_asr_end(synapse_cuda_asr::Request *r) {
    cudaSetDevice(r->model.gpu.device);
    delete r;
}
} // extern "C"
