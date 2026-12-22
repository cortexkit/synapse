# On x86-64, llama.cpp's own defaults compile its processor code for AVX2 and
# FMA without a check at run time, so the worker dies with an illegal
# instruction on processors without them, even when the GPU does the work.
# Build for SSE4.2, which x86-64 processors have had since 2011 at the latest. The processor
# only looks up token embeddings and picks tokens, so this costs no real speed.
#
# Cargo doesn't rebuild llama-cpp-sys-2 when this file changes. Run
# `cargo clean -p llama-cpp-sys-2` and raise the cache prefix in
# .github/actions/ci-rust/action.yml and .github/workflows/tests.yml.
set(GGML_SSE42 ON CACHE BOOL "" FORCE)
foreach(feature AVX AVX2 BMI2 FMA F16C)
  set(GGML_${feature} OFF CACHE BOOL "" FORCE)
endforeach()
