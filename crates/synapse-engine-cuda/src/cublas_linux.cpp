// Forwards the cuBLAS functions called by the kernels to the shared libraries,
// which are opened at run time. The worker therefore starts, answers --version
// and refuses with a clear reason on computers without cuBLAS. Our packages have
// the libraries beside the worker; without them there, the system's are used.
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cstdio>
#include <dlfcn.h>
#include <string>
#include <unistd.h>

// One row per function: name, parameters, arguments. FORWARD below defines each
// name as a C function, so the compiler refuses a row whose parameters differ
// from NVIDIA's declaration. To call another cuBLAS function from the kernels,
// add its row here.
#define CUBLASLT_FUNCTIONS(F)                                                  \
  F(cublasLtCreate, (cublasLtHandle_t *handle), (handle))                      \
  F(cublasLtDestroy, (cublasLtHandle_t handle), (handle))                      \
  F(cublasLtMatmul,                                                            \
    (cublasLtHandle_t handle, cublasLtMatmulDesc_t desc, const void *alpha,    \
     const void *a, cublasLtMatrixLayout_t a_layout, const void *b,            \
     cublasLtMatrixLayout_t b_layout, const void *beta, const void *c,         \
     cublasLtMatrixLayout_t c_layout, void *d,                                 \
     cublasLtMatrixLayout_t d_layout, const cublasLtMatmulAlgo_t *algo,        \
     void *workspace, size_t workspace_bytes, cudaStream_t stream),            \
    (handle, desc, alpha, a, a_layout, b, b_layout, beta, c, c_layout, d,      \
     d_layout, algo, workspace, workspace_bytes, stream))                      \
  F(cublasLtMatmulAlgoConfigGetAttribute,                                      \
    (const cublasLtMatmulAlgo_t *algo,                                         \
     cublasLtMatmulAlgoConfigAttributes_t attribute, void *buffer,             \
     size_t bytes, size_t *written),                                           \
    (algo, attribute, buffer, bytes, written))                                 \
  F(cublasLtMatmulAlgoGetHeuristic,                                            \
    (cublasLtHandle_t handle, cublasLtMatmulDesc_t desc,                       \
     cublasLtMatrixLayout_t a_layout, cublasLtMatrixLayout_t b_layout,         \
     cublasLtMatrixLayout_t c_layout, cublasLtMatrixLayout_t d_layout,         \
     cublasLtMatmulPreference_t preference, int requested,                     \
     cublasLtMatmulHeuristicResult_t results[], int *returned),                \
    (handle, desc, a_layout, b_layout, c_layout, d_layout, preference,         \
     requested, results, returned))                                            \
  F(cublasLtMatmulDescCreate,                                                  \
    (cublasLtMatmulDesc_t *desc, cublasComputeType_t compute_type,             \
     cudaDataType_t scale_type),                                               \
    (desc, compute_type, scale_type))                                          \
  F(cublasLtMatmulDescDestroy, (cublasLtMatmulDesc_t desc), (desc))            \
  F(cublasLtMatmulDescSetAttribute,                                            \
    (cublasLtMatmulDesc_t desc, cublasLtMatmulDescAttributes_t attribute,      \
     const void *buffer, size_t bytes),                                        \
    (desc, attribute, buffer, bytes))                                          \
  F(cublasLtMatmulPreferenceCreate,                                            \
    (cublasLtMatmulPreference_t *preference), (preference))                    \
  F(cublasLtMatmulPreferenceDestroy, (cublasLtMatmulPreference_t preference),  \
    (preference))                                                              \
  F(cublasLtMatmulPreferenceSetAttribute,                                      \
    (cublasLtMatmulPreference_t preference,                                    \
     cublasLtMatmulPreferenceAttributes_t attribute, const void *buffer,       \
     size_t bytes),                                                            \
    (preference, attribute, buffer, bytes))                                    \
  F(cublasLtMatrixLayoutCreate,                                                \
    (cublasLtMatrixLayout_t *layout, cudaDataType type, uint64_t rows,         \
     uint64_t cols, int64_t leading),                                          \
    (layout, type, rows, cols, leading))                                       \
  F(cublasLtMatrixLayoutDestroy, (cublasLtMatrixLayout_t layout), (layout))    \
  F(cublasLtMatrixLayoutSetAttribute,                                          \
    (cublasLtMatrixLayout_t layout, cublasLtMatrixLayoutAttribute_t attribute, \
     const void *buffer, size_t bytes),                                        \
    (layout, attribute, buffer, bytes))

#define CUBLAS_FUNCTIONS(F)                                                    \
  F(cublasCreate, (cublasHandle_t *handle), (handle))                          \
  F(cublasDestroy, (cublasHandle_t handle), (handle))                          \
  F(cublasSetStream, (cublasHandle_t handle, cudaStream_t stream),             \
    (handle, stream))                                                          \
  F(cublasSetMathMode, (cublasHandle_t handle, cublasMath_t mode),             \
    (handle, mode))                                                            \
  F(cublasSetAtomicsMode, (cublasHandle_t handle, cublasAtomicsMode_t mode),   \
    (handle, mode))                                                            \
  F(cublasGemmEx,                                                              \
    (cublasHandle_t handle, cublasOperation_t trans_a,                         \
     cublasOperation_t trans_b, int m, int n, int k, const void *alpha,        \
     const void *a, cudaDataType a_type, int lda, const void *b,               \
     cudaDataType b_type, int ldb, const void *beta, void *c,                  \
     cudaDataType c_type, int ldc, cublasComputeType_t compute_type,           \
     cublasGemmAlgo_t algo),                                                   \
    (handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda, b, b_type, ldb, \
     beta, c, c_type, ldc, compute_type, algo))                                \
  F(cublasGemmStridedBatchedEx,                                                \
    (cublasHandle_t handle, cublasOperation_t trans_a,                         \
     cublasOperation_t trans_b, int m, int n, int k, const void *alpha,        \
     const void *a, cudaDataType a_type, int lda, long long int a_stride,      \
     const void *b, cudaDataType b_type, int ldb, long long int b_stride,      \
     const void *beta, void *c, cudaDataType c_type, int ldc,                  \
     long long int c_stride, int batch_count,                                  \
     cublasComputeType_t compute_type, cublasGemmAlgo_t algo),                 \
    (handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda, a_stride, b,    \
     b_type, ldb, b_stride, beta, c, c_type, ldc, c_stride, batch_count,       \
     compute_type, algo))

namespace {

struct Functions {
#define DECLARE(name, parameters, arguments) \
  cublasStatus_t(CUBLASWINAPI *name) parameters;
  CUBLASLT_FUNCTIONS(DECLARE)
  CUBLAS_FUNCTIONS(DECLARE)
#undef DECLARE
  decltype(&::cublasLtGetVersion) cublasLtGetVersion;
};

// Null until every function is resolved.
Functions functions;

// The program's folder with a slash at the end if cuBLASLt lies there, or an
// empty string. Both libraries come from one place, so their versions fit.
std::string bundled_folder() {
  char program[4096];
  const ssize_t length = readlink("/proc/self/exe", program, sizeof program);
  if (length <= 0 || length == sizeof program) return "";
  std::string folder(program, length);
  folder.resize(folder.rfind('/') + 1);
  return access((folder + "libcublasLt.so.13").c_str(), F_OK) == 0 ? folder : "";
}

void *open_library(const std::string &path) {
  void *library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) std::fprintf(stderr, "cannot load %s: %s\n", path.c_str(), dlerror());
  return library;
}

template <typename Function>
bool resolve(void *library, const char *file, const char *name, Function *out) {
  *out = reinterpret_cast<Function>(dlsym(library, name));
  if (*out) return true;
  std::fprintf(stderr, "%s has no function %s\n", file, name);
  return false;
}

}  // namespace

// NVIDIA's headers rename some functions with macros (cublasCreate is
// cublasCreate_v2). The second step expands them, so that dlsym gets the name
// the library exports.
#define EXPORTED_NAME_TEXT(name) #name
#define EXPORTED_NAME(name) EXPORTED_NAME_TEXT(name)
#define RESOLVE(name, parameters, arguments) \
  if (!resolve(library, file, EXPORTED_NAME(name), &loaded.name)) return file;

// Returns null on success, or the file that is missing or lacks a function.
// Call it once, before any other thread uses cuBLAS.
extern "C" const char *synapse_cublas_load() {
  Functions loaded{};
  const std::string folder = bundled_folder();
  const char *file = "libcublasLt.so.13";
  void *library = open_library(folder + file);
  if (!library) return file;
  CUBLASLT_FUNCTIONS(RESOLVE)
  RESOLVE(cublasLtGetVersion, , )
  // libcublas depends on libcublasLt and binds to the copy opened above.
  file = "libcublas.so.13";
  library = open_library(folder + file);
  if (!library) return file;
  CUBLAS_FUNCTIONS(RESOLVE)
  functions = loaded;
  return nullptr;
}

// Hidden: if the program exported these names, libcublas itself could bind its
// own calls to them.
#define HIDDEN extern "C" __attribute__((visibility("hidden")))
#define FORWARD(name, parameters, arguments)                              \
  HIDDEN cublasStatus_t CUBLASWINAPI name parameters {                    \
    return functions.name ? functions.name arguments                      \
                          : CUBLAS_STATUS_NOT_INITIALIZED;                \
  }
CUBLASLT_FUNCTIONS(FORWARD)
CUBLAS_FUNCTIONS(FORWARD)

// Returns a version instead of a status; callers refuse version 0.
HIDDEN size_t CUBLASWINAPI cublasLtGetVersion() {
  return functions.cublasLtGetVersion ? functions.cublasLtGetVersion() : 0;
}
