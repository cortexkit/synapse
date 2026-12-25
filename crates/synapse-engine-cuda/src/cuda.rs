#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod enabled {
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr::NonNull;

    use anyhow::{bail, ensure, Result};

    use crate::failure::{driver_check_code, CudaFailure};
    use crate::model::{ModernBertLayer, Qwen3Layer};
    use crate::Precision;

    #[repr(C)]
    struct MiniLmLayerParams {
        query_weight: *const f32,
        query_bias: *const f32,
        key_weight: *const f32,
        key_bias: *const f32,
        value_weight: *const f32,
        value_bias: *const f32,
        attention_output_weight: *const f32,
        attention_output_bias: *const f32,
        attention_ln_weight: *const f32,
        attention_ln_bias: *const f32,
        intermediate_weight: *const f32,
        intermediate_bias: *const f32,
        output_weight: *const f32,
        output_bias: *const f32,
        output_ln_weight: *const f32,
        output_ln_bias: *const f32,
    }

    #[repr(C)]
    struct ModernBertLayerParams {
        qkv_weight: *const f32,
        attention_output_weight: *const f32,
        attention_norm_weight: *const f32,
        mlp_input_weight: *const f32,
        mlp_output_weight: *const f32,
        mlp_norm_weight: *const f32,
        attention_type: i32,
    }

    #[repr(C)]
    struct Qwen3LayerParams {
        input_norm: *const f32,
        post_attention_norm: *const f32,
        q_weight: *const f32,
        q_norm: *const f32,
        k_weight: *const f32,
        k_norm: *const f32,
        v_weight: *const f32,
        o_weight: *const f32,
        gate_weight: *const f32,
        up_weight: *const f32,
        down_weight: *const f32,
    }

    /// The library handle of the driver, kept for the life of the process.
    /// The driver is optional at process startup, so it is loaded on first use.
    fn driver_library() -> Result<*mut c_void> {
        use std::sync::LazyLock;
        static HANDLE: LazyLock<usize> = LazyLock::new(|| {
            #[cfg(unix)]
            {
                open_library(c"libcuda.so.1") as usize
            }
            #[cfg(windows)]
            {
                windows_libraries::driver() as usize
            }
        });
        if *HANDLE == 0 {
            bail!("cuda_no_driver");
        }
        Ok(*HANDLE as *mut c_void)
    }

    #[cfg(unix)]
    fn open_library(name: &CStr) -> *mut c_void {
        unsafe extern "C" {
            fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        }
        unsafe { dlopen(name.as_ptr(), 2) }
    }

    fn driver_symbol(name: &CStr) -> Result<*mut c_void> {
        let symbol = library_symbol(driver_library()?, name);
        if symbol.is_null() {
            bail!("cuda_no_driver");
        }
        Ok(symbol)
    }

    /// The address of `name` in a library that stays loaded, or null.
    fn library_symbol(library: *mut c_void, name: &CStr) -> *mut c_void {
        #[cfg(unix)]
        unsafe {
            unsafe extern "C" {
                fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
            }
            dlsym(library, name.as_ptr())
        }
        #[cfg(windows)]
        unsafe {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetProcAddress(handle: *mut c_void, name: *const c_char) -> *mut c_void;
            }
            GetProcAddress(library, name.as_ptr())
        }
    }
    macro_rules! driver_api {
        ($name:ident($($arg:ident: $ty:ty),*)) => {
            #[allow(non_snake_case)]
            unsafe fn $name($($arg: $ty),*) -> i32 {
                let Ok(symbol) = driver_symbol(std::ffi::CStr::from_bytes_with_nul(concat!(stringify!($name), "\0").as_bytes()).unwrap()) else { return 3; };
                let function: unsafe extern "system" fn($($ty),*) -> i32 = unsafe { std::mem::transmute(symbol) };
                unsafe { function($($arg),*) }
            }
        };
    }
    driver_api!(cuInit(flags: u32));
    driver_api!(cuDriverGetVersion(version: *mut i32));
    driver_api!(cuDeviceGet(device: *mut i32, ordinal: i32));
    driver_api!(cuDeviceGetAttribute(value: *mut i32, attrib: i32, device: i32));
    driver_api!(cuCtxGetDevice(device: *mut i32));
    driver_api!(cuCtxSetCurrent(context: *mut c_void));
    driver_api!(cuDevicePrimaryCtxRetain(context: *mut *mut c_void, device: i32));
    driver_api!(cuDevicePrimaryCtxRelease(device: i32));
    driver_api!(cuDeviceGetName(name: *mut c_char, len: i32, device: i32));
    driver_api!(cuGetErrorName(status: i32, name: *mut *const c_char));
    driver_api!(cuGetErrorString(status: i32, message: *mut *const c_char));

    struct DeviceBinding {
        runtime_device: i32,
        driver_device: i32,
        context: NonNull<c_void>,
    }

    /// Load the driver and cuBLAS once and keep them for the life of the
    /// process. Every path that calls CUDA or cuBLAS must come through here
    /// first, so that a missing library is a Rust error that names the file.
    fn ensure_libraries_loaded() -> Result<()> {
        driver_library()?;
        load_math_libraries()
    }

    /// Load cuBLAS, which needs neither a driver nor a GPU for that. A package
    /// can be checked with this on a computer that has none.
    pub fn load_math_libraries() -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            use std::sync::LazyLock;
            unsafe extern "C" {
                fn synapse_cublas_load() -> *const c_char;
            }
            static CUBLAS: LazyLock<Result<(), String>> = LazyLock::new(|| {
                let missing = unsafe { synapse_cublas_load() };
                if missing.is_null() {
                    return Ok(());
                }
                // The name is a string literal in cublas_linux.cpp.
                let name = unsafe { CStr::from_ptr(missing) }.to_string_lossy();
                Err(format!("cuda_runtime_missing:{name}"))
            });
            if let Err(message) = &*CUBLAS {
                bail!("{message}");
            }
        }
        #[cfg(windows)]
        windows_libraries::load()?;
        Ok(())
    }

    #[cfg(windows)]
    pub use windows_libraries::load_only_beside_program;

    #[cfg(windows)]
    mod windows_libraries {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;
        use std::path::Path;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::LazyLock;

        use anyhow::{bail, Result};

        const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

        static ONLY_BESIDE_PROGRAM: AtomicBool = AtomicBool::new(false);

        /// Take cuBLAS and the CUDA runtime only from the running program's own
        /// folder and the driver only from the Windows system folder. Call this
        /// before the first CUDA operation; without it Windows searches as usual,
        /// which developer tests need because no DLLs lie beside a test binary.
        pub fn load_only_beside_program() {
            ONLY_BESIDE_PROGRAM.store(true, Ordering::Relaxed);
        }

        fn load_library(name: &Path, flags: u32) -> *mut c_void {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
            }
            let wide: Vec<u16> = name.as_os_str().encode_wide().chain(Some(0)).collect();
            let handle = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
            if handle.is_null() {
                let error = std::io::Error::last_os_error();
                eprintln!("cannot load {}: {error}", name.display());
            }
            handle
        }

        pub(super) fn driver() -> *mut c_void {
            from_driver_package("nvcuda.dll")
        }

        /// Load a library that the graphics driver installs.
        pub(super) fn from_driver_package(name: &str) -> *mut c_void {
            let flags = if ONLY_BESIDE_PROGRAM.load(Ordering::Relaxed) {
                LOAD_LIBRARY_SEARCH_SYSTEM32
            } else {
                0
            };
            load_library(Path::new(name), flags)
        }

        /// Resolve explicitly before touching a delay import so failure is a Rust
        /// error, not an unhandled Windows loader exception. Windows binds the
        /// delay imports, and cuBLAS's own import of cuBLASLt, to the already
        /// loaded module with the same file name, so the order matters.
        pub(super) fn load() -> Result<()> {
            static LOADED: LazyLock<Result<(), String>> = LazyLock::new(|| {
                for name in ["cublasLt64_13.dll", "cublas64_13.dll", "cudart64_13.dll"] {
                    let handle = if ONLY_BESIDE_PROGRAM.load(Ordering::Relaxed) {
                        let beside = std::env::current_exe()
                            .map(|program| program.with_file_name(name))
                            .map_err(|error| {
                                eprintln!("cannot find the program's own folder: {error}");
                                format!("cuda_runtime_missing:{name}")
                            })?;
                        load_library(
                            &beside,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
                        )
                    } else {
                        load_library(Path::new(name), 0)
                    };
                    if handle.is_null() {
                        return Err(format!("cuda_runtime_missing:{name}"));
                    }
                }
                Ok(())
            });
            if let Err(message) = &*LOADED {
                bail!("{message}");
            }
            Ok(())
        }
    }

    impl DeviceBinding {
        fn capture() -> Result<Self> {
            ensure_libraries_loaded()?;
            cuda_driver_check(unsafe { cuInit(0) }, "cuInit")?;
            let mut runtime_device = 0;
            cuda_runtime_check(
                unsafe { cudaGetDevice(&mut runtime_device) },
                "cudaGetDevice",
            )?;
            cuda_runtime_check(unsafe { cudaSetDevice(runtime_device) }, "cudaSetDevice")?;
            let mut driver_device = 0;
            cuda_driver_check(
                unsafe { cuCtxGetDevice(&mut driver_device) },
                "cuCtxGetDevice",
            )?;
            let mut context = std::ptr::null_mut();
            cuda_driver_check(
                unsafe { cuDevicePrimaryCtxRetain(&mut context, driver_device) },
                "cuDevicePrimaryCtxRetain",
            )?;
            let binding = Self {
                runtime_device,
                driver_device,
                context: NonNull::new(context)
                    .ok_or_else(|| anyhow::anyhow!("CUDA primary context is null"))?,
            };
            binding.bind()?;
            Ok(binding)
        }

        fn bind(&self) -> Result<()> {
            cuda_driver_check(
                unsafe { cuCtxSetCurrent(self.context.as_ptr()) },
                "cuCtxSetCurrent",
            )?;
            cuda_runtime_check(
                unsafe { cudaSetDevice(self.runtime_device) },
                "cudaSetDevice",
            )
        }
    }

    impl Drop for DeviceBinding {
        fn drop(&mut self) {
            unsafe {
                cuDevicePrimaryCtxRelease(self.driver_device);
            }
        }
    }

    pub fn ensure_available() -> Result<()> {
        ensure_libraries_loaded()?;
        cuda_driver_check(unsafe { cuInit(0) }, "cuInit")?;
        let version = unsafe { synapse_cuda_cublaslt_version() };
        ensure!(version > 0, "cuBLASLt did not report a version");
        Ok(())
    }

    /// Read the driver API version and device 0's compute capability.
    ///
    /// This runs before an owned-CUDA load is admitted, so it deliberately
    /// touches nothing else: no context is retained, no model is loaded, and
    /// no weights are mapped. The reading is what the floor predicate is
    /// applied to, which is why it reports the raw numbers rather than a
    /// verdict.
    ///
    /// cuBLAS comes last, and only for a driver and GPU that can serve: someone
    /// with an old driver has to be told about the driver first, not to install
    /// libraries that wouldn't help yet.
    pub fn probe_hardware_floor() -> Result<crate::HardwareFloorProbe> {
        driver_symbol(c"cuInit")?;
        let mut driver_api = 0;
        driver_probe_check(unsafe { cuDriverGetVersion(&mut driver_api) })?;
        driver_probe_check(unsafe { cuInit(0) })?;
        let mut device = 0;
        driver_probe_check(unsafe { cuDeviceGet(&mut device, 0) })?;
        let mut major = 0;
        driver_probe_check(unsafe {
            cuDeviceGetAttribute(
                &mut major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                device,
            )
        })?;
        let mut minor = 0;
        driver_probe_check(unsafe {
            cuDeviceGetAttribute(
                &mut minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                device,
            )
        })?;
        let reading = crate::HardwareFloorProbe {
            driver_api: driver_api as u32,
            compute_major: major as u32,
            compute_minor: minor as u32,
        };
        if crate::manifest::default_floor().accepts(reading) {
            ensure_libraries_loaded()?;
        }
        Ok(reading)
    }

    /// Turn a failed driver call of the hardware check into the check's code.
    fn driver_probe_check(status: i32) -> Result<()> {
        if status == 0 {
            return Ok(());
        }
        let mut raw = std::ptr::null();
        let name = unsafe {
            if cuGetErrorName(status, &mut raw) != 0 || raw.is_null() {
                format!("status {status}")
            } else {
                CStr::from_ptr(raw).to_string_lossy().into_owned()
            }
        };
        bail!(driver_check_code(status, &name))
    }

    /// Name the GPU and its driver release, after a hardware check that passed.
    /// `None` if either is unknown.
    ///
    /// CUDA itself reports only the API version, which many driver releases
    /// share. The exact release comes from the management library that every
    /// driver installs beside CUDA.
    pub fn driver_identity() -> Option<crate::DriverIdentity> {
        let mut device = 0;
        let mut name = [0 as c_char; 256];
        let named = unsafe {
            cuDeviceGet(&mut device, 0) == 0
                && cuDeviceGetName(name.as_mut_ptr(), name.len() as i32, device) == 0
        };
        let device_name = named.then(|| text(&name)).filter(|name| !name.is_empty())?;
        Some(crate::DriverIdentity {
            device_name,
            driver_version: driver_release()?,
        })
    }

    fn driver_release() -> Option<String> {
        #[cfg(unix)]
        let library = open_library(c"libnvidia-ml.so.1");
        #[cfg(windows)]
        let library = windows_libraries::from_driver_package("nvml.dll");
        if library.is_null() {
            return None;
        }
        let symbol = |name| Some(library_symbol(library, name)).filter(|s| !s.is_null());
        // These three signatures are part of NVML's stable C interface.
        type Plain = unsafe extern "C" fn() -> i32;
        type Version = unsafe extern "C" fn(*mut c_char, u32) -> i32;
        let start: Plain = unsafe { std::mem::transmute(symbol(c"nvmlInit_v2")?) };
        let version: Version =
            unsafe { std::mem::transmute(symbol(c"nvmlSystemGetDriverVersion")?) };
        let stop: Plain = unsafe { std::mem::transmute(symbol(c"nvmlShutdown")?) };
        if unsafe { start() } != 0 {
            return None;
        }
        let mut release = [0 as c_char; 80];
        let status = unsafe { version(release.as_mut_ptr(), release.len() as u32) };
        unsafe { stop() };
        (status == 0)
            .then(|| text(&release))
            .filter(|release| !release.is_empty())
    }

    /// The text before the first NUL of a buffer that a C function filled.
    fn text(buffer: &[c_char]) -> String {
        let bytes: Vec<u8> = buffer
            .iter()
            .map(|&c| c as u8)
            .take_while(|&byte| byte != 0)
            .collect();
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }

    pub struct MiniLmContext {
        binding: DeviceBinding,
        raw: NonNull<c_void>,
    }

    impl MiniLmContext {
        pub fn new(graphs: bool) -> Result<Self> {
            let binding = DeviceBinding::capture()?;
            let raw = unsafe { synapse_cuda_context_new(i32::from(graphs)) };
            Ok(Self {
                binding,
                raw: NonNull::new(raw).ok_or_else(last_error)?,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn forward(
            &mut self,
            hidden_states: &[u16],
            attention_mask: &[u8],
            batch: usize,
            seq: usize,
            hidden: usize,
            heads: usize,
            intermediate: usize,
            epsilon: f32,
            layers: &[crate::model::MiniLmLayer],
        ) -> Result<Vec<Vec<f32>>> {
            self.binding.bind()?;
            ensure!(batch > 0 && seq > 0 && hidden > 0 && heads > 0);
            ensure!(hidden_states.len() == batch * seq * hidden);
            ensure!(attention_mask.len() == batch * seq);
            let params = layers
                .iter()
                .map(|layer| MiniLmLayerParams {
                    query_weight: layer.query.weight.as_ptr(),
                    query_bias: layer.query.bias.as_ptr(),
                    key_weight: layer.key.weight.as_ptr(),
                    key_bias: layer.key.bias.as_ptr(),
                    value_weight: layer.value.weight.as_ptr(),
                    value_bias: layer.value.bias.as_ptr(),
                    attention_output_weight: layer.attention_output.weight.as_ptr(),
                    attention_output_bias: layer.attention_output.bias.as_ptr(),
                    attention_ln_weight: layer.attention_norm.weight.as_ptr(),
                    attention_ln_bias: layer.attention_norm.bias.as_ptr(),
                    intermediate_weight: layer.intermediate.weight.as_ptr(),
                    intermediate_bias: layer.intermediate.bias.as_ptr(),
                    output_weight: layer.output.weight.as_ptr(),
                    output_bias: layer.output.bias.as_ptr(),
                    output_ln_weight: layer.output_norm.weight.as_ptr(),
                    output_ln_bias: layer.output_norm.bias.as_ptr(),
                })
                .collect::<Vec<_>>();
            let mut output = vec![0.0f32; batch * hidden];
            let status = unsafe {
                synapse_cuda_encoder_forward(
                    self.raw.as_ptr(),
                    batch as u64,
                    seq as u64,
                    hidden as u64,
                    heads as u64,
                    intermediate as u64,
                    params.len() as u64,
                    epsilon,
                    hidden_states.as_ptr(),
                    attention_mask.as_ptr(),
                    output.as_mut_ptr(),
                    params.as_ptr(),
                )
            };
            check_status(status)?;
            Ok(output.chunks_exact(hidden).map(<[f32]>::to_vec).collect())
        }
    }

    impl Drop for MiniLmContext {
        fn drop(&mut self) {
            let _ = self.binding.bind();
            unsafe { synapse_cuda_context_free(self.raw.as_ptr()) }
        }
    }

    pub struct ModernBertContext {
        binding: DeviceBinding,
        raw: NonNull<c_void>,
        precision: Precision,
    }

    impl ModernBertContext {
        pub fn new(graphs: bool, precision: Precision) -> Result<Self> {
            let binding = DeviceBinding::capture()?;
            let raw = unsafe {
                synapse_cuda_modernbert_context_new(i32::from(graphs), precision_code(precision))
            };
            Ok(Self {
                binding,
                raw: NonNull::new(raw).ok_or_else(last_error)?,
                precision,
            })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn forward(
            &mut self,
            hidden_states: &mut [f32],
            attention_mask: &[u8],
            batch: usize,
            seq: usize,
            hidden: usize,
            heads: usize,
            intermediate: usize,
            epsilon: f32,
            global_theta: f32,
            local_theta: f32,
            local_half_window: usize,
            layers: &[ModernBertLayer],
            final_norm: &[f32],
        ) -> Result<()> {
            self.binding.bind()?;
            ensure!(hidden_states.len() == batch * seq * hidden);
            ensure!(attention_mask.len() == batch * seq);
            ensure!(final_norm.len() == hidden);
            let params = layers
                .iter()
                .map(|layer| ModernBertLayerParams {
                    qkv_weight: layer.qkv_weight.as_ptr(),
                    attention_output_weight: layer.attention_output_weight.as_ptr(),
                    attention_norm_weight: layer
                        .attention_norm_weight
                        .as_ref()
                        .map_or(std::ptr::null(), Vec::as_ptr),
                    mlp_input_weight: layer.mlp_input_weight.as_ptr(),
                    mlp_output_weight: layer.mlp_output_weight.as_ptr(),
                    mlp_norm_weight: layer.mlp_norm_weight.as_ptr(),
                    attention_type: i32::from(layer.sliding_attention),
                })
                .collect::<Vec<_>>();
            let input_f16 = matches!(self.precision, Precision::F16)
                .then(|| crate::encode_f16_bits(hidden_states));
            let input = input_f16
                .as_ref()
                .map_or(hidden_states.as_ptr().cast(), |v| v.as_ptr().cast());
            let status = unsafe {
                synapse_cuda_modernbert_forward(
                    self.raw.as_ptr(),
                    batch as u64,
                    seq as u64,
                    hidden as u64,
                    heads as u64,
                    intermediate as u64,
                    params.len() as u64,
                    epsilon,
                    global_theta,
                    local_theta,
                    local_half_window as u64,
                    input,
                    attention_mask.as_ptr(),
                    params.as_ptr(),
                    final_norm.as_ptr(),
                    hidden_states.as_mut_ptr(),
                )
            };
            check_status(status)
        }
    }

    impl Drop for ModernBertContext {
        fn drop(&mut self) {
            let _ = self.binding.bind();
            unsafe { synapse_cuda_modernbert_context_free(self.raw.as_ptr()) }
        }
    }

    pub struct Qwen3Context {
        binding: DeviceBinding,
        raw: NonNull<c_void>,
        /// Layer count from the first (upload) forward; later forwards pass no
        /// weight pointers, so the count must be remembered for the shape key.
        layer_count: usize,
    }

    impl Qwen3Context {
        pub fn new(graphs: bool, precision: Precision) -> Result<Self> {
            ensure!(
                matches!(precision, Precision::F16),
                "Qwen3 CUDA requires f16 storage"
            );
            let binding = DeviceBinding::capture()?;
            let raw = unsafe { synapse_cuda_qwen3_context_new(i32::from(graphs)) };
            Ok(Self {
                binding,
                raw: NonNull::new(raw).ok_or_else(last_error)?,
                layer_count: 0,
            })
        }

        /// First call uploads the layer weights and the embedding table, then
        /// the caller drops its host copies. Every later call passes null
        /// pointers for the upload payloads and the flags as 0.
        #[allow(clippy::too_many_arguments)]
        pub fn forward(
            &mut self,
            token_ids: &[u32],
            attention_mask: &[u8],
            batch: usize,
            seq: usize,
            hidden: usize,
            query_heads: usize,
            kv_heads: usize,
            head_dim: usize,
            intermediate: usize,
            epsilon: f32,
            rope_theta: f32,
            layers: Option<&[Qwen3Layer]>,
            final_norm: Option<&[f32]>,
            embeddings: Option<&[u16]>,
            vocab_size: usize,
            output: &mut [f32],
        ) -> Result<()> {
            self.binding.bind()?;
            ensure!(token_ids.len() == batch * seq);
            ensure!(attention_mask.len() == batch * seq);
            ensure!(output.len() == batch * seq * hidden);
            let params = match layers {
                Some(layers) => {
                    ensure!(
                        final_norm.is_some_and(|norm| norm.len() == hidden),
                        "Qwen3 weight upload requires a final-norm vector of length {hidden}"
                    );
                    layers
                        .iter()
                        .map(|layer| Qwen3LayerParams {
                            input_norm: layer.input_norm.as_ptr(),
                            post_attention_norm: layer.post_attention_norm.as_ptr(),
                            q_weight: layer.q_weight.as_ptr(),
                            q_norm: layer.q_norm.as_ptr(),
                            k_weight: layer.k_weight.as_ptr(),
                            k_norm: layer.k_norm.as_ptr(),
                            v_weight: layer.v_weight.as_ptr(),
                            o_weight: layer.o_weight.as_ptr(),
                            gate_weight: layer.gate_weight.as_ptr(),
                            up_weight: layer.up_weight.as_ptr(),
                            down_weight: layer.down_weight.as_ptr(),
                        })
                        .collect::<Vec<_>>()
                }
                None => Vec::new(),
            };
            if !params.is_empty() {
                self.layer_count = params.len();
            }
            ensure!(
                self.layer_count > 0,
                "Qwen3 CUDA forward requires layer weights to be uploaded on the first call"
            );
            let layers_ptr = if params.is_empty() {
                std::ptr::null()
            } else {
                params.as_ptr()
            };
            let final_norm_ptr = final_norm.map_or(std::ptr::null(), <[f32]>::as_ptr);
            let embeddings_ptr = embeddings.map_or(std::ptr::null(), <[u16]>::as_ptr);
            let status = unsafe {
                synapse_cuda_qwen3_forward(
                    self.raw.as_ptr(),
                    batch as u64,
                    seq as u64,
                    hidden as u64,
                    query_heads as u64,
                    kv_heads as u64,
                    head_dim as u64,
                    intermediate as u64,
                    self.layer_count as u64,
                    epsilon,
                    rope_theta,
                    token_ids.as_ptr(),
                    attention_mask.as_ptr(),
                    layers_ptr,
                    final_norm_ptr,
                    embeddings_ptr,
                    vocab_size as u64,
                    i32::from(!params.is_empty()),
                    i32::from(embeddings.is_some()),
                    output.as_mut_ptr(),
                )
            };
            check_status(status)
        }
    }

    impl Drop for Qwen3Context {
        fn drop(&mut self) {
            let _ = self.binding.bind();
            unsafe { synapse_cuda_qwen3_context_free(self.raw.as_ptr()) }
        }
    }

    fn precision_code(precision: Precision) -> i32 {
        match precision {
            Precision::F32 => 0,
            Precision::F16 => 1,
        }
    }

    fn check_status(status: i32) -> Result<()> {
        if status != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    fn cuda_driver_check(status: i32, operation: &str) -> Result<()> {
        if status != 0 {
            let mut raw = std::ptr::null();
            let message = unsafe {
                if cuGetErrorString(status, &mut raw) != 0 || raw.is_null() {
                    "unknown CUDA driver error".into()
                } else {
                    CStr::from_ptr(raw).to_string_lossy()
                }
            };
            return Err(call_failure(status, operation, &message));
        }
        Ok(())
    }

    fn cuda_runtime_check(status: i32, operation: &str) -> Result<()> {
        if status != 0 {
            let message = unsafe {
                let raw = cudaGetErrorString(status);
                if raw.is_null() {
                    "unknown CUDA runtime error".into()
                } else {
                    CStr::from_ptr(raw).to_string_lossy()
                }
            };
            return Err(call_failure(status, operation, &message));
        }
        Ok(())
    }

    fn call_failure(status: i32, operation: &str, message: &str) -> anyhow::Error {
        CudaFailure::from_status(
            status,
            format!("{operation} failed with status {status}: {message}"),
        )
        .into()
    }

    fn last_error() -> anyhow::Error {
        unsafe {
            let raw = synapse_cuda_last_error();
            if raw.is_null() {
                anyhow::anyhow!("unknown CUDA error")
            } else {
                CudaFailure::from_native(CStr::from_ptr(raw).to_string_lossy().into_owned())
            }
        }
    }

    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` from `cuda.h`.
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` from `cuda.h`.
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

    unsafe extern "C" {

        fn cudaGetDevice(device: *mut i32) -> i32;
        fn cudaSetDevice(device: i32) -> i32;
        fn cudaGetErrorString(status: i32) -> *const c_char;
        fn synapse_cuda_context_new(graphs_enabled: i32) -> *mut c_void;
        fn synapse_cuda_context_free(context: *mut c_void);
        fn synapse_cuda_encoder_forward(
            context: *mut c_void,
            batch: u64,
            seq: u64,
            hidden: u64,
            heads: u64,
            intermediate: u64,
            layer_count: u64,
            layer_norm_eps: f32,
            input: *const u16,
            attention_mask: *const u8,
            output: *mut f32,
            layers: *const MiniLmLayerParams,
        ) -> i32;
        fn synapse_cuda_modernbert_context_new(graphs_enabled: i32, precision: i32) -> *mut c_void;
        fn synapse_cuda_modernbert_context_free(context: *mut c_void);
        fn synapse_cuda_modernbert_forward(
            context: *mut c_void,
            batch: u64,
            seq: u64,
            hidden: u64,
            heads: u64,
            intermediate: u64,
            layer_count: u64,
            epsilon: f32,
            global_theta: f32,
            local_theta: f32,
            local_half_window: u64,
            input: *const c_void,
            attention_mask: *const u8,
            layers: *const ModernBertLayerParams,
            final_norm: *const f32,
            output: *mut f32,
        ) -> i32;
        fn synapse_cuda_qwen3_context_new(graphs_enabled: i32) -> *mut c_void;
        fn synapse_cuda_qwen3_context_free(context: *mut c_void);
        fn synapse_cuda_qwen3_forward(
            context: *mut c_void,
            batch: u64,
            seq: u64,
            hidden: u64,
            query_heads: u64,
            kv_heads: u64,
            head_dim: u64,
            intermediate: u64,
            layer_count: u64,
            epsilon: f32,
            rope_theta: f32,
            token_ids: *const u32,
            attention_mask: *const u8,
            layers: *const Qwen3LayerParams,
            final_norm: *const f32,
            embeddings: *const u16,
            vocab_size: u64,
            upload_weights: i32,
            upload_embeddings: i32,
            output: *mut f32,
        ) -> i32;
        fn synapse_cuda_last_error() -> *const c_char;
        fn synapse_cuda_cublaslt_version() -> u64;
    }
}

#[cfg(any(not(feature = "cuda"), target_os = "macos"))]
mod enabled {
    use anyhow::{bail, Result};

    use crate::model::{MiniLmLayer, ModernBertLayer, Qwen3Layer};
    use crate::Precision;

    pub fn ensure_available() -> Result<()> {
        bail!("owned CUDA requires a non-macOS build with cargo feature `cuda`")
    }

    pub fn probe_hardware_floor() -> Result<crate::HardwareFloorProbe> {
        bail!("owned CUDA requires a non-macOS build with cargo feature `cuda`")
    }

    pub fn load_math_libraries() -> Result<()> {
        bail!("owned CUDA requires a non-macOS build with cargo feature `cuda`")
    }

    pub fn driver_identity() -> Option<crate::DriverIdentity> {
        None
    }

    pub struct MiniLmContext;
    impl MiniLmContext {
        pub fn new(_graphs: bool) -> Result<Self> {
            bail!("owned CUDA is unavailable in this build")
        }
        #[allow(clippy::too_many_arguments)]
        pub fn forward(
            &mut self,
            _hidden_states: &[u16],
            _attention_mask: &[u8],
            _batch: usize,
            _seq: usize,
            _hidden: usize,
            _heads: usize,
            _intermediate: usize,
            _epsilon: f32,
            _layers: &[MiniLmLayer],
        ) -> Result<Vec<Vec<f32>>> {
            bail!("owned CUDA is unavailable in this build")
        }
    }

    pub struct ModernBertContext;
    impl ModernBertContext {
        pub fn new(_graphs: bool, _precision: Precision) -> Result<Self> {
            bail!("owned CUDA is unavailable in this build")
        }
        #[allow(clippy::too_many_arguments)]
        pub fn forward(
            &mut self,
            _hidden_states: &mut [f32],
            _attention_mask: &[u8],
            _batch: usize,
            _seq: usize,
            _hidden: usize,
            _heads: usize,
            _intermediate: usize,
            _epsilon: f32,
            _global_theta: f32,
            _local_theta: f32,
            _local_half_window: usize,
            _layers: &[ModernBertLayer],
            _final_norm: &[f32],
        ) -> Result<()> {
            bail!("owned CUDA is unavailable in this build")
        }
    }

    pub struct Qwen3Context;
    impl Qwen3Context {
        pub fn new(_graphs: bool, _precision: Precision) -> Result<Self> {
            bail!("owned CUDA is unavailable in this build")
        }
        #[allow(clippy::too_many_arguments)]
        pub fn forward(
            &mut self,
            _token_ids: &[u32],
            _attention_mask: &[u8],
            _batch: usize,
            _seq: usize,
            _hidden: usize,
            _query_heads: usize,
            _kv_heads: usize,
            _head_dim: usize,
            _intermediate: usize,
            _epsilon: f32,
            _rope_theta: f32,
            _layers: Option<&[Qwen3Layer]>,
            _final_norm: Option<&[f32]>,
            _embeddings: Option<&[u16]>,
            _vocab_size: usize,
            _output: &mut [f32],
        ) -> Result<()> {
            bail!("owned CUDA is unavailable in this build")
        }
    }
}

#[cfg(all(feature = "cuda", windows))]
pub use enabled::load_only_beside_program;
pub use enabled::{
    driver_identity, ensure_available, load_math_libraries, probe_hardware_floor, MiniLmContext,
    ModernBertContext, Qwen3Context,
};
