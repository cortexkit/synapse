#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod enabled {
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr::NonNull;

    use anyhow::{bail, ensure, Result};

    use crate::failure::{driver_check_code, CudaFailure};
    use crate::layout::Layout;
    use crate::model::{Matrix, ModernBertWeights, Qwen3Weights};
    use crate::Precision;

    /// A [`Layout`] as the kernels' side reads it.
    #[repr(C)]
    struct LayoutParams {
        rows: u64,
        batch: u64,
        seq: u64,
        row_of: *const i32,
        place_of: *const i32,
        spans: *const [u32; 2],
    }

    impl LayoutParams {
        /// The layout has to live as long as the forward that gets this.
        fn of(layout: &Layout) -> Result<Self> {
            let (rows, batch, seq) = (layout.rows(), layout.batch, layout.seq);
            ensure!(layout.row_of.len() == batch * seq && layout.place_of.len() == rows);
            ensure!(layout.spans.len() == batch);
            Ok(Self {
                rows: rows as u64,
                batch: batch as u64,
                seq: seq as u64,
                row_of: layout.row_of.as_ptr(),
                place_of: layout.place_of.as_ptr(),
                spans: layout.spans.as_ptr(),
            })
        }
    }

    #[repr(C)]
    struct ModernBertLayerParams {
        qkv_weight: *const c_void,
        attention_output_weight: *const c_void,
        attention_norm_weight: *const f32,
        mlp_input_weight: *const c_void,
        mlp_output_weight: *const c_void,
        mlp_norm_weight: *const f32,
        attention_type: i32,
    }

    #[repr(C)]
    struct Qwen3LayerParams {
        input_norm: *const f32,
        post_attention_norm: *const f32,
        q_weight: *const c_void,
        q_norm: *const f32,
        k_weight: *const c_void,
        k_norm: *const f32,
        v_weight: *const c_void,
        o_weight: *const c_void,
        gate_weight: *const c_void,
        up_weight: *const c_void,
        down_weight: *const c_void,
    }

    /// The bytes of a matrix for the card, which must be as many as its shape takes.
    fn matrix(matrix: &Matrix, values: usize, precision: Precision) -> Result<*const c_void> {
        ensure!(
            matrix.bytes().len() == values * precision.bytes(),
            "a weight matrix has the wrong size"
        );
        Ok(matrix.bytes().as_ptr().cast())
    }

    fn norm(values: &[f32], width: usize) -> Result<*const f32> {
        ensure!(values.len() == width, "a norm has the wrong size");
        Ok(values.as_ptr())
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
            // `c_char` is signed on x64 and unsigned on Arm.
            .flat_map(|c| c.to_ne_bytes())
            .take_while(|&byte| byte != 0)
            .collect();
        String::from_utf8_lossy(&bytes).trim().to_owned()
    }

    pub struct ModernBertContext {
        binding: DeviceBinding,
        raw: NonNull<c_void>,
        precision: Precision,
        hidden: usize,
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
                hidden: 0,
            })
        }

        /// Copies the weights to the card, which reads nothing of them afterwards.
        pub fn load(&mut self, weights: &ModernBertWeights) -> Result<()> {
            self.binding.bind()?;
            let (hidden, intermediate) = (weights.hidden, weights.intermediate);
            let matrix = |m, values| matrix(m, values, self.precision);
            let layers = weights
                .layers
                .iter()
                .map(|layer| {
                    Ok(ModernBertLayerParams {
                        qkv_weight: matrix(&layer.qkv_weight, 3 * hidden * hidden)?,
                        attention_output_weight: matrix(
                            &layer.attention_output_weight,
                            hidden * hidden,
                        )?,
                        attention_norm_weight: match &layer.attention_norm_weight {
                            Some(weight) => norm(weight, hidden)?,
                            None => std::ptr::null(),
                        },
                        mlp_input_weight: matrix(
                            &layer.mlp_input_weight,
                            2 * intermediate * hidden,
                        )?,
                        mlp_output_weight: matrix(&layer.mlp_output_weight, hidden * intermediate)?,
                        mlp_norm_weight: norm(&layer.mlp_norm_weight, hidden)?,
                        attention_type: i32::from(layer.sliding_attention),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            check_status(unsafe {
                synapse_cuda_modernbert_load(
                    self.raw.as_ptr(),
                    hidden as u64,
                    weights.heads as u64,
                    intermediate as u64,
                    layers.len() as u64,
                    weights.epsilon,
                    weights.global_rope_theta,
                    weights.local_rope_theta,
                    weights.local_half_window as u64,
                    layers.as_ptr(),
                    norm(&weights.final_norm, hidden)?,
                )
            })?;
            self.hidden = hidden;
            Ok(())
        }

        /// `input` holds the normalized embedding of each row in this context's
        /// precision. `output` gets one pooled state per sequence.
        pub fn forward(&mut self, input: &[u8], layout: &Layout, output: &mut [f32]) -> Result<()> {
            self.binding.bind()?;
            ensure!(input.len() == layout.rows() * self.hidden * self.precision.bytes());
            ensure!(output.len() == layout.batch * self.hidden);
            let layout = LayoutParams::of(layout)?;
            check_status(unsafe {
                synapse_cuda_modernbert_forward(
                    self.raw.as_ptr(),
                    &layout,
                    input.as_ptr().cast(),
                    output.as_mut_ptr(),
                )
            })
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
        hidden: usize,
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
                hidden: 0,
            })
        }

        /// Copies the weights to the card, which reads nothing of them afterwards.
        pub fn load(&mut self, weights: &Qwen3Weights) -> Result<()> {
            self.binding.bind()?;
            let (hidden, intermediate) = (weights.hidden, weights.intermediate);
            let query_width = weights.query_heads * weights.head_dim;
            let key_width = weights.kv_heads * weights.head_dim;
            let matrix = |m, width| matrix(m, width * hidden, Precision::F16);
            let layers = weights
                .layers
                .iter()
                .map(|layer| {
                    Ok(Qwen3LayerParams {
                        input_norm: norm(&layer.input_norm, hidden)?,
                        post_attention_norm: norm(&layer.post_attention_norm, hidden)?,
                        q_weight: matrix(&layer.q_weight, query_width)?,
                        q_norm: norm(&layer.q_norm, weights.head_dim)?,
                        k_weight: matrix(&layer.k_weight, key_width)?,
                        k_norm: norm(&layer.k_norm, weights.head_dim)?,
                        v_weight: matrix(&layer.v_weight, key_width)?,
                        o_weight: matrix(&layer.o_weight, query_width)?,
                        gate_weight: matrix(&layer.gate_weight, intermediate)?,
                        up_weight: matrix(&layer.up_weight, intermediate)?,
                        down_weight: matrix(&layer.down_weight, intermediate)?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            check_status(unsafe {
                synapse_cuda_qwen3_load(
                    self.raw.as_ptr(),
                    hidden as u64,
                    weights.query_heads as u64,
                    weights.kv_heads as u64,
                    weights.head_dim as u64,
                    intermediate as u64,
                    layers.len() as u64,
                    weights.epsilon,
                    weights.rope_theta,
                    layers.as_ptr(),
                    norm(&weights.final_norm, hidden)?,
                    matrix(&weights.embeddings, weights.vocab_size)?,
                    weights.vocab_size as u64,
                )
            })?;
            self.hidden = hidden;
            Ok(())
        }

        /// `token_ids` holds the token of each row. `output` gets one pooled
        /// state per sequence.
        pub fn forward(
            &mut self,
            token_ids: &[u32],
            layout: &Layout,
            output: &mut [f32],
        ) -> Result<()> {
            self.binding.bind()?;
            ensure!(token_ids.len() == layout.rows());
            ensure!(output.len() == layout.batch * self.hidden);
            let layout = LayoutParams::of(layout)?;
            check_status(unsafe {
                synapse_cuda_qwen3_forward(
                    self.raw.as_ptr(),
                    &layout,
                    token_ids.as_ptr(),
                    output.as_mut_ptr(),
                )
            })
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
        fn synapse_cuda_modernbert_context_new(graphs_enabled: i32, precision: i32) -> *mut c_void;
        fn synapse_cuda_modernbert_context_free(context: *mut c_void);
        fn synapse_cuda_modernbert_load(
            context: *mut c_void,
            hidden: u64,
            heads: u64,
            intermediate: u64,
            layer_count: u64,
            epsilon: f32,
            global_theta: f32,
            local_theta: f32,
            local_half_window: u64,
            layers: *const ModernBertLayerParams,
            final_norm: *const f32,
        ) -> i32;
        fn synapse_cuda_modernbert_forward(
            context: *mut c_void,
            layout: *const LayoutParams,
            input: *const c_void,
            output: *mut f32,
        ) -> i32;
        fn synapse_cuda_qwen3_context_new(graphs_enabled: i32) -> *mut c_void;
        fn synapse_cuda_qwen3_context_free(context: *mut c_void);
        fn synapse_cuda_qwen3_load(
            context: *mut c_void,
            hidden: u64,
            query_heads: u64,
            kv_heads: u64,
            head_dim: u64,
            intermediate: u64,
            layer_count: u64,
            epsilon: f32,
            rope_theta: f32,
            layers: *const Qwen3LayerParams,
            final_norm: *const f32,
            embeddings: *const c_void,
            vocab_size: u64,
        ) -> i32;
        fn synapse_cuda_qwen3_forward(
            context: *mut c_void,
            layout: *const LayoutParams,
            token_ids: *const u32,
            output: *mut f32,
        ) -> i32;
        fn synapse_cuda_last_error() -> *const c_char;
        fn synapse_cuda_cublaslt_version() -> u64;
    }
}

#[cfg(any(not(feature = "cuda"), target_os = "macos"))]
mod enabled {
    use anyhow::{bail, Result};

    use crate::layout::Layout;
    use crate::model::{ModernBertWeights, Qwen3Weights};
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

    pub struct ModernBertContext;
    impl ModernBertContext {
        pub fn new(_graphs: bool, _precision: Precision) -> Result<Self> {
            bail!("owned CUDA is unavailable in this build")
        }
        pub fn load(&mut self, _weights: &ModernBertWeights) -> Result<()> {
            bail!("owned CUDA is unavailable in this build")
        }
        pub fn forward(
            &mut self,
            _input: &[u8],
            _layout: &Layout,
            _output: &mut [f32],
        ) -> Result<()> {
            bail!("owned CUDA is unavailable in this build")
        }
    }

    pub struct Qwen3Context;
    impl Qwen3Context {
        pub fn new(_graphs: bool, _precision: Precision) -> Result<Self> {
            bail!("owned CUDA is unavailable in this build")
        }
        pub fn load(&mut self, _weights: &Qwen3Weights) -> Result<()> {
            bail!("owned CUDA is unavailable in this build")
        }
        pub fn forward(
            &mut self,
            _token_ids: &[u32],
            _layout: &Layout,
            _output: &mut [f32],
        ) -> Result<()> {
            bail!("owned CUDA is unavailable in this build")
        }
    }
}

#[cfg(all(feature = "cuda", windows))]
pub use enabled::load_only_beside_program;
pub use enabled::{
    driver_identity, ensure_available, load_math_libraries, probe_hardware_floor,
    ModernBertContext, Qwen3Context,
};
