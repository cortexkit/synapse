//! The worker must start a model on x86-64 processors without AVX.
#![cfg(target_arch = "x86_64")]

use std::ffi::CStr;

#[test]
fn llama_processor_code_does_not_require_avx() {
    // SAFETY: llama.cpp returns a static, NUL-terminated string.
    let info = unsafe { CStr::from_ptr(llama_cpp_sys_2::llama_print_system_info()) };
    let info = info.to_str().unwrap();
    assert!(
        info.contains("CPU"),
        "no processor backend reported: {info}"
    );
    assert!(!info.contains("AVX"), "built for AVX: {info}");
}
