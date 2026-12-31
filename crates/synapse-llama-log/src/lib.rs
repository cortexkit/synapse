//! Quiets llama.cpp's log. A crate of its own, because it takes unsafe calls that the
//! worker program forbids itself.

use std::{
    ffi::{c_char, c_void, CStr},
    ptr::null_mut,
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

use llama_cpp_sys_2::{
    ggml_log_level, llama_log_set, mtmd_helper_log_set, GGML_LOG_LEVEL_CONT, GGML_LOG_LEVEL_ERROR,
    GGML_LOG_LEVEL_WARN,
};

/// From now on llama.cpp and its image reader write only warnings and errors to
/// standard error.
///
/// They report some forty lines for every new context, and each page and each text
/// gets a context of its own. Call it after loading a model: what llama.cpp says
/// while loading names the graphics card in use and is worth keeping.
pub fn keep_warnings_only() {
    // SAFETY: the callback lives as long as the program and needs no user data.
    unsafe {
        llama_log_set(Some(write_warning), null_mut());
        mtmd_helper_log_set(Some(write_warning), null_mut());
    }
}

unsafe extern "C" fn write_warning(level: ggml_log_level, text: *const c_char, _: *mut c_void) {
    if is_written(level) && !text.is_null() {
        // SAFETY: llama.cpp passes a string that ends with a zero byte.
        eprint!("{}", unsafe { CStr::from_ptr(text) }.to_string_lossy());
    }
}

/// A long line comes in parts, and only its first part says how serious it is.
fn is_written(level: ggml_log_level) -> bool {
    static LINE_IS_WRITTEN: AtomicBool = AtomicBool::new(false);
    if level != GGML_LOG_LEVEL_CONT {
        let written = level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
        LINE_IS_WRITTEN.store(written, Relaxed);
    }
    LINE_IS_WRITTEN.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use llama_cpp_sys_2::{
        GGML_LOG_LEVEL_CONT, GGML_LOG_LEVEL_ERROR, GGML_LOG_LEVEL_INFO, GGML_LOG_LEVEL_WARN,
    };

    #[test]
    fn a_continued_line_is_written_only_when_it_began_as_a_warning() {
        let levels = [
            GGML_LOG_LEVEL_INFO,
            GGML_LOG_LEVEL_CONT,
            GGML_LOG_LEVEL_WARN,
            GGML_LOG_LEVEL_CONT,
            GGML_LOG_LEVEL_ERROR,
            GGML_LOG_LEVEL_INFO,
            GGML_LOG_LEVEL_CONT,
        ];
        assert_eq!(
            levels.map(super::is_written),
            [false, false, true, true, true, false, false]
        );
    }
}
