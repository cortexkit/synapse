//! Checks that the system's Vulkan loader is there before code that calls it.

use std::ffi::{c_void, CStr};

/// The file that the operating system searches for.
pub const FILE: &str = if cfg!(windows) {
    "vulkan-1.dll"
} else {
    "libvulkan.so.1"
};

/// The functions that ggml-vulkan calls by name. It fetches the others through
/// the first one.
const FUNCTIONS: [&CStr; 3] = [
    c"vkGetInstanceProcAddr",
    c"vkGetPhysicalDeviceFeatures2",
    c"vkCmdCopyBuffer",
];

/// Loads the Vulkan loader and keeps it for the life of the process. The error
/// says why the file can't be used.
pub fn ensure_available() -> Result<(), String> {
    require(FILE, &FUNCTIONS)
}

fn require(file: &str, functions: &[&CStr]) -> Result<(), String> {
    let library = open(file)?;
    for name in functions {
        if !has_function(library, name) {
            return Err(format!("{file} has no function {}", name.to_string_lossy()));
        }
    }
    Ok(())
}

#[cfg(unix)]
fn open(file: &str) -> Result<*mut c_void, String> {
    let name = std::ffi::CString::new(file).map_err(|error| error.to_string())?;
    // SAFETY: name is NUL-terminated and outlives the call. The library is
    // never closed, so its handle stays valid.
    let library = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if !library.is_null() {
        return Ok(library);
    }
    // SAFETY: dlerror returns null or a NUL-terminated string that stays valid
    // until this thread's next dl* call; it is copied before that.
    let message = unsafe {
        let message = libc::dlerror();
        if message.is_null() {
            return Err(format!("cannot load {file}"));
        }
        CStr::from_ptr(message).to_string_lossy().into_owned()
    };
    Err(message)
}

#[cfg(unix)]
fn has_function(library: *mut c_void, name: &CStr) -> bool {
    // SAFETY: library is a handle from dlopen that is never closed, and name is
    // NUL-terminated. The address is only compared with null.
    !unsafe { libc::dlsym(library, name.as_ptr()) }.is_null()
}

#[cfg(windows)]
fn open(file: &str) -> Result<*mut c_void, String> {
    let name: Vec<u16> = file.encode_utf16().chain(Some(0)).collect();
    // SAFETY: name is NUL-terminated and outlives the call. The library is
    // never freed, so its handle stays valid.
    let library = unsafe { windows_sys::Win32::System::LibraryLoader::LoadLibraryW(name.as_ptr()) };
    if library.is_null() {
        return Err(format!("{file}: {}", std::io::Error::last_os_error()));
    }
    Ok(library)
}

#[cfg(windows)]
fn has_function(library: *mut c_void, name: &CStr) -> bool {
    // SAFETY: library is a handle from LoadLibraryW that is never freed, and
    // name is NUL-terminated. The address is not called.
    unsafe {
        windows_sys::Win32::System::LibraryLoader::GetProcAddress(library, name.as_ptr().cast())
    }
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refusal_names_the_missing_file_or_function() {
        let missing = "synapse-no-such-library";
        assert!(require(missing, &[]).unwrap_err().contains(missing));

        let (system, function) = if cfg!(windows) {
            ("kernel32.dll", c"GetTickCount")
        } else {
            ("libc.so.6", c"getpid")
        };
        require(system, &[function]).unwrap();
        let error = require(system, &[function, c"synapse_no_such_function"]).unwrap_err();
        assert!(
            error.contains(system) && error.contains("synapse_no_such_function"),
            "{error}"
        );
    }
}
