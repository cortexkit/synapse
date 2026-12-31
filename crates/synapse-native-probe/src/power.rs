//! Whether the computer runs on battery now.

/// `None` if the system doesn't tell. A computer without a battery says `false`.
#[cfg(target_os = "linux")]
pub fn on_battery() -> Option<bool> {
    linux::on_battery(std::path::Path::new("/sys/class/power_supply"))
}

#[cfg(target_os = "linux")]
mod linux {
    use std::{fs, path::Path};

    pub(super) fn on_battery(supplies: &Path) -> Option<bool> {
        let (mut unplugged, mut batteries) = (false, Vec::new());
        for supply in fs::read_dir(supplies).ok()?.flatten() {
            let read = |name: &str| fs::read_to_string(supply.path().join(name)).ok();
            // The battery of a mouse or a headset has the scope "Device".
            if read("scope").is_some_and(|scope| scope.trim() == "Device") {
                continue;
            }
            match read("type").as_deref().map(str::trim) {
                Some("Battery") => batteries.push(supply.path()),
                Some(_) => match read("online").as_deref().map(str::trim) {
                    Some("0") => unplugged = true,
                    Some(_) => return Some(false),
                    None => {}
                },
                None => {}
            }
        }
        // Asking a battery can take the laptop's firmware many milliseconds, so
        // its own word counts only where no socket or plug is listed.
        Some(if unplugged {
            !batteries.is_empty()
        } else {
            batteries.iter().any(|battery| {
                fs::read_to_string(battery.join("status"))
                    .is_ok_and(|status| status.trim() == "Discharging")
            })
        })
    }

    #[test]
    fn a_plugged_in_or_batteryless_computer_is_not_on_battery() {
        let root =
            std::env::temp_dir().join(format!("synapse-power-supply-{}", std::process::id()));
        for (name, supplies, expected) in [
            ("none", &[][..], Some(false)),
            (
                "plugged",
                &[
                    ("Battery", "status", "Not charging"),
                    ("Mains", "online", "1"),
                ],
                Some(false),
            ),
            (
                "two sockets, one used",
                &[
                    ("Mains", "online", "0"),
                    ("USB", "online", "1"),
                    ("Battery", "status", "Charging"),
                ],
                Some(false),
            ),
            (
                "unplugged",
                &[
                    ("Mains", "online", "0"),
                    ("Battery", "status", "Discharging"),
                ],
                Some(true),
            ),
            (
                "battery only",
                &[("Battery", "status", "Discharging")],
                Some(true),
            ),
            ("a mouse", &[("Battery", "scope", "Device")], Some(false)),
        ] {
            let folder = root.join(name);
            fs::create_dir_all(&folder).unwrap();
            for (index, (kind, file, value)) in supplies.iter().enumerate() {
                let supply = folder.join(index.to_string());
                fs::create_dir_all(&supply).unwrap();
                fs::write(supply.join("type"), format!("{kind}\n")).unwrap();
                fs::write(supply.join(file), format!("{value}\n")).unwrap();
            }
            assert_eq!(on_battery(&folder), expected, "{name}");
        }
        assert_eq!(on_battery(&root.join("missing")), None);
        fs::remove_dir_all(root).unwrap();
    }
}

/// `None` if the system doesn't tell. A computer without a battery says `false`.
#[cfg(target_os = "macos")]
pub fn on_battery() -> Option<bool> {
    use std::ffi::{c_char, c_void, CStr};

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> *const c_void;
        fn IOPSGetProvidingPowerSourceType(snapshot: *const c_void) -> *const c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(object: *const c_void);
        fn CFStringGetCString(
            string: *const c_void,
            buffer: *mut c_char,
            size: isize,
            encoding: u32,
        ) -> u8;
    }
    const UTF8: u32 = 0x0800_0100;

    let mut name: [c_char; 32] = [0; 32];
    // SAFETY: the snapshot is released once, after its string has been copied
    // into a buffer of the given size, which ends with a zero on success.
    let copied = unsafe {
        let snapshot = IOPSCopyPowerSourcesInfo();
        if snapshot.is_null() {
            return None;
        }
        let source = IOPSGetProvidingPowerSourceType(snapshot);
        let copied = !source.is_null()
            && CFStringGetCString(source, name.as_mut_ptr(), name.len() as isize, UTF8) != 0;
        CFRelease(snapshot);
        copied
    };
    if !copied {
        return None;
    }
    // SAFETY: CFStringGetCString succeeded, so the buffer holds a C string.
    match unsafe { CStr::from_ptr(name.as_ptr()) }.to_bytes() {
        b"AC Power" => Some(false),
        b"Battery Power" | b"UPS Power" => Some(true),
        _ => None,
    }
}

/// `None` if the system doesn't tell. A computer without a battery says `false`.
#[cfg(windows)]
pub fn on_battery() -> Option<bool> {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};

    let mut status = SYSTEM_POWER_STATUS::default();
    // SAFETY: the structure is writable and the call doesn't keep the pointer.
    if unsafe { GetSystemPowerStatus(&mut status) } == 0 {
        return None;
    }
    match status.ACLineStatus {
        0 => Some(true),
        1 => Some(false),
        _ => None,
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub fn on_battery() -> Option<bool> {
    None
}
