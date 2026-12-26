//! The choice of the cached plans that make room for a new one, which is C++
//! without any CUDA call. The system's own compiler can therefore test it.
#![cfg(unix)]

use std::path::Path;
use std::process::Command;

#[test]
fn resting_plans_make_room_for_a_new_one() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/plan_room.cpp");
    let program = Path::new(env!("CARGO_TARGET_TMPDIR")).join("plan_room");
    let compiled = Command::new("c++")
        .arg("-std=c++17")
        .arg(source)
        .arg("-o")
        .arg(&program)
        .status()
        .expect("run the C++ compiler");
    assert!(compiled.success());
    assert!(Command::new(program).status().unwrap().success());
}
