//! Shared Git provenance stamping for Synapse Cargo build scripts.

use std::path::Path;
use std::process::Command;

/// Emit Cargo rerun watches and clean/dirty revision variables for the calling crate.
pub fn emit_git_provenance() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let workspace = Path::new(&manifest_dir).join("../..");
    let git_dir = workspace.join(".git");
    if git_dir.exists() {
        // A worktree's .git entry is a pointer file, not a directory. Resolve
        // real metadata paths instead of registering always-stale missing files.
        let mut names = vec![
            "HEAD".to_string(),
            "index".to_string(),
            "packed-refs".to_string(),
        ];
        // Other branches moving do not change this checkout's provenance, so
        // watch this branch's loose ref rather than the whole common refs tree.
        // Switching branches or detaching rewrites the separately watched HEAD.
        if let Some(reference) = git(&manifest_dir, &["symbolic-ref", "-q", "HEAD"]) {
            names.push(reference);
        }
        for name in names {
            if let Some(path) = git(&manifest_dir, &["rev-parse", "--git-path", &name]) {
                let path = Path::new(&manifest_dir).join(path);
                // Packed references and loose branch refs are optional. A
                // missing watch would force a rebuild on every Cargo invocation.
                if path.exists() {
                    println!("cargo:rerun-if-changed={}", path.display());
                }
            }
        }
        // An unstaged edit touches none of those, and a cached "clean" stamp
        // over edited sources would attest code HEAD does not describe. So the
        // source trees this binary is built from also rerun the script.
        for source in ["crates", "Cargo.toml", "Cargo.lock"] {
            println!(
                "cargo:rerun-if-changed={}",
                workspace.join(source).display()
            );
        }
        let parity = workspace.join("bench/parity");
        for source in PARITY_SOURCES {
            println!("cargo:rerun-if-changed={}", parity.join(source).display());
        }
    }
    println!("cargo:rerun-if-env-changed={REMOTE_CLEAN_ENV}");
    println!("cargo:rerun-if-env-changed={REMOTE_COMMIT_ENV}");
    let Some(revision) = git(&manifest_dir, &["rev-parse", "HEAD"]) else {
        // Remote build jobs on some runners receive the files without `.git`.
        // The runner then says whether those files are exactly the sender's
        // commit; only that case can be attested.
        let clean = std::env::var(REMOTE_CLEAN_ENV).ok();
        let commit = std::env::var(REMOTE_COMMIT_ENV).ok();
        if let Some(revision) = remote_clean_revision(clean.as_deref(), commit.as_deref()) {
            println!("cargo:rustc-env=SYNAPSE_BUILD_REV={revision}");
            println!("cargo:rustc-env=SYNAPSE_BUILD_TREE=clean");
        }
        return;
    };
    if !is_full_revision(&revision) {
        return;
    }
    // Dirty source cannot be attested to HEAD, so the runtime reports only why
    // this build omitted its commit rather than carrying a misleading revision.
    let Some(status) = git(&manifest_dir, &["status", "--porcelain"]) else {
        return;
    };
    let tree = if status.is_empty() { "clean" } else { "dirty" };
    println!("cargo:rustc-env=SYNAPSE_BUILD_REV={revision}");
    println!("cargo:rustc-env=SYNAPSE_BUILD_TREE={tree}");
}

/// The files and folders of `bench/parity` that the programs compile in. The
/// rest of it is thousands of reference recordings and traces, which Cargo
/// would otherwise look through at every build.
const PARITY_SOURCES: [&str; 14] = [
    "Cargo.toml",
    "checkpoints",
    "fixtures/index.json",
    "fixtures/parakeet-tdt-0.6b-v3/self-check",
    "fixtures/parakeet-tdt-0.6b-v3/self-check.json",
    "fixtures/qwen3-asr-1.7b/self-check",
    "fixtures/qwen3-asr-1.7b/self-check.json",
    "machines.json",
    "models.json",
    "oracles",
    "reference/qwen3-asr-quant-profile.json",
    "reference/qwen3-asr-reference.json",
    "release-assets.json",
    "src",
];

/// Set by the remote build runner: `1` when the job's files are exactly the
/// tree of [`REMOTE_COMMIT_ENV`], `0` when they differ, unset when unknown.
const REMOTE_CLEAN_ENV: &str = "CK_REMOTE_SOURCE_CLEAN";
/// The commit the remote build runner received the files from. When the files
/// differ, it can name a snapshot commit that exists in no repository.
const REMOTE_COMMIT_ENV: &str = "CK_REMOTE_SOURCE_COMMIT";

/// The revision a build without `.git` may claim: the runner's commit, only
/// when the runner says the files match it exactly.
fn remote_clean_revision<'a>(clean: Option<&str>, commit: Option<&'a str>) -> Option<&'a str> {
    let commit = commit?.trim();
    (clean == Some("1") && is_full_revision(commit)).then_some(commit)
}

fn is_full_revision(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn git(dir: &str, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        // Reading provenance must not refresh the watched index and force a
        // rebuild on every Cargo invocation.
        .env("GIT_OPTIONAL_LOCKS", "0")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8(output.stdout).ok()?.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::{remote_clean_revision, PARITY_SOURCES};
    use std::path::{Component, Path, PathBuf};

    const COMMIT: &str = "36ea0912bddca20132956130df79b544467c5ac8";

    #[test]
    fn remote_commit_is_claimed_only_when_the_runner_says_the_files_match() {
        assert_eq!(remote_clean_revision(Some("1"), Some(COMMIT)), Some(COMMIT));
        assert_eq!(remote_clean_revision(Some("0"), Some(COMMIT)), None);
        assert_eq!(remote_clean_revision(None, Some(COMMIT)), None);
        assert_eq!(remote_clean_revision(Some("1"), None), None);
        assert_eq!(remote_clean_revision(Some("1"), Some("36ea0912")), None);
    }

    fn rust_sources(directory: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_sources(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "rs")
                && !path.to_string_lossy().ends_with("tests.rs")
            {
                found.push(path);
            }
        }
    }

    /// The files under `parity` that `source` embeds. The path of an `include_*!`
    /// is the first text after it with a slash, also inside a `concat!`.
    fn embedded(parity: &Path, source: &Path) -> Vec<PathBuf> {
        let text = std::fs::read_to_string(source).unwrap();
        ["include_bytes!(", "include_str!("]
            .iter()
            .flat_map(|include| text.split(include).skip(1))
            .filter_map(|after| {
                let mut texts = after.split('"').skip(1).step_by(2);
                let named = texts.find(|text| text.contains('/'))?;
                if let Some((_, inside)) = named.split_once("bench/parity/") {
                    return Some(inside.into());
                }
                let mut path = PathBuf::new();
                for part in source.parent()?.join(named).components() {
                    if part == Component::ParentDir {
                        path.pop();
                    } else {
                        path.push(part);
                    }
                }
                path.strip_prefix(parity).ok().map(Path::to_path_buf)
            })
            .collect()
    }

    #[test]
    fn every_embedded_parity_file_makes_the_stamp_run_again() {
        let package = Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace = package.ancestors().nth(2).unwrap();
        let parity = workspace.join("bench/parity");
        for source in PARITY_SOURCES {
            // Cargo runs a build script every time if a watched file is missing.
            assert!(parity.join(source).exists(), "{source} is missing");
        }
        let mut sources = Vec::new();
        rust_sources(&parity.join("src"), &mut sources);
        for member in std::fs::read_dir(workspace.join("crates")).unwrap() {
            let member = member.unwrap().path();
            // This package embeds nothing, it only names the macros.
            if member != package && member.join("src").is_dir() {
                rust_sources(&member.join("src"), &mut sources);
            }
        }
        let mut checked = 0;
        for source in &sources {
            for file in embedded(&parity, source) {
                // Only the unit tests of a crate embed these.
                if file.starts_with("tests") {
                    continue;
                }
                assert!(
                    // A macro that appends the file name shows only the folder.
                    PARITY_SOURCES
                        .iter()
                        .any(|watched| file.starts_with(watched)
                            || Path::new(watched).starts_with(&file)),
                    "{} embeds bench/parity/{}, which no watch covers",
                    source.display(),
                    file.display()
                );
                checked += 1;
            }
        }
        assert!(checked > 10, "found only {checked} embedded files");
    }
}
