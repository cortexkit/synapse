//! Embeds the git commit this binary was built from, as the module's build script
//! does: a result of the runner names the commit that it checked.

fn main() {
    synapse_build_stamp::emit_git_provenance();
}
