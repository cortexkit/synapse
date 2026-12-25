//! Printing for commands whose reader may stop early, as `head` and `less` do. The
//! command then goes on without output, so its exit code still says whether it
//! worked. `println!` would end it with a panic.

use std::{
    fmt::Display,
    io::{self, ErrorKind, Write},
};

/// Prints one line of the command's answer.
pub fn print_line(line: impl Display) {
    write_line(io::stdout().lock(), line);
}

/// Prints one line beside the answer, such as progress.
pub(crate) fn print_note(line: impl Display) {
    write_line(io::stderr().lock(), line);
}

fn write_line(mut stream: impl Write, line: impl Display) {
    match writeln!(stream, "{line}") {
        Err(error) if error.kind() != ErrorKind::BrokenPipe => {
            panic!("failed to print: {error}")
        }
        _ => {}
    }
}
