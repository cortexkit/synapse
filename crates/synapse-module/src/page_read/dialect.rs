use std::fmt::Write;

use super::Task;

pub(super) fn project(task: Task, paddle: bool, text: &str) -> (String, bool) {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "[Non-Text]" {
        return (String::new(), true);
    }
    let output = match task {
        Task::Table if paddle => paddle_table(trimmed),
        Task::Formula => formula(trimmed).to_owned(),
        // GLM-OCR begins every answer with a line break.
        _ => trimmed.to_owned(),
    };
    let empty = output.trim().is_empty();
    (output, empty)
}

fn formula(text: &str) -> &str {
    for (open, close) in [("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")] {
        if let Some(inner) = text.strip_prefix(open).and_then(|s| s.strip_suffix(close)) {
            return inner.trim();
        }
    }
    text
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    Cell,
    Left,
    Up,
    Both,
    Row,
}

fn rows(text: &str) -> Vec<Vec<(Mark, &str)>> {
    let markers = [
        ("<fcel>", Mark::Cell),
        ("<ecel>", Mark::Cell),
        ("<lcel>", Mark::Left),
        ("<ucel>", Mark::Up),
        ("<xcel>", Mark::Both),
        ("<nl>", Mark::Row),
    ];
    let mut rows = vec![vec![]];
    let mut previous = Mark::Row;
    let mut start = 0;
    for (index, _) in text.match_indices('<') {
        let Some((tag, mark)) = markers
            .iter()
            .find(|(tag, _)| text[index..].starts_with(tag))
        else {
            continue;
        };
        push_cell(&mut rows, previous, &text[start..index]);
        start = index + tag.len();
        previous = *mark;
    }
    push_cell(&mut rows, previous, &text[start..]);
    if rows.last().is_some_and(Vec::is_empty) {
        rows.pop();
    }
    rows
}

fn push_cell<'a>(rows: &mut Vec<Vec<(Mark, &'a str)>>, mark: Mark, text: &'a str) {
    if mark == Mark::Row && !rows.last().expect("first row").is_empty() {
        rows.push(vec![]);
    }
    if mark != Mark::Row || !text.trim().is_empty() {
        rows.last_mut().expect("first row").push((mark, text));
    }
}

struct Cell<'a> {
    row: usize,
    col: usize,
    height: usize,
    width: usize,
    count: usize,
    text: &'a str,
}

fn paddle_table(text: &str) -> String {
    let rows = rows(text);
    let mut grid: Vec<Vec<usize>> = Vec::new();
    let mut cells: Vec<Cell<'_>> = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        let mut current = Vec::new();
        for (c, &(mark, text)) in row.iter().enumerate() {
            let left = current.last().copied();
            let up = grid.last().and_then(|row| row.get(c)).copied();
            let owner = match mark {
                Mark::Left => left,
                Mark::Up => up,
                Mark::Both if left == up => up,
                _ => None,
            };
            if let Some(owner) = owner.filter(|_| text.trim().is_empty()) {
                let cell = &mut cells[owner];
                cell.width = cell.width.max(c - cell.col + 1);
                cell.height = cell.height.max(r - cell.row + 1);
                cell.count += 1;
                current.push(owner);
            } else {
                current.push(cells.len());
                cells.push(Cell {
                    row: r,
                    col: c,
                    height: 1,
                    width: 1,
                    count: 1,
                    text,
                });
            }
        }
        grid.push(current);
    }
    let mut table = String::from("<table>");
    // HTML spans must be rectangular. Keep the unmerged grid, including all
    // recovered text, if a broken span would overlap a different cell.
    let valid = cells
        .iter()
        .all(|cell| cell.height * cell.width == cell.count);
    for (r, row) in rows.iter().enumerate() {
        table.push_str("<tr>");
        for (c, &(_, text)) in row.iter().enumerate() {
            if valid {
                let cell = &cells[grid[r][c]];
                if r == cell.row && c == cell.col {
                    append_cell(&mut table, cell.text, cell.width, cell.height);
                }
            } else {
                append_cell(&mut table, text, 1, 1);
            }
        }
        table.push_str("</tr>");
    }
    table.push_str("</table>");
    table
}

fn append_cell(html: &mut String, text: &str, width: usize, height: usize) {
    html.push_str("<td");
    if width > 1 {
        write!(html, " colspan=\"{width}\"").expect("string write");
    }
    if height > 1 {
        write!(html, " rowspan=\"{height}\"").expect("string write");
    }
    html.push('>');
    for ch in text.chars() {
        match ch {
            '&' => html.push_str("&amp;"),
            '<' => html.push_str("&lt;"),
            '>' => html.push_str("&gt;"),
            '"' => html.push_str("&quot;"),
            '\'' => html.push_str("&#39;"),
            _ => html.push(ch),
        }
    }
    html.push_str("</td>");
}
