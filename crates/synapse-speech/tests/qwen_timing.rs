use synapse_speech::{normalize_words, qwen::align_words, Error, Word};

fn word(text: &str, start_ms: f64, end_ms: f64) -> Word {
    Word {
        word: text.into(),
        start_ms,
        end_ms,
    }
}

fn check(text: &str, anchors: &[Word], duration: f64, expected: &[Word]) {
    let words = align_words(text, anchors, duration).unwrap();
    assert_eq!(words, expected);
    let mut previous = 0.0;
    for w in words {
        assert!(w.start_ms.is_finite() && w.end_ms.is_finite());
        assert!(0.0 <= w.start_ms && w.start_ms <= w.end_ms && w.end_ms <= duration);
        assert!(w.start_ms >= previous);
        previous = w.start_ms;
    }
}

#[test]
fn listed_name_missing_from_companion_shares_gap() {
    check(
        "call Ada Lovelace now",
        &[word("call", 10.0, 20.0), word("now", 60.0, 80.0)],
        100.0,
        &[
            word("call", 10.0, 20.0),
            word("Ada", 20.0, 40.0),
            word("Lovelace", 40.0, 60.0),
            word("now", 60.0, 80.0),
        ],
    );
}

#[test]
fn all_words_align_with_normalization_for_matching_only() {
    check(
        "ＳＴＲＡＳＳＥ!\tHello,\nWORLD",
        &[
            word("Straße", 10.0, 20.0),
            word("hello", 30.0, 40.0),
            word("world", 50.0, 60.0),
        ],
        100.0,
        &[
            word("ＳＴＲＡＳＳＥ!", 10.0, 20.0),
            word("Hello,", 30.0, 40.0),
            word("WORLD", 50.0, 60.0),
        ],
    );
    assert_eq!(
        normalize_words("(Straße) ＨＥＬＬＯ a—b ①"),
        ["strasse", "hello", "ab", "1"]
    );
}

#[test]
fn leading_and_trailing_unaligned_runs_share_duration_edges() {
    check(
        "first two middle last two",
        &[word("middle", 40.0, 60.0)],
        100.0,
        &[
            word("first", 0.0, 20.0),
            word("two", 20.0, 40.0),
            word("middle", 40.0, 60.0),
            word("last", 60.0, 80.0),
            word("two", 80.0, 100.0),
        ],
    );
}

#[test]
fn empty_normalized_words_share_companion_span_without_aligning() {
    check(
        "... !!! —",
        &[word("speech", 10.0, 30.0), word("here", 50.0, 70.0)],
        100.0,
        &[
            word("...", 10.0, 30.0),
            word("!!!", 30.0, 50.0),
            word("—", 50.0, 70.0),
        ],
    );
}

#[test]
fn repeated_word_ties_choose_earliest_position() {
    check(
        "go go",
        &[word("go", 20.0, 40.0)],
        100.0,
        &[word("go", 20.0, 40.0), word("go", 40.0, 100.0)],
    );
    check(
        "go",
        &[word("go", 20.0, 40.0), word("go", 60.0, 80.0)],
        100.0,
        &[word("go", 20.0, 40.0)],
    );
}

#[test]
fn substitutions_win_edit_distance_ties_and_keep_anchor_times() {
    check(
        "left right",
        &[word("right", 10.0, 20.0), word("left", 30.0, 40.0)],
        100.0,
        &[word("left", 10.0, 20.0), word("right", 30.0, 40.0)],
    );
}

#[test]
fn overlapping_and_zero_duration_anchors_never_reverse_gap_words() {
    check(
        "one missing two",
        &[word("one", 10.0, 70.0), word("two", 30.0, 50.0)],
        100.0,
        &[
            word("one", 10.0, 70.0),
            word("missing", 30.0, 30.0),
            word("two", 30.0, 50.0),
        ],
    );
    check(
        "one ... two",
        &[word("one", 30.0, 30.0), word("two", 30.0, 30.0)],
        100.0,
        &[
            word("one", 30.0, 30.0),
            word("...", 30.0, 30.0),
            word("two", 30.0, 30.0),
        ],
    );
}

#[test]
fn invalid_companion_times_and_missing_words_are_refused() {
    for anchors in [
        vec![word("bad", f64::NAN, 30.0)],
        vec![word("bad", 0.0, f64::INFINITY)],
        vec![word("bad", -1.0, 20.0)],
        vec![word("bad", 40.0, 20.0)],
        vec![word("bad", 20.0, 101.0)],
        vec![word("one", 20.0, 30.0), word("two", 10.0, 40.0)],
        vec![],
    ] {
        assert!(matches!(
            align_words("text", &anchors, 100.0),
            Err(Error::InvalidWordTiming(_))
        ));
    }
    for duration in [f64::NAN, f64::INFINITY, -1.0] {
        assert!(matches!(
            align_words("text", &[], duration),
            Err(Error::InvalidWordTiming(_))
        ));
    }
    assert!(align_words(" \t\n", &[], 100.0).unwrap().is_empty());
}

/// The pairs an alignment finds with the cost of every cell at hand.
fn pairs_by_full_table(text: &[&str], companion: &[&str]) -> Vec<(usize, usize)> {
    let (rows, cols) = (text.len() + 1, companion.len() + 1);
    let mut costs = vec![vec![0usize; cols]; rows];
    for i in (0..rows).rev() {
        for j in (0..cols).rev() {
            costs[i][j] = if i == text.len() {
                companion.len() - j
            } else if j == companion.len() {
                text.len() - i
            } else {
                (costs[i + 1][j + 1] + usize::from(text[i] != companion[j]))
                    .min(1 + costs[i + 1][j])
                    .min(1 + costs[i][j + 1])
            };
        }
    }
    let (mut i, mut j, mut pairs) = (0, 0, Vec::new());
    while i < text.len() && j < companion.len() {
        if costs[i][j] == costs[i + 1][j + 1] + usize::from(text[i] != companion[j]) {
            pairs.push((i, j));
            i += 1;
            j += 1;
        } else if costs[i][j] == 1 + costs[i + 1][j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    pairs
}

#[test]
fn alignment_takes_the_same_pairs_as_a_full_cost_table() {
    let mut state = 7u32;
    let mut random = |below: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) as usize % below
    };
    // Few different words, so that many alignments cost the same.
    let vocabulary = ["a", "b", "c", "d"];
    for _ in 0..500 {
        let mut words =
            |count: usize| -> Vec<&str> { (0..count).map(|_| vocabulary[random(4)]).collect() };
        let (text, companion) = (words(17), words(12));
        let anchors: Vec<_> = companion
            .iter()
            .enumerate()
            .map(|(j, text)| word(text, j as f64 * 100.0, j as f64 * 100.0 + 50.0))
            .collect();
        let aligned = align_words(&text.join(" "), &anchors, 1_200.0).unwrap();
        for (i, j) in pairs_by_full_table(&text, &companion) {
            assert_eq!(
                (aligned[i].start_ms, aligned[i].end_ms),
                (anchors[j].start_ms, anchors[j].end_ms),
                "word {i} of {text:?} against {companion:?}"
            );
        }
    }
}
