use cortexkit_role_media::{
    bias::{check_bias, trim_bias, Bias, BiasTerm},
    CheckError,
};

use super::{Tokenizer, NAME_LIST_LIMIT, NAME_LIST_TOKENS};

#[derive(Debug)]
pub struct TrimmedNameList<'a> {
    pub kept: &'a [BiasTerm],
    pub dropped: &'a [BiasTerm],
}

/// Validate the whole request before splitting its terms in rank order.
/// Phrase limits do not forward the caller's prompt.
pub fn trim_name_list(bias: &Bias) -> Result<TrimmedNameList<'_>, CheckError> {
    check_bias(bias)?;
    let costs = vec![1; bias.terms.len()];
    let applied = trim_bias(&costs, None, NAME_LIST_LIMIT as u64);
    let used = fitting_prefix(&bias.terms[..applied.terms_used]);
    let (kept, dropped) = bias.terms.split_at(used);
    Ok(TrimmedNameList { kept, dropped })
}

/// How many leading names fit into [`NAME_LIST_TOKENS`].
fn fitting_prefix(terms: &[BiasTerm]) -> usize {
    let names: Vec<&str> = terms.iter().map(|term| term.text.as_str()).collect();
    let fits = |count: usize| {
        Tokenizer::pinned()
            .context_tokens(&names[..count], None)
            .is_ok_and(|tokens| tokens <= NAME_LIST_TOKENS)
    };
    if fits(names.len()) {
        return names.len();
    }
    // Every try encodes the list again, so halve the range instead of dropping
    // one name at a time.
    let (mut used, mut over) = (0, names.len());
    while over - used > 1 {
        let middle = (used + over) / 2;
        if fits(middle) {
            used = middle;
        } else {
            over = middle;
        }
    }
    used
}
