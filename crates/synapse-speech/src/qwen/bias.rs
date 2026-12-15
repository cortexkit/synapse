use cortexkit_role_media::{
    bias::{check_bias, trim_bias, Bias, BiasTerm},
    CheckError,
};

use super::NAME_LIST_LIMIT;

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
    let (kept, dropped) = bias.terms.split_at(applied.terms_used);
    Ok(TrimmedNameList { kept, dropped })
}
