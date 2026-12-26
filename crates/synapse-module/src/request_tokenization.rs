use std::ops::Range;

use super::*;

#[cfg(test)]
mod tests;

pub(super) async fn tokenize_blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T, WireOperationError> + Send + 'static,
) -> Result<T, WireOperationError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| artifact_invalid_error(error.to_string()))?
}

pub(super) async fn preflight_catalog<T: Send + 'static>(
    state: &Arc<ModuleState>,
    model_id: Option<&str>,
    required_fingerprint: Option<&str>,
    target_fingerprint: Option<&str>,
    request: T,
    inputs: impl FnOnce(&T) -> (Option<&str>, Vec<&str>) + Send + 'static,
) -> Result<Option<CatalogSequences>, WireOperationError> {
    if model_id.is_some_and(|id| !state.runtime.release_catalog.is_reserved_id(id)) {
        return Ok(None);
    }
    #[cfg(test)]
    let gate = state.runtime.tokenized_gate.lock().unwrap().take();
    let state = Arc::clone(state);
    let model_id = model_id.map(str::to_owned);
    let required = required_fingerprint.map(str::to_owned);
    let target = target_fingerprint.map(str::to_owned);
    let sequences = tokenize_blocking(move || {
        let (query, texts) = inputs(&request);
        preflight_catalog_sequences(
            &state,
            model_id.as_deref(),
            required.as_deref(),
            target.as_deref(),
            query,
            &texts,
        )
    })
    .await;
    #[cfg(test)]
    if let Some((tokenized, resolve)) = gate {
        tokenized.notify_one();
        resolve.notified().await;
    }
    sequences.map(Some)
}

pub(super) struct CatalogSequences {
    /// Kept until the lane is resolved: a lane that has to be loaded then takes
    /// this tokenizer instead of parsing the file again.
    pub _tokenizer: Arc<SanitizedTokenizer>,
    pub ids: Vec<Vec<u32>>,
    pub rerank_request: Option<RerankRequest>,
}

/// How much text is tokenized at a time. The tokenizer's own answer takes about a
/// hundred bytes per token, of which only the id is kept.
const ENCODE_GROUP_BYTES: usize = 1024 * 1024;

/// Cuts inputs of these lengths into groups of at most `ENCODE_GROUP_BYTES`, in
/// order. A longer input is a group of its own.
fn encode_groups(lengths: impl Iterator<Item = usize>) -> Vec<Range<usize>> {
    let mut groups: Vec<Range<usize>> = Vec::new();
    let mut bytes = 0;
    for (index, length) in lengths.enumerate() {
        bytes += length;
        match groups.last_mut() {
            Some(group) if bytes <= ENCODE_GROUP_BYTES => group.end = index + 1,
            _ => {
                groups.push(index..index + 1);
                bytes = length;
            }
        }
    }
    groups
}

/// Checks the lengths of `sequences`, the first of which is input `first`.
fn catalog_sequence_ceiling(
    first: usize,
    sequences: &[Vec<u32>],
) -> Result<(), WireOperationError> {
    if let Some((index, ids)) = (first..).zip(sequences).find(|(_, ids)| ids.len() > 8192) {
        return Err(WireOperationError::from_stable(
            StableError::sequence_too_long(ids.len(), 8192, Some(&index.to_string())),
            "composed input exceeds the catalog lane's context limit",
        ));
    }
    Ok(())
}

// Select by reserved ID, not profile flag: native Metal lanes lack that flag.
// Check the full composed input before loading a worker or admitting work.
pub(super) fn preflight_catalog_sequences(
    state: &ModuleState,
    model_id: Option<&str>,
    required_fingerprint: Option<&str>,
    target_fingerprint: Option<&str>,
    query: Option<&str>,
    texts: &[&str],
) -> Result<CatalogSequences, WireOperationError> {
    let task = if query.is_some() {
        ModelTask::Rerank
    } else {
        ModelTask::Embed
    };
    let (entry, backend) = select_catalog_lane(
        state,
        model_id,
        task,
        required_fingerprint,
        target_fingerprint,
    )?;
    let lane = backend.lane_id(&entry.id);
    let loaded = model_slot_snapshot(&state.runtime, &lane).and_then(|slot| slot.loaded);
    let tokenizer = if let Some(model) = loaded {
        Arc::clone(&model.tokenizer)
    } else {
        let files = entry.backend_files(&backend.backend);
        let file = files["tokenizer"];
        let path = state.model_cache.blob_path(&file.sha256);
        let install = current_catalog_install(state, &entry, &backend.backend)?.ok_or_else(||
            catalog_wire_error("model_not_installed", json!({"catalog_id":entry.id,"lane_id":lane,"download_op":"models.download","download_job_id":null}), "catalog installation disappeared"))?;
        use store::CatalogBlobCache;
        let size = CatalogCache(&state.model_cache)
            .blob_size(&file.sha256)
            .map_err(catalog_store_error)?;
        let digest = verified_catalog_file_digest(
            &state.store,
            &install,
            &file.path,
            &file.sha256,
            &path,
            hash_model_file,
        )?;
        if size != Some(file.size_bytes) || digest.as_deref() != Some(file.sha256.as_str()) {
            let error = catalog_artifact_error(file, digest, size);
            state
                .store
                .quarantine_catalog_blob(
                    &file.sha256,
                    &serde_json::to_value(&error).expect("wire error"),
                    &CatalogCache(&state.model_cache),
                    now_ms(),
                )
                .map_err(catalog_store_error)?;
            return Err(error);
        }
        shared_tokenizer(&path, catalog_tokenizer_config(&backend)?)
            .map_err(|error| artifact_invalid_error(error.to_string()))?
    };
    let profile = backend
        .profile
        .as_deref()
        .map(CatalogProfile::load)
        .transpose()
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
    if let Some(query) = query {
        return tokenize_rerank_pairs(
            &tokenizer,
            profile,
            query,
            texts,
            entry.id == "gte-reranker-modernbert-base",
            true,
        );
    }
    let terminal = if backend.family.as_deref() == Some("qwen3-0.6b") {
        let embed_profile = CatalogProfile::load("qwen3-embedding-0.6b.owned-metal")
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        let id = embed_profile.model()["grammar"]["terminal_tokens"][0]["id"]
            .as_u64()
            .expect("manifest EOS");
        Some(id as u32)
    } else {
        None
    };
    let mut ids = Vec::with_capacity(texts.len());
    for group in encode_groups(texts.iter().map(|text| text.len())) {
        let first = group.start;
        let mut encoded = encode_catalog_batch(&tokenizer, &texts[group], true)?;
        if let Some(terminal) = terminal {
            for ids in &mut encoded {
                if ids.last() != Some(&terminal) {
                    ids.push(terminal);
                }
            }
        }
        catalog_sequence_ceiling(first, &encoded)?;
        ids.append(&mut encoded);
    }
    Ok(CatalogSequences {
        _tokenizer: tokenizer,
        ids,
        rerank_request: None,
    })
}

pub(super) fn encode_catalog_batch(
    tokenizer: &SanitizedTokenizer,
    texts: &[&str],
    special: bool,
) -> Result<Vec<Vec<u32>>, WireOperationError> {
    let tokenizer = tokenizer.tokenizer();
    if let Ok(encodings) = tokenizer.encode_batch(texts.to_vec(), special) {
        return Ok(encodings
            .into_iter()
            .map(|encoding| encoding.get_ids().to_vec())
            .collect());
    }
    // The batch API can report any failing item. Preserve the first input error.
    texts
        .iter()
        .map(|text| {
            tokenizer
                .encode(*text, special)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| artifact_invalid_error(error.to_string()))
        })
        .collect()
}

pub(super) fn catalog_embed_batch(texts: &[&str], sequences: Vec<Vec<u32>>) -> TokenizedBatch {
    let counts = sequences
        .iter()
        .map(|ids| ids.len() as u32)
        .collect::<Vec<_>>();
    TokenizedBatch {
        batch: TokenBatch { items: sequences },
        disclosures: counts
            .iter()
            .map(|count| TruncationDisclosure {
                submitted_tokens: *count,
                effective_tokens: *count,
                truncated: false,
            })
            .collect(),
        real_token_counts: counts,
        embedded_texts: texts.iter().map(|text| (*text).to_string()).collect(),
        submitted_sha256s: texts
            .iter()
            .map(|text| sha256_hex(text.as_bytes()))
            .collect(),
    }
}

pub(super) async fn prepare_embed_batch(
    model: Arc<EmbeddingModel>,
    items: Arc<Vec<EmbedBatchItem>>,
    preflight: Option<CatalogSequences>,
) -> Result<TokenizedBatch, WireOperationError> {
    tokenize_blocking(move || {
        let texts = items
            .iter()
            .map(|item| item.text.as_str())
            .collect::<Vec<_>>();
        if let Some(preflight) = preflight {
            Ok(catalog_embed_batch(&texts, preflight.ids))
        } else {
            model
                .tokenizer
                .tokenize_batch_parallel(&texts)
                .map_err(|error| artifact_invalid_error(error.to_string()))
        }
    })
    .await
}

pub(super) fn compose_catalog_embed(
    model: &EmbeddingModel,
    tokenized: &mut TokenizedBatch,
) -> Result<(), WireOperationError> {
    let Some(id) = release_profile(&model.engine_identity) else {
        return Ok(());
    };
    let catalog =
        CatalogProfile::load(id).map_err(|error| artifact_invalid_error(error.to_string()))?;
    if catalog.slug == "qwen3-embedding-0.6b" {
        let terminal = catalog.model()["grammar"]["terminal_tokens"][0]["id"]
            .as_u64()
            .expect("manifest EOS") as u32;
        for (index, ids) in tokenized.batch.items.iter_mut().enumerate() {
            if ids.last() != Some(&terminal) {
                ids.push(terminal);
            }
            let count = ids.len().min(u32::MAX as usize) as u32;
            tokenized.real_token_counts[index] = count;
            tokenized.disclosures[index].submitted_tokens = count;
            tokenized.disclosures[index].effective_tokens = count;
        }
    }
    catalog_sequence_ceiling(0, &tokenized.batch.items)
}

pub(super) fn owned_rerank_pairs(
    model: &EmbeddingModel,
    query: &str,
    candidates: &[String],
) -> Result<Option<Vec<Vec<u32>>>, WireOperationError> {
    let catalog = release_profile(&model.engine_identity)
        .map(CatalogProfile::load)
        .transpose()
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
    if !matches!(&model.backend, EmbedBackend::Owned(_)) && catalog.is_none() {
        return Ok(None);
    }
    let candidates = candidates.iter().map(String::as_str).collect::<Vec<_>>();
    let pairs = tokenize_rerank_pairs(
        &model.tokenizer,
        catalog,
        query,
        &candidates,
        false,
        catalog.is_some(),
    )?;
    Ok(Some(pairs.ids))
}

// For this pinned tokenizer, the pair post-processor only adds special tokens;
// each tagged sequence has exactly the IDs of a standalone, no-special encode.
const MODERNBERT_PAIR_TOKENIZER: &str =
    "f64652c0d4292921662f8a34068ed38c9db4a8e78daae667eaff88a30494ef8b";

pub(super) fn reused_rerank_disclosures(
    tokenizer: &SanitizedTokenizer,
    request: &RerankRequest,
) -> Option<(Vec<u32>, Vec<TruncationDisclosure>)> {
    let lengths =
        std::iter::once(request.query.len()).chain(request.candidates.iter().map(Vec::len));
    // If resolution used a different tokenizer or would truncate a bare text,
    // take the original reply path, including any errors decoding kept IDs.
    if tokenizer.sanitized_sha256() != MODERNBERT_PAIR_TOKENIZER
        || lengths.clone().any(|len| len > tokenizer.max_tokens())
    {
        return None;
    }
    let counts: Vec<u32> = lengths.map(|len| len as u32).collect();
    let disclosures = counts
        .iter()
        .map(|&len| TruncationDisclosure {
            submitted_tokens: len,
            effective_tokens: len,
            truncated: false,
        })
        .collect();
    Some((counts, disclosures))
}

pub(super) fn tokenize_rerank_reply(
    tokenizer: &SanitizedTokenizer,
    params: &RerankScoreParams,
) -> Result<(RerankRequest, Vec<u32>, Vec<TruncationDisclosure>), WireOperationError> {
    let texts =
        std::iter::once(params.query.as_str()).chain(params.candidates.iter().map(String::as_str));
    let tokenized = tokenizer
        .tokenize_batch_without_special_tokens(texts)
        .map_err(|error| artifact_invalid_error(error.to_string()))?;
    let mut candidates = tokenized.batch.items;
    let query = candidates.remove(0);
    Ok((
        RerankRequest { query, candidates },
        tokenized.real_token_counts,
        tokenized.disclosures,
    ))
}

/// With `ceiling`, the first pair that is too long for a catalog lane is refused.
/// Each pair repeats the query, so a long text given as the query would grow with
/// the number of candidates if all pairs were built before the first is checked.
pub(super) fn tokenize_rerank_pairs(
    tokenizer: &Arc<SanitizedTokenizer>,
    catalog: Option<&CatalogProfile>,
    query: &str,
    candidates: &[&str],
    reuse_modernbert: bool,
    ceiling: bool,
) -> Result<CatalogSequences, WireOperationError> {
    let groups = encode_groups(candidates.iter().map(|text| query.len() + text.len()));
    let mut ids = Vec::with_capacity(candidates.len());
    if let Some(catalog) = catalog {
        if catalog.model()["grammar"]["kind"] == "template" {
            let template = &catalog.model()["grammar"]["template"];
            let encode = |text: &str| {
                tokenizer
                    .tokenizer()
                    .encode(text, false)
                    .map(|encoding| encoding.get_ids().to_vec())
                    .map_err(|error| artifact_invalid_error(error.to_string()))
            };
            let prefix = encode(template["prefix"].as_str().expect("template prefix"))?;
            let suffix = encode(template["suffix"].as_str().expect("template suffix"))?;
            let format = template["body_format"].as_str().expect("template body");
            let (head, tail) = format.split_once("{query}").expect("query placeholder");
            let (middle, end) = tail.split_once("{doc}").expect("doc placeholder");
            let head = head.replace(
                "{instruction}",
                template["instruction"]
                    .as_str()
                    .expect("template instruction"),
            );
            for group in groups {
                let first = group.start;
                // Tokenization across template boundaries can change the standalone counts.
                // Keep each body intact and leave reply counts to the bare-text path.
                let bodies: Vec<_> = candidates[group]
                    .iter()
                    .map(|candidate| format!("{head}{query}{middle}{candidate}{end}"))
                    .collect();
                for body in encode_catalog_batch(tokenizer, &text_refs(&bodies), false)? {
                    ids.push([prefix.as_slice(), &body, &suffix].concat());
                }
                if ceiling {
                    catalog_sequence_ceiling(first, &ids[first..])?;
                }
            }
            return Ok(CatalogSequences {
                _tokenizer: Arc::clone(tokenizer),
                ids,
                rerank_request: None,
            });
        }
    }
    let mut rerank_request = (reuse_modernbert
        && tokenizer.sanitized_sha256() == MODERNBERT_PAIR_TOKENIZER)
        .then(RerankRequest::default);
    for group in groups {
        let first = group.start;
        let inputs = candidates[group]
            .iter()
            .map(|candidate| (query, *candidate))
            .collect::<Vec<_>>();
        let encodings = tokenizer
            .tokenizer()
            .encode_batch(inputs, true)
            .map_err(|error| {
                artifact_invalid_error(format!("encode owned-metal rerank pairs: {error}"))
            })?;
        if let Some(raw) = &mut rerank_request {
            for (index, encoding) in (first..).zip(&encodings) {
                let mut candidate = Vec::new();
                for (&id, sequence) in encoding.get_ids().iter().zip(encoding.get_sequence_ids()) {
                    match sequence {
                        Some(0) if index == 0 => raw.query.push(id),
                        Some(1) => candidate.push(id),
                        _ => {}
                    }
                }
                raw.candidates.push(candidate);
            }
        }
        ids.extend(encodings.iter().map(|encoding| encoding.get_ids().to_vec()));
        if ceiling {
            catalog_sequence_ceiling(first, &ids[first..])?;
        }
    }
    if ids.iter().any(Vec::is_empty) {
        return Err(artifact_invalid_error(
            "owned-metal rerank pair tokenization produced an empty sequence",
        ));
    }
    Ok(CatalogSequences {
        _tokenizer: Arc::clone(tokenizer),
        ids,
        rerank_request,
    })
}

pub(super) fn text_refs<T: AsRef<str>>(texts: &[T]) -> Vec<&str> {
    texts.iter().map(AsRef::as_ref).collect()
}
