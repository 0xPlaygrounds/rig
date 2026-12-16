//! Generation configuration, sampling, incremental decoding, and inference sessions.
//!
//! ```
//! use rig_candle::GenerationConfig;
//!
//! let config = GenerationConfig { temperature: 0.0, ..Default::default() };
//! ```

use rig_core::completion::CompletionRequest;
use rig_core::completion::options::FinalBody;
use serde::Deserialize;

use crate::CandleError;

/// Sampling and length defaults used when a completion request does not override them.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationConfig {
    /// Maximum number of tokens generated for a request.
    pub max_tokens: u64,
    /// Sampling temperature. Zero selects greedy decoding.
    pub temperature: f64,
    /// Optional number of highest-probability tokens retained during sampling.
    pub top_k: Option<usize>,
    /// Optional nucleus-sampling probability threshold.
    pub top_p: Option<f64>,
    /// Deterministic random seed used by the sampler.
    pub seed: u64,
    /// Penalty applied to tokens repeated in the recent context. `1.0` disables it.
    pub repeat_penalty: f32,
    /// Number of recent tokens considered by the repeat penalty.
    pub repeat_last_n: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.8,
            top_k: None,
            top_p: Some(0.95),
            seed: 299_792_458,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RequestGenerationOverrides {
    top_k: Option<usize>,
    top_p: Option<f64>,
    seed: Option<u64>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<usize>,
}

/// The generation settings for `request`: its typed fields over the
/// model's `defaults`, then `params`, the merged option and raw overrides.
/// `params` holds no key but the overrides: an unknown key is refused.
pub(crate) fn effective_generation(
    request: &CompletionRequest,
    params: &FinalBody,
    defaults: &GenerationConfig,
    vocab_size: usize,
) -> Result<GenerationConfig, CandleError> {
    let overrides = params
        .deserialize::<RequestGenerationOverrides>()
        .map_err(|error| CandleError::InvalidGeneration(error.to_string()))?;
    // Missing keys inherit the defaults. Explicit null disables the cutoff.
    let generation = GenerationConfig {
        max_tokens: request.max_tokens.unwrap_or(defaults.max_tokens),
        temperature: request.temperature.unwrap_or(defaults.temperature),
        top_k: if params.get("top_k").is_some() {
            overrides.top_k
        } else {
            defaults.top_k
        },
        top_p: if params.get("top_p").is_some() {
            overrides.top_p
        } else {
            defaults.top_p
        },
        seed: overrides.seed.unwrap_or(defaults.seed),
        repeat_penalty: overrides.repeat_penalty.unwrap_or(defaults.repeat_penalty),
        repeat_last_n: overrides.repeat_last_n.unwrap_or(defaults.repeat_last_n),
    };
    validate_generation(&generation, Some(vocab_size))?;
    Ok(generation)
}

pub(crate) fn valid_top_p(top_p: f64) -> bool {
    top_p.is_finite() && 0.0 < top_p && top_p <= 1.0
}

pub(crate) fn validate_generation(
    generation: &GenerationConfig,
    vocab_size: Option<usize>,
) -> Result<(), CandleError> {
    if generation.max_tokens == 0 {
        return Err(CandleError::InvalidGeneration(
            "max_tokens must be greater than zero".to_string(),
        ));
    }
    if !generation.temperature.is_finite() || generation.temperature < 0.0 {
        return Err(CandleError::InvalidGeneration(
            "temperature must be finite and non-negative".to_string(),
        ));
    }
    if let Some(top_k) = generation.top_k
        && (top_k == 0 || vocab_size.is_some_and(|size| top_k > size))
    {
        return Err(CandleError::InvalidGeneration(
            "top_k must be greater than zero and no larger than the vocabulary".to_string(),
        ));
    }
    if let Some(top_p) = generation.top_p
        && !valid_top_p(top_p)
    {
        return Err(CandleError::InvalidGeneration(
            "top_p must be finite and in (0, 1]".to_string(),
        ));
    }
    if !generation.repeat_penalty.is_finite() || generation.repeat_penalty <= 0.0 {
        return Err(CandleError::InvalidGeneration(
            "repeat_penalty must be finite and greater than zero".to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn effective_output_limit(
    prompt_tokens: usize,
    requested_max_tokens: u64,
    context_limit: usize,
) -> Result<usize, CandleError> {
    if prompt_tokens > context_limit {
        return Err(CandleError::PromptTooLong {
            prompt_tokens,
            context_limit,
        });
    }
    let remaining = context_limit - prompt_tokens;
    if remaining == 0 {
        return Err(CandleError::NoGenerationCapacity {
            prompt_tokens,
            context_limit,
        });
    }
    // A request wider than usize always exhausts the remaining context.
    Ok(remaining.min(usize::try_from(requested_max_tokens).unwrap_or(usize::MAX)))
}

pub(crate) fn recent_tokens(tokens: &[u32], repeat_last_n: usize) -> &[u32] {
    tokens
        .get(tokens.len().saturating_sub(repeat_last_n)..)
        .map_or(&[], |recent| recent)
}

use std::sync::{Mutex, PoisonError};

use candle_core::{CpuStorage, DType, Storage, Tensor};
use candle_transformers::models::llama::{Cache, Llama};
use candle_transformers::models::quantized_llama::ModelWeights as QuantizedLlama;
use candle_transformers::models::quantized_qwen3::ModelWeights as QuantizedQwen3;
use rig_core::completion::AssistantContent;
use rig_core::message::{Reasoning, ToolCall};
use tokenizers::Tokenizer;
use web_time::{Duration, Instant};

use crate::loader::{LoadedModel, LoadedWeights};
use crate::model::CandleRequest;
use crate::profile::ConversationProtocol;
use crate::runtime::{CancellationSignal, check_cancellation};
use crate::types::{CandleCompletionResponse, FinishReason};

/// Maximum cached quantized weight clones retained per model for reuse across requests.
const MAX_POOLED_WEIGHTS: usize = 4;

/// Decode the full turn once, checking any text already delivered before flushing the suffix.
pub(crate) fn decode_turn(
    tokenizer: &Tokenizer,
    generated: &[u32],
    delivered: Option<&str>,
) -> Result<(String, Option<String>), CandleError> {
    let text = tokenizer
        .decode(generated, true)
        .map_err(|error| CandleError::TokenizerDecoding(error.to_string()))?;
    let Some(prefix) = delivered else {
        return Ok((text, None));
    };
    let suffix = text.strip_prefix(prefix).ok_or_else(|| {
        CandleError::TokenizerDecoding(
            "incremental decoding did not match complete decoding".to_string(),
        )
    })?;
    let suffix = (!suffix.is_empty()).then(|| suffix.to_string());
    Ok((text, suffix))
}

/// Deterministic seeded PRNG (SplitMix64) driven strictly by `generation.seed`.
struct SeededRng(u64);

impl SeededRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / (1_u32 << 24) as f32)
    }
}

/// Reusable scratch-buffer sampler avoiding per-token tensor and full-vocab allocations.
struct Sampler {
    rng: SeededRng,
    config: GenerationConfig,
    logits: Vec<f32>,
    seen: Vec<u32>,
    candidates: Vec<(f32, u32)>,
}

impl Sampler {
    fn new(mut config: GenerationConfig) -> Self {
        if config.repeat_penalty == 1.0 {
            config.repeat_last_n = 0;
        }
        Self {
            rng: SeededRng(config.seed),
            config,
            logits: Vec::new(),
            seen: Vec::new(),
            candidates: Vec::new(),
        }
    }

    fn sample(&mut self, logits: &Tensor, tokens: &[u32]) -> Result<u32, CandleError> {
        let GenerationConfig {
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            repeat_last_n,
            ..
        } = self.config;
        let recent = recent_tokens(tokens, repeat_last_n);
        let apply_penalty = !recent.is_empty();

        // Zero-copy fast path for contiguous CPU F32 logits.
        let mut copied = false;
        {
            let (storage, layout) = logits.storage_and_layout();
            if layout.is_contiguous()
                && let Storage::Cpu(CpuStorage::F32(slice)) = &*storage
            {
                let start = layout.start_offset();
                let len = layout.shape().elem_count();
                if let Some(view) = slice.get(start..start.saturating_add(len)) {
                    if temperature == 0.0 && !apply_penalty {
                        return argmax(view);
                    }
                    self.logits.clear();
                    self.logits.extend_from_slice(view);
                    copied = true;
                }
            }
        }
        if !copied {
            self.logits = logits
                .to_dtype(DType::F32)
                .and_then(|tensor| tensor.to_vec1::<f32>())
                .map_err(|error| CandleError::Inference(error.to_string()))?;
        }

        if self.logits.is_empty() {
            return Err(CandleError::Inference(
                "model produced empty logits".to_string(),
            ));
        }

        if apply_penalty {
            self.seen.clear();
            self.seen.extend_from_slice(recent);
            self.seen.sort_unstable();
            self.seen.dedup();
            for &token_id in &self.seen {
                if let Some(logit) = self.logits.get_mut(token_id as usize) {
                    if *logit >= 0.0 {
                        *logit /= repeat_penalty;
                    } else {
                        *logit *= repeat_penalty;
                    }
                }
            }
        }

        if temperature == 0.0 {
            return argmax(&self.logits);
        }
        let sum = softmax_in_place(&mut self.logits, temperature)?;
        let u = self.rng.next_f32();
        let (candidates, threshold) = if let Some(k) = top_k.filter(|&k| k < self.logits.len()) {
            self.fill_all_candidates();
            let (top, _, _) = self
                .candidates
                .select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            let sum_k = top.iter().map(|&(prob, _)| prob).sum::<f32>();
            let threshold = top_p.unwrap_or_default() as f32;
            if threshold <= 0.0 || threshold >= sum_k {
                return Ok(draw(top.iter().copied(), sum_k, u));
            }
            (top, threshold)
        } else if let Some(p) = top_p.filter(|&p| p < 1.0) {
            self.fill_nucleus_candidates(p as f32);
            (self.candidates.as_mut_slice(), p as f32)
        } else {
            return Ok(draw(probabilities(&self.logits), sum, u));
        };
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let (keep, keep_sum) = nucleus_prefix(candidates, threshold);
        Ok(draw(keep.iter().copied(), keep_sum, u))
    }

    fn fill_all_candidates(&mut self) {
        self.candidates.clear();
        self.candidates.extend(probabilities(&self.logits));
    }

    fn fill_nucleus_candidates(&mut self, top_p: f32) {
        let n = self.logits.len();
        // Any token with probability below `(1 - p) / n` cannot belong to the
        // nucleus because all such tokens sum to strictly less than `1 - p`.
        // Use half that bound for f32 rounding headroom and fall back if needed.
        let cutoff = 0.5 * (1.0 - top_p) / (n as f32).max(1.0);
        self.candidates.clear();
        let mut kept_sum = 0.0_f32;
        for (prob, idx) in probabilities(&self.logits) {
            if prob >= cutoff {
                self.candidates.push((prob, idx));
                kept_sum += prob;
            }
        }
        if kept_sum < top_p || self.candidates.is_empty() {
            self.fill_all_candidates();
        }
    }
}

fn probabilities(logits: &[f32]) -> impl Iterator<Item = (f32, u32)> + '_ {
    logits
        .iter()
        .enumerate()
        .map(|(idx, &prob)| (prob, idx as u32))
}

fn argmax(logits: &[f32]) -> Result<u32, CandleError> {
    let mut iter = logits.iter().enumerate();
    let Some((mut best_idx, &first)) = iter.next() else {
        return Err(CandleError::Inference(
            "model produced empty logits".to_string(),
        ));
    };
    let mut best_val = first;
    for (idx, &val) in iter {
        if val > best_val || (best_val.is_nan() && !val.is_nan()) {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx)
        .map_err(|_| CandleError::Inference("sampled token id overflowed u32".to_string()))
}

/// Converts `logits` into normalized probabilities in place and returns their sum.
fn softmax_in_place(logits: &mut [f32], temperature: f64) -> Result<f32, CandleError> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return Err(CandleError::Inference(
            "model produced non-finite logits".to_string(),
        ));
    }
    let inv_temp = (1.0 / temperature) as f32;
    let mut sum = 0.0_f32;
    for value in logits.iter_mut() {
        let exp = ((*value - max_logit) * inv_temp).exp();
        let prob = if exp.is_finite() { exp } else { 0.0 };
        *value = prob;
        sum += prob;
    }
    if !(sum > 0.0 && sum.is_finite()) {
        return Err(CandleError::Inference(
            "softmax produced non-positive probability sum".to_string(),
        ));
    }
    let inv_sum = 1.0 / sum;
    let mut norm_sum = 0.0_f32;
    for value in logits.iter_mut() {
        *value *= inv_sum;
        norm_sum += *value;
    }
    Ok(norm_sum)
}

fn nucleus_prefix(sorted: &[(f32, u32)], top_p: f32) -> (&[(f32, u32)], f32) {
    let mut cumsum = 0.0_f32;
    let mut count = 0usize;
    for &(prob, _) in sorted {
        cumsum += prob;
        count += 1;
        if cumsum >= top_p {
            break;
        }
    }
    let keep = sorted.get(..count.max(1)).unwrap_or(sorted);
    (keep, cumsum)
}

fn draw(candidates: impl Iterator<Item = (f32, u32)>, sum: f32, u: f32) -> u32 {
    let mut remaining = u * sum;
    // Every cutoff retains a positive maximum. Rounding may leave a residue.
    let mut last = 0;
    for (prob, idx) in candidates {
        if prob > 0.0 {
            last = idx;
            remaining -= prob;
            if remaining <= 0.0 {
                return idx;
            }
        }
    }
    last
}

enum SessionWeights<'a> {
    Safetensors(&'a Llama, Cache),
    QuantizedLlama(Lease<'a, QuantizedLlama>),
    QuantizedQwen3(Lease<'a, QuantizedQwen3>),
}

/// A checked-out clone owns its KV cache until the request exits, even on failure.
struct Lease<'a, T> {
    model: Option<T>,
    pool: &'a Mutex<Vec<T>>,
    clear: fn(&mut T),
}

impl<'a, T: Clone> Lease<'a, T> {
    fn checkout(template: &T, pool: &'a Mutex<Vec<T>>, clear: fn(&mut T)) -> Self {
        let cached = pool.lock().unwrap_or_else(PoisonError::into_inner).pop();
        Self {
            model: Some(cached.unwrap_or_else(|| template.clone())),
            pool,
            clear,
        }
    }

    fn model(&mut self, family: &str) -> Result<&mut T, CandleError> {
        self.model.as_mut().ok_or_else(|| {
            CandleError::Inference(format!("quantized {family} weights unavailable"))
        })
    }
}

impl<T> Drop for Lease<'_, T> {
    fn drop(&mut self) {
        if let Some(mut weights) = self.model.take() {
            (self.clear)(&mut weights);
            let mut guard = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.len() < MAX_POOLED_WEIGHTS {
                guard.push(weights);
            }
        }
    }
}

impl SessionWeights<'_> {
    fn forward(&mut self, input: &Tensor, position: usize) -> Result<Tensor, CandleError> {
        match self {
            Self::Safetensors(model, cache) => model.forward(input, position, cache),
            Self::QuantizedLlama(lease) => lease.model("Llama")?.forward(input, position),
            Self::QuantizedQwen3(lease) => lease.model("Qwen3")?.forward(input, position),
        }
        .and_then(|tensor| tensor.squeeze(0))
        .map_err(|error| CandleError::Inference(error.to_string()))
    }
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).map_or(u64::MAX, |value| value)
}

fn prepare_generation(
    loaded: &LoadedModel,
    payload: &CandleRequest,
) -> Result<(GenerationConfig, tokenizers::Encoding, usize), CandleError> {
    let CandleRequest { request, params } = payload;
    // Hosted tools have no local form.
    if params.get("tools").is_some() {
        return Err(CandleError::UnsupportedFeature(
            "provider-native hosted tools".to_string(),
        ));
    }
    // A prepared request names the loaded checkpoint; any other model is
    // an override this runtime cannot serve.
    if let Some(model) = request
        .model
        .as_deref()
        .filter(|model| *model != loaded.model_id)
    {
        return Err(CandleError::UnsupportedFeature(format!(
            "model override `{model}`; byte-loaded models do not support request-time model selection"
        )));
    }
    let prompt = crate::protocol::render_prompt(request, loaded.profile.definition.protocol)?;
    let generation = effective_generation(
        request,
        params,
        &loaded.generation,
        loaded.profile.vocab_size,
    )?;
    let encoding = loaded
        .tokenizer
        .encode(prompt, false)
        .map_err(|error| CandleError::TokenizerEncoding(error.to_string()))?;
    let prompt_ids = encoding.get_ids();
    if prompt_ids.is_empty() {
        return Err(CandleError::TokenizerEncoding(
            "the rendered prompt produced no tokens".to_string(),
        ));
    }
    let max_tokens = effective_output_limit(
        prompt_ids.len(),
        generation.max_tokens,
        loaded.profile.context_limit,
    )?;
    Ok((generation, encoding, max_tokens))
}

fn generate(
    loaded: &LoadedModel,
    payload: &CandleRequest,
    cancellation: &CancellationSignal,
    streaming: bool,
    mut emit: impl FnMut(String) -> Result<(), CandleError>,
) -> Result<CandleCompletionResponse, CandleError> {
    #[cfg(all(test, not(target_family = "wasm")))]
    if let Some(control) = &loaded.test_control {
        control.enter_generation()?;
    }
    let (generation, encoding, max_tokens) = prepare_generation(loaded, payload)?;
    let prompt_ids = encoding.get_ids();
    check_cancellation(cancellation)?;
    let started = Instant::now();
    let device = loaded.runtime.device();
    let input = Tensor::new(prompt_ids, device)
        .and_then(|tensor| tensor.unsqueeze(0))
        .map_err(|error| CandleError::Inference(error.to_string()))?;
    let mut weights = match &loaded.model {
        LoadedWeights::Safetensors { model, base_cache } => {
            SessionWeights::Safetensors(model, base_cache.clone())
        }
        LoadedWeights::QuantizedLlama { template, pool } => SessionWeights::QuantizedLlama(
            Lease::checkout(template, pool, QuantizedLlama::clear_kv_cache),
        ),
        LoadedWeights::QuantizedQwen3 { template, pool } => SessionWeights::QuantizedQwen3(
            Lease::checkout(template, pool, QuantizedQwen3::clear_kv_cache),
        ),
    };
    check_cancellation(cancellation)?;
    let mut logits = weights.forward(&input, 0)?;
    let prefill_duration = started.elapsed();
    let prompt_tokens = prompt_ids.len();
    // Only the repeat window can observe prompt IDs after prefill.
    let mut sampler = Sampler::new(generation);
    let history = recent_tokens(prompt_ids, sampler.config.repeat_last_n);
    let history_len = history.len();
    let mut tokens = Vec::with_capacity(history_len + max_tokens.min(4096));
    tokens.extend_from_slice(history);
    drop(encoding);
    drop(input);
    let mut decoder = streaming.then(|| (loaded.tokenizer.decode_stream(true), String::new()));
    let mut delivery = Duration::ZERO;
    let mut deliver = |fragment: Option<String>| -> Result<(), CandleError> {
        if let Some(text) = fragment.filter(|text| !text.is_empty()) {
            let start = Instant::now();
            emit(text)?;
            delivery = delivery.saturating_add(start.elapsed());
        }
        Ok(())
    };
    let mut time_to_first_token = None;
    let mut generated_tokens = 0usize;
    let finish_reason = loop {
        check_cancellation(cancellation)?;
        let token = sampler.sample(&logits, &tokens)?;
        // The nonzero output limit bounds this counter, including EOS.
        generated_tokens += 1;
        time_to_first_token.get_or_insert_with(|| started.elapsed());
        if loaded.profile.stop_tokens.contains(&token) {
            break FinishReason::Eos;
        }
        tokens.push(token);
        let fragment = if let Some((stream, delivered)) = &mut decoder {
            let fragment = stream
                .step(token)
                .map_err(|error| CandleError::TokenizerDecoding(error.to_string()))?;
            if let Some(text) = &fragment {
                delivered.push_str(text);
            }
            fragment
        } else {
            None
        };
        if generated_tokens == max_tokens {
            deliver(fragment)?;
            break FinishReason::MaxTokens;
        }
        check_cancellation(cancellation)?;
        let next = Tensor::from_slice(&[token], (1, 1), device)
            .map_err(|error| CandleError::Inference(error.to_string()))?;
        logits = weights.forward(&next, prompt_tokens + generated_tokens - 1)?;
        deliver(fragment)?;
    };
    check_cancellation(cancellation)?;
    let generated = tokens.get(history_len..).unwrap_or_default();
    let (text, suffix) = decode_turn(
        &loaded.tokenizer,
        generated,
        decoder.map(|(_, delivered)| delivered).as_deref(),
    )?;
    if suffix.is_some() {
        deliver(suffix)?;
        check_cancellation(cancellation)?;
    }
    let generation_duration = started.elapsed().saturating_sub(delivery);
    Ok(CandleCompletionResponse {
        text,
        prompt_tokens: prompt_tokens as u64,
        generated_tokens: generated_tokens as u64,
        requested_max_tokens: sampler.config.max_tokens,
        effective_max_tokens: max_tokens as u64,
        finish_reason,
        prefill_duration_ms: duration_millis(prefill_duration),
        time_to_first_token_ms: time_to_first_token.map(duration_millis),
        generation_duration_ms: duration_millis(generation_duration),
        tokens_per_second: (!generation_duration.is_zero())
            .then(|| generated_tokens as f64 / generation_duration.as_secs_f64()),
    })
}

pub(crate) fn infer(
    loaded: &LoadedModel,
    request: &CandleRequest,
    cancellation: &CancellationSignal,
) -> Result<InferredCompletion, CandleError> {
    let mut raw_response = generate(loaded, request, cancellation, false, |_| Ok(()))?;
    let parsed = crate::protocol::parse_assistant(
        std::mem::take(&mut raw_response.text),
        &request.request,
        loaded.profile.definition.protocol,
    )?;
    raw_response.text = parsed.visible_text;
    // Immediate EOS or trimmed whitespace may produce a valid empty assistant turn.
    Ok(InferredCompletion {
        response: raw_response,
        choice: parsed.items,
    })
}

/// Local response metadata and assistant content from one protocol parse.
/// `response.text` has markup removed; use `choice` to retain parsed tool calls.
pub struct InferredCompletion {
    /// The local model's own response record.
    pub(crate) response: CandleCompletionResponse,
    /// Assistant content parsed out of the generated text.
    pub(crate) choice: Vec<AssistantContent>,
}

/// One event of a local generation, as the generator hands it to the
/// streaming adapter.
///
/// The in-process wire's typed frame: the generator sends these over the
/// streaming channel and the shared driver maps each onto the canonical
/// stream vocabulary.
#[derive(Debug, Clone, PartialEq)]
pub enum GenerationEvent {
    /// A fragment of visible text.
    Text(String),
    /// A whole tool call parsed out of the buffered turn; arguments never
    /// stream.
    ToolCall(ToolCall),
    /// A whole reasoning block parsed out of the buffered turn.
    Reasoning(Reasoning),
    /// The terminal record: generation finished.
    Final(CandleCompletionResponse),
}

pub(crate) fn stream_generate(
    loaded: &LoadedModel,
    request: &CandleRequest,
    cancellation: &CancellationSignal,
    mut emit: impl FnMut(GenerationEvent) -> Result<(), CandleError>,
) -> Result<CandleCompletionResponse, CandleError> {
    if loaded.profile.definition.protocol != ConversationProtocol::Qwen3 {
        return generate(loaded, request, cancellation, true, |fragment| {
            emit(GenerationEvent::Text(fragment))
        });
    }

    // Qwen tool syntax can straddle arbitrary token boundaries. Buffer one
    // model turn so control markup is never leaked as assistant text; complete
    // tool calls are still delivered through Rig's streaming agent driver.
    let InferredCompletion { response, choice } = infer(loaded, request, cancellation)?;
    emit_parsed_items(choice, emit)?;
    Ok(response)
}

fn emit_parsed_items(
    items: Vec<AssistantContent>,
    mut emit: impl FnMut(GenerationEvent) -> Result<(), CandleError>,
) -> Result<(), CandleError> {
    for item in items {
        match item {
            AssistantContent::Text(text) => emit(GenerationEvent::Text(text.text))?,
            AssistantContent::ToolCall(call) => emit(GenerationEvent::ToolCall(call))?,
            AssistantContent::Reasoning(reasoning) => {
                emit(GenerationEvent::Reasoning(reasoning))?;
            }
            _ => {
                return Err(CandleError::Inference(
                    "text-only Qwen output parser produced non-text content".to_string(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
