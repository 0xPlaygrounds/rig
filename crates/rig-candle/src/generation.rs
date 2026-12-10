//! Generation configuration, sampling, incremental decoding, and inference sessions.
//!
//! ```
//! use rig_candle::GenerationConfig;
//!
//! let config = GenerationConfig { temperature: 0.0, ..Default::default() };
//! ```

use candle_transformers::generation::Sampling;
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

#[derive(Debug, Clone, Default, PartialEq)]
enum OptionalGenerationOverride<T> {
    #[default]
    Inherit,
    Set(T),
    Disable,
}

impl<'de, T> Deserialize<'de> for OptionalGenerationOverride<T>
where
    T: Deserialize<'de>,
{
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Option::<T>::deserialize(deserializer).map(|value| match value {
            Some(value) => Self::Set(value),
            None => Self::Disable,
        })
    }
}

impl<T> OptionalGenerationOverride<T> {
    fn resolve(self, default: Option<T>) -> Option<T> {
        match self {
            Self::Inherit => default,
            Self::Set(value) => Some(value),
            Self::Disable => None,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RequestGenerationOverrides {
    top_k: OptionalGenerationOverride<usize>,
    top_p: OptionalGenerationOverride<f64>,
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
    let generation = GenerationConfig {
        max_tokens: request.max_tokens.unwrap_or(defaults.max_tokens),
        temperature: request.temperature.unwrap_or(defaults.temperature),
        top_k: overrides.top_k.resolve(defaults.top_k),
        top_p: overrides.top_p.resolve(defaults.top_p),
        seed: overrides.seed.unwrap_or(defaults.seed),
        repeat_penalty: overrides.repeat_penalty.unwrap_or(defaults.repeat_penalty),
        repeat_last_n: overrides.repeat_last_n.unwrap_or(defaults.repeat_last_n),
    };
    validate_generation(&generation, Some(vocab_size))?;
    Ok(generation)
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
        && !(top_p.is_finite() && 0.0 < top_p && top_p <= 1.0)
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

pub(crate) fn sampling(config: &GenerationConfig) -> Sampling {
    if config.temperature == 0.0 {
        Sampling::ArgMax
    } else {
        match (config.top_k, config.top_p) {
            (Some(k), Some(p)) => Sampling::TopKThenTopP {
                k,
                p,
                temperature: config.temperature,
            },
            (Some(k), None) => Sampling::TopK {
                k,
                temperature: config.temperature,
            },
            (None, Some(p)) => Sampling::TopP {
                p,
                temperature: config.temperature,
            },
            (None, None) => Sampling::All {
                temperature: config.temperature,
            },
        }
    }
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
    let remaining = u64::try_from(remaining).map_err(|_| CandleError::NumericConversion {
        field: "remaining_context_tokens",
        value: u64::MAX,
    })?;
    max_tokens_to_usize(requested_max_tokens.min(remaining), usize::MAX as u64)
}

pub(crate) fn max_tokens_to_usize(value: u64, platform_max: u64) -> Result<usize, CandleError> {
    if value > platform_max {
        return Err(CandleError::NumericConversion {
            field: "max_tokens",
            value,
        });
    }
    usize::try_from(value).map_err(|_| CandleError::NumericConversion {
        field: "max_tokens",
        value,
    })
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
use tokenizers::tokenizer::DecodeStream;
use tokenizers::{
    DecoderWrapper, ModelWrapper, NormalizerWrapper, PostProcessorWrapper, PreTokenizerWrapper,
    Tokenizer,
};
use web_time::{Duration, Instant};

use crate::loader::{LoadedModel, LoadedWeights};
use crate::model::CandleRequest;
use crate::profile::ConversationProtocol;
use crate::runtime::{CancellationSignal, check_cancellation};
use crate::types::{CandleCompletionResponse, FinishReason};

/// Maximum cached quantized weight clones retained per model for reuse across requests.
const MAX_POOLED_WEIGHTS: usize = 4;

type TokenDecodeStream<'a> = DecodeStream<
    'a,
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

enum GenerationStep {
    /// A token was sampled. Some token sequences need more IDs before they decode to valid UTF-8.
    Token(Option<String>),
    /// Generation and incremental decoding are complete.
    Finished(CandleCompletionResponse),
}

pub(crate) struct IncrementalTextDecoder<'a> {
    tokenizer: &'a Tokenizer,
    stream: TokenDecodeStream<'a>,
    token_ids: Vec<u32>,
    text: String,
    flushed: bool,
}

impl<'a> IncrementalTextDecoder<'a> {
    pub(crate) fn new(tokenizer: &'a Tokenizer) -> Self {
        Self {
            tokenizer,
            stream: tokenizer.decode_stream(true),
            token_ids: Vec::new(),
            text: String::new(),
            flushed: false,
        }
    }

    pub(crate) fn push(&mut self, token: u32) -> Result<Option<String>, CandleError> {
        self.token_ids.push(token);
        let fragment = self
            .stream
            .step(token)
            .map_err(|error| CandleError::TokenizerDecoding(error.to_string()))?;
        if let Some(fragment) = &fragment {
            self.text.push_str(fragment);
        }
        Ok(fragment)
    }

    pub(crate) fn finish(&mut self) -> Result<Option<String>, CandleError> {
        if self.flushed {
            return Ok(None);
        }
        self.flushed = true;
        let fully_decoded = self
            .tokenizer
            .decode(&self.token_ids, true)
            .map_err(|error| CandleError::TokenizerDecoding(error.to_string()))?;
        let suffix = fully_decoded.strip_prefix(&self.text).ok_or_else(|| {
            CandleError::TokenizerDecoding(
                "incremental decoding did not match complete decoding".to_string(),
            )
        })?;
        if suffix.is_empty() {
            Ok(None)
        } else {
            let suffix = suffix.to_string();
            self.text.push_str(&suffix);
            Ok(Some(suffix))
        }
    }

    #[cfg(test)]
    pub(crate) fn text(&self) -> &str {
        &self.text
    }
}

enum TextAccumulator<'a> {
    /// Non-streaming or turn-buffered generation: decode all generated tokens once at the end.
    Buffered(&'a Tokenizer),
    /// Streaming generation: decode incrementally as each token is sampled.
    Streaming(IncrementalTextDecoder<'a>),
}

/// Deterministic seeded PRNG (SplitMix64) driven strictly by `generation.seed`.
struct SeededRng(u64);

impl SeededRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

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
    sampling: Sampling,
    logits: Vec<f32>,
    seen: Vec<u32>,
    candidates: Vec<(f32, u32)>,
}

impl Sampler {
    fn new(seed: u64, sampling: Sampling) -> Self {
        Self {
            rng: SeededRng::new(seed),
            sampling,
            logits: Vec::new(),
            seen: Vec::new(),
            candidates: Vec::new(),
        }
    }

    fn sample(
        &mut self,
        logits: &Tensor,
        repeat_penalty: f32,
        recent: &[u32],
    ) -> Result<u32, CandleError> {
        let apply_penalty = repeat_penalty != 1.0 && !recent.is_empty();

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
                    if matches!(self.sampling, Sampling::ArgMax) && !apply_penalty {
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

        match self.sampling {
            Sampling::ArgMax => argmax(&self.logits),
            Sampling::All { temperature } => {
                let sum = softmax_in_place(&mut self.logits, temperature)?;
                Ok(sample_linear(&self.logits, sum, self.rng.next_f32()))
            }
            Sampling::TopK { k, temperature } => {
                let sum = softmax_in_place(&mut self.logits, temperature)?;
                if k >= self.logits.len() {
                    Ok(sample_linear(&self.logits, sum, self.rng.next_f32()))
                } else {
                    self.sample_top_k(k)
                }
            }
            Sampling::TopP { p, temperature } => {
                let sum = softmax_in_place(&mut self.logits, temperature)?;
                if p <= 0.0 || p >= 1.0 {
                    Ok(sample_linear(&self.logits, sum, self.rng.next_f32()))
                } else {
                    self.sample_top_p(p as f32)
                }
            }
            Sampling::TopKThenTopP { k, p, temperature } => {
                let sum = softmax_in_place(&mut self.logits, temperature)?;
                if k >= self.logits.len() {
                    if p <= 0.0 || p >= 1.0 {
                        Ok(sample_linear(&self.logits, sum, self.rng.next_f32()))
                    } else {
                        self.sample_top_p(p as f32)
                    }
                } else {
                    self.sample_top_k_top_p(k, p as f32)
                }
            }
            Sampling::GumbelSoftmax { temperature } => {
                let sum = softmax_in_place(&mut self.logits, temperature)?;
                Ok(sample_linear(&self.logits, sum, self.rng.next_f32()))
            }
        }
    }

    fn fill_all_candidates(&mut self) {
        self.candidates.clear();
        self.candidates.extend(
            self.logits
                .iter()
                .enumerate()
                .map(|(idx, &prob)| (prob, idx as u32)),
        );
    }

    fn sample_top_k(&mut self, k: usize) -> Result<u32, CandleError> {
        self.fill_all_candidates();
        let (top, _, _) = self
            .candidates
            .select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
        let sum: f32 = top.iter().map(|&(prob, _)| prob).sum();
        Ok(sample_pairs(top, sum, self.rng.next_f32()))
    }

    fn sample_top_p(&mut self, top_p: f32) -> Result<u32, CandleError> {
        let n = self.logits.len();
        // Any token with probability below `(1 - p) / n` cannot belong to the
        // nucleus because all such tokens sum to strictly less than `1 - p`.
        // Use half that bound for f32 rounding headroom and fall back if needed.
        let cutoff = 0.5 * (1.0 - top_p) / (n as f32).max(1.0);
        self.candidates.clear();
        let mut kept_sum = 0.0_f32;
        for (idx, &prob) in self.logits.iter().enumerate() {
            if prob >= cutoff {
                self.candidates.push((prob, idx as u32));
                kept_sum += prob;
            }
        }
        if kept_sum < top_p || self.candidates.is_empty() {
            self.fill_all_candidates();
        }
        self.candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let (keep, keep_sum) = nucleus_prefix(&self.candidates, top_p);
        Ok(sample_pairs(keep, keep_sum, self.rng.next_f32()))
    }

    fn sample_top_k_top_p(&mut self, k: usize, top_p: f32) -> Result<u32, CandleError> {
        self.fill_all_candidates();
        let (top, _, _) = self
            .candidates
            .select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
        let sum_k: f32 = top.iter().map(|&(prob, _)| prob).sum();
        if top_p <= 0.0 || top_p >= sum_k {
            return Ok(sample_pairs(top, sum_k, self.rng.next_f32()));
        }
        top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let (keep, keep_sum) = nucleus_prefix(top, top_p);
        Ok(sample_pairs(keep, keep_sum, self.rng.next_f32()))
    }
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

fn sample_linear(probs: &[f32], sum: f32, u: f32) -> u32 {
    let mut remaining = u * sum;
    let mut last_positive = 0_u32;
    for (idx, &prob) in probs.iter().enumerate() {
        if prob > 0.0 {
            last_positive = idx as u32;
            remaining -= prob;
            if remaining <= 0.0 {
                return last_positive;
            }
        }
    }
    last_positive
}

fn sample_pairs(candidates: &[(f32, u32)], sum: f32, u: f32) -> u32 {
    let mut remaining = u * sum;
    let mut last = candidates.first().map_or(0, |&(_, idx)| idx);
    for &(prob, idx) in candidates {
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

struct GenerationSession<'a> {
    loaded: &'a LoadedModel,
    generation: GenerationConfig,
    cancellation: &'a CancellationSignal,
    accumulator: TextAccumulator<'a>,
    weights: SessionWeights<'a>,
    logits: Tensor,
    sampler: Sampler,
    prompt_tokens: usize,
    max_tokens: usize,
    effective_max_tokens: u64,
    all_tokens: Vec<u32>,
    generated_tokens: usize,
    finish_reason: Option<FinishReason>,
    started: Instant,
    prefill_duration: Duration,
    time_to_first_token: Option<Duration>,
    delivery_duration: Duration,
}

enum SessionWeights<'a> {
    Safetensors {
        model: &'a Llama,
        cache: Cache,
    },
    QuantizedLlama {
        model: Option<QuantizedLlama>,
        pool: &'a Mutex<Vec<QuantizedLlama>>,
    },
    QuantizedQwen3 {
        model: Option<QuantizedQwen3>,
        pool: &'a Mutex<Vec<QuantizedQwen3>>,
    },
}

impl Drop for SessionWeights<'_> {
    fn drop(&mut self) {
        match self {
            Self::Safetensors { .. } => {}
            Self::QuantizedLlama { model, pool } => {
                if let Some(mut weights) = model.take() {
                    weights.clear_kv_cache();
                    let mut guard = pool.lock().unwrap_or_else(PoisonError::into_inner);
                    if guard.len() < MAX_POOLED_WEIGHTS {
                        guard.push(weights);
                    }
                }
            }
            Self::QuantizedQwen3 { model, pool } => {
                if let Some(mut weights) = model.take() {
                    weights.clear_kv_cache();
                    let mut guard = pool.lock().unwrap_or_else(PoisonError::into_inner);
                    if guard.len() < MAX_POOLED_WEIGHTS {
                        guard.push(weights);
                    }
                }
            }
        }
    }
}

impl SessionWeights<'_> {
    fn forward(&mut self, input: &Tensor, position: usize) -> Result<Tensor, CandleError> {
        match self {
            Self::Safetensors { model, cache } => model
                .forward(input, position, cache)
                .and_then(|tensor| tensor.squeeze(0)),
            Self::QuantizedLlama { model, .. } => {
                let Some(model) = model.as_mut() else {
                    return Err(CandleError::Inference(
                        "quantized Llama weights unavailable".to_string(),
                    ));
                };
                model
                    .forward(input, position)
                    .and_then(|tensor| tensor.squeeze(0))
            }
            Self::QuantizedQwen3 { model, .. } => {
                let Some(model) = model.as_mut() else {
                    return Err(CandleError::Inference(
                        "quantized Qwen3 weights unavailable".to_string(),
                    ));
                };
                model
                    .forward(input, position)
                    .and_then(|tensor| tensor.squeeze(0))
            }
        }
        .map_err(|error| CandleError::Inference(error.to_string()))
    }
}

impl<'a> GenerationSession<'a> {
    pub(crate) fn new(
        loaded: &'a LoadedModel,
        payload: &CandleRequest,
        cancellation: &'a CancellationSignal,
        streaming: bool,
    ) -> Result<Self, CandleError> {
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
        let effective_max_tokens =
            u64::try_from(max_tokens).map_err(|_| CandleError::NumericConversion {
                field: "effective_max_tokens",
                value: u64::MAX,
            })?;

        check_cancellation(cancellation)?;
        let started = Instant::now();
        let device = loaded.runtime.device();
        let input = Tensor::new(prompt_ids, device)
            .and_then(|tensor| tensor.unsqueeze(0))
            .map_err(|error| CandleError::Inference(error.to_string()))?;
        let mut weights = match &loaded.model {
            LoadedWeights::Safetensors { model, base_cache } => SessionWeights::Safetensors {
                model,
                cache: base_cache.clone(),
            },
            LoadedWeights::QuantizedLlama { template, pool } => {
                let model = pool
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .pop()
                    .unwrap_or_else(|| template.clone());
                SessionWeights::QuantizedLlama {
                    model: Some(model),
                    pool,
                }
            }
            LoadedWeights::QuantizedQwen3 { template, pool } => {
                let model = pool
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .pop()
                    .unwrap_or_else(|| template.clone());
                SessionWeights::QuantizedQwen3 {
                    model: Some(model),
                    pool,
                }
            }
        };
        check_cancellation(cancellation)?;
        let logits = weights.forward(&input, 0)?;
        let prefill_duration = started.elapsed();
        let sampler = Sampler::new(generation.seed, sampling(&generation));
        let mut all_tokens =
            Vec::with_capacity(prompt_ids.len().saturating_add(max_tokens.min(4096)));
        all_tokens.extend_from_slice(prompt_ids);
        let accumulator = if streaming {
            TextAccumulator::Streaming(IncrementalTextDecoder::new(&loaded.tokenizer))
        } else {
            TextAccumulator::Buffered(&loaded.tokenizer)
        };

        Ok(Self {
            loaded,
            sampler,
            accumulator,
            weights,
            logits,
            prompt_tokens: prompt_ids.len(),
            max_tokens,
            effective_max_tokens,
            all_tokens,
            generated_tokens: 0,
            finish_reason: None,
            started,
            prefill_duration,
            time_to_first_token: None,
            delivery_duration: Duration::ZERO,
            generation,
            cancellation,
        })
    }

    fn next_token(&mut self) -> Result<GenerationStep, CandleError> {
        check_cancellation(self.cancellation)?;

        if self.finish_reason.is_some() {
            return self.finish();
        }

        let recent = if self.generation.repeat_penalty != 1.0 && self.generation.repeat_last_n > 0 {
            recent_tokens(&self.all_tokens, self.generation.repeat_last_n)
        } else {
            &[]
        };
        let token = self
            .sampler
            .sample(&self.logits, self.generation.repeat_penalty, recent)?;
        self.generated_tokens = self.generated_tokens.checked_add(1).ok_or_else(|| {
            CandleError::Inference("generated token count overflowed usize".to_string())
        })?;
        if self.time_to_first_token.is_none() {
            self.time_to_first_token = Some(self.started.elapsed());
        }

        if self.loaded.profile.stop_tokens.contains(&token) {
            self.finish_reason = Some(FinishReason::Eos);
            return Ok(GenerationStep::Token(None));
        }

        // The sequence holds the prompt and every earlier non-EOS token, so
        // its length is this token's cache position.
        let position = self.all_tokens.len();
        self.all_tokens.push(token);
        let fragment = match &mut self.accumulator {
            TextAccumulator::Buffered(_) => None,
            TextAccumulator::Streaming(decoder) => decoder.push(token)?,
        };

        if self.generated_tokens >= self.max_tokens {
            self.finish_reason = Some(FinishReason::MaxTokens);
        } else {
            check_cancellation(self.cancellation)?;
            let next = Tensor::from_slice(&[token], (1, 1), self.loaded.runtime.device())
                .map_err(|error| CandleError::Inference(error.to_string()))?;
            self.logits = self.weights.forward(&next, position)?;
        }

        Ok(GenerationStep::Token(fragment))
    }

    pub(crate) fn finish(&mut self) -> Result<GenerationStep, CandleError> {
        if let TextAccumulator::Streaming(decoder) = &mut self.accumulator
            && let Some(suffix) = decoder.finish()?
        {
            return Ok(GenerationStep::Token(Some(suffix)));
        }

        let finish_reason = self.finish_reason.ok_or_else(|| {
            CandleError::Inference("generation finished without a finish reason".to_string())
        })?;
        let prompt_tokens = u64::try_from(self.prompt_tokens).map_err(|_| {
            CandleError::Inference("prompt token count does not fit in u64".to_string())
        })?;
        let generated_tokens = u64::try_from(self.generated_tokens).map_err(|_| {
            CandleError::Inference("generated token count does not fit in u64".to_string())
        })?;
        let text = match &mut self.accumulator {
            TextAccumulator::Buffered(tokenizer) => {
                let ids = self
                    .all_tokens
                    .get(self.prompt_tokens..)
                    .unwrap_or_default();
                tokenizer
                    .decode(ids, true)
                    .map_err(|error| CandleError::TokenizerDecoding(error.to_string()))?
            }
            TextAccumulator::Streaming(decoder) => std::mem::take(&mut decoder.text),
        };
        let generation_duration = self
            .started
            .elapsed()
            .saturating_sub(self.delivery_duration);
        let tokens_per_second = if generation_duration.is_zero() {
            None
        } else {
            Some(generated_tokens as f64 / generation_duration.as_secs_f64())
        };
        Ok(GenerationStep::Finished(CandleCompletionResponse {
            text,
            prompt_tokens,
            generated_tokens,
            requested_max_tokens: self.generation.max_tokens,
            effective_max_tokens: self.effective_max_tokens,
            finish_reason,
            prefill_duration_ms: duration_millis(self.prefill_duration),
            time_to_first_token_ms: self.time_to_first_token.map(duration_millis),
            generation_duration_ms: duration_millis(generation_duration),
            tokens_per_second,
        }))
    }

    fn record_delivery_duration(&mut self, duration: Duration) {
        self.delivery_duration = self.delivery_duration.saturating_add(duration);
    }
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).map_or(u64::MAX, |value| value)
}

pub(crate) fn generate(
    loaded: &LoadedModel,
    request: &CandleRequest,
    cancellation: &CancellationSignal,
    streaming: bool,
    mut emit: impl FnMut(String) -> Result<(), CandleError>,
) -> Result<CandleCompletionResponse, CandleError> {
    #[cfg(all(test, not(target_family = "wasm")))]
    if let Some(control) = &loaded.test_control {
        control.enter_generation()?;
    }
    let mut session = GenerationSession::new(loaded, request, cancellation, streaming)?;
    loop {
        match session.next_token()? {
            GenerationStep::Token(Some(fragment)) if !fragment.is_empty() => {
                let delivery_started = Instant::now();
                let result = emit(fragment);
                session.record_delivery_duration(delivery_started.elapsed());
                result?;
            }
            GenerationStep::Token(_) => {}
            GenerationStep::Finished(response) => return Ok(response),
        }
    }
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
    let mut response = generate(loaded, request, cancellation, false, |_| Ok(()))?;
    let parsed = crate::protocol::parse_assistant(
        std::mem::take(&mut response.text),
        &request.request,
        loaded.profile.definition.protocol,
    )?;
    response.text = parsed.visible_text;
    emit_parsed_items(parsed.items, emit)?;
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
