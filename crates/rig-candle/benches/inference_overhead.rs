//! Head-to-head overhead benchmark comparing raw `candle` against `rig-candle`
//! on a realistic vocabulary (32,000 tokens) and context window (8,192), plus
//! YOLOv8 pose preprocessing and postprocessing.
//!
//! `cargo bench -p rig-candle --bench inference_overhead`.

#![allow(clippy::expect_used, clippy::indexing_slicing)]

use std::borrow::Cow;

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::llama::{Cache, Config, Llama, LlamaConfig};
use candle_transformers::utils::apply_repeat_penalty;
use divan::{AllocProfiler, Bencher, black_box};
use rig_candle::{CandleModel, ModelData};
use rig_core::completion::CompletionRequest;
use rig_core::message::Message;
use safetensors::{Dtype, View, serialize};
use tokenizers::models::bpe::BPE;
use tokenizers::{AddedToken, Tokenizer};

const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
const START_HEADER: &str = "<|start_header_id|>";
const END_HEADER: &str = "<|end_header_id|>";
const END_OF_TURN: &str = "<|eot_id|>";

#[global_allocator]
static ALLOC: AllocProfiler = AllocProfiler::system();

fn main() {
    divan::main();
}

const VOCAB_SIZE: usize = 32_000;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const MAX_POS: usize = 65_536;
const GEN_TOKENS: u64 = 16;

struct BenchTensor {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl View for BenchTensor {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.bytes)
    }

    fn data_len(&self) -> usize {
        self.bytes.len()
    }
}

fn zero_tensor(shape: &[usize]) -> BenchTensor {
    let elements: usize = shape.iter().product();
    BenchTensor {
        shape: shape.to_vec(),
        bytes: vec![0; elements * 4],
    }
}

fn bench_artifacts() -> (ModelData, Config) {
    let config_json = format!(
        r#"{{
            "hidden_size": {HIDDEN_SIZE},
            "intermediate_size": {INTERMEDIATE_SIZE},
            "vocab_size": {VOCAB_SIZE},
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "rms_norm_eps": 0.00001,
            "max_position_embeddings": {MAX_POS},
            "bos_token_id": 2,
            "eos_token_id": [1, 3],
            "tie_word_embeddings": false
        }}"#
    );
    let config_bytes = config_json.into_bytes();
    let parsed_cfg: LlamaConfig = serde_json::from_slice(&config_bytes).expect("valid config");
    let config = parsed_cfg.into_config(false);

    let vocab: tokenizers::models::bpe::Vocab = [
        ("<unk>".to_string(), 0_u32),
        (END_OF_TURN.to_string(), 1),
        (BEGIN_OF_TEXT.to_string(), 2),
        ("<eos>".to_string(), 3),
        (START_HEADER.to_string(), 4),
        (END_HEADER.to_string(), 5),
        ("assistant".to_string(), 6),
        ("hello".to_string(), 7),
        ("user".to_string(), 8),
        ("\n".to_string(), 9),
    ]
    .into_iter()
    .chain((10..VOCAB_SIZE as u32).map(|id| (format!("t{id}"), id)))
    .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .unk_token("<unk>".to_string())
        .build()
        .expect("valid bpe");
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer
        .add_special_tokens(vec![
            AddedToken::from(END_OF_TURN, true),
            AddedToken::from(BEGIN_OF_TEXT, true),
            AddedToken::from(START_HEADER, true),
            AddedToken::from(END_HEADER, true),
        ])
        .expect("special tokens");
    let tokenizer_bytes = tokenizer.to_string(false).expect("tok json").into_bytes();

    // Realistic peaked logit distribution: top ~64 tokens carry most probability mass.
    let mut lm_head = zero_tensor(&[VOCAB_SIZE, HIDDEN_SIZE]);
    for row in 0..VOCAB_SIZE {
        let base = if (10..74).contains(&row) {
            8.0 - ((row - 10) as f32) * 0.1
        } else {
            -4.0
        };
        let off = row * HIDDEN_SIZE * 4;
        lm_head.bytes[off..off + 4].copy_from_slice(&base.to_le_bytes());
    }
    let mut embed = zero_tensor(&[VOCAB_SIZE, HIDDEN_SIZE]);
    for row in 0..VOCAB_SIZE {
        let off = row * HIDDEN_SIZE * 4;
        embed.bytes[off..off + 4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    let mut norm = zero_tensor(&[HIDDEN_SIZE]);
    for chunk in norm.bytes.chunks_exact_mut(4) {
        chunk.copy_from_slice(&1.0_f32.to_le_bytes());
    }

    let tensors = vec![
        ("model.embed_tokens.weight".to_string(), embed),
        ("model.norm.weight".to_string(), norm),
        (
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE, HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE, HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE, HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE, HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            zero_tensor(&[INTERMEDIATE_SIZE, HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.mlp.up_proj.weight".to_string(),
            zero_tensor(&[INTERMEDIATE_SIZE, HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.mlp.down_proj.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE, INTERMEDIATE_SIZE]),
        ),
        (
            "model.layers.0.input_layernorm.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE]),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            zero_tensor(&[HIDDEN_SIZE]),
        ),
        ("lm_head.weight".to_string(), lm_head),
    ];
    let weights = serialize(tensors, None).expect("serialize safetensors");
    (
        ModelData {
            config: config_bytes,
            tokenizer: tokenizer_bytes,
            weights,
        },
        config,
    )
}

#[divan::bench]
fn raw_candle_greedy_16_tokens(bencher: Bencher) {
    let (data, config) = bench_artifacts();
    let device = Device::Cpu;
    let vb = VarBuilder::from_buffered_safetensors(data.weights, DType::F32, &device).expect("vb");
    let llama = Llama::load(vb, &config).expect("llama");
    let tokenizer = Tokenizer::from_bytes(&data.tokenizer).expect("tok");
    let base_cache = Cache::new(true, DType::F32, &config, &device).expect("cache");
    let prompt = format!(
        "{BEGIN_OF_TEXT}{START_HEADER}user{END_HEADER}\n\nhello{END_OF_TURN}{START_HEADER}assistant{END_HEADER}\n\n"
    );

    bencher.bench_local(|| {
        let encoding = tokenizer.encode(prompt.as_str(), false).expect("encode");
        let mut tokens = encoding.get_ids().to_vec();
        let prompt_len = tokens.len();
        let mut cache = base_cache.clone();
        let input = Tensor::new(tokens.as_slice(), &device)
            .expect("t")
            .unsqueeze(0)
            .expect("u");
        let mut logits = llama
            .forward(&input, 0, &mut cache)
            .expect("fwd")
            .squeeze(0)
            .expect("sq");
        let mut processor = LogitsProcessor::from_sampling(42, Sampling::ArgMax);
        for step in 0..GEN_TOKENS as usize {
            let tok = processor.sample(&logits).expect("sample");
            let pos = tokens.len();
            tokens.push(tok);
            if step + 1 < GEN_TOKENS as usize {
                let next = Tensor::from_slice(&[tok], (1, 1), &device).expect("next");
                logits = llama
                    .forward(&next, pos, &mut cache)
                    .expect("fwd")
                    .squeeze(0)
                    .expect("sq");
            }
        }
        let text = tokenizer.decode(&tokens[prompt_len..], true).expect("dec");
        black_box(text)
    });
}

#[divan::bench]
fn rig_candle_greedy_16_tokens(bencher: Bencher) {
    let (data, _) = bench_artifacts();
    let model = CandleModel::builder(data)
        .temperature(0.0)
        .repeat_penalty(1.0)
        .max_tokens(GEN_TOKENS)
        .build()
        .expect("build")
        .completion();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");

    bencher.bench_local(|| {
        let req = CompletionRequest::from(vec![Message::user("hello")]);
        let resp = rt.block_on(model.call(req)).expect("call");
        black_box(resp)
    });
}

#[divan::bench]
fn raw_candle_top_p_repeat_penalty_16_tokens(bencher: Bencher) {
    let (data, config) = bench_artifacts();
    let device = Device::Cpu;
    let vb = VarBuilder::from_buffered_safetensors(data.weights, DType::F32, &device).expect("vb");
    let llama = Llama::load(vb, &config).expect("llama");
    let tokenizer = Tokenizer::from_bytes(&data.tokenizer).expect("tok");
    let base_cache = Cache::new(true, DType::F32, &config, &device).expect("cache");
    let prompt = format!(
        "{BEGIN_OF_TEXT}{START_HEADER}user{END_HEADER}\n\nhello{END_OF_TURN}{START_HEADER}assistant{END_HEADER}\n\n"
    );

    bencher.bench_local(|| {
        let encoding = tokenizer.encode(prompt.as_str(), false).expect("encode");
        let mut tokens = encoding.get_ids().to_vec();
        let prompt_len = tokens.len();
        let mut cache = base_cache.clone();
        let input = Tensor::new(tokens.as_slice(), &device)
            .expect("t")
            .unsqueeze(0)
            .expect("u");
        let mut logits = llama
            .forward(&input, 0, &mut cache)
            .expect("fwd")
            .squeeze(0)
            .expect("sq");
        let mut processor = LogitsProcessor::from_sampling(
            42,
            Sampling::TopP {
                p: 0.95,
                temperature: 0.8,
            },
        );
        for step in 0..GEN_TOKENS as usize {
            let start = tokens.len().saturating_sub(64);
            let penalized = apply_repeat_penalty(&logits, 1.1, &tokens[start..]).expect("rep");
            let tok = processor.sample(&penalized).expect("sample");
            let pos = tokens.len();
            tokens.push(tok);
            if step + 1 < GEN_TOKENS as usize {
                let next = Tensor::from_slice(&[tok], (1, 1), &device).expect("next");
                logits = llama
                    .forward(&next, pos, &mut cache)
                    .expect("fwd")
                    .squeeze(0)
                    .expect("sq");
            }
        }
        let text = tokenizer.decode(&tokens[prompt_len..], true).expect("dec");
        black_box(text)
    });
}

#[divan::bench]
fn rig_candle_top_p_repeat_penalty_16_tokens(bencher: Bencher) {
    let (data, _) = bench_artifacts();
    let model = CandleModel::builder(data)
        .temperature(0.8)
        .top_p(Some(0.95))
        .repeat_penalty(1.1)
        .repeat_last_n(64)
        .seed(42)
        .max_tokens(GEN_TOKENS)
        .build()
        .expect("build")
        .completion();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("rt");

    bencher.bench_local(|| {
        let req = CompletionRequest::from(vec![Message::user("hello")]);
        let resp = rt.block_on(model.call(req)).expect("call");
        black_box(resp)
    });
}
