//! Inference.net's model identifiers.
//!
//! [`from_env`] and [`new`] build a client on the
//! [`INFERENCE_NET`](crate::providers::openai::wire::INFERENCE_NET) dialect
//! targeting `https://api.inference.net/v1` with `INFERENCE_API_KEY`.
//!
//! ```no_run
//! use rig_core::providers::inference_net;
//!
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let provider = inference_net::from_env()?;
//! let model = provider.chat(inference_net::DEEPSEEK_V4_1_FLASH);
//! # let _ = model;
//! # Ok(())
//! # }
//! ```

/// DeepSeek V4.1 Flash (1017 snapshot) model identifier.
pub const DEEPSEEK_V4_1_FLASH: &str = "deepseek-v4.1-flash-1017";
/// DeepSeek V4 Pro model identifier.
pub const DEEPSEEK_V4_PRO: &str = "deepseek-v4-pro";
/// Moonshot Kimi K3.1 Pro model identifier.
pub const KIMI_K3_1_PRO: &str = "moonshotai/kimi-k3.1-pro";
/// Moonshot Kimi K3 model identifier.
pub const KIMI_K3: &str = "moonshotai/kimi-k3";
/// GLM-5.3 model identifier.
pub const GLM_5_3: &str = "glm-5.3";
/// GLM-5.3 Flash model identifier.
pub const GLM_5_3_FLASH: &str = "glm-5.3-flash";
/// Meta Llama 3.3 70B Instruct model identifier.
pub const LLAMA_3_3_70B: &str = "llama-3.3-70b-instruct";
/// Inference.net Schematron V2 Turbo structured extraction model identifier.
pub const SCHEMATRON_V2_TURBO: &str = "inference-net/schematron-v2-turbo";

/// The provider key: the dialect name, a reply's `Origin::provider` and
/// the typed provider-options key.
pub const PROVIDER_NAME: &str = "inference_net";

crate::client::macros::openai_vendor!(
    crate::providers::openai::wire::INFERENCE_NET,
    "InferenceNet"
);
