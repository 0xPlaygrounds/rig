//! Registered OpenAI-compatible dialects and their endpoint policies.
//!
//! ```
//! use rig_core::providers::openai::wire::by_name;
//! assert!(by_name("deepseek").is_some());
//! ```

use crate::completion::FinishReason;
use crate::providers::openai::options;

use super::{
    Auth, AuthAlternative, BodyRewrite, Dialect, DimensionsField, EmbeddingQuirks, ImageBody,
    OutputCap, Quirks, RerankQuirks, ResponsesQuirks, Route, Routing, SpeechBody, StrictSchema,
    SystemInstructionsPlacement, TranscriptionBody,
};

/// Azure reads its API version from the environment because every Azure
/// route carries it and no default addresses the right API.
pub(super) const AZURE_API_VERSION_ENV: &str = "AZURE_API_VERSION";

/// Default Azure API version when no environment override is read.
pub const AZURE_DEFAULT_API_VERSION: &str = "2024-10-21";

/// Azure versions its speech endpoint separately from the rest.
pub(super) const AZURE_AUDIO_API_VERSION_ENV: &str = "AZURE_AUDIO_API_VERSION";

/// Default Azure speech API version.
pub(super) const AZURE_DEFAULT_AUDIO_API_VERSION: &str = "2025-04-01-preview";

/// Official OpenAI: the Responses endpoint by default, Chat Completions
/// beside it.
pub const OPENAI: Dialect = Dialect {
    base_url_env: Some("OPENAI_BASE_URL"),
    request_id_header: Some("x-request-id"),
    quirks: Quirks {
        option_policy: &options::OPENAI,
        completion_route: Route::Responses,
        // OpenAI's reasoning families take `max_completion_tokens`; every
        // compatible gateway on this wire takes `max_tokens`, which is the
        // baseline.
        output_cap: OutputCap::OpenAiReasoningFamilies,
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::openai::PROVIDER_NAME,
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
    )
};

/// Azure OpenAI: the deployment is in the URL, the API version is a query
/// parameter, and the credential is an `api-key` header.
pub const AZURE: Dialect = Dialect {
    base_url_env: Some("AZURE_ENDPOINT"),
    // Azure tokens require bearer authentication rather than the api-key header.
    alternate_auth: Some(AuthAlternative {
        api_key_env: "AZURE_TOKEN",
        auth: Auth::Bearer,
    }),
    quirks: Quirks {
        option_policy: &options::AZURE,
        auth: Auth::ApiKeyHeader,
        routing: Routing::AzureDeployment,
        // Verifying a credential without deploying and spending tokens is
        // not offered.
        verify_path: "",
        embedding: EmbeddingQuirks {
            // The deployment is in the URL, so the body carries no model.
            sends_model_field: false,
            ..EmbeddingQuirks::openai()
        },
        ..Quirks::openai()
    },
    // The base URL is the account's own resource endpoint; there is no
    // shared host, so the dialect names none.
    ..Dialect::gateway(crate::providers::azure::PROVIDER_NAME, "", "AZURE_API_KEY")
};

/// DeepSeek.
pub const DEEPSEEK: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::DEEPSEEK,
        // DeepSeek accepts json_object through additional_params, not json_schema.
        supports_response_format: false,
        // Strict function calling is a beta feature, served under `/beta`.
        strict_tools_prefix: Some("/beta"),
        strict_schema: StrictSchema::DeepSeek,
        // `/beta` sits at the root, beside the `/v1` alias of the API.
        root_relative_routes: &["/beta/chat/completions"],
        verify_path: "/user/balance",
        rewrite: BodyRewrite::DeepSeek,
        // Its thinking models take `reasoning_content` back on every
        // assistant message (pi).
        reasoning_field: Some("reasoning_content"),
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::deepseek::PROVIDER_NAME,
        "https://api.deepseek.com",
        "DEEPSEEK_API_KEY",
    )
};

/// Groq.
pub const GROQ: Dialect = Dialect {
    request_id_header: Some("x-request-id"),
    quirks: Quirks {
        option_policy: &options::GROQ,
        // Its Responses route takes no `include`.
        responses: ResponsesQuirks {
            reasoning_ciphertext: false,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::groq::PROVIDER_NAME,
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
    )
};

/// Hyperbolic.
pub const HYPERBOLIC: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::UNVERIFIED,
        // Hyperbolic does not support tool calling, and its
        // structured-output support is unverified.
        supports_tools: false,
        supports_response_format: false,
        completion_path: "/v1/chat/completions",
        embeddings_path: "/v1/embeddings",
        models_path: "/v1/models",
        verify_path: "/models",
        image_generation_path: "/v1/image/generation",
        audio_generation_path: "/v1/audio/generation",
        image_body: ImageBody::Hyperbolic,
        speech_body: SpeechBody::Hyperbolic,
        ..Quirks::openai()
    },
    // The bare host: the chat path carries its own `/v1`.
    ..Dialect::gateway(
        crate::providers::hyperbolic::PROVIDER_NAME,
        "https://api.hyperbolic.xyz",
        "HYPERBOLIC_API_KEY",
    )
};

/// Inference.net's OpenAI-compatible API.
pub const INFERENCE_NET: Dialect = Dialect {
    base_url_env: Some("INFERENCE_NET_API_BASE"),
    quirks: Quirks {
        option_policy: &options::UNVERIFIED,
        // The model listing is public, and nothing else checks a
        // credential without spending tokens.
        verify_path: "",
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::inference_net::PROVIDER_NAME,
        "https://api.inference.net/v1",
        "INFERENCE_API_KEY",
    )
};

/// Mira's gateway.
pub const MIRA: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::MIRA,
        // The gateway rejects tool parameters, OpenAI structured-output
        // parameters, and unknown parameters such as `stream_options`.
        supports_tools: false,
        supports_response_format: false,
        stream_include_usage: false,
        completion_path: "/v1/chat/completions",
        models_path: "/v1/models",
        verify_path: "/user-credits",
        // The gateway can answer with a bare JSON string.
        accepts_bare_string_reply: true,
        rewrite: BodyRewrite::Mira,
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::mira::PROVIDER_NAME,
        "https://api.mira.network",
        "MIRA_API_KEY",
    )
};

/// Perplexity.
pub const PERPLEXITY: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::PERPLEXITY,
        supports_tools: false,
        supports_response_format: false,
        stream_include_usage: false,
        // No endpoint checks a credential without spending tokens.
        verify_path: "",
        rewrite: BodyRewrite::Perplexity,
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::perplexity::PROVIDER_NAME,
        "https://api.perplexity.ai",
        "PERPLEXITY_API_KEY",
    )
};

/// Together AI.
pub const TOGETHER: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::TOGETHER,
        // Structured-output support is per model on Together, so the schema
        // is dropped with a warning rather than sent and rejected.
        supports_response_format: false,
        completion_path: "/v1/chat/completions",
        embeddings_path: "/v1/embeddings",
        models_path: "/v1/models",
        verify_path: "/models",
        embedding: EmbeddingQuirks {
            requires_usage: false,
            ..EmbeddingQuirks::openai()
        },
        ..Quirks::openai()
    },
    // The bare host: every path carries its own `/v1`.
    ..Dialect::gateway(
        crate::providers::together::PROVIDER_NAME,
        "https://api.together.xyz",
        "TOGETHER_API_KEY",
    )
};

/// Hugging Face's inference router.
pub const HUGGINGFACE: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::UNVERIFIED,
        supports_response_format: false,
        // Chat lives under the router's `/v1`; verification, transcription
        // and image generation are root-relative, so the prefix cannot live
        // in the base URL.
        completion_path: "/v1/chat/completions",
        verify_path: "/api/whoami-v2",
        // Transcription and image generation address
        // `/hf-inference/models/{model}`, not a fixed path under `/v1`.
        model_is_modality_path: true,
        // The router's image endpoint takes none of OpenAI's fields and
        // answers with the image bytes rather than a JSON envelope.
        image_body: ImageBody::HuggingFace,
        rewrite: BodyRewrite::HuggingFaceRouter,
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::huggingface::PROVIDER_NAME,
        "https://router.huggingface.co",
        "HUGGINGFACE_API_KEY",
    )
};

/// A local `llama-server`.
pub const LLAMACPP: Dialect = Dialect {
    base_url_env: Some("LLAMACPP_API_BASE_URL"),
    quirks: Quirks {
        option_policy: &options::LLAMACPP,
        // A server started without `--api-key` rejects a request that
        // carries an `Authorization` header.
        auth: Auth::OptionalBearer,
        supports_image_tool_results: true,
        verify_path: "/props",
        // These management routes live at the server root, outside /v1.
        root_relative_routes: &[
            "/props",
            "/health",
            "/slots",
            "/metrics",
            "/tokenize",
            "/detokenize",
            "/apply-template",
            "/infill",
            "/lora-adapters",
        ],
        rewrite: BodyRewrite::LlamaCpp,
        rerank: RerankQuirks {
            // `llama-server` serves one rerank handler behind four aliases
            // (`/rerank`, `/reranking`, `/v1/rerank`, `/v1/reranking`); the
            // base URL already carries `/v1`.
            path: "/rerank",
            // This is a batching hint; the server documents no document-count cap.
            max_documents: 1024,
            sends_model_field: true,
        },
        embedding: EmbeddingQuirks {
            // `llama-server`'s embeddings handler reads no width field, so
            // sending one would leave `ndims()` describing vectors the
            // server never returned.
            dimensions: DimensionsField::Ignored,
            ..EmbeddingQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::llamacpp::PROVIDER_NAME,
        "http://localhost:8080/v1",
        "LLAMACPP_API_KEY",
    )
};

/// Mistral.
pub const MISTRAL: Dialect = Dialect {
    request_id_header: Some("mistral-correlation-id"),
    quirks: Quirks {
        option_policy: &options::MISTRAL,
        // Mistral reports usage on its final chunk without asking.
        stream_include_usage: false,
        // pi's default fold of later system messages into the leading one.
        later_system: crate::completion::LaterSystem::Leading,
        completion_path: "/v1/chat/completions",
        embeddings_path: "/v1/embeddings",
        models_path: "/v1/models",
        verify_path: "/v1/models",
        transcription_path: "/v1/audio/transcriptions",
        rewrite: BodyRewrite::Mistral,
        embedding: EmbeddingQuirks {
            max_documents: 256,
            // Codestral Embed takes its width as `output_dimension`.
            dimensions: DimensionsField::OutputDimension,
            widths: super::modality::MISTRAL_EMBEDDING_WIDTHS,
            ..EmbeddingQuirks::openai()
        },
        ..Quirks::openai()
    },
    // The bare host: every path carries its own `/v1`.
    ..Dialect::gateway(
        crate::providers::mistral::PROVIDER_NAME,
        "https://api.mistral.ai",
        "MISTRAL_API_KEY",
    )
};

/// OpenRouter.
pub const OPENROUTER: Dialect = Dialect {
    quirks: Quirks {
        option_policy: &options::OPENROUTER,
        stream_include_usage: false,
        verify_path: "/key",
        // A gateway forwards its upstream's own finish reason.
        native_finish_reason: true,
        response_format_with_tools: true,
        accepts_file_ids: false,
        rewrite: BodyRewrite::OpenRouter,
        // Its speech-to-text route takes the audio base64 in a JSON body,
        // not a multipart upload.
        transcription_body: TranscriptionBody::InputAudioJson,
        embedding: EmbeddingQuirks {
            requires_usage: false,
            ..EmbeddingQuirks::openai()
        },
        // The Responses route accepts system instructions as input messages.
        responses: ResponsesQuirks {
            system_instructions: SystemInstructionsPlacement::InputSystemMessages,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::openrouter::PROVIDER_NAME,
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
    )
};

/// Venice.
pub const VENICE: Dialect = Dialect {
    base_url_env: Some("VENICE_BASE_URL"),
    quirks: Quirks {
        option_policy: &options::VENICE,
        image_generation_path: "/image/generate",
        // Its own endpoint, so its own body and its own reply: `width`/
        // `height` rather than OpenAI's `size`, and `images` holding the
        // base64 payloads themselves.
        image_body: ImageBody::Venice,
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::venice::PROVIDER_NAME,
        crate::providers::venice::VENICE_API_BASE_URL,
        "VENICE_API_KEY",
    )
};

/// Doubleword.
pub const DOUBLEWORD: Dialect = Dialect {
    base_url_env: Some("DOUBLEWORD_BASE_URL"),
    quirks: Quirks {
        option_policy: &options::UNVERIFIED,
        embedding: EmbeddingQuirks {
            requires_usage: false,
            widths: super::modality::DOUBLEWORD_EMBEDDING_WIDTHS,
            // Doubleword refuses a zero width itself, and stating it here
            // keeps the refusal ahead of a request that cannot succeed.
            refuse_zero_width: Some("to be greater than zero"),
            ..EmbeddingQuirks::openai()
        },
        // Qwen3.5 replies report more reasoning tokens than completion
        // tokens, while `total_tokens` counts only the completion.
        reliable_reasoning_count: false,
        // Its Responses route returns no ciphertext.
        responses: ResponsesQuirks {
            reasoning_ciphertext: false,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::doubleword::PROVIDER_NAME,
        "https://api.doubleword.ai/v1",
        "DOUBLEWORD_API_KEY",
    )
};

/// Z.AI's OpenAI-compatible half. Its Anthropic half is a separate wire.
pub const ZAI: Dialect = Dialect {
    base_url_env: Some("ZAI_API_BASE"),
    quirks: Quirks {
        option_policy: &options::ZAI,
        finishes: &[
            ("model_context_window_exceeded", FinishReason::Length),
            ("sensitive", FinishReason::ContentFilter),
        ],
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::zai::PROVIDER_NAME,
        crate::providers::zai::GENERAL_API_BASE_URL,
        "ZAI_API_KEY",
    )
};

/// Z.AI's coding endpoint: the same dialect at a different base URL.
pub const ZAI_CODING: Dialect = Dialect {
    base_url: crate::providers::zai::CODING_API_BASE_URL,
    ..ZAI
};

/// MiniMax's OpenAI-compatible half (global).
pub const MINIMAX: Dialect = Dialect {
    base_url_env: Some("MINIMAX_API_BASE"),
    quirks: Quirks {
        option_policy: &options::MINIMAX,
        image_generation_path: "/image_generation",
        audio_generation_path: "/t2a_v2",
        image_body: ImageBody::MiniMax,
        speech_body: SpeechBody::MiniMax,
        // Its Responses route documents no `include`.
        responses: ResponsesQuirks {
            reasoning_ciphertext: false,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::minimax::PROVIDER_NAME,
        crate::providers::minimax::GLOBAL_API_BASE_URL,
        "MINIMAX_API_KEY",
    )
};

/// MiniMax's China endpoint.
pub const MINIMAX_CHINA: Dialect = Dialect {
    base_url: crate::providers::minimax::CHINA_API_BASE_URL,
    ..MINIMAX
};

/// Moonshot's OpenAI-compatible half (global).
pub const MOONSHOT: Dialect = Dialect {
    base_url_env: Some("MOONSHOT_API_BASE"),
    quirks: Quirks {
        option_policy: &options::MOONSHOT,
        // Moonshot rejects `json_schema` response formats.
        supports_response_format: false,
        rewrite: BodyRewrite::Moonshot,
        // Its Responses input reads a `developer` message as a system
        // instruction and takes no `system` role, and its `include` takes
        // web search fields only.
        responses: ResponsesQuirks {
            system_role: "developer",
            reasoning_ciphertext: false,
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::moonshot::PROVIDER_NAME,
        crate::providers::moonshot::GLOBAL_API_BASE_URL,
        "MOONSHOT_API_KEY",
    )
};

/// Moonshot's China endpoint.
pub const MOONSHOT_CHINA: Dialect = Dialect {
    base_url: crate::providers::moonshot::CHINA_API_BASE_URL,
    ..MOONSHOT
};

/// Xiaomi MiMo's OpenAI-compatible half.
pub const XIAOMIMIMO: Dialect = Dialect {
    base_url_env: Some("XIAOMI_MIMO_API_BASE"),
    quirks: Quirks {
        option_policy: &options::XIAOMIMIMO,
        // Every MiMo model takes `reasoning_content` back on every assistant
        // message (pi).
        reasoning_field: Some("reasoning_content"),
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::xiaomimimo::PROVIDER_NAME,
        crate::providers::xiaomimimo::API_BASE_URL,
        "XIAOMI_MIMO_API_KEY",
    )
};

/// Cohere's OpenAI Compatibility API. Cohere's embedding endpoints are its
/// own wires.
pub const COHERE: Dialect = Dialect::gateway(
    crate::providers::cohere::PROVIDER_NAME,
    "https://api.cohere.ai/compatibility/v1",
    "COHERE_API_KEY",
)
.with_quirks(Quirks {
    option_policy: &options::COHERE,
    ..Quirks::openai()
});

/// An Ollama daemon's OpenAI-compatible API, at `/v1` under the daemon
/// `OLLAMA_API_BASE_URL` names, as for its other wires. Its embedding and
/// model-listing endpoints are its own wires.
pub const OLLAMA: Dialect = Dialect {
    base_url_env: Some("OLLAMA_API_BASE_URL"),
    quirks: Quirks {
        option_policy: &options::OLLAMA,
        // A local daemon takes no credential; a proxied one takes a token.
        auth: Auth::OptionalBearer,
        base_url_env_path: "/v1",
        rewrite: BodyRewrite::Ollama,
        // A daemon is usually local; the catalog's prices are Ollama Cloud's.
        catalog_priced: false,
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::ollama::PROVIDER_NAME,
        "http://localhost:11434/v1",
        "OLLAMA_API_KEY",
    )
};

/// OpenCode Zen's Chat Completions and Responses endpoints. Which one serves
/// a model is in the model catalog; its Messages-format models are the
/// [Anthropic dialect](crate::providers::anthropic::wire::OPENCODE)'s.
pub const OPENCODE: Dialect = Dialect {
    base_url_env: Some("OPENCODE_BASE_URL"),
    quirks: Quirks {
        option_policy: &options::GATEWAY,
        routes_by_catalog: true,
        // Each API sits under its own prefix; the model listing sits at the
        // root.
        completion_path: "/openai/v1/chat/completions",
        models_path: "/v1/models",
        // The model listing is public, and nothing else checks a
        // credential without spending tokens.
        verify_path: "",
        responses: ResponsesQuirks {
            path: "/openai/v1/responses",
            ..ResponsesQuirks::openai()
        },
        ..Quirks::openai()
    },
    ..Dialect::gateway(
        crate::providers::opencode::ZEN,
        "https://opencode.ai/inference",
        "OPENCODE_API_KEY",
    )
};

/// OpenCode Go: Zen's layout under `/go`, refusing a request without an
/// `x-opencode-session` header.
pub const OPENCODE_GO: Dialect = Dialect {
    name: crate::providers::opencode::GO,
    base_url: "https://opencode.ai/inference/go",
    base_url_env: Some("OPENCODE_GO_BASE_URL"),
    quirks: Quirks {
        session_header: Some(crate::providers::opencode::SESSION_HEADER),
        ..OPENCODE.quirks
    },
    ..OPENCODE
};

/// The dialect named `name`, or `None` when this build has no such provider.
pub fn by_name(name: &str) -> Option<&'static Dialect> {
    all().find(|dialect| dialect.name == name)
}

/// Every dialect this build knows, in declaration order.
pub fn all() -> impl Iterator<Item = &'static Dialect> {
    crate::providers::registry::OPENAI_DIALECTS.iter().copied()
}
