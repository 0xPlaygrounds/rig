//! The canonical proto3 JSON of the Gemini messages, which is the REST
//! JSON: camelCase field names, enum values by name, bytes in base64, and
//! `google.protobuf.Struct` as a JSON object. Replies are read as this JSON
//! by the Gemini API's decoder, and requests built as REST JSON by the
//! shared Gemini encoder are read back into protobuf messages. One
//! generic mapping, driven by the descriptors `build.rs` compiles, covers
//! every field the proto declares.
//!
//! ```
//! use rig_gemini_grpc::proto::{Content, Part, part::Data};
//!
//! let content = Content {
//!     parts: vec![Part {
//!         data: Some(Data::Text("hi".to_owned())),
//!         ..Part::default()
//!     }],
//!     role: "user".to_owned(),
//! };
//! let json = rig_gemini_grpc::rest::to_rest(&content)?;
//! assert_eq!(json, serde_json::json!({"parts": [{"text": "hi"}], "role": "user"}));
//! assert_eq!(rig_gemini_grpc::rest::from_rest::<Content>(json)?, content);
//! # Ok::<(), rig_gemini_grpc::rest::TranscodeError>(())
//! ```

use std::sync::LazyLock;

use base64::{Engine, prelude::BASE64_STANDARD};
use prost_reflect::{DescriptorPool, DynamicMessage, MessageDescriptor};
use prost_types::{Struct, Value as ProtoValue, value::Kind};
use serde_json::{Map, Value};

use crate::proto;

static DESCRIPTORS: LazyLock<Result<DescriptorPool, prost_reflect::DescriptorError>> =
    LazyLock::new(|| {
        DescriptorPool::decode(
            include_bytes!(concat!(env!("OUT_DIR"), "/gemini_descriptor.bin")).as_ref(),
        )
    });

/// Why a message could not be transcoded.
#[derive(Debug, thiserror::Error)]
pub enum TranscodeError {
    /// The compiled descriptors do not load or do not name the message.
    #[error("the Gemini proto descriptors do not describe `{0}`")]
    Descriptor(&'static str),
    /// The message bytes do not match its descriptor.
    #[error("Gemini protobuf message does not decode: {0}")]
    Decode(#[from] prost::DecodeError),
    /// The JSON is not the message's proto3 JSON.
    #[error("JSON is not a Gemini protobuf message: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<TranscodeError> for rig_core::error::ProviderError {
    fn from(error: TranscodeError) -> Self {
        Self::Response(error.to_string())
    }
}

impl From<TranscodeError> for rig_core::error::EncodeError {
    fn from(error: TranscodeError) -> Self {
        Self::request(error.to_string())
    }
}

/// A generated message and its full protobuf name.
pub trait Rest: prost::Message + Default {
    /// The message's full name in the `google.ai.generativelanguage.v1beta`
    /// package.
    const NAME: &'static str;

    /// Cached descriptor for this message type.
    #[doc(hidden)]
    fn descriptor() -> Result<MessageDescriptor, TranscodeError> {
        DESCRIPTORS
            .as_ref()
            .ok()
            .and_then(|pool| pool.get_message_by_name(Self::NAME))
            .ok_or(TranscodeError::Descriptor(Self::NAME))
    }

    /// Optional direct proto3 JSON conversion avoiding `DynamicMessage`
    /// reflection overhead on common streaming payloads.
    #[doc(hidden)]
    fn fast_to_rest(&self) -> Option<Value> {
        None
    }
}

macro_rules! rest_messages {
    ($($message:ident $(=> $fast:ident)?),+ $(,)?) => {
        $(impl Rest for proto::$message {
            const NAME: &'static str =
                concat!("google.ai.generativelanguage.v1beta.", stringify!($message));

            fn descriptor() -> Result<MessageDescriptor, TranscodeError> {
                static DESCRIPTOR: LazyLock<Option<MessageDescriptor>> = LazyLock::new(|| {
                    DESCRIPTORS
                        .as_ref()
                        .ok()
                        .and_then(|pool| {
                            pool.get_message_by_name(concat!(
                                "google.ai.generativelanguage.v1beta.",
                                stringify!($message)
                            ))
                        })
                });
                DESCRIPTOR
                    .as_ref()
                    .cloned()
                    .ok_or(TranscodeError::Descriptor(Self::NAME))
            }

            $(fn fast_to_rest(&self) -> Option<Value> {
                $fast(self).map(Value::Object)
            })?
        })+
    };
}

rest_messages!(
    Content,
    GenerateContentRequest,
    GenerateContentResponse => direct_response_to_map,
);

/// `message` as its REST JSON. A value of an enum the proto does not list
/// is spelled as its number, as proto3 JSON spells it. A whole-number
/// double is written as an integer, as Google's JSON printer writes it, so
/// a call's `args` read the same on every Gemini wire.
///
/// # Errors
///
/// When the descriptors do not describe the message.
pub fn to_rest<M: Rest>(message: &M) -> Result<Value, TranscodeError> {
    if let Some(json) = message.fast_to_rest() {
        return Ok(json);
    }
    to_rest_dynamic(message)
}

pub(crate) fn to_rest_dynamic<M: Rest>(message: &M) -> Result<Value, TranscodeError> {
    let mut dynamic = DynamicMessage::new(M::descriptor()?);
    dynamic.transcode_from(message)?;
    let mut json = serde_json::to_value(&dynamic)?;
    integral_numbers(&mut json);
    Ok(json)
}

/// `response` as its REST JSON object map, using the direct serializer for
/// standard streaming/unary payloads and falling back to descriptor-driven
/// transcoding when rare fields are present.
pub(crate) fn response_to_rest_map(
    response: &proto::GenerateContentResponse,
) -> Result<Map<String, Value>, TranscodeError> {
    Ok(match to_rest(response)? {
        Value::Object(map) => map,
        _ => Map::new(),
    })
}

/// Proto3 omits defaults for implicit fields, but keeps explicit optional
/// values and selected oneof members, even when empty.
fn fields<const N: usize>(entries: [(&str, Option<Value>); N]) -> Map<String, Value> {
    let mut map = Map::with_capacity(N);
    for (key, value) in entries {
        if let Some(value) = value {
            map.insert(key.to_owned(), value);
        }
    }
    map
}

fn text(value: &str) -> Option<Value> {
    (!value.is_empty()).then(|| value.into())
}

fn count(value: &i32) -> Option<Value> {
    (*value != 0).then(|| (*value).into())
}

fn bytes(value: &[u8]) -> Option<Value> {
    (!value.is_empty()).then(|| encode_base64(value).into())
}

fn enum_field<T: TryFrom<i32>>(number: i32, name: fn(&T) -> &'static str) -> Option<Value> {
    (number != 0).then(|| match T::try_from(number) {
        Ok(value) => name(&value).into(),
        Err(_) => number.into(),
    })
}

fn direct_response_to_map(response: &proto::GenerateContentResponse) -> Option<Map<String, Value>> {
    // Exhaustive destructuring: adding a proto field must fail to compile here
    // rather than silently dropping it on the fast path.
    let proto::GenerateContentResponse {
        candidates,
        prompt_feedback,
        usage_metadata,
        model_version,
        response_id,
    } = response;
    if prompt_feedback.is_some() {
        return None;
    }
    let candidates = candidates
        .iter()
        .map(direct_candidate)
        .collect::<Option<Vec<_>>>()?;
    Some(fields([
        (
            "candidates",
            (!candidates.is_empty()).then_some(Value::Array(candidates)),
        ),
        ("usageMetadata", usage_metadata.as_ref().map(direct_usage)),
        ("modelVersion", text(model_version)),
        ("responseId", text(response_id)),
    ]))
}

fn direct_candidate(candidate: &proto::Candidate) -> Option<Value> {
    let proto::Candidate {
        content,
        finish_reason,
        index,
        finish_message,
        safety_ratings,
        citation_metadata,
        token_count,
        grounding_metadata,
        avg_logprobs,
        logprobs_result,
    } = candidate;
    if !safety_ratings.is_empty()
        || citation_metadata.is_some()
        || grounding_metadata.is_some()
        || logprobs_result.is_some()
        || *avg_logprobs != 0.0
    {
        return None;
    }
    let content = match content {
        Some(proto::Content { parts, role }) => {
            let parts = parts.iter().map(direct_part).collect::<Option<Vec<_>>>()?;
            Some(Value::Object(fields([
                ("parts", (!parts.is_empty()).then_some(Value::Array(parts))),
                ("role", text(role)),
            ])))
        }
        None => None,
    };
    Some(Value::Object(fields([
        ("content", content),
        (
            "finishReason",
            enum_field(*finish_reason, proto::candidate::FinishReason::as_str_name),
        ),
        ("index", index.map(Value::from)),
        ("finishMessage", finish_message.as_deref().map(Value::from)),
        ("tokenCount", count(token_count)),
    ])))
}

fn direct_part(part: &proto::Part) -> Option<Value> {
    use proto::part::Data;
    let proto::Part {
        data,
        metadata,
        thought,
        thought_signature,
        part_metadata,
    } = part;
    if metadata.is_some() || part_metadata.is_some() {
        return None;
    }
    let data = match data {
        Some(Data::Text(value)) => ("text", Some(value.as_str().into())),
        Some(Data::FunctionCall(proto::FunctionCall { name, args, id })) => {
            let args = match args {
                Some(args) => Some(Value::Object(direct_struct_to_map(args)?)),
                None => None,
            };
            (
                "functionCall",
                Some(Value::Object(fields([
                    ("name", text(name)),
                    ("args", args),
                    ("id", text(id)),
                ]))),
            )
        }
        Some(Data::InlineData(proto::Blob { mime_type, data })) => (
            "inlineData",
            Some(Value::Object(fields([
                ("mimeType", text(mime_type)),
                ("data", bytes(data)),
            ]))),
        ),
        Some(
            Data::FunctionResponse(_)
            | Data::FileData(_)
            | Data::ExecutableCode(_)
            | Data::CodeExecutionResult(_),
        ) => return None,
        None => ("", None),
    };
    Some(Value::Object(fields([
        data,
        ("thought", thought.then_some(Value::Bool(true))),
        ("thoughtSignature", bytes(thought_signature)),
    ])))
}

fn direct_struct_to_map(s: &Struct) -> Option<Map<String, Value>> {
    let Struct { fields } = s;
    let mut map = Map::with_capacity(fields.len());
    for (key, value) in fields {
        map.insert(key.clone(), direct_proto_value_to_json(value)?);
    }
    Some(map)
}

fn direct_proto_value_to_json(value: &ProtoValue) -> Option<Value> {
    let ProtoValue { kind } = value;
    match kind {
        None | Some(Kind::NullValue(_)) => Some(Value::Null),
        Some(Kind::NumberValue(float)) => {
            if !float.is_finite() {
                return None;
            }
            if float.fract() == 0.0 && float.abs() <= EXACT {
                Some(Value::Number((*float as i64).into()))
            } else {
                serde_json::Number::from_f64(*float).map(Value::Number)
            }
        }
        Some(Kind::StringValue(text)) => Some(Value::String(text.clone())),
        Some(Kind::BoolValue(flag)) => Some(Value::Bool(*flag)),
        Some(Kind::StructValue(s)) => Some(Value::Object(direct_struct_to_map(s)?)),
        Some(Kind::ListValue(list)) => list
            .values
            .iter()
            .map(direct_proto_value_to_json)
            .collect::<Option<Vec<_>>>()
            .map(Value::Array),
    }
}

fn direct_usage(usage: &proto::UsageMetadata) -> Value {
    fn details(entries: &[proto::ModalityTokenCount]) -> Option<Value> {
        (!entries.is_empty()).then(|| {
            let counts = entries.iter().map(
                |proto::ModalityTokenCount {
                     modality,
                     token_count,
                 }| {
                    Value::Object(fields([
                        (
                            "modality",
                            enum_field(*modality, proto::Modality::as_str_name),
                        ),
                        ("tokenCount", count(token_count)),
                    ]))
                },
            );
            Value::Array(counts.collect())
        })
    }

    let proto::UsageMetadata {
        prompt_token_count,
        candidates_token_count,
        total_token_count,
        cached_content_token_count,
        prompt_tokens_details,
        cache_tokens_details,
        candidates_tokens_details,
        tool_use_prompt_token_count,
        tool_use_prompt_tokens_details,
        thoughts_token_count,
    } = usage;

    Value::Object(fields([
        ("promptTokenCount", count(prompt_token_count)),
        ("candidatesTokenCount", count(candidates_token_count)),
        ("totalTokenCount", count(total_token_count)),
        ("cachedContentTokenCount", count(cached_content_token_count)),
        ("promptTokensDetails", details(prompt_tokens_details)),
        ("cacheTokensDetails", details(cache_tokens_details)),
        (
            "candidatesTokensDetails",
            details(candidates_tokens_details),
        ),
        (
            "toolUsePromptTokenCount",
            count(tool_use_prompt_token_count),
        ),
        (
            "toolUsePromptTokensDetails",
            details(tool_use_prompt_tokens_details),
        ),
        ("thoughtsTokenCount", count(thoughts_token_count)),
    ]))
}

/// Standard padded RFC 4648 base64 encoding matching proto3 JSON `bytes`.
fn encode_base64(input: &[u8]) -> String {
    BASE64_STANDARD.encode(input)
}

/// The largest magnitude a double holds every integer up to.
const EXACT: f64 = 9_007_199_254_740_992.0;

fn integral_numbers(value: &mut Value) {
    match value {
        Value::Number(number) => {
            if let Some(float) = number.as_f64().filter(|_| number.is_f64())
                && float.fract() == 0.0
                && float.abs() <= EXACT
            {
                *number = (float as i64).into();
            }
        }
        Value::Array(values) => values.iter_mut().for_each(integral_numbers),
        Value::Object(fields) => fields.values_mut().for_each(integral_numbers),
        Value::Null | Value::Bool(_) | Value::String(_) => {}
    }
}

/// The message `json`, its REST JSON, describes. Bytes are read as
/// standard or URL-safe base64, so Google's placeholder thought signature
/// becomes the bytes it spells. A field the proto does not declare is an
/// error rather than dropped.
///
/// # Errors
///
/// When `json` is not the message's proto3 JSON.
pub fn from_rest<'de, M: Rest>(
    json: impl serde::Deserializer<'de, Error = serde_json::Error>,
) -> Result<M, TranscodeError> {
    let dynamic = DynamicMessage::deserialize(M::descriptor()?, json)?;
    Ok(dynamic.transcode_to()?)
}

#[cfg(test)]
mod tests;
