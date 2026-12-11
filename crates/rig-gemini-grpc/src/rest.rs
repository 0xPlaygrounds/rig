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
    if let Some(map) = direct_response_to_map(response) {
        return Ok(map);
    }
    Ok(match to_rest_dynamic(response)? {
        Value::Object(map) => map,
        _ => Map::new(),
    })
}

fn insert_str(map: &mut Map<String, Value>, key: &str, value: &str) {
    if !value.is_empty() {
        map.insert(key.to_owned(), Value::String(value.to_owned()));
    }
}

fn insert_i32(map: &mut Map<String, Value>, key: &str, count: i32) {
    if count != 0 {
        map.insert(key.to_owned(), Value::Number(count.into()));
    }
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
    let mut map = Map::with_capacity(4);
    if !candidates.is_empty() {
        let items: Option<Vec<Value>> = candidates
            .iter()
            .map(|c| direct_candidate_to_map(c).map(Value::Object))
            .collect();
        map.insert("candidates".to_owned(), Value::Array(items?));
    }
    if let Some(usage) = usage_metadata {
        map.insert(
            "usageMetadata".to_owned(),
            Value::Object(direct_usage_to_map(usage)),
        );
    }
    insert_str(&mut map, "modelVersion", model_version);
    insert_str(&mut map, "responseId", response_id);
    Some(map)
}

fn direct_candidate_to_map(candidate: &proto::Candidate) -> Option<Map<String, Value>> {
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
    let mut map = Map::with_capacity(4);
    if let Some(content) = content {
        map.insert(
            "content".to_owned(),
            Value::Object(direct_content_to_map(content)?),
        );
    }
    if *finish_reason != 0 {
        let value = match proto::candidate::FinishReason::try_from(*finish_reason) {
            Ok(reason) => Value::String(reason.as_str_name().to_owned()),
            Err(_) => Value::Number((*finish_reason).into()),
        };
        map.insert("finishReason".to_owned(), value);
    }
    if let Some(index) = index {
        map.insert("index".to_owned(), Value::Number((*index).into()));
    }
    if let Some(message) = finish_message {
        map.insert("finishMessage".to_owned(), Value::String(message.clone()));
    }
    insert_i32(&mut map, "tokenCount", *token_count);
    Some(map)
}

fn direct_content_to_map(content: &proto::Content) -> Option<Map<String, Value>> {
    let proto::Content { parts, role } = content;
    let mut map = Map::with_capacity(2);
    if !parts.is_empty() {
        let items: Option<Vec<Value>> = parts
            .iter()
            .map(|p| direct_part_to_map(p).map(Value::Object))
            .collect();
        map.insert("parts".to_owned(), Value::Array(items?));
    }
    insert_str(&mut map, "role", role);
    Some(map)
}

fn direct_part_to_map(part: &proto::Part) -> Option<Map<String, Value>> {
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
    let mut map = Map::with_capacity(3);
    if let Some(data) = data {
        match data {
            proto::part::Data::Text(text) => {
                map.insert("text".to_owned(), Value::String(text.clone()));
            }
            proto::part::Data::FunctionCall(call) => {
                map.insert(
                    "functionCall".to_owned(),
                    Value::Object(direct_function_call_to_map(call)?),
                );
            }
            proto::part::Data::InlineData(proto::Blob { mime_type, data }) => {
                let mut obj = Map::with_capacity(2);
                insert_str(&mut obj, "mimeType", mime_type);
                if !data.is_empty() {
                    obj.insert("data".to_owned(), Value::String(encode_base64(data)));
                }
                map.insert("inlineData".to_owned(), Value::Object(obj));
            }
            proto::part::Data::FunctionResponse(_)
            | proto::part::Data::FileData(_)
            | proto::part::Data::ExecutableCode(_)
            | proto::part::Data::CodeExecutionResult(_) => return None,
        }
    }
    if *thought {
        map.insert("thought".to_owned(), Value::Bool(true));
    }
    if !thought_signature.is_empty() {
        map.insert(
            "thoughtSignature".to_owned(),
            Value::String(encode_base64(thought_signature)),
        );
    }
    Some(map)
}

fn direct_function_call_to_map(call: &proto::FunctionCall) -> Option<Map<String, Value>> {
    let proto::FunctionCall { name, args, id } = call;
    let mut map = Map::with_capacity(3);
    insert_str(&mut map, "name", name);
    if let Some(args) = args {
        map.insert(
            "args".to_owned(),
            Value::Object(direct_struct_to_map(args)?),
        );
    }
    insert_str(&mut map, "id", id);
    Some(map)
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

fn direct_usage_to_map(usage: &proto::UsageMetadata) -> Map<String, Value> {
    fn push_details(
        map: &mut Map<String, Value>,
        key: &str,
        details: &[proto::ModalityTokenCount],
    ) {
        if !details.is_empty() {
            map.insert(
                key.to_owned(),
                Value::Array(details.iter().map(direct_modality_count).collect()),
            );
        }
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

    let mut map = Map::with_capacity(8);
    insert_i32(&mut map, "promptTokenCount", *prompt_token_count);
    insert_i32(&mut map, "candidatesTokenCount", *candidates_token_count);
    insert_i32(&mut map, "totalTokenCount", *total_token_count);
    insert_i32(
        &mut map,
        "cachedContentTokenCount",
        *cached_content_token_count,
    );
    push_details(&mut map, "promptTokensDetails", prompt_tokens_details);
    push_details(&mut map, "cacheTokensDetails", cache_tokens_details);
    push_details(
        &mut map,
        "candidatesTokensDetails",
        candidates_tokens_details,
    );
    insert_i32(
        &mut map,
        "toolUsePromptTokenCount",
        *tool_use_prompt_token_count,
    );
    push_details(
        &mut map,
        "toolUsePromptTokensDetails",
        tool_use_prompt_tokens_details,
    );
    insert_i32(&mut map, "thoughtsTokenCount", *thoughts_token_count);
    map
}

fn direct_modality_count(entry: &proto::ModalityTokenCount) -> Value {
    let proto::ModalityTokenCount {
        modality,
        token_count,
    } = entry;
    let mut map = Map::with_capacity(2);
    if *modality != 0 {
        let value = match proto::Modality::try_from(*modality) {
            Ok(m) => Value::String(m.as_str_name().to_owned()),
            Err(_) => Value::Number((*modality).into()),
        };
        map.insert("modality".to_owned(), value);
    }
    insert_i32(&mut map, "tokenCount", *token_count);
    Value::Object(map)
}

/// Standard padded RFC 4648 base64 encoding matching proto3 JSON `bytes`.
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut push = |idx: u8| {
        if let Some(&byte) = TABLE.get(usize::from(idx & 0x3F)) {
            out.push(char::from(byte));
        }
    };
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        if let [b0, b1, b2] = *chunk {
            push(b0 >> 2);
            push((b0 << 4) | (b1 >> 4));
            push((b1 << 2) | (b2 >> 6));
            push(b2);
        }
    }
    match *chunks.remainder() {
        [b0] => {
            push(b0 >> 2);
            push(b0 << 4);
            out.push_str("==");
        }
        [b0, b1] => {
            push(b0 >> 2);
            push((b0 << 4) | (b1 >> 4));
            push(b1 << 2);
            out.push('=');
        }
        _ => {}
    }
    out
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
pub fn from_rest<M: Rest>(json: Value) -> Result<M, TranscodeError> {
    let dynamic = DynamicMessage::deserialize(M::descriptor()?, json)?;
    Ok(dynamic.transcode_to()?)
}

#[cfg(test)]
mod tests;
