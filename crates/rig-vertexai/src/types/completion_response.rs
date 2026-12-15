use google_cloud_aiplatform_v1 as vertexai;
use rig_core::error::ProviderError;
use rig_core::providers::gemini::streaming::GenerateContentChunk;
use serde_json::Value;

/// Stable descriptor name reported on normalized Vertex AI responses.
pub const PROVIDER_NAME: &str = "vertexai";

/// `response` as the REST chunk Vertex AI sent, which the Gemini API's
/// decoder and reassembler read: the SDK's own JSON, with each enum value
/// respelled by name, since the SDK serializes enums by number. The SDK
/// keeps the tool-use prompt count only per modality, so its total is the
/// breakdown's sum. A transport of the wire transcodes each reply once,
/// with this.
pub fn rest_chunk(
    response: &vertexai::model::GenerateContentResponse,
) -> Result<GenerateContentChunk, ProviderError> {
    let Value::Object(mut chunk) = serde_json::to_value(response)? else {
        return Ok(GenerateContentChunk::default());
    };
    for (candidate, json) in response
        .candidates
        .iter()
        .zip(elements(chunk.get_mut("candidates")))
    {
        spell(json, "finishReason", candidate.finish_reason.name());
        ratings(json, &candidate.safety_ratings);
        // A part's enums too, so a stored part reads back whatever a store
        // does to its numbers.
        let parts = candidate.content.iter().flat_map(|content| &content.parts);
        let json_parts = json
            .get_mut("content")
            .and_then(|content| content.get_mut("parts"));
        for (part, json) in parts.zip(elements(json_parts)) {
            if let (Some(code), Some(json)) =
                (part.executable_code(), json.get_mut("executableCode"))
            {
                spell(json, "language", code.language.name());
            }
            if let (Some(result), Some(json)) = (
                part.code_execution_result(),
                json.get_mut("codeExecutionResult"),
            ) {
                spell(json, "outcome", result.outcome.name());
            }
        }
    }
    if let (Some(feedback), Some(json)) =
        (&response.prompt_feedback, chunk.get_mut("promptFeedback"))
    {
        spell(json, "blockReason", feedback.block_reason.name());
        ratings(json, &feedback.safety_ratings);
    }
    if let (Some(usage), Some(json)) = (&response.usage_metadata, chunk.get_mut("usageMetadata")) {
        spell(json, "trafficType", usage.traffic_type.name());
        for (key, details) in [
            ("promptTokensDetails", &usage.prompt_tokens_details),
            ("cacheTokensDetails", &usage.cache_tokens_details),
            ("candidatesTokensDetails", &usage.candidates_tokens_details),
            (
                "toolUsePromptTokensDetails",
                &usage.tool_use_prompt_tokens_details,
            ),
        ] {
            for (detail, json) in details.iter().zip(elements(json.get_mut(key))) {
                spell(json, "modality", detail.modality.name());
            }
        }
        // Any negative count must invalidate the sum, even if the other counts offset it.
        let (invalid, total) = usage.tool_use_prompt_tokens_details.iter().fold(
            (false, 0_i64),
            |(invalid, sum), detail| {
                let count = i64::from(detail.token_count);
                (invalid || count < 0, sum + count)
            },
        );
        if (invalid || total > 0)
            && let Some(json) = json.as_object_mut()
        {
            json.entry("toolUsePromptTokenCount")
                .or_insert_with(|| Value::from(if invalid { -1 } else { total }));
        }
    }
    Ok(GenerateContentChunk(chunk))
}

fn elements(value: Option<&mut Value>) -> impl Iterator<Item = &mut Value> {
    value.and_then(Value::as_array_mut).into_iter().flatten()
}

/// Respell the safety ratings under `json` by name.
fn ratings(json: &mut Value, ratings: &[vertexai::model::SafetyRating]) {
    for (rating, json) in ratings.iter().zip(elements(json.get_mut("safetyRatings"))) {
        spell(json, "category", rating.category.name());
        spell(json, "probability", rating.probability.name());
        spell(json, "severity", rating.severity.name());
    }
}

/// Replace the number at `json[key]` with `name`, when both exist.
fn spell(json: &mut Value, key: &str, name: Option<&str>) {
    if let (Some(slot), Some(name)) = (json.get_mut(key), name) {
        *slot = Value::String(name.to_owned());
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod vertex_usage_mapping_tests;
