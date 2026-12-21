//! Read-only access to Timotheia's public settlement recipes.
//!
//! The tool never signs, moves funds, or needs a wallet: it only reads the
//! public recipe list at `GET /api/v1/recipes`, documented at
//! <https://api.timotheia.com/llms.txt>. A recipe tells an agent which
//! settlement block (arbiter escrow, milestones, dispute window, atomic swap,
//! and the rest) fits a need, and the exact steps for it.

use rig::tool::ToolExecutionError;
use serde::Deserialize;

/// Base URL of the Timotheia API.
const BASE_URL: &str = "https://api.timotheia.com";

/// One recipe from the Timotheia recipe list.
#[derive(Clone, Debug, Deserialize)]
struct Recipe {
    /// Recipe id, for example `pay-unknown-agent`.
    id: String,
    /// Short statement of the need this recipe covers.
    #[serde(default)]
    need: String,
    /// Human name of the settlement block, for example `Arbiter escrow`.
    #[serde(default)]
    block: String,
    /// Template name, for example `arbiter_escrow`.
    #[serde(default)]
    template: String,
    /// Live status, for example `live`.
    #[serde(default)]
    status: String,
    /// Chains the recipe runs on.
    #[serde(default)]
    chains: Vec<String>,
}

/// The `GET /api/v1/recipes` response body.
#[derive(Deserialize)]
struct RecipeList {
    /// The recipes. The live list holds 15 entries.
    #[serde(default)]
    recipes: Vec<Recipe>,
}

/// One recipe in full, as returned by `GET /api/v1/recipes?id=<id>`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RecipeDetail {
    /// Recipe id, for example `pay-unknown-agent`.
    id: String,
    /// Short statement of the need this recipe covers.
    #[serde(default)]
    need: String,
    /// Human name of the settlement block, for example `Arbiter escrow`.
    #[serde(default)]
    block: String,
    /// Template name, for example `arbiter_escrow`.
    #[serde(default)]
    template: String,
    /// Situations the recipe fits.
    #[serde(default)]
    use_when: Vec<String>,
    /// Situations the recipe does not fit.
    #[serde(default)]
    not_for: Vec<String>,
    /// What each role does, keyed by role name.
    #[serde(default)]
    roles: std::collections::BTreeMap<String, String>,
    /// What happens on each outcome, keyed by outcome name.
    #[serde(default)]
    outcomes: std::collections::BTreeMap<String, String>,
    /// What the agent must trust for this recipe to hold.
    #[serde(default)]
    trust_assumption: String,
    /// Fee terms, for example `No Timotheia protocol fee (0%, network gas only).`
    #[serde(default)]
    fee: String,
    /// Steps that follow after the recipe is chosen.
    #[serde(default)]
    after: Vec<String>,
}

/// The `GET /api/v1/recipes?id=<id>` response body.
#[derive(Deserialize)]
struct RecipeResponse {
    /// The requested recipe.
    recipe: RecipeDetail,
}

/// The error envelope Timotheia returns, for example on an unknown recipe id.
#[derive(Deserialize)]
struct ApiErrorBody {
    /// The error object.
    error: ApiError,
}

/// One Timotheia API error.
#[derive(Deserialize)]
struct ApiError {
    /// Human message, for example `Unknown recipe. Choose one of: ...`.
    #[serde(default)]
    message: String,
}

/// Request URL for the recipe list, or for one recipe when `id` is given.
///
/// An empty id lists all recipes. An id may only use letters, digits, and
/// `-`, which is all the live recipe ids use, so no percent-encoding is
/// needed.
pub fn recipes_url(id: Option<&str>) -> Result<String, ToolExecutionError> {
    match id.map(str::trim).filter(|id| !id.is_empty()) {
        None => Ok(format!("{BASE_URL}/api/v1/recipes")),
        Some(id) => {
            if !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                return Err(ToolExecutionError::invalid_args(
                    "Recipe id may only use letters, digits, and '-'.",
                ));
            }
            Ok(format!("{BASE_URL}/api/v1/recipes?id={id}"))
        }
    }
}

/// Render the recipe list body as one line per recipe.
pub fn summarize_list(body: &str) -> Result<String, ToolExecutionError> {
    let list: RecipeList = serde_json::from_str(body).map_err(ToolExecutionError::from_error)?;
    if list.recipes.is_empty() {
        return Ok("Timotheia lists no settlement recipes.".to_owned());
    }
    let mut out = String::from("Timotheia settlement recipes:");
    for recipe in &list.recipes {
        out.push_str(&format!(
            "\n- {} ({}; template `{}`): {} [chains: {}] ({})",
            recipe.id,
            recipe.block,
            recipe.template,
            recipe.need,
            recipe.chains.join(", "),
            recipe.status
        ));
    }
    Ok(out)
}

/// Append a titled bullet section to a recipe summary when it is non-empty.
fn push_section(out: &mut String, title: &str, items: &[String]) {
    if items.is_empty() {
        return;
    }
    out.push_str(&format!("\n\n{title}:"));
    for item in items {
        out.push_str(&format!("\n- {item}"));
    }
}

/// Render one full recipe body as readable steps for the model.
pub fn summarize_recipe(body: &str) -> Result<String, ToolExecutionError> {
    let response: RecipeResponse =
        serde_json::from_str(body).map_err(ToolExecutionError::from_error)?;
    let recipe = response.recipe;
    let mut out = format!(
        "Recipe `{}` ({}; template `{}`): {}",
        recipe.id, recipe.block, recipe.template, recipe.need
    );
    push_section(&mut out, "Use when", &recipe.use_when);
    push_section(&mut out, "Not for", &recipe.not_for);
    if !recipe.roles.is_empty() {
        out.push_str("\n\nRoles:");
        for (role, duty) in &recipe.roles {
            out.push_str(&format!("\n- {role}: {duty}"));
        }
    }
    if !recipe.outcomes.is_empty() {
        out.push_str("\n\nOutcomes:");
        for (outcome, what) in &recipe.outcomes {
            out.push_str(&format!("\n- {outcome}: {what}"));
        }
    }
    if !recipe.trust_assumption.is_empty() {
        out.push_str(&format!(
            "\n\nTrust assumption: {}",
            recipe.trust_assumption
        ));
    }
    if !recipe.fee.is_empty() {
        out.push_str(&format!("\n\nFee: {}", recipe.fee));
    }
    push_section(&mut out, "After choosing this recipe", &recipe.after);
    Ok(out)
}

/// Map a failed Timotheia HTTP status to a classified tool error.
fn error_for_status(status: u16, body: &str) -> ToolExecutionError {
    let detail = serde_json::from_str::<ApiErrorBody>(body)
        .ok()
        .map(|envelope| envelope.error.message)
        .filter(|message| !message.is_empty())
        .unwrap_or_else(|| format!("Timotheia answered HTTP {status}."));
    match status {
        404 => ToolExecutionError::not_found(detail).with_http_status(status),
        429 => ToolExecutionError::rate_limited(
            "Timotheia rate-limited the recipes request; try again later.",
        )
        .with_http_status(status),
        _ => ToolExecutionError::provider(detail).with_http_status(status),
    }
}

/// Fetch the Timotheia recipe list, or one recipe when `id` is given.
///
/// Read-only: one unauthenticated `GET` to the public Timotheia API. No
/// wallet, signature, or funds are involved.
pub async fn fetch_recipes(
    client: &reqwest::Client,
    id: Option<&str>,
) -> Result<String, ToolExecutionError> {
    let url = recipes_url(id)?;
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(ToolExecutionError::from_error)?;
    let status = response.status().as_u16();
    let body = response
        .text()
        .await
        .map_err(ToolExecutionError::from_error)?;
    if !(200..300).contains(&status) {
        return Err(error_for_status(status, &body));
    }
    if id.map(str::trim).is_some_and(|id| !id.is_empty()) {
        summarize_recipe(&body)
    } else {
        summarize_list(&body)
    }
}

#[cfg(test)]
mod tests;
