//! How the Gemini wires answer
//! [`GenerationOptions`](crate::completion::GenerationOptions). GenerateContent
//! and Interactions share the model's thinking controls and sampling limits.
//! The API decides the available fields and their spellings.

use serde_json::json;

use crate::catalog::{ModelFacts, ReasoningSupport};
use crate::completion::options::{Mapping, OptionFields, OptionMap};
use crate::completion::{CacheRetention, Effort, Reasoning, ServiceTier};
use crate::providers::internal::object;

/// The GenerateContent route a request takes, which decides the service
/// tiers it can name and whether an unverified field reaches it.
///
/// For rig's own crates; not covered by semver.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Route {
    /// The Gemini API's REST endpoint.
    Rest,
    /// Vertex AI, through its SDK.
    Vertex,
    /// The Gemini API over gRPC.
    Grpc,
}

/// The thinking a Gemini model takes, from its catalog entry.
enum Thinking<'a> {
    /// These levels, and whether thinking turns off (Gemma 4, by level
    /// `minimal`). Gemini 3 cannot turn it off.
    Levels {
        levels: &'a [Effort],
        can_disable: bool,
    },
    /// A token budget in this range (Gemini 2.5), and whether `0` turns it
    /// off.
    Budget {
        range: std::ops::RangeInclusive<u32>,
        can_disable: bool,
    },
    /// A model that does not think.
    None,
    /// A model the catalog does not list.
    Unknown,
}

/// The thinking `model` takes, by its id past a `models/` prefix. An id
/// the catalog does not list is looked up as the model it versions: without
/// a `-001` revision or a `-preview…`/`-exp…` tag. Failing that, or when
/// its entry does not say which thinking controls it takes, its family
/// decides ([`named_thinking`]).
fn thinking<'f>(facts: &'f ModelFacts, model: &str) -> Thinking<'f> {
    let model = model.to_ascii_lowercase();
    let model = model.strip_prefix("models/").unwrap_or(&model);
    let lookup = |model: &str| facts.for_model(super::PROVIDER_NAME, model);
    let Some(spec) = lookup(model).or_else(|| lookup(versioned_model(model)?)) else {
        return named_thinking(model);
    };
    match &spec.reasoning {
        ReasoningSupport::Listed {
            levels,
            budget: Some(range),
            can_disable,
            ..
        } if levels.is_empty() => Thinking::Budget {
            range: range.clone(),
            can_disable: *can_disable,
        },
        ReasoningSupport::Listed {
            levels,
            can_disable,
            ..
        } => Thinking::Levels {
            levels,
            can_disable: *can_disable,
        },
        // A thinking row that lists no controls: its family decides, as for
        // a model the catalog does not list.
        ReasoningSupport::Unknown { .. } => named_thinking(model),
        _ => Thinking::None,
    }
}

const LOW_TO_HIGH: &[Effort] = &[Effort::Low, Effort::Medium, Effort::High];
const MINIMAL_TO_HIGH: &[Effort] = &[Effort::Minimal, Effort::Low, Effort::Medium, Effort::High];

/// The thinking of a model the catalog does not list, by the family its id
/// starts with (`gemini-2.5-flash-latest`, a `-tts` variant): Gemini 3's
/// levels, Gemini 2.5's budgets, no thinking before 2.5, and otherwise
/// unknown.
fn named_thinking(model: &str) -> Thinking<'static> {
    let levels = |levels| Thinking::Levels {
        levels,
        can_disable: false,
    };
    match model {
        id if id.starts_with("gemini-3.8-flash") || id.starts_with("gemini-3.7-flash") => {
            levels(LOW_TO_HIGH)
        }
        id if id.starts_with("gemini-3.6-flash") || id.starts_with("gemini-3.5-flash") => {
            levels(MINIMAL_TO_HIGH)
        }
        id if id.starts_with("gemini-3.1-pro") => levels(LOW_TO_HIGH),
        id if id.starts_with("gemini-3.1-flash-lite")
            || id.starts_with("gemini-3-flash-preview") =>
        {
            levels(MINIMAL_TO_HIGH)
        }
        id if id.starts_with("gemini-3-pro") => levels(&[Effort::Low, Effort::High]),
        id if id.starts_with("gemini-2.5-flash-lite") => Thinking::Budget {
            range: 512..=24_576,
            can_disable: true,
        },
        id if id.starts_with("gemini-2.5-flash") => Thinking::Budget {
            range: 0..=24_576,
            can_disable: true,
        },
        id if id.starts_with("gemini-2.5-pro") => Thinking::Budget {
            range: 128..=32_768,
            can_disable: false,
        },
        _ => match super::completion::gemini_major(model) {
            Some(major) if major < 2 || model.starts_with("gemini-2.0") => Thinking::None,
            _ => Thinking::Unknown,
        },
    }
}

/// The model a Gemini id versions: `gemini-2.0-flash-001` to
/// `gemini-2.0-flash`, `gemini-2.5-flash-preview-09-2025` to
/// `gemini-2.5-flash`. `None` when the id has no such suffix.
fn versioned_model(model: &str) -> Option<&str> {
    if let Some((base, revision)) = model.rsplit_once('-')
        && revision.len() == 3
        && revision.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Some(base);
    }
    ["-preview", "-exp"]
        .iter()
        .filter_map(|tag| model.find(tag).map(|at| &model[..at]))
        .find(|base| !base.is_empty())
}

/// Why `xhigh` or `max` is refused for a model whose catalog entry lists
/// neither: only some Gemini models go past `high`.
const UNLISTED_LEVEL: &str =
    "Gemini's thinking levels stop at `high`, or `xhigh` where the catalog lists it";

/// The API encoding the request. Only GenerateContent has multiple routes.
#[derive(Clone, Copy)]
pub(super) enum Api {
    GenerateContent(Route),
    Interactions,
}

impl Api {
    fn config(self, value: serde_json::Value) -> Mapping {
        Mapping::Send(match self {
            Self::GenerateContent(_) => object! {"generationConfig": value},
            Self::Interactions => object! {"generation_config": value},
        })
    }

    fn reasoning(self, thinking: Thinking<'_>, reasoning: &Reasoning) -> Mapping {
        let budget =
            |tokens: u32| self.config(json!({"thinkingConfig": {"thinkingBudget": tokens}}));
        let level = |effort: Effort| match self {
            Self::GenerateContent(_) => {
                self.config(json!({"thinkingConfig": {"thinkingLevel": effort.as_str()}}))
            }
            Self::Interactions => self.config(json!({"thinking_level": effort.as_str()})),
        };
        match reasoning {
            Reasoning::Off | Reasoning::Budget { .. } if matches!(self, Self::Interactions) => {
                Mapping::unsupported(
                    "the Interactions API takes a thinking level: no budget, no off",
                )
            }
            Reasoning::Off => match thinking {
                Thinking::Budget {
                    can_disable: true, ..
                } => budget(0),
                Thinking::Levels {
                    can_disable: true, ..
                } => level(Effort::Minimal),
                Thinking::None => Mapping::Omit("the model does not think"),
                _ => Mapping::unsupported("this model cannot turn thinking off"),
            },
            Reasoning::Effort(Effort::XHigh)
                if matches!(self, Self::GenerateContent(Route::Grpc)) =>
            {
                Mapping::unsupported("the gRPC proto has no `xhigh` thinking level")
            }
            Reasoning::Effort(effort) => match thinking {
                Thinking::Levels { levels, .. } if levels.contains(effort) => level(*effort),
                Thinking::Levels { .. } => Mapping::unsupported(format!(
                    "this model has no `{}` thinking level",
                    effort.as_str()
                )),
                Thinking::Budget { .. } | Thinking::None if matches!(self, Self::Interactions) => {
                    Mapping::unsupported("this model takes no thinking level")
                }
                _ if matches!(effort, Effort::XHigh | Effort::Max) => {
                    Mapping::unsupported(UNLISTED_LEVEL)
                }
                Thinking::Budget { .. } => Mapping::unsupported(
                    "Gemini 2.5 takes a thinking budget, and rig has no effort-to-budget table",
                ),
                Thinking::None => Mapping::unsupported("the model does not think"),
                Thinking::Unknown => level(*effort),
            },
            Reasoning::Budget { tokens } => match thinking {
                Thinking::Budget { range, .. } if !range.contains(tokens) => {
                    Mapping::unsupported(format!(
                        "this model takes a thinking budget from {} to {}",
                        range.start(),
                        range.end()
                    ))
                }
                Thinking::Budget { .. } | Thinking::Unknown => budget(*tokens),
                Thinking::Levels { .. } => {
                    Mapping::unsupported("this model takes a thinking level, not a budget")
                }
                Thinking::None => Mapping::unsupported("the model does not think"),
            },
        }
    }

    /// Map each set field to the wire spelling or a reason not to send it.
    pub(super) fn options(
        self,
        facts: &ModelFacts,
        model: &str,
        fields: OptionFields<'_>,
    ) -> OptionMap {
        use Api::{GenerateContent, Interactions};
        const NO_FIELD: &str = "the Interactions API has no such field";
        OptionMap {
            reasoning: Mapping::of(fields.reasoning, |reasoning| {
                self.reasoning(thinking(facts, model), reasoning)
            }),
            cache: Mapping::of(fields.cache, |cache| match cache {
                CacheRetention::Short => Mapping::Omit("Gemini caches prompts implicitly"),
                _ if matches!(self, Interactions) => {
                    Mapping::unsupported("the Interactions API has no cache control")
                }
                CacheRetention::None => {
                    Mapping::unsupported("implicit caching cannot be turned off per request")
                }
                CacheRetention::Long | CacheRetention::For(_) => Mapping::unsupported(
                    "explicit caching is a `cachedContents` resource, not a request field",
                ),
            }),
            cache_mode: Mapping::no_cache_mode(fields.cache_mode),
            service_tier: Mapping::of(fields.service_tier, |tier| {
                let name = match tier {
                    ServiceTier::Auto => return Mapping::Omit("the standard tier is the default"),
                    ServiceTier::Default => "standard",
                    ServiceTier::Flex => "flex",
                    ServiceTier::Priority => "priority",
                };
                match self {
                    Interactions => Mapping::Send(json!({"service_tier": name})),
                    GenerateContent(Route::Rest) => Mapping::Send(json!({"serviceTier": name})),
                    GenerateContent(Route::Grpc) => {
                        Mapping::unsupported("the gRPC request has no service tier")
                    }
                    GenerateContent(Route::Vertex) if matches!(tier, ServiceTier::Default) => {
                        Mapping::Omit("Vertex AI serves standard pay-as-you-go by default")
                    }
                    GenerateContent(Route::Vertex) => Mapping::unsupported(
                        "Vertex AI selects this tier by request headers its SDK transport cannot set",
                    ),
                }
            }),
            verbosity: Mapping::refuse(
                fields.verbosity,
                match self {
                    GenerateContent(_) => "Gemini has no verbosity setting",
                    Interactions => NO_FIELD,
                },
            ),
            parallel_tool_calls: Mapping::of(
                fields.parallel_tool_calls,
                |parallel| match parallel {
                    true => Mapping::Omit("parallel function calls are the default"),
                    false => Mapping::unsupported(match self {
                        GenerateContent(_) => "Gemini cannot turn parallel function calls off",
                        Interactions => NO_FIELD,
                    }),
                },
            ),
            top_p: match self {
                GenerateContent(_) => {
                    Mapping::of(fields.top_p, |top_p| self.config(json!({"topP": top_p})))
                }
                Interactions => Mapping::refuse(
                    fields.top_p,
                    "unverified for the Interactions API, which no longer lists it",
                ),
            },
            seed: Mapping::of(fields.seed, |seed| match i32::try_from(seed) {
                Ok(seed) => self.config(json!({"seed": seed})),
                Err(_) => Mapping::unsupported("Gemini's seed is a 32-bit integer"),
            }),
            stop: Mapping::of_stop(fields.stop, |stop| match stop.len() {
                0..=5 => self.config(match self {
                    GenerateContent(_) => json!({"stopSequences": stop}),
                    Interactions => json!({"stop_sequences": stop}),
                }),
                _ => Mapping::unsupported("Gemini takes at most 5 stop sequences"),
            }),
            cache_key: Mapping::unrouted(fields.cache_key),
        }
    }
}

#[cfg(test)]
mod tests;
