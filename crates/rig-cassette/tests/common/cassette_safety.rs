//! Safety checks for committed cassette fixtures.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

const CASSETTE_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/cassettes");

struct ProviderCassetteSuite {
    provider: &'static str,
    source_dir: &'static str,
    wrapper_names: &'static [&'static str],
}

const PROVIDER_CASSETTE_SUITES: &[ProviderCassetteSuite] = &[
    ProviderCassetteSuite {
        provider: "openai",
        source_dir: "tests/providers/openai/cassette",
        wrapper_names: &[
            "with_openai_cassette",
            "with_openai_lifecycle_cassette",
            "with_openai_completions_prompt_caching_cassette",
            "with_openai_cassette_bogus_key",
            "with_openai_completions_cassette",
            "with_openai_cassette_result",
            "with_openai_completions_cassette_result",
            "with_openai_vllm_cassette",
            "with_local_reasoning_content_cassette",
            "with_local_dual_reasoning_keys_cassette",
            "with_openai_truncation_cassette",
            "with_openai_audio_cassette",
            "with_openai_websocket_cassette",
            "with_openai_links_cassette",
            "with_openai_voice_cassette",
            "with_openai_call_cassette",
            "with_openai_long_run_cassette",
            "with_openai_model_session_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "chatgpt",
        source_dir: "tests/providers/chatgpt/cassette",
        wrapper_names: &[
            "with_chatgpt_cassette",
            "with_chatgpt_cassette_default_instructions",
            "with_chatgpt_noninteractive_oauth_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "copilot",
        source_dir: "tests/providers/copilot",
        wrapper_names: &[
            "with_copilot_cassette",
            "with_copilot_cassette_result",
            "with_copilot_noninteractive_oauth_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "anthropic",
        source_dir: "tests/providers/anthropic/cassette",
        wrapper_names: &[
            "with_anthropic_cassette",
            "with_anthropic_checked_cassette",
            "with_anthropic_long_run_cassette",
            "with_anthropic_model_session_cassette",
            "with_anthropic_lifecycle_cassette",
            "with_anthropic_turn_metadata_cassette",
            "with_anthropic_cassette_result",
            "with_anthropic_cassette_bogus_key",
            "with_anthropic_files_cassette",
            "with_anthropic_gateway_cassette",
            "with_anthropic_reasoning_usage_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "bedrock",
        source_dir: "tests/providers/bedrock/cassette",
        wrapper_names: &["with_bedrock_cassette"],
    },
    ProviderCassetteSuite {
        provider: "doubleword",
        source_dir: "tests/providers/doubleword/cassette",
        wrapper_names: &[
            "with_doubleword_cassette",
            "with_doubleword_bogus_key_cassette",
            "with_doubleword_cassette_result",
            "with_doubleword_embedding_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "cohere",
        source_dir: "tests/providers/cohere/cassette",
        wrapper_names: &["with_cohere_cassette"],
    },
    ProviderCassetteSuite {
        provider: "venice",
        source_dir: "tests/providers/venice/cassette",
        wrapper_names: &[
            "with_venice_cassette",
            "with_venice_cassette_result",
            "with_venice_direct_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "gemini",
        source_dir: "tests/providers/gemini/cassette",
        wrapper_names: &[
            "with_gemini_cassette",
            "with_gemini_checked_cassette",
            "with_gemini_lifecycle_cassette",
            "with_gemini_turn_metadata_cassette",
            "with_gemini_cassette_bogus_key",
            "with_gemini_stream_terminal_cassette",
            "with_gemini_auto_caching_cassette",
            "with_gemini_voice_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "ollama",
        source_dir: "tests/providers/ollama/cassette",
        wrapper_names: &["with_ollama_cassette"],
    },
    ProviderCassetteSuite {
        provider: "llamacpp",
        source_dir: "tests/providers/llamacpp/cassette",
        wrapper_names: &[
            "with_llamacpp_cassette",
            "with_llamacpp_cassette_result",
            "with_llamacpp_bare_openai_cassette",
            "with_llamacpp_embeddings_cassette",
            "with_llamacpp_vision_cassette",
            "with_llamacpp_small_context_cassette",
            "with_llamacpp_no_jinja_cassette",
            "with_llamacpp_rerank_cassette",
            "with_llamacpp_pooling_none_cassette",
            "with_llamacpp_causal_embeddings_cassette",
            "with_llamacpp_competent_cassette",
            "with_llamacpp_llama_family_cassette",
            "with_llamacpp_mistral_family_cassette",
            "with_llamacpp_gemma_family_cassette",
            "with_llamacpp_large_vision_cassette",
            "with_llamacpp_raw_http_cassette",
            "with_llamacpp_api_key_cassette",
            "with_llamacpp_missing_api_key_cassette",
        ],
    },
    ProviderCassetteSuite {
        provider: "xai",
        source_dir: "tests/providers/xai",
        wrapper_names: &[
            "with_xai_cassette",
            "with_xai_cassette_bogus_key",
            "with_xai_cassette_result",
        ],
    },
    ProviderCassetteSuite {
        provider: "openrouter",
        source_dir: "tests/providers/openrouter/cassette",
        wrapper_names: &[
            "with_openrouter_cassette",
            "with_openrouter_checked_cassette",
            "with_openrouter_cassette_result",
            "with_openrouter_cassette_bogus_key_result",
            "with_openrouter_jev_cassette_result",
            "with_openrouter_openai_cassette",
            "with_openrouter_tool_truncation_cassette_result",
        ],
    },
    ProviderCassetteSuite {
        provider: "deepseek",
        source_dir: "tests/providers/deepseek",
        wrapper_names: &[
            "with_deepseek_cassette",
            "with_deepseek_cassette_result",
            "with_deepseek_cassette_bogus_key_result",
        ],
    },
    ProviderCassetteSuite {
        provider: "groq",
        source_dir: "tests/providers/groq",
        wrapper_names: &[
            "with_groq_prompt_caching_cassette",
            "with_groq_cassette_result",
            "with_groq_cassette_bogus_key_result",
        ],
    },
    ProviderCassetteSuite {
        provider: "mistral",
        source_dir: "tests/providers/mistral",
        wrapper_names: &[
            "with_mistral_cassette",
            "with_mistral_cassette_result",
            "with_mistral_cassette_bogus_key_result",
        ],
    },
    ProviderCassetteSuite {
        provider: "perplexity",
        source_dir: "tests/providers/perplexity/cassette",
        wrapper_names: &["with_perplexity_cassette"],
    },
    ProviderCassetteSuite {
        provider: "mistralrs",
        source_dir: "tests/providers/mistralrs/cassette",
        wrapper_names: &[
            "with_mistralrs_cassette",
            "with_mistralrs_completions_cassette",
            "with_mistralrs_raw_cassette",
        ],
    },
];

#[test]
fn cassettes_do_not_contain_obvious_secrets() {
    let root = Path::new(CASSETTE_ROOT);
    if !root.exists() {
        return;
    }

    // Every top-level entry must be a registered provider directory, so a
    // stray file or an unregistered directory fails instead of escaping the
    // scan of every registered one below.
    let mut failures = Vec::new();

    let registered: BTreeSet<&str> = PROVIDER_CASSETTE_SUITES
        .iter()
        .map(|suite| suite.provider)
        .collect();
    for entry in fs::read_dir(root).expect("cassette root should be readable") {
        let entry = entry.expect("cassette root entry should be readable");
        let name = entry.file_name();
        let name = name.to_string_lossy().into_owned();
        if !entry.path().is_dir() {
            failures.push(format!(
                "crates/rig-cassette/fixtures/cassettes/{name} is not a provider directory; loose files under the \
                 cassette root are scanned by no test"
            ));
        } else if !registered.contains(name.as_str()) {
            failures.push(format!(
                "crates/rig-cassette/fixtures/cassettes/{name} has no PROVIDER_CASSETTE_SUITES entry, so no test \
                 scans it for secrets: register it in \
                 tests/common/cassette_safety.rs"
            ));
        }
    }
    let mut files = Vec::new();
    for suite in PROVIDER_CASSETTE_SUITES {
        let dir = root.join(suite.provider);
        if dir.is_dir() {
            collect_scan_files(&dir, &mut files);
        }
    }
    // Longest processing time first avoids a single-file tail on multi-MB fixtures.
    files.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .min(files.len().max(1));
    let next = AtomicUsize::new(0);
    let files_ref = &files;
    let mut scanned = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut found = Vec::new();
                    while let Some((path, _)) = files_ref.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let mut file_failures = Vec::new();
                        scan_file(path, &mut file_failures);
                        if !file_failures.is_empty() {
                            found.push((path.clone(), file_failures));
                        }
                    }
                    found
                })
            })
            .collect();
        let mut all = Vec::new();
        for handle in handles {
            match handle.join() {
                Ok(worker_failures) => all.extend(worker_failures),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        all
    });
    scanned.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, file_failures) in scanned {
        failures.extend(file_failures);
    }

    assert!(
        failures.is_empty(),
        "cassette secret scan failed:\n{}",
        failures.join("\n")
    );
}

/// All committed speech clips together.
const CLIPS_CEILING: usize = 262_144;

/// The clips folder holds its two documents and the clips `clips.toml`
/// admits, and nothing else. An admitted clip has a text, the listed length
/// and sum, and is PCM 16-bit mono at 8 kHz in one `data` chunk. This checks
/// what is admitted and its format, not where the speech came from.
#[test]
fn every_clip_is_admitted_by_its_text() {
    let clips = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/clips");
    let manifest = fs::read_to_string(clips.join("clips.toml")).expect("the manifest");
    let field = |entry: &str, key: &str| {
        let line = entry
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{key} = ")));
        line.map(|value| value.trim_matches('"').to_owned())
    };
    let mut admitted = BTreeSet::from(["README.md".to_owned(), "clips.toml".to_owned()]);
    let mut total = 0;
    for entry in manifest.split("[[clip]]").skip(1) {
        let name = field(entry, "name").expect("a name");
        assert!(
            field(entry, "text").is_some_and(|text| !text.trim().is_empty()),
            "{name} has no text"
        );
        assert!(
            admitted.insert(format!("{name}.wav")),
            "{name} is listed twice"
        );
        let file = fs::read(clips.join(format!("{name}.wav"))).expect("an entry has its clip");
        let sum = file.iter().fold(0xcbf2_9ce4_8422_2325_u64, |sum, byte| {
            (sum ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        let listed = (field(entry, "bytes"), field(entry, "sum"));
        let found = (Some(file.len().to_string()), Some(format!("{sum:016x}")));
        assert_eq!(listed, found, "{name}");
        // RIFF of the whole file, WAVE, a 16-byte PCM format, one channel, 8 kHz,
        // 16,000 bytes a second, 2 a sample, 16 bits, and a `data` chunk that is the rest.
        let size = |less: usize| {
            u32::try_from(file.len() - less)
                .expect("small")
                .to_le_bytes()
        };
        let header = [
            &b"RIFF"[..],
            &size(8),
            b"WAVEfmt ",
            &[16, 0, 0, 0, 1, 0, 1, 0],
            &[0x40, 0x1f, 0, 0, 0x80, 0x3e, 0, 0, 2, 0, 16, 0],
            b"data",
            &size(44),
        ];
        assert_eq!(file.get(..44), Some(&header.concat()[..]), "{name}");
        assert_eq!(file.len() % 2, 0, "{name}: whole samples");
        total += file.len();
    }
    let found = fs::read_dir(&clips).expect("the folder").flatten();
    let found: BTreeSet<_> = found
        .map(|file| file.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(found, admitted, "the folder holds what is admitted, only");
    assert!(total <= CLIPS_CEILING, "{total} bytes of clips");
}

#[test]
fn cassette_files_match_registered_scenarios() {
    let root = Path::new(CASSETTE_ROOT);
    let actual = collect_yaml_files(root);
    let (expected, mut failures) = collect_expected_cassette_paths();

    let missing = expected
        .difference(&actual)
        .cloned()
        .collect::<BTreeSet<_>>();
    let orphaned = actual
        .difference(&expected)
        .cloned()
        .collect::<BTreeSet<_>>();

    if !missing.is_empty() {
        failures.push(format!(
            "missing cassette file(s) for registered scenario(s):\n{}",
            format_path_list(&missing)
        ));
    }

    if !orphaned.is_empty() {
        failures.push(format!(
            "orphaned cassette file(s) without registered scenario(s):\n{}",
            format_path_list(&orphaned)
        ));
    }

    assert!(
        failures.is_empty(),
        "cassette scenario/file check failed:\n{}",
        failures.join("\n\n")
    );
}

/// A committed reply that is an account failure (a refused credential, a
/// spent quota, a rate limit, an empty balance) must be the declared subject
/// of the cell that recorded it: declared on its `CassetteSpec`, or by the
/// wrapper that presents the rejected credential. The recorder refuses an
/// undeclared one at record time; this keeps the committed corpus to the
/// same rule, for every registered provider.
#[test]
fn account_failures_are_declared_by_their_cells() {
    let mut failures = Vec::new();
    for suite in PROVIDER_CASSETTE_SUITES {
        undeclared_account_failures(suite, &mut failures);
    }
    assert!(
        failures.is_empty(),
        "account failures without a declaring cell:\n{}",
        failures.join("\n")
    );
}

/// Appends to `failures` each account failure in `suite`'s fixtures that no
/// cell of its sources declares.
fn undeclared_account_failures(suite: &ProviderCassetteSuite, failures: &mut Vec<String>) {
    let own = suite.provider;

    // Every definition of each helper name: its file and what it declares.
    let mut definitions =
        std::collections::BTreeMap::<String, Vec<(PathBuf, BTreeSet<String>)>>::new();
    for dir in [format!("tests/providers/{own}"), "tests/common".to_owned()] {
        let dir = repo_path(&dir);
        if !dir.exists() {
            continue;
        }
        for source in collect_rust_files(&dir) {
            let contents = fs::read_to_string(&source).expect("test source should be readable");
            match rig_test_support::scenario_registry::declaring_functions(&contents) {
                Ok(functions) => {
                    for (function, kinds) in functions {
                        definitions
                            .entry(function)
                            .or_default()
                            .push((source.clone(), kinds.into_iter().collect()));
                    }
                }
                Err(error) => failures.push(format!("{}: {error}", display_repo_path(&source))),
            }
        }
    }

    let mut declared = std::collections::BTreeMap::<PathBuf, BTreeSet<String>>::new();
    for source in collect_rust_files(&repo_path(suite.source_dir)) {
        let contents = fs::read_to_string(&source).expect("test source should be readable");
        let sites = match rig_test_support::scenario_registry::cassette_scenario_sites(
            &contents,
            suite.wrapper_names,
        ) {
            Ok(sites) => sites,
            Err(error) => {
                failures.push(format!("{}: {error}", display_repo_path(&source)));
                continue;
            }
        };
        for site in sites {
            // Calls name a helper by its last path segment, so same-named
            // helpers that disagree cannot be told apart: the call is refused,
            // never credited with their union.
            let reached = definitions
                .get(&site.wrapper)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let wrapper_kinds = match reached.split_first() {
                None => BTreeSet::new(),
                Some(((_, first), rest)) if rest.iter().all(|(_, kinds)| kinds == first) => {
                    first.clone()
                }
                Some(_) => {
                    failures.push(format!(
                        "{}: `{}` is defined in {} with different account-failure \
                         declarations; rename one so the call names one helper",
                        display_repo_path(&source),
                        site.wrapper,
                        reached
                            .iter()
                            .map(|(file, _)| display_repo_path(file))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                    BTreeSet::new()
                }
            };
            let kinds = declared
                .entry(crate::cassettes::cassette_path(
                    suite.provider,
                    &site.scenario,
                ))
                .or_default();
            kinds.extend(site.declared);
            kinds.extend(wrapper_kinds);
        }
    }

    for fixture in collect_yaml_files(&Path::new(CASSETTE_ROOT).join(own)) {
        let contents = fs::read_to_string(&fixture).expect("cassette should be readable");
        for found in crate::cassettes::cassette_account_failures(&contents) {
            let kind = format!("{:?}", found.failure);
            if !declared
                .get(&fixture)
                .is_some_and(|kinds| kinds.contains(&kind))
            {
                failures.push(format!(
                    "{} interaction {} ({}, status {}) is an undeclared {kind} failure",
                    display_repo_path(&fixture),
                    found.index,
                    found.request,
                    found.status
                ));
            }
        }
    }
}

/// Fixtures recorded before the recorder refused stored state: each stores a
/// Responses response it never deletes. The cleanup pass removes that state;
/// re-recording one of them must send `store: false` and drop its line.
const STORED_STATE_GRANDFATHERED: &str = include_str!("stored_state_grandfathered.txt");

/// A committed Responses fixture on a storing provider sends `store: false`
/// or deletes what it stored in the same cassette, unless it predates the
/// rule and is grandfathered. A grandfathered line that no longer stores
/// state, or names no fixture, is stale and must go.
#[test]
fn stored_responses_are_deleted_or_grandfathered() {
    let grandfathered: BTreeSet<&str> = STORED_STATE_GRANDFATHERED
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let root = Path::new(CASSETTE_ROOT);
    let mut failures = Vec::new();
    let mut storing = BTreeSet::new();
    for suite in PROVIDER_CASSETTE_SUITES {
        for fixture in collect_yaml_files(&root.join(suite.provider)) {
            let contents = fs::read_to_string(&fixture).expect("cassette should be readable");
            let stored = crate::cassettes::cassette_stored_state(suite.provider, &contents);
            let relative = fixture
                .strip_prefix(root)
                .expect("fixture under the cassette root")
                .display()
                .to_string();
            if stored.is_empty() {
                continue;
            }
            storing.insert(relative.clone());
            if !grandfathered.contains(relative.as_str()) {
                failures.push(format!(
                    "{relative} stores responses it never deletes ({}): send `store: false` or \
                     delete them in the same cassette",
                    stored.join(", ")
                ));
            }
        }
    }
    for line in &grandfathered {
        if !storing.contains(*line) {
            failures.push(format!(
                "stored_state_grandfathered.txt lists {line}, which no longer stores state: \
                 remove the line"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "stored Responses state check failed:\n{}",
        failures.join("\n")
    );
}

/// No cassette test compares a volatile key (one the recorder normalizes)
/// exactly outside replay: such a comparison passes in CI and fails only on
/// the next recording. It checks every provider's sources and the shared ones.
#[test]
fn volatile_keys_are_not_compared_exactly_outside_replay() {
    let mut failures = Vec::new();
    let dirs = PROVIDER_CASSETTE_SUITES
        .iter()
        .map(|suite| format!("tests/providers/{}", suite.provider))
        .chain(["tests/common".to_owned()]);
    for dir in dirs {
        let dir = repo_path(&dir);
        if !dir.exists() {
            continue;
        }
        for source in collect_rust_files(&dir) {
            let contents = fs::read_to_string(&source).expect("test source should be readable");
            match rig_test_support::comparison_guard::exact_volatile_comparisons(
                &contents,
                crate::cassettes::volatile_json_keys(),
            ) {
                Ok(found) => failures.extend(
                    found
                        .into_iter()
                        .map(|finding| format!("{}: {finding}", display_repo_path(&source))),
                ),
                Err(error) => failures.push(format!("{}: {error}", display_repo_path(&source))),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "volatile keys compared exactly outside replay:\n{}",
        failures.join("\n")
    );
}

fn collect_scan_files(dir: &Path, files: &mut Vec<(PathBuf, u64)>) {
    for entry in fs::read_dir(dir).expect("cassette directory should be readable") {
        let entry = entry.expect("cassette directory entry should be readable");
        let path = entry.path();

        if path.is_dir() {
            collect_scan_files(&path, files);
            continue;
        }

        let is_snapshot = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".requests.json"));
        let is_yaml = path.extension().and_then(|ext| ext.to_str()) == Some("yaml");
        if is_snapshot || is_yaml {
            let len = entry.metadata().map_or(0, |meta| meta.len());
            files.push((path, len));
        }
    }
}

fn scan_file(path: &Path, failures: &mut Vec<String>) {
    if let Some(stem) = path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(".requests.json"))
    {
        // A request snapshot describes its fixture's recorded requests.
        if !path.with_file_name(format!("{stem}.yaml")).is_file() {
            failures.push(format!(
                "{} is a request snapshot with no fixture beside it; run \
                 `cargo xtask cassette snapshots`",
                display_repo_path(path)
            ));
        }
        let contents = fs::read_to_string(path).expect("snapshot should be readable as UTF-8");
        failures.extend(crate::cassettes::artifact_safety_failures(path, &contents));
        return;
    }

    if path.extension().and_then(|ext| ext.to_str()) != Some("yaml") {
        return;
    }

    let contents = fs::read_to_string(path).expect("cassette should be readable as UTF-8");
    failures.extend(crate::cassettes::cassette_safety_failures(path, &contents));
}

fn collect_yaml_files(root: &Path) -> BTreeSet<PathBuf> {
    let mut files = BTreeSet::new();
    if root.exists() {
        collect_yaml_files_in_dir(root, &mut files);
    }
    files
}

fn collect_yaml_files_in_dir(dir: &Path, files: &mut BTreeSet<PathBuf>) {
    for entry in fs::read_dir(dir).expect("cassette directory should be readable") {
        let entry = entry.expect("cassette directory entry should be readable");
        let path = entry.path();

        if path.is_dir() {
            collect_yaml_files_in_dir(&path, files);
            continue;
        }

        if path.extension().and_then(|ext| ext.to_str()) == Some("yaml") {
            files.insert(path);
        }
    }
}

fn collect_expected_cassette_paths() -> (BTreeSet<PathBuf>, Vec<String>) {
    let mut expected = BTreeSet::new();
    let mut failures = Vec::new();

    for suite in PROVIDER_CASSETTE_SUITES {
        let source_dir = repo_path(suite.source_dir);
        if !source_dir.exists() {
            failures.push(format!(
                "cassette source directory does not exist: {}",
                display_repo_path(&source_dir)
            ));
            continue;
        }

        for source_file in collect_rust_files(&source_dir) {
            match cassette_scenarios_in_file(&source_file, suite.wrapper_names) {
                Ok(scenarios) => {
                    for scenario in scenarios {
                        expected.insert(crate::cassettes::cassette_path(suite.provider, &scenario));
                    }
                }
                Err(error) => failures.push(error),
            }
        }
    }

    (expected, failures)
}

fn collect_rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_rust_files_in_dir(dir, &mut files);
    files.sort();
    files
}

fn collect_rust_files_in_dir(dir: &Path, files: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("cassette source directory should be readable") {
        let entry = entry.expect("cassette source directory entry should be readable");
        let path = entry.path();

        if path.is_dir() {
            collect_rust_files_in_dir(&path, files);
            continue;
        }

        if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            files.push(path);
        }
    }
}

fn cassette_scenarios_in_file(
    path: &Path,
    wrapper_names: &[&'static str],
) -> Result<Vec<String>, String> {
    let source = fs::read_to_string(path)
        .map_err(|error| format!("{} should be readable: {error}", display_repo_path(path)))?;
    rig_test_support::scenario_registry::cassette_scenarios(&source, wrapper_names)
        .map_err(|error| format!("{}: {error}", display_repo_path(path)))
}

fn repo_path(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn format_path_list(paths: &BTreeSet<PathBuf>) -> String {
    paths
        .iter()
        .map(|path| format!("- {}", display_repo_path(path)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn display_repo_path(path: &Path) -> String {
    path.strip_prefix(env!("CARGO_MANIFEST_DIR"))
        .unwrap_or(path)
        .display()
        .to_string()
}
