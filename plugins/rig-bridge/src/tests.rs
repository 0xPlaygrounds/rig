use std::ffi::OsStr;
use std::path::Path;

use rig_harness::rig_core::catalog::{Catalog, ModelSpec, ReasoningSupport};
use rig_harness::rig_core::completion::{Effort, Reasoning};
use rig_harness::rig_core::providers::registry::ProviderId;

use crate::harness::{Listed, Vendor};
use crate::plugin::{enrich_limits, enrich_reasoning, expand_home_with, spec};

#[test]
fn enrich_limits_populates_context_windows_across_bridge_vendors() {
    let catalog = Catalog::builtin();
    let check = |vendor: Vendor, id: &str| {
        let Ok(pid) = ProviderId::declare(vendor.as_str()) else {
            return None;
        };
        enrich_limits(catalog, vendor, ModelSpec::new(pid, id)).input_limit()
    };

    assert_eq!(check(Vendor::GrokBuild, "grok-4.7"), Some(500_000));
    assert_eq!(
        check(Vendor::GrokBuild, "grok-4.7-build-fast"),
        Some(500_000)
    );
    assert_eq!(
        check(Vendor::Antigravity, "gemini-4-neon-high"),
        Some(1_048_576)
    );
    assert_eq!(
        check(Vendor::Antigravity, "gemini-4-carbon-medium"),
        Some(1_048_576)
    );
    assert_eq!(
        check(Vendor::Antigravity, "gemini-pro-orchestrator-neon"),
        Some(1_048_576)
    );
    assert_eq!(
        check(Vendor::Antigravity, "claude-opus-5-5-medium"),
        Some(1_000_000)
    );
    assert_eq!(
        check(Vendor::Antigravity, "gpt-oss-120b-medium"),
        Some(131_072)
    );
    assert_eq!(check(Vendor::Muse, "muse-wonder-1.0"), Some(1_048_576));
    assert_eq!(check(Vendor::Muse, "muse-wonder-full-1.0"), Some(1_048_576));
    assert_eq!(check(Vendor::Copilot, "gpt-6.1-terra"), Some(922_000));
    assert_eq!(check(Vendor::Copilot, "claude-sonnet-5.5"), Some(1_000_000));
    assert_eq!(check(Vendor::Copilot, "mai-code-2"), Some(922_000));
    assert_eq!(check(Vendor::Copilot, "auto"), None);
}

#[test]
fn bridge_vendor_names_do_not_collide_with_builtin_catalog_vendors() {
    let catalog = Catalog::builtin();
    assert_eq!(Vendor::Copilot.as_str(), "copilot-cli");
    for vendor in [
        Vendor::ClaudeCode,
        Vendor::GrokBuild,
        Vendor::Antigravity,
        Vendor::Codex,
        Vendor::Muse,
        Vendor::Copilot,
    ] {
        assert!(
            !catalog
                .iter()
                .any(|spec| spec.provider.vendor() == vendor.as_str()),
            "bridge vendor `{}` must not collide with a built-in catalog vendor",
            vendor.as_str()
        );
    }
}

#[test]
fn expand_home_resolves_tilde_prefix_only() {
    let home = Some(OsStr::new("/home/tester"));
    assert_eq!(expand_home_with(Path::new("agy"), home), Path::new("agy"));
    assert_eq!(
        expand_home_with(Path::new("/usr/bin/agy"), home),
        Path::new("/usr/bin/agy")
    );
    assert_eq!(
        expand_home_with(Path::new("~/.local/bin/agy"), home),
        Path::new("/home/tester/.local/bin/agy")
    );
    assert_eq!(expand_home_with(Path::new("~"), home), Path::new("~"));
    assert_eq!(
        expand_home_with(Path::new("~other/bin/agy"), home),
        Path::new("~other/bin/agy")
    );
    assert_eq!(
        expand_home_with(Path::new("~/.local/bin/agy"), Some(OsStr::new(""))),
        Path::new("~/.local/bin/agy")
    );
    assert_eq!(
        expand_home_with(Path::new("~/.local/bin/agy"), None),
        Path::new("~/.local/bin/agy")
    );
}

#[test]
fn enrich_reasoning_populates_expected_controls_across_bridge_vendors() {
    // Claude Code strips token budgets and `off` from catalog specs.
    let claude = enrich_reasoning(
        Vendor::ClaudeCode,
        "claude-sonnet-5-5",
        ReasoningSupport::Listed {
            levels: vec![Effort::Low, Effort::Medium, Effort::High, Effort::Max],
            budget: Some(1024..=65536),
            can_disable: true,
            default: Some(Effort::High),
        },
    );
    assert_eq!(
        claude,
        ReasoningSupport::Listed {
            levels: vec![Effort::Low, Effort::Medium, Effort::High, Effort::Max],
            budget: None,
            can_disable: false,
            default: Some(Effort::High),
        }
    );

    // Grok Build lists per-model levels and rejects `off`.
    let grok47 = enrich_reasoning(
        Vendor::GrokBuild,
        "grok-4.7",
        ReasoningSupport::Unknown { default: None },
    );
    assert_eq!(
        grok47.levels(),
        Some(&[Effort::Low, Effort::Medium, Effort::High, Effort::XHigh][..])
    );
    assert_eq!(grok47.default_effort(), Some(Effort::High));
    assert!(grok47.refusal(&Reasoning::Off).is_some());

    let grok45 = enrich_reasoning(
        Vendor::GrokBuild,
        "grok-4.5",
        ReasoningSupport::Unknown { default: None },
    );
    assert_eq!(
        grok45.levels(),
        Some(&[Effort::Low, Effort::Medium, Effort::High][..])
    );
    assert!(grok45.refusal(&Reasoning::Effort(Effort::XHigh)).is_some());

    // Muse lists minimal..max with High default.
    let muse = enrich_reasoning(
        Vendor::Muse,
        "muse-wonder-1.0",
        ReasoningSupport::Unknown { default: None },
    );
    assert_eq!(
        muse.levels(),
        Some(
            &[
                Effort::Minimal,
                Effort::Low,
                Effort::Medium,
                Effort::High,
                Effort::XHigh,
                Effort::Max
            ][..]
        )
    );
    assert_eq!(muse.default_effort(), Some(Effort::High));

    // Antigravity fixes effort in the model id and rejects separate `/effort` overrides.
    let agy = enrich_reasoning(
        Vendor::Antigravity,
        "gemini-4-neon-high",
        ReasoningSupport::Unknown { default: None },
    );
    assert_eq!(agy.levels(), Some(&[][..]));
    assert_eq!(agy.default_effort(), Some(Effort::High));
    assert!(agy.refusal(&Reasoning::Effort(Effort::Low)).is_some());
    assert!(agy.refusal(&Reasoning::Off).is_some());
}

#[test]
fn spec_keeps_the_fields_a_harness_lists() {
    let bare = Listed::id("bridge-test-bare".to_owned());
    assert_eq!(bare.reasoning, ReasoningSupport::Unknown { default: None });
    let named = Listed {
        name: Some("Named".to_owned()),
        context_window: Some(123_456),
        ..Listed::id("bridge-test-named".to_owned())
    };
    let kept = |item| {
        let pid = ProviderId::declare(Vendor::Codex.as_str()).ok()?;
        let spec = spec(Catalog::builtin(), Vendor::Codex, pid, item);
        Some((spec.display_name, spec.context_window))
    };
    assert_eq!(kept(named), Some(("Named".to_owned(), Some(123_456))));
    assert_eq!(kept(bare), Some(("bridge-test-bare".to_owned(), None)));
}
