use std::ffi::OsStr;
use std::path::Path;

use rig_harness::rig_core::catalog::{Catalog, ModelSpec, ReasoningSupport};
use rig_harness::rig_core::completion::{Effort, Reasoning};
use rig_harness::rig_core::providers::registry::ProviderId;

use crate::bridge::harness::{Listed, Vendor};
use crate::bridge::plugin::{enrich_limits, enrich_reasoning, expand_home_with, spec};

#[test]
fn enrich_limits_populates_context_windows_across_bridge_vendors() {
    let catalog = Catalog::builtin();
    let check = |vendor: Vendor, id: &str| {
        let pid = ProviderId::declare(vendor.as_str()).ok()?;
        enrich_limits(catalog, vendor, ModelSpec::new(pid, id)).input_limit()
    };
    for (vendor, id, expected) in [
        (Vendor::GrokBuild, "grok-4.7", Some(500_000)),
        (Vendor::GrokBuild, "grok-4.7-build-fast", Some(500_000)),
        (Vendor::Antigravity, "gemini-4-neon-high", Some(1_048_576)),
        (
            Vendor::Antigravity,
            "gemini-4-carbon-medium",
            Some(1_048_576),
        ),
        (
            Vendor::Antigravity,
            "gemini-pro-orchestrator-neon",
            Some(1_048_576),
        ),
        (
            Vendor::Antigravity,
            "claude-opus-5-5-medium",
            Some(1_000_000),
        ),
        (Vendor::Antigravity, "gpt-oss-120b-medium", Some(131_072)),
        (Vendor::Muse, "muse-wonder-1.0", Some(1_048_576)),
        (Vendor::Muse, "muse-wonder-full-1.0", Some(1_048_576)),
        (Vendor::Copilot, "gpt-6.1-terra", Some(922_000)),
        (Vendor::Copilot, "claude-sonnet-5.5", Some(1_000_000)),
        (Vendor::Copilot, "mai-code-2", Some(922_000)),
        (Vendor::Copilot, "auto", None),
    ] {
        assert_eq!(check(vendor, id), expected, "{vendor}/{id}");
    }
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
    for (input, home_dir, expected) in [
        ("agy", home, "agy"),
        ("/usr/bin/agy", home, "/usr/bin/agy"),
        ("~/.local/bin/agy", home, "/home/tester/.local/bin/agy"),
        ("~", home, "~"),
        ("~other/bin/agy", home, "~other/bin/agy"),
        ("~/.local/bin/agy", Some(OsStr::new("")), "~/.local/bin/agy"),
        ("~/.local/bin/agy", None, "~/.local/bin/agy"),
    ] {
        assert_eq!(
            expand_home_with(Path::new(input), home_dir),
            Path::new(expected)
        );
    }
}

#[test]
fn enrich_reasoning_populates_expected_controls_across_bridge_vendors() {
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

    let from_unknown =
        |vendor, id| enrich_reasoning(vendor, id, ReasoningSupport::Unknown { default: None });

    let grok47 = from_unknown(Vendor::GrokBuild, "grok-4.7");
    assert_eq!(
        grok47.levels(),
        Some(&[Effort::Low, Effort::Medium, Effort::High, Effort::XHigh][..])
    );
    assert_eq!(grok47.default_effort(), Some(Effort::High));
    assert!(grok47.refusal(&Reasoning::Off).is_some());

    let grok45 = from_unknown(Vendor::GrokBuild, "grok-4.5");
    assert_eq!(
        grok45.levels(),
        Some(&[Effort::Low, Effort::Medium, Effort::High][..])
    );
    assert!(grok45.refusal(&Reasoning::Effort(Effort::XHigh)).is_some());

    let muse = from_unknown(Vendor::Muse, "muse-wonder-1.0");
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

    let agy = from_unknown(Vendor::Antigravity, "gemini-4-neon-high");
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

#[test]
fn claude_discovery_extends_the_fallback_without_replacing_known_limits() {
    let pid =
        crate::bridge::test_support::need_ok!(ProviderId::declare(Vendor::ClaudeCode.as_str()));
    let catalog = Catalog::builtin();
    let fallback = crate::bridge::plugin::claude_specs(catalog, pid, Vec::new());
    let known =
        crate::bridge::test_support::need!(fallback.iter().find(|s| s.input_limit().is_some()));
    let new = Listed::id("claude-future-99".to_owned());
    let merged = crate::bridge::plugin::claude_specs(
        catalog,
        pid,
        vec![Listed::id(known.id.to_string()), new],
    );
    assert_eq!(merged.len(), fallback.len() + 1);
    let retained = crate::bridge::test_support::need!(merged.iter().find(|s| s.id == known.id));
    assert_eq!(retained.input_limit(), known.input_limit());
    let added =
        crate::bridge::test_support::need!(merged.iter().find(|s| s.id == "claude-future-99"));
    assert_eq!(added.provider, pid);
    assert!(added.tools && added.pricing.is_none() && added.input_limit().is_none());
}
