//! Prebuilt `rig-harness` agent binary carrying every built-in plugin except
//! `rig-inspect`.
//!
//! The launcher selects which plugins run at startup by passing their
//! comma-separated type paths in `RIG_PLUGINS`. A missing `RIG_PLUGINS` or an
//! unknown plugin name is refused with a nonzero exit code.

use std::ffi::OsString;

use rig_harness::harness_protocol::env;
use rig_harness::prelude::*;

/// Table of `(type path, app loader)` pairs generated from
/// `built_in_plugins!`, skipping `rig-inspect` and gating target-restricted
/// plugins.
macro_rules! prebuilt_plugins {
    (@keep [$($kept:tt)*]) => { &[$($kept)*] };
    (@keep [$($kept:tt)*] $state:ident rig_inspect $(:: $rest:ident)*, $krate:literal, $name:literal,
        [$($os:literal),*], $essential:expr, $about:literal; $($more:tt)*) => {
        prebuilt_plugins!(@keep [$($kept)*] $($more)*)
    };
    (@keep [$($kept:tt)*] $state:ident $first:ident $(:: $rest:ident)*, $krate:literal, $name:literal,
        [], $essential:expr, $about:literal; $($more:tt)*) => {
        prebuilt_plugins!(@keep [$($kept)* (
            concat!(stringify!($first) $(, "::", stringify!($rest))*),
            |app: &mut App| rig_harness::load::<$first $(:: $rest)*>(
                app,
                $krate,
                concat!("version ", env!("CARGO_PKG_VERSION")),
            ),
        ),] $($more)*)
    };
    (@keep [$($kept:tt)*] $state:ident $first:ident $(:: $rest:ident)*, $krate:literal, $name:literal,
        [$($os:literal),+], $essential:expr, $about:literal; $($more:tt)*) => {
        prebuilt_plugins!(@keep [$($kept)*
            #[cfg(any($(target_os = $os),+))]
            (
                concat!(stringify!($first) $(, "::", stringify!($rest))*),
                |app: &mut App| rig_harness::load::<$first $(:: $rest)*>(
                    app,
                    $krate,
                    concat!("version ", env!("CARGO_PKG_VERSION")),
                ),
            ),
        ] $($more)*)
    };
    ($($entries:tt)*) => { prebuilt_plugins!(@keep [] $($entries)*) };
}

/// Every prebuilt plugin available on this target, in `BUILT_IN` order.
pub(crate) const PLUGINS: &[(&str, fn(&mut App))] =
    rig_harness::harness_protocol::built_in_plugins!(prebuilt_plugins);

/// Resolves a comma-separated list of plugin type paths against [`PLUGINS`].
///
/// Empty text yields no plugins; an unknown or non-prebuilt plugin name is an
/// error.
pub(crate) fn resolve(list: &str) -> Result<Vec<fn(&mut App)>, String> {
    list.split(',')
        .filter(|name| !name.is_empty())
        .map(|name| {
            PLUGINS
                .iter()
                .find(|(path, _)| *path == name)
                .map(|(_, add)| *add)
                .ok_or_else(|| format!("unknown prebuilt plugin `{name}`"))
        })
        .collect()
}

/// Parses the raw `RIG_PLUGINS` environment value into plugin loaders.
///
/// Missing `RIG_PLUGINS` or non-UTF-8 text is an error rather than a silent
/// default.
pub(crate) fn configured_plugins(
    raw: Option<Result<String, OsString>>,
) -> Result<Vec<fn(&mut App)>, String> {
    match raw {
        None => Err(format!(
            "{} is not set; start the agent through `rig`",
            env::PLUGINS
        )),
        Some(Err(_)) => Err(format!("{} is not UTF-8", env::PLUGINS)),
        Some(Ok(list)) => resolve(&list),
    }
}

fn main() -> rig_harness::AppExit {
    let raw = std::env::var_os(env::PLUGINS).map(OsString::into_string);
    let loaders = match configured_plugins(raw) {
        Ok(loaders) => loaders,
        Err(why) => {
            eprintln!("rig: {why}");
            return rig_harness::AppExit::from_code(1);
        }
    };
    let mut app = App::new();
    app.set_error_handler(rig_harness::error::warn);
    app.add_plugins((HeadlessPlugins, RigHarnessPlugins));
    for add in loaders {
        add(&mut app);
    }
    #[cfg(debug_assertions)]
    rig_harness::check_stages_at_start(&mut app);
    rig_harness::run(app)
}

#[cfg(test)]
mod tests;
