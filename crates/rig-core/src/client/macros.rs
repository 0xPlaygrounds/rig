//! The declarations every HTTP provider client shares: a configuration on a
//! transport, the models it builds, and the vendors that build it by name.

/// Declare `$client`, the configuration `$config` on an erased HTTP
/// transport, with the transport-handling methods every HTTP provider
/// client has: `config`, `from_env`, and the configuration's `connect` and
/// `client`. Naming the key argument adds `new`, for a provider that needs a
/// key. Each provider writes its capability methods beside it, through the
/// crate-private `model`.
macro_rules! http_client {
    ($(#[$meta:meta])* $client:ident, $config:ident $(, $api_key:ident)?) => {
        $(#[$meta])*
        #[derive(Clone, Debug)]
        pub struct $client {
            config: $config,
            http: $crate::http_client::DynHttpClient,
        }

        impl $client {
            $(
                /// The provider with `api_key` and default settings, on the
                /// shared reqwest client.
                #[cfg(feature = "reqwest")]
                #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
                pub fn new($api_key: impl Into<$crate::wire::Secret>) -> Self {
                    $config::new($api_key).client()
                }
            )?

            #[doc = concat!(
                "The provider from the environment variables [`",
                stringify!($config),
                "::from_env`] reads, on the shared reqwest client."
            )]
            #[cfg(feature = "reqwest")]
            #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
            pub fn from_env() -> Result<Self, $crate::client::env::EnvError> {
                Ok($config::from_env()?.client())
            }

            /// The configuration this client sends with.
            pub fn config(&self) -> &$config {
                &self.config
            }

            /// `wire` on this client's transport.
            pub(crate) fn model<W>(&self, wire: W) -> $crate::driver::Model<W> {
                $crate::driver::Model::new(wire, self.http.clone())
            }
        }

        impl $config {
            /// A client that sends this configuration's requests through
            /// `http`.
            pub fn connect(self, http: impl $crate::http_client::HttpClientExt + 'static) -> $client {
                $client {
                    config: self,
                    http: $crate::http_client::DynHttpClient::new(http),
                }
            }

            /// A client that sends through the shared reqwest client
            /// (`rig_reqwest::shared()`), built once per process.
            #[cfg(feature = "reqwest")]
            #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
            pub fn client(self) -> $client {
                self.connect(rig_reqwest::shared())
            }
        }
    };
}

pub(crate) use http_client;

/// Declare a vendor's by-name constructors, each building a client on the
/// shared reqwest client:
///
/// - `vendor!(path::to::DIALECT, "Name")` is `from_env` and `new`, building an
///   [`OpenAI`](crate::providers::openai::OpenAI) client on that dialect.
/// - `vendor!(@both DIALECT, "Name")` is those two on the OpenAI-shaped
///   `DIALECT`, and `anthropic_from_env` and `anthropic_new`, building an
///   [`Anthropic`](crate::providers::anthropic::Anthropic) client on the
///   Messages-format dialect of the same name. Four more names, in that order,
///   replace the functions' own.
///
/// `@one` is the single implementation: the two functions for one client.
macro_rules! vendor {
    ($dialect:path, $name:literal) => {
        $crate::client::macros::vendor!(
            @one openai OpenAI OpenAIConfig "",
            $dialect, $name, from_env, new
        );
    };
    (@both $dialect:ident, $name:literal) => {
        $crate::client::macros::vendor!(
            @both $dialect, $name, from_env, new, anthropic_from_env, anthropic_new
        );
    };
    (
        @both $dialect:ident, $name:literal,
        $from_env:ident, $new:ident, $anthropic_from_env:ident, $anthropic_new:ident
    ) => {
        // `crate` and not `$crate`: the path is also the docs' link text.
        $crate::client::macros::vendor!(
            @one openai OpenAI OpenAIConfig "",
            crate::providers::openai::wire::$dialect, $name, $from_env, $new
        );
        $crate::client::macros::vendor!(
            @one anthropic Anthropic AnthropicConfig "'s Messages-format endpoint",
            crate::providers::anthropic::wire::$dialect, $name, $anthropic_from_env, $anthropic_new
        );
    };
    (
        @one $module:ident $client:ident $config:ident $endpoint:literal,
        $dialect:path, $name:literal, $from_env:ident, $new:ident
    ) => {
        #[doc = concat!(
            $name,
            $endpoint,
            " from the environment variables [`",
            stringify!($dialect),
            "`] names, on the shared reqwest client."
        )]
        #[cfg(feature = "reqwest")]
        #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
        pub fn $from_env()
        -> Result<$crate::providers::$module::$client, $crate::client::env::EnvError> {
            Ok($crate::providers::$module::$config::from_env_with(&$dialect)?.client())
        }

        #[doc = concat!($name, $endpoint, " with `api_key`, on the shared reqwest client.")]
        #[cfg(feature = "reqwest")]
        #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
        pub fn $new(
            api_key: impl Into<$crate::wire::Secret>,
        ) -> $crate::providers::$module::$client {
            $crate::providers::$module::$config::with_key(&$dialect, api_key).client()
        }
    };
}

pub(crate) use vendor;
