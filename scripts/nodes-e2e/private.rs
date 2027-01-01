// Replaces only the N0 preset in the test's private copy of iroh 1.7.0.
impl Preset for N0 {
    fn apply(self, builder: Builder) -> Builder {
        use crate::address_lookup::{AddressLookup, EndpointInfo, Error, Item};
        use n0_future::{
            boxed::BoxStream,
            stream::{self, StreamExt},
        };

        #[derive(Debug)]
        struct OnlyRelay(crate::RelayUrl);

        impl AddressLookup for OnlyRelay {
            fn resolve(&self, id: crate::EndpointId) -> Option<BoxStream<Result<Item, Error>>> {
                let info = EndpointInfo::new(id).with_relay_url(self.0.clone());
                Some(stream::iter([Ok(Item::new(info, "fixture", None))]).boxed())
            }
        }

        let url: crate::RelayUrl = std::env::var("E2E_RELAY").unwrap().parse().unwrap();
        assert_eq!(url.host_str(), Some("127.0.0.1"));
        Minimal
            .apply(builder)
            .clear_ip_transports()
            .relay_mode(crate::RelayMode::Custom(url.clone().into()))
            .ca_tls_config(iroh_relay::tls::CaTlsConfig::insecure_skip_verify())
            .address_lookup(OnlyRelay(url))
    }
}
