use std::{convert::Infallible, error::Error};

use quick_xml::Reader;
use quick_xml::escape::{resolve_xml_entity, unescape_with};
use quick_xml::events::Event;

use crate::wasm_compat::{WasmCompatSend, WasmCompatSync};

pub trait TextProcessor {
    type Error: Error + WasmCompatSend + WasmCompatSync + 'static;

    fn process(text: &str) -> Result<String, Self::Error>;
}

pub struct RawTextProcessor;

impl TextProcessor for RawTextProcessor {
    type Error = Infallible;

    fn process(text: &str) -> Result<String, Self::Error> {
        Ok(text.to_string())
    }
}

/// Strip markup while resolving predefined XML entities and numeric character references.
/// Unknown references are errors; DTD entity declarations are not expanded.
pub struct StripXmlProcessor;

impl TextProcessor for StripXmlProcessor {
    type Error = quick_xml::Error;

    fn process(xml: &str) -> Result<String, Self::Error> {
        let mut reader = Reader::from_str(xml.trim());

        let mut result = String::with_capacity(xml.len() / 2);
        let mut last_was_text = false;
        let mut text = String::new();

        loop {
            let event = reader.read_event()?;
            match &event {
                Event::Text(e) => {
                    text.push_str(&e.decode()?);
                    continue;
                }
                Event::GeneralRef(e) => {
                    let reference = format!("&{};", e.decode()?);
                    text.push_str(
                        &unescape_with(&reference, resolve_xml_entity)
                            .map_err(quick_xml::Error::from)?,
                    );
                    continue;
                }
                _ => {}
            }

            // References split a single text node into events, so defer whitespace
            // filtering until the whole node is available, including spaces around refs.
            if !text.trim().is_empty() {
                if last_was_text {
                    result.push(' ');
                }
                result.push_str(&text);
                last_was_text = true;
            }
            text.clear();

            // CDATA stays literal; markup resets text adjacency.
            match event {
                Event::CData(e) => {
                    let text = e.decode()?;
                    if !text.trim().is_empty() {
                        if last_was_text {
                            result.push(' ');
                        }
                        result.push_str(&text);
                        last_was_text = true;
                    }
                }
                Event::Eof => break,
                _ => {
                    last_was_text = false;
                }
            }
        }

        Ok(result)
    }
}
