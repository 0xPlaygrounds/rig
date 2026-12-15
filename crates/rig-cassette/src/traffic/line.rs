//! One exchange as a scrubbed JSON line: the writer thread's work.

use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::time::Duration;

use rig_core::http_client::{Bytes, HeaderMap, MultipartForm, multipart::PartContent};
use serde_json::{Map, Value, json};

use super::{End, Exchange, Reply, RequestBody};
use crate::scrub::{OpaqueBody, PreparedBody, Purpose, ScrubbedEvent, Scrubber};

/// The version of the line format, the `v` of every line. A change that
/// renames, removes or retypes a field takes the next one.
pub const LINE_VERSION: u64 = 1;

/// The latest request bodies of each handler and URL a log wrote, newest
/// first, with their exchanges: the bases a next body can be written
/// against. Several agents on one model take turns, so each keeps its own
/// conversation's last body here, up to [`HEADS`].
#[derive(Default)]
pub(super) struct Bases(HashMap<String, VecDeque<(u64, Map<String, Value>)>>);

/// The most bases kept per handler and URL.
const HEADS: usize = 8;

/// `exchange` as one line, written by process `pid`, its request body
/// against `bases`.
pub(super) fn line(exchange: &Exchange, pid: u32, bases: &mut Bases) -> Value {
    let mut scrubber = Scrubber::new(Purpose::Traffic);
    let response_headers = exchange.response_headers.as_ref();
    let raw_response = exchange.response_bytes();
    let prepared = scrubber.prepare_exchange_with_headers(
        &exchange.uri,
        crate::scrub::header_pairs(&exchange.request_headers),
        match &exchange.request_body {
            RequestBody::Bytes(bytes) => crate::scrub::RequestBodyRef::Bytes(bytes),
            RequestBody::Multipart(form) => crate::scrub::RequestBodyRef::Multipart(form),
        },
        response_headers
            .into_iter()
            .flat_map(crate::scrub::header_pairs),
        raw_response.as_deref(),
    );
    let request_uninspected = prepared.request_withheld().is_some();
    let response_uninspected = prepared.response_withheld().is_some()
        || exchange
            .incomplete(|| raw_response.as_deref().unwrap_or_default())
            .is_some();
    drop(raw_response);
    let response_headers = response_headers.map(|original| {
        headers(original, |name, value| {
            prepared.scrub_response_header(&mut scrubber, name, value)
        })
    });
    if request_uninspected {
        bases.0.clear();
    }
    // Scrub the body before the URL and headers to keep placeholder order.
    let request_sized = request_uninspected
        || prepared
            .request_body
            .as_ref()
            .is_some_and(PreparedBody::is_binary);
    let request_body = prepared.request_body.and_then(|body| {
        if request_sized {
            return Some(body.summary().value());
        }
        body_value(&mut scrubber, body)
    });

    let mut line = Map::from_iter([
        ("v".into(), LINE_VERSION.into()),
        ("exchange".into(), exchange.number.into()),
        ("pid".into(), pid.into()),
        ("started_ms".into(), exchange.started_ms.into()),
    ]);
    if let Some(serving) = &exchange.serving {
        line.insert("effect".into(), json!(serving.effect.as_u64()));
        line.insert("handler".into(), json!(serving.handler.as_str()));
        if let Some(provider) = &serving.provider {
            line.insert("provider".into(), json!(provider.to_string()));
        }
    }

    let url = scrubber.scrub_url(&exchange.uri);
    let sent = headers(&exchange.request_headers, |name, value| {
        scrubber.scrub_header_value(name, value)
    });
    let mut request = Map::from_iter([
        ("method".into(), Value::String(exchange.method.clone())),
        ("url".into(), Value::String(url)),
        ("headers".into(), sent),
    ]);
    match (request_body, &exchange.request_body, &exchange.serving) {
        (Some(summary), _, _) if request_sized => {
            request.insert("body".into(), summary);
        }
        (_, RequestBody::Multipart(form), _) => {
            request.insert("parts".into(), parts(&mut scrubber, form));
        }
        (Some(Value::Object(full)), _, Some(serving)) => {
            let chain = format!("{}\n{}", serving.handler.as_str(), exchange.uri);
            let heads = bases.0.entry(chain).or_default();
            // The base it shares the most with, the newest of equals.
            let best = heads
                .iter()
                .enumerate()
                .filter_map(|(at, (after, base))| {
                    Delta::of(*after, base, &full).map(|delta| (at, delta))
                })
                .max_by_key(|(at, delta)| (delta.kept, Reverse(*at)));
            if let Some((at, delta)) = best {
                // Only an extension of the entire base replaces it.
                if delta.extends {
                    heads.remove(at);
                }
                delta.write_into(&mut request, &full);
            } else {
                request.insert("body".into(), Value::Object(full.clone()));
            }
            heads.push_front((exchange.number, full));
            heads.truncate(HEADS);
        }
        (Some(body), _, _) => {
            request.insert("body".into(), body);
        }
        _ => {}
    }
    line.insert("request".into(), Value::Object(request));

    if let Some(status) = exchange.status {
        let mut response = Map::new();
        response.insert("status".into(), json!(status.as_u16()));
        if let Some(headers) = response_headers {
            response.insert("headers".into(), headers);
        }
        if let Some(body) = prepared.response_body {
            let withheld = response_uninspected || body.is_binary();
            let (name, value) = match &exchange.reply {
                Reply::Stream(chunks) => ("events", events(&mut scrubber, chunks, body, !withheld)),
                Reply::Unary(_) if withheld => ("body", body.summary().value()),
                Reply::Unary(_) => {
                    let value = body_value(&mut scrubber, body)
                        .unwrap_or_else(|| Value::String(String::new()));
                    ("body", value)
                }
            };
            response.insert(name.into(), value);
        }
        line.insert("response".into(), Value::Object(response));
    }

    let (first, last) = match &exchange.reply {
        Reply::Stream(chunks) => (chunks.first().map(|c| c.0), chunks.last().map(|c| c.0)),
        Reply::Unary(_) if exchange.end == End::Complete => (None, exchange.ended_at),
        Reply::Unary(_) => (None, None),
    };
    let mut timings = Map::new();
    for (name, at) in [
        ("headers_ms", exchange.headers_at),
        ("first_byte_ms", first),
        ("last_byte_ms", last),
        ("end_ms", exchange.ended_at),
    ] {
        if let Some(at) = at {
            timings.insert(name.into(), json!(ms(at)));
        }
    }
    line.insert("timings".into(), Value::Object(timings));
    if let Some(error) = &exchange.error {
        let error = if request_uninspected {
            format!("[{} bytes]", error.len())
        } else {
            scrubber.scrub_text(error)
        };
        line.insert("error".into(), Value::String(error));
    }
    let end = match exchange.end {
        End::Complete => "complete",
        End::Error => "error",
        End::Stopped => "stopped",
    };
    line.insert("end".into(), json!(end));
    Value::Object(line)
}

/// `full` written against `base`, the body of exchange `after`: `after`;
/// `keep`, each field equal to the base's as `true` and each array that
/// starts with the base's first `n` items as `n`; and `body`, every other
/// field and those arrays' tails. A reader rebuilds `full` from the base's
/// fields in their order, those in `keep` or `body`, then `body`'s new ones.
struct Delta {
    after: u64,
    fields: Vec<Field>,
    kept: usize,
    extends: bool,
}

enum Field {
    Whole,
    Prefix(usize),
    New,
}

impl Delta {
    /// Score a base without copying the tails of every candidate.
    fn of(after: u64, base: &Map<String, Value>, full: &Map<String, Value>) -> Option<Self> {
        let rebuilt_keys = base
            .keys()
            .filter(|key| full.contains_key(*key))
            .chain(full.keys().filter(|key| !base.contains_key(*key)));
        if !rebuilt_keys.eq(full.keys()) {
            return None;
        }
        let mut fields = Vec::with_capacity(full.len());
        let mut kept = 0;
        let mut extended = 0;
        for (key, value) in full {
            fields.push(match (base.get(key), value) {
                (Some(was), _) if same_json(was, value) => {
                    kept += 1;
                    extended += 1;
                    Field::Whole
                }
                (Some(Value::Array(was)), Value::Array(items)) => {
                    let n = was
                        .iter()
                        .zip(items)
                        .take_while(|(a, b)| same_json(a, b))
                        .count();
                    kept += n;
                    extended += usize::from(n > 0 && n == was.len());
                    if n > 0 { Field::Prefix(n) } else { Field::New }
                }
                _ => Field::New,
            });
        }
        (kept > 0).then_some(Self {
            after,
            fields,
            kept,
            extends: extended == base.len(),
        })
    }

    fn write_into(self, dst: &mut Map<String, Value>, full: &Map<String, Value>) {
        let mut keep = Map::new();
        let mut body = Map::new();
        for ((key, value), field) in full.iter().zip(self.fields) {
            match (field, value) {
                (Field::Whole, _) => {
                    keep.insert(key.clone(), Value::Bool(true));
                }
                (Field::Prefix(n), Value::Array(items)) => {
                    keep.insert(key.clone(), json!(n));
                    body.insert(
                        key.clone(),
                        Value::Array(items.iter().skip(n).cloned().collect()),
                    );
                }
                _ => {
                    body.insert(key.clone(), value.clone());
                }
            }
        }
        dst.insert("after".into(), json!(self.after));
        dst.insert("keep".into(), Value::Object(keep));
        dst.insert("body".into(), Value::Object(body));
    }
}

/// Exact serialized equality: `Map::eq` ignores key order even with `preserve_order`.
fn same_json(left: &Value, right: &Value) -> bool {
    left == right && serde_json::to_string(left).ok() == serde_json::to_string(right).ok()
}

fn ms(at: Duration) -> u64 {
    u64::try_from(at.as_millis()).unwrap_or(u64::MAX)
}

/// Headers as an object of lowercase names; a repeated header's values as
/// an array. A credential header's value is [`REDACTED`].
fn headers(headers: &HeaderMap, mut render: impl FnMut(&str, &str) -> String) -> Value {
    let mut out = Map::new();
    for name in headers.keys() {
        let mut values = headers.get_all(name).into_iter().map(|value| {
            match std::str::from_utf8(value.as_bytes()) {
                Ok(value) => Value::String(render(name.as_str(), value)),
                Err(_) => OpaqueBody::new(value.len(), None).value(),
            }
        });
        let value = match (values.next(), values.next()) {
            (Some(value), None) => value,
            (first, second) => {
                Value::Array(first.into_iter().chain(second).chain(values).collect())
            }
        };
        out.insert(name.as_str().to_owned(), value);
    }
    Value::Object(out)
}

/// An empty body has no bytes. A JSON empty string still has its quotes.
fn body_value(scrubber: &mut Scrubber, body: PreparedBody) -> Option<Value> {
    let metadata = body.summary().clone();
    let bytes = scrubber.scrub_prepared(body);
    (!bytes.is_empty()).then(|| match std::str::from_utf8(&bytes) {
        Ok(text) => text_value(text),
        Err(_) => metadata.value(),
    })
}

fn text_value(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()))
}

fn parts(scrubber: &mut Scrubber, form: &MultipartForm) -> Value {
    form.parts()
        .iter()
        .map(|part| {
            let mut out = Map::new();
            let metadata = scrubber.scrub_part_metadata(&crate::scrub::part_metadata(part));
            for (name, value) in metadata {
                let name = if name == "content-type" {
                    "content_type".to_owned()
                } else {
                    name
                };
                out.insert(name, Value::String(value));
            }
            let value = match part.content() {
                PartContent::Text(text) => {
                    text_value(&scrubber.scrub_part_value(part.name(), text))
                }
                PartContent::Binary(bytes) => OpaqueBody::new(bytes.len(), None).value(),
            };
            out.insert("value".into(), value);
            Value::Object(out)
        })
        .collect()
}

/// Scrub complete events and retain the time of each event's last chunk.
fn events(
    scrubber: &mut Scrubber,
    chunks: &[(Duration, Bytes)],
    body: PreparedBody,
    inspected: bool,
) -> Value {
    // Both the framer and the scrubber emit events in byte order.
    let ends = chunks.iter().scan(0, |end, (at, chunk)| {
        *end += chunk.len();
        Some((*end, *at))
    });
    let events = if inspected {
        scrubber.scrub_stream(body, ends.clone().map(|(end, _)| end))
    } else {
        vec![ScrubbedEvent {
            end: body.summary().bytes,
            event: None,
            id: None,
            data: body.summary().value(),
        }]
    };
    let mut ends = ends.peekable();
    events
        .into_iter()
        .map(|event| {
            while ends.next_if(|(end, _)| *end < event.end).is_some() {}
            let at = ends
                .peek()
                .map(|(_, at)| *at)
                .or_else(|| chunks.last().map(|c| c.0))
                .unwrap_or_default();
            let mut value = Map::new();
            value.insert("ms".into(), ms(at).into());
            if let Some(name) = event.event {
                value.insert("event".into(), Value::String(name));
            }
            if let Some(id) = event.id {
                value.insert("id".into(), Value::String(id));
            }
            value.insert("data".into(), event.data);
            Value::Object(value)
        })
        .collect()
}

#[cfg(test)]
mod tests;
