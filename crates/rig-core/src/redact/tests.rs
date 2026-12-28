//! What the rules find: each kind by its shape, where a token starts, and
//! nothing that only looks like the start of a key.

use serde_json::json;

use super::*;

/// One key of every kind, each found whole, and redacted once.
#[test]
fn every_kind_is_found_by_its_shape_and_redacted() {
    let keys = [
        (
            "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890",
            Kind::OpenAiApiKey,
        ),
        ("sk-svcacct-abcdefghijklmnop1234", Kind::OpenAiApiKey),
        ("ek_68af296e8e408191a1120ab6383263c2", Kind::OpenAiApiKey),
        (
            "sk-abcdefghijklmnopqrstuvwxyz1234567890",
            Kind::OpenAiApiKey,
        ),
        (
            "sk-ant-api03-abcdefghijklmnopqrstuvwxyz1234567890",
            Kind::AnthropicApiKey,
        ),
        ("AIzaSyExampleSecretToken1234567890", Kind::GoogleApiKey),
        ("AKIA1234567890ABCDEF", Kind::AwsAccessKey),
        ("ASIA0123456789ABCDEF", Kind::AwsAccessKey),
        (
            "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
            Kind::GitHubToken,
        ),
        (
            "github_pat_11ABCDEFG0123456789_abcdefghij",
            Kind::GitHubToken,
        ),
        ("glpat-abcdefghij0123456789", Kind::GitLabToken),
        ("xoxb-1234567890-abcdefghij", Kind::SlackToken),
        ("sk_live_abcdefghij0123456789", Kind::StripeKey),
        (
            "hf_abcdefghijklmnopqrstuvwxyz0123456789",
            Kind::HuggingFaceToken,
        ),
        (
            "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJlLWJ5dGVz",
            Kind::JsonWebToken,
        ),
        (
            "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxMjM0In0.",
            Kind::JsonWebToken,
        ),
        (
            "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXk=\n-----END OPENSSH PRIVATE KEY-----",
            Kind::PrivateKey,
        ),
    ];
    for (key, kind) in keys {
        let line = format!("before \"{key}\", after");
        let found: Vec<SecretMatch> = find(&line).collect();
        let start = "before \"".len();
        assert_eq!(
            found,
            [SecretMatch {
                kind,
                range: start..start + key.len()
            }],
            "{key}"
        );
        let redacted = text(&line);
        assert_eq!(redacted, format!("before \"{REDACTED}\", after"));
        assert!(!has_secret(&redacted));
    }
}

/// Key prefixes inside a word or a base64 blob, and prefixes with a short
/// or letterless tail, are not keys; text without one is not copied.
#[test]
fn only_a_whole_token_of_a_key_shape_is_a_key() {
    let harmless = [
        "the sk-etch marker is harmless",
        "ek_short and week_68af296e8e408191a1120ab6383263c2 are no token",
        "sk-12345678901234567890123456789012345",
        "rig-file-id-page-two-verifier-8c27 file_011Cb1W1wnAxQP1a6AuVcPx5",
        "ErUBCkYIBRgCIkAIzaSyExampleSecretToken1234567890ABCDEFGHIJAKIA0123456789ABCDEFsk-proj-notakeyhereatall0123456789abcdef",
        "Eq/AIzaSyExampleSecretToken1234567890ABCDEFGHIJ+AKIA0123456789ABCDEF==",
        "AKIA0123456789ABCDEFG is one letter too long",
        "-----BEGIN PUBLIC KEY-----\nMFkw\n-----END PUBLIC KEY-----",
        "eyJhbGciOiJSUzI1NiJ9 alone, or eyJhbGciOiJSUzI1NiJ9.eyJz.c2ln with a short payload",
        "theyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2ln inside a word",
    ];
    for line in harmless {
        assert!(matches!(text(line), Cow::Borrowed(_)), "{line}");
    }
}

/// Every string of a JSON value is redacted, keys and other values are
/// kept, a private key cut off mid-block is redacted to the end, and only
/// a value that held a secret says it changed.
#[test]
fn json_redacts_every_string_and_a_cut_off_key_to_the_end() {
    let mut value = json!({
        "sk-abcdefghijklmnopqrstuvwxyz1234567890": 1,
        "headers": ["Bearer ghp_abcdefghijklmnopqrstuvwxyz0123456789", "plain"],
        "chunk": "key: -----BEGIN RSA PRIVATE KEY-----\nMIIEow",
        "count": 7,
    });
    assert!(json(&mut value));
    assert!(!json(&mut json!({ "a": ["b"] })));
    // A provider's raw arguments, JSON in a string: the escape before the
    // key does not hide it.
    let raw = r#"{"content":"\nghp_abcdefghijklmnopqrstuvwxyz0123456789"}"#;
    let mut native = json!({ "arguments": raw });
    assert!(json(&mut native));
    assert_eq!(
        native,
        json!({ "arguments": r#"{"content":"\n[REDACTED]"}"# })
    );
    // With space before it, and a secret named in it, as text finds it.
    let mut spaced = json!(format!(" {raw}"));
    assert!(json(&mut spaced));
    assert_eq!(spaced, json!(r#"{"content":"\n[REDACTED]"}"#));
    let mut named = json!(r#"{"PASSWORD":"hunter2hunter2"}"#);
    assert!(json(&mut named));
    assert!(!named.to_string().contains("hunter2"), "{named}");
    assert_eq!(
        value,
        json!({
            "sk-abcdefghijklmnopqrstuvwxyz1234567890": 1,
            "headers": [format!("Bearer {REDACTED}"), "plain"],
            "chunk": format!("key: {REDACTED}"),
            "count": 7,
        })
    );
}

/// A value assigned to a secret-named variable is redacted with the name
/// kept; a count, a reference, a short value and a name that only holds a
/// secret word are not secrets, and a known key keeps its own kind.
#[test]
fn a_value_assigned_to_a_secret_name_is_redacted_and_counts_are_not() {
    // A sentence's full stop after the value is not part of it.
    assert_eq!(
        text("The password is DB_PASSWORD=hunter2hunter2. Write it."),
        "The password is DB_PASSWORD=[REDACTED]. Write it."
    );
    // Unless the value is too short without it.
    assert_eq!(text("DB_PASSWORD=abcdefg!"), "DB_PASSWORD=[REDACTED]");
    // Not when it is no value without it.
    assert_eq!(text("DB_PASSWORD=20241031."), "DB_PASSWORD=20241031.");
    let line = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY region=us-east-1";
    assert_eq!(
        text(line),
        "AWS_SECRET_ACCESS_KEY=[REDACTED] region=us-east-1"
    );
    assert_eq!(
        text(r#"{"DB_PASSWORD": "correct horse battery", "GITHUB_TOKEN": 'abcdefgh'}"#),
        r#"{"DB_PASSWORD": "[REDACTED]", "GITHUB_TOKEN": '[REDACTED]'}"#
    );
    assert_eq!(
        text("?API_KEY=abcdefghij&page=2"),
        "?API_KEY=[REDACTED]&page=2"
    );
    for kept in [
        "MAX_TOKENS=4096",
        "TOKEN_COUNT=12345678",
        "MAX_TOKENS_PER_CALL=unlimited",
        "TOKEN_BUDGET=generous-enough",
        "GH_TOKEN=$GITHUB_TOKEN",
        "API_KEY=short",
        "my_token=abcdefghijk",
        "API_KEY=[REDACTED]",
        "API_KEY=‹SECRET_1›",
    ] {
        assert_eq!(text(kept), kept);
    }
    let shaped: Vec<Kind> = find("GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789")
        .map(|secret| secret.kind)
        .collect();
    assert_eq!(shaped, [Kind::GitHubToken]);
}

/// A text redacted in pieces, cut anywhere, joins to the text redacted
/// whole: no secret the whole holds is shown, however it streams.
#[test]
fn a_streamed_text_redacts_as_the_whole_text_wherever_it_is_cut() {
    let texts = [
        "Set OPENAI_API_KEY=sk-proj-abcdefghijklmnop1234 first, then run it.",
        "export GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789\nnext",
        "PASSWORD: hunter2hunter2 and DB_PASSWORD = \"two words here\" end",
        "id AKIA0123456789ABCDEF and eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2ln done",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\nabcd\n-----END RSA PRIVATE KEY-----\nafter",
        "-----BEGIN PRIVATE KEY-----\nMIIEowIBAAKCAQEA never ends",
        "Prose with é and 日本語の文 words, no key, MAX_TOKENS=4096 and TOKEN_COUNT: 12345678.",
        "https://example.com/a+b/sk-proj-abcdefghijklmnop1234,(ghp_abcdefghijklmnopqrstuvwxyz0123456789)",
        "\"API_KEY\": \"abcdefgh12345678\", \"name\": \"x\"\n\tSECRET=$HOME",
        "Export it (GITHUB_TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789).",
        "PASSWORD=\"sk-proj-abcdefghijklmnop1234 trailing\" then",
        "AKIA0123456789ABCDEFghp_abcdefghijklmnopqrstuvwxyz0123456789 and AKIA0123456789ABCDEFsk-proj-abcdefghijklmnop1234",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----TOKEN=abcdefgh12345678",
        "TOKEN=\"key: -----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----\" after",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY----- API_KEY=abcdefgh12345678",
    ];
    for input in texts {
        let whole = text(input).into_owned();
        // Redacting it again changes nothing, as a front that redacts what
        // it writes does.
        assert_eq!(text(&whole), whole);
        let cuts: Vec<usize> = (0..=input.len())
            .filter(|&at| input.is_char_boundary(at))
            .collect();
        // Every cut into two pieces, and the text one character at a time.
        let splits = cuts.iter().map(|&at| vec![&input[..at], &input[at..]]);
        let chars = cuts
            .windows(2)
            .map(|pair| &input[pair[0]..pair[1]])
            .collect::<Vec<_>>();
        for pieces in splits.chain(std::iter::once(chars)) {
            let mut streamed = Streamed::default();
            let mut shown: String = pieces
                .iter()
                .map(|piece| text(&streamed.push(piece)).into_owned())
                .collect();
            shown += &text(&streamed.finish());
            assert_eq!(shown, whole, "{pieces:?}");
        }
    }
}

/// Past `HELD_MOST`, a run of key characters with no end, such as a base64
/// blob, streams instead of being held whole, and a key still forming at
/// the end of a long line that names a secret is still held.
#[test]
fn a_streamed_text_past_its_bound_streams_and_still_holds_a_forming_key() {
    let mut streamed = Streamed::default();
    let piece = "a".repeat(100);
    let shown = (0..400).map(|_| streamed.push(&piece).len()).sum::<usize>();
    assert!(400 * 100 - shown <= HELD_MOST + 100, "{shown}");
    let rest = streamed.finish();
    assert_eq!(shown + rest.len(), 400 * 100);
    // A piece that carries what is held past the bound while a key block is
    // open, on its own line or after the prose, or ended, still holds it.
    let words = "word ".repeat(3300);
    let body = "EowIBAAKCAQEA\nabcd\n-----END RSA PRIVATE KEY-----\nafter";
    let open = [
        format!("{words}\n-----BEGIN RSA PRIVATE KEY-----\nMII"),
        format!("{words}-----BEGIN RSA PRIVATE KEY-----\nMII"),
    ];
    let ended =
        format!("{words}\n-----BEGIN RSA PRIVATE KEY-----\nMII\n-----END RSA PRIVATE KEY-----");
    // And a whole key before them on the line, which the bound would cut.
    let key = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let after_key = format!(
        "{key} {}-----BEGIN RSA PRIVATE KEY-----\nMII",
        "word ".repeat(3266)
    );
    let cases = open
        .iter()
        .chain([&after_key])
        .map(|first| vec![first.as_str(), body]);
    for pieces in cases.chain([vec![ended.as_str()]]) {
        let mut streamed = Streamed::default();
        let mut shown: String = pieces
            .iter()
            .map(|piece| text(&streamed.push(piece)).into_owned())
            .collect();
        shown += &text(&streamed.finish());
        assert_eq!(shown, text(&pieces.concat()));
    }
    // A key, or an assigned value with its name and quotes, on a held line
    // the bound lets go of a few bytes at a time.
    for line in [
        format!("TOKEN note: {key} {}", "word ".repeat(3300)),
        format!("GITHUB_TOKEN=abcdefgh12345678 {}", "word ".repeat(3300)),
        format!("TOKEN=\"abcdefgh12345678\" {}", "word ".repeat(3300)),
    ] {
        let pieces: Vec<&str> = line
            .as_bytes()
            .chunks(5)
            .filter_map(|piece| std::str::from_utf8(piece).ok())
            .collect();
        let mut streamed = Streamed::default();
        let mut shown: String = pieces
            .iter()
            .map(|piece| text(&streamed.push(piece)).into_owned())
            .collect();
        shown += &text(&streamed.finish());
        assert_eq!(shown, text(&line));
    }
    for line in [
        format!("TOKEN {}gh", "word ".repeat(3275)),
        format!("one {}API_KEY=abcd", "word ".repeat(3275)),
    ] {
        let pieces = [line.as_str(), "p_", "efghijklmnopqrstuvwxyz0123456789 end"];
        let mut streamed = Streamed::default();
        let mut shown: String = pieces
            .iter()
            .map(|piece| text(&streamed.push(piece)).into_owned())
            .collect();
        shown += &text(&streamed.finish());
        assert_eq!(shown, text(&pieces.concat()), "{}", &line[..8]);
    }
}

/// A secret right after another, with no space between, is found too: what
/// follows a secret starts a token, as it does once the first is redacted.
#[test]
fn a_secret_right_after_another_is_found_too() {
    let glued = "AKIA0123456789ABCDEFghp_abcdefghijklmnopqrstuvwxyz0123456789";
    assert_eq!(text(glued), "[REDACTED][REDACTED]");
    let after_a_block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\n-----END RSA PRIVATE KEY-----TOKEN=abcdefgh12345678";
    assert_eq!(text(after_a_block), "[REDACTED]TOKEN=[REDACTED]");
}

/// A JSON object's secret-named key redacts its string value, as the same
/// object written as text does; a known key under such a name keeps its kind.
#[test]
fn json_redacts_the_value_of_a_secret_named_key() {
    let mut value = json!({ "API_KEY": "mysecretvalue123", "count": "12345678", "name": "plain" });
    assert!(json(&mut value));
    assert_eq!(
        value,
        json!({ "API_KEY": REDACTED, "count": "12345678", "name": "plain" })
    );
    let mut raw = json!({ "arguments": r#"{"env":{"DB_PASSWORD":"hunter2 hunter2"}}"# });
    assert!(json(&mut raw));
    assert_eq!(
        raw,
        json!({ "arguments": r#"{"env":{"DB_PASSWORD":"[REDACTED]"}}"# })
    );
    assert!(!json(
        &mut json!({ "TOKEN": "1234567890", "PASSWORD": "$HOME/pw" })
    ));
}

/// A private key cut off inside a string that holds JSON is redacted within
/// that JSON, which stays JSON.
#[test]
fn json_keeps_embedded_json_whole_around_a_cut_off_private_key() {
    let mut value = json!(r#"{"key":"-----BEGIN PRIVATE KEY-----\nMIIEow","n":1}"#);
    assert!(json(&mut value));
    assert_eq!(value, json!(r#"{"key":"[REDACTED]","n":1}"#));
}

/// The cheap test before the full one passes every shape and name the
/// tables list, so an entry added to either is not skipped.
#[test]
fn the_cheap_test_passes_every_listed_shape_and_name() {
    let shapes = TOKENS.iter().map(|(prefix, ..)| *prefix);
    for start in shapes.chain(["AKIA", "ASIA", "eyJ", "-----BEGIN"]) {
        assert!(may_be_secret(start.as_bytes()), "{start}");
    }
    for name in SECRET_NAMES {
        assert!(may_be_secret(name.as_bytes()), "{name}");
        assert!(may_be_secret(format!("MY_{name}").as_bytes()), "{name}");
    }
}

/// A private key cut off inside a key of JSON a string holds is redacted
/// within that key, so the JSON stays JSON and the rest of it is kept.
#[test]
fn json_keeps_embedded_json_whole_around_a_cut_off_private_key_in_a_key() {
    let mut value = json!(r#"{"-----BEGIN PRIVATE KEY-----":"x","n":1}"#);
    assert!(json(&mut value));
    let text = value.as_str().expect("still a string");
    assert!(!text.contains("-----BEGIN"), "{text}");
    let inner: Value = serde_json::from_str(text).expect("still JSON");
    assert_eq!(inner, json!({"[REDACTED]": "x", "n": 1}));
    // A key of the value itself, not of JSON in a string, is left as it is.
    let mut keyed = json!({"-----BEGIN PRIVATE KEY-----": "x"});
    assert!(!json(&mut keyed));
}

/// A key of JSON a string holds that is given twice reads as its last
/// value only; if an earlier shadowed entry holds a secret (including an
/// unterminated PEM block), the secret is removed and the JSON stays valid.
#[test]
fn json_redacts_a_secret_a_duplicate_key_of_embedded_json_shadows() {
    let cases = [
        (
            r#"{"x":"sk-proj-abcdefghijklmnopqrstuvwxyz1234567890","x":"plain"}"#,
            json!({"x": "plain"}),
        ),
        (
            r#"{"x":"-----BEGIN PRIVATE KEY-----","x":"plain"}"#,
            json!({"x": "plain"}),
        ),
        (
            r#"{"x":"-----BEGIN PRIVATE KEY-----\nMIIEow","x":"plain","n":1}"#,
            json!({"x": "plain", "n": 1}),
        ),
    ];
    for (raw, expected) in cases {
        let mut value = json!(raw);
        assert!(json(&mut value), "{raw}");
        let text = value.as_str().expect("still a string");
        assert!(!text.contains("sk-proj-"), "{text}");
        assert!(!text.contains("BEGIN PRIVATE KEY"), "{text}");
        let inner: Value = serde_json::from_str(text).expect("still JSON");
        assert_eq!(inner, expected, "{text}");
    }
}

/// A redacted key of JSON a string holds takes a name no other key has, so
/// a key already named as the redaction keeps its name and value, and no
/// member is lost.
#[test]
fn json_keeps_every_member_when_a_redacted_key_collides() {
    let cases = [
        (
            r#"{"-----BEGIN PRIVATE KEY-----":"x","[REDACTED]":"keep"}"#,
            json!("keep"),
            json!("x"),
        ),
        (
            r#"{"[REDACTED]":1,"sk-proj-abcdefghijklmnopqrstuvwxyz1234567890":2}"#,
            json!(1),
            json!(2),
        ),
    ];
    for (raw, kept, other) in cases {
        let mut value = json!(raw);
        assert!(json(&mut value), "{raw}");
        let text = value.as_str().expect("still a string");
        assert!(!text.contains("BEGIN PRIVATE KEY"), "{text}");
        assert!(!text.contains("sk-proj-"), "{text}");
        let inner: Value = serde_json::from_str(text).expect("still JSON");
        let fields = inner.as_object().expect("still an object");
        assert_eq!(fields.len(), 2, "{text}");
        assert_eq!(fields.get(REDACTED), Some(&kept), "{text}");
        assert!(
            fields
                .iter()
                .any(|(key, field)| key != REDACTED && *field == other),
            "{text}"
        );
    }
}

/// A [`Redactor`] that numbers each secret, finds one more by its value,
/// and keeps the field named `kept`.
struct Numbered(Vec<String>);

impl Redactor for Numbered {
    fn replace(&mut self, secret: &str) -> String {
        self.0.push(secret.to_owned());
        format!("<{}>", self.0.len())
    }

    fn text<'a>(&mut self, input: &'a str) -> Cow<'a, str> {
        let shaped = text_with(input, |secret| self.replace(secret));
        match shaped.contains("swordfish") {
            true => Cow::Owned(shaped.replace("swordfish", "<known>")),
            false => shaped,
        }
    }

    fn keeps(&self, _: &Map<String, Value>, key: &str) -> bool {
        key == "kept"
    }
}

/// [`json_with`] gives each secret, and each value under a secret-named key,
/// to its redactor, redacts each string by the redactor's text, JSON a
/// string holds included and its keys, and leaves a kept field whole.
#[test]
fn json_with_redacts_as_its_redactor_says() {
    let token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
    let mut value = json!({
        "DB_PASSWORD": "correct-horse-battery",
        "kept": token,
        "said": "the swordfish",
        "args": format!(r#"{{"{token}":"swordfish","n":1}}"#),
    });
    let mut redactor = Numbered(Vec::new());
    assert!(json_with(&mut value, &mut redactor));
    assert_eq!(redactor.0, ["correct-horse-battery", token]);
    assert_eq!(
        value,
        json!({
            "DB_PASSWORD": "<1>",
            "kept": token,
            "said": "the <known>",
            "args": r#"{"<2>":"<known>","n":1}"#,
        })
    );
    assert!(!json_with(&mut json!({ "kept": token }), &mut redactor));
}

/// A [`Redactor`] that knows one secret by its value, as a host that
/// learned it does, keeps the field named `kept`, and keeps a `data:` URL's
/// base64.
struct Knowing(&'static str);

impl Redactor for Knowing {
    fn replace(&mut self, _: &str) -> String {
        REDACTED.to_owned()
    }

    fn text<'a>(&mut self, input: &'a str) -> Cow<'a, str> {
        let shaped = text_with(input, |secret| self.replace(secret));
        match shaped.contains(self.0) {
            true => Cow::Owned(shaped.replace(self.0, "<known>")),
            false => shaped,
        }
    }

    fn keeps(&self, _: &Map<String, Value>, key: &str) -> bool {
        key == "kept"
    }

    fn kept(&self, text: &str) -> Option<Range<usize>> {
        let header = text.strip_prefix("data:")?.find(";base64,")?;
        Some("data:".len() + header + ";base64,".len()..text.len())
    }
}

/// A secret the redactor knows by its value is redacted in JSON a string
/// holds where the JSON's syntax splits it, as a number, across values, or
/// beside a string that was redacted.
#[test]
fn a_known_secret_bare_in_json_text_is_redacted() {
    let cases = [
        (
            "1234.5678",
            r#"{"total":1234.5678}"#,
            r#"{"total":<known>}"#,
        ),
        ("null,true", "[null,true]", "[<known>]"),
        (
            "1234.5678",
            r#"{"TOKEN":"abcdefghijk","n":1234.5678}"#,
            r#"{"TOKEN":"[REDACTED]","n":<known>}"#,
        ),
    ];
    for (known, raw, redacted) in cases {
        let mut value = json!({ "args": raw });
        assert!(json_with(&mut value, &mut Knowing(known)), "{raw}");
        assert_eq!(value, json!({ "args": redacted }), "{raw}");
    }
}

/// What a redactor keeps is never searched, in JSON a string holds too,
/// though a key's shape matches it: a kept field, and a `data:` URL's
/// base64, whose header is redacted.
#[test]
fn json_with_never_searches_what_its_redactor_keeps() {
    let body = "AKIA0123456789ABCDEF";
    let url = format!("data:text/plain;name=GITHUB_TOKEN=abcdefghijk;base64,{body}");
    let shown = format!("data:text/plain;name=GITHUB_TOKEN={REDACTED};base64,{body}");
    let alone = format!(r#"{{"kept":"{body}","said":"plain"}}"#);
    let mut value = json!({ "args": alone, "url": url });
    let mut embedded =
        json!({ "args": json!({ "kept": body, "said": "swordfish", "url": url }).to_string() });
    assert!(json_with(&mut value, &mut Knowing("swordfish")));
    assert_eq!(value, json!({ "args": alone, "url": shown }));
    assert!(json_with(&mut embedded, &mut Knowing("swordfish")));
    let inner = embedded
        .get("args")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let inner: Value = serde_json::from_str(inner).unwrap_or_default();
    assert_eq!(
        inner,
        json!({ "kept": body, "said": "<known>", "url": shown })
    );
}

/// A [`Redactor`] that knows one secret by its value, keeps a `data:` URL's
/// base64, and notes every text it searches.
struct Watching {
    known: &'static str,
    seen: Vec<String>,
}

impl Redactor for Watching {
    fn replace(&mut self, _: &str) -> String {
        REDACTED.to_owned()
    }

    fn text<'a>(&mut self, input: &'a str) -> Cow<'a, str> {
        self.seen.push(input.to_owned());
        match input.contains(self.known) {
            true => Cow::Owned(input.replace(self.known, "<known>")),
            false => text_with(input, |_| REDACTED.to_owned()),
        }
    }

    fn keeps(&self, object: &Map<String, Value>, key: &str) -> bool {
        key == "value" && object.get("type").and_then(Value::as_str) == Some("base64")
    }

    fn kept(&self, text: &str) -> Option<Range<usize>> {
        Knowing("").kept(text)
    }
}

/// A `data:` URL's base64 is never searched, however its JSON is written,
/// however deep JSON in a string holds it, and under a key named as a
/// secret, and where it is written in more than one form, as `/` and `\/`;
/// only the base64 is kept, so a known secret across JSON's syntax and the
/// URL's header is found. Where the raw JSON is not what is written, the
/// written form goes.
#[test]
fn json_with_searches_only_around_the_kept_base64() {
    let body = "AKIA0123456789ABCDEF";
    let url = format!("data:text/plain;base64,{body}");
    let spaced = format!(r#"{{ "url" : "{url}" }}"#);
    let deep = json!({
        "inner": json!({ "url": url, "said": "swordfish" }).to_string(),
        "said": "swordfish",
    })
    .to_string();
    let named = json!({ "API_KEY": url, "said": "swordfish" }).to_string();
    let slashed = format!(r#"{{"a":"{url}/x","b":"{}\/x"}}"#, url.replace('/', r"\/"));
    let mut value = json!({
        "spaced": spaced,
        "deep": deep,
        "named": named,
        "slashed": slashed,
    });
    let mut watching = Watching {
        known: "swordfish",
        seen: Vec::new(),
    };
    assert!(json_with(&mut value, &mut watching));
    assert!(
        watching.seen.iter().all(|seen| !seen.contains(body)),
        "{:?}",
        watching.seen
    );
    let read = |text: Option<&Value>| -> Value {
        serde_json::from_str(text.and_then(Value::as_str).unwrap_or_default()).unwrap_or_default()
    };
    assert_eq!(
        value.get("spaced"),
        Some(&json!(json!({ "url": url }).to_string()))
    );
    let slashed = format!("{url}/x");
    assert_eq!(
        read(value.get("slashed")),
        json!({ "a": slashed, "b": slashed })
    );
    let deep = read(value.get("deep"));
    assert_eq!(deep.get("said"), Some(&json!("<known>")));
    assert_eq!(
        read(deep.get("inner")),
        json!({ "url": url, "said": "<known>" })
    );
    assert_eq!(
        read(value.get("named")),
        json!({ "API_KEY": url, "said": "<known>" })
    );

    let mut across = json!({ "args": json!({ "url": url }).to_string() });
    let mut watching = Watching {
        known: r#"url":"data:text"#,
        seen: Vec::new(),
    };
    assert!(json_with(&mut across, &mut watching));
    let args = across
        .get("args")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        !args.contains(r#"url":"data:text"#) && args.contains(body),
        "{args}"
    );
}

/// What the redactor keeps stays kept in the JSON text around it when what
/// told it so is redacted: a field whose sibling `type` changed, and a
/// `data:` URL's base64 whose header changed.
#[test]
fn what_is_kept_stays_kept_when_what_told_it_is_redacted() {
    let body = "AKIA0123456789ABCDEF";
    let media = json!({ "type": "base64", "value": body }).to_string();
    let url = json!({ "url": format!("data:text/base64;base64,{body}") }).to_string();
    let mut value = json!({ "media": media, "url": url });
    let mut watching = Watching {
        known: "base64",
        seen: Vec::new(),
    };
    assert!(json_with(&mut value, &mut watching));
    assert!(
        watching.seen.iter().all(|seen| !seen.contains(body)),
        "{:?}",
        watching.seen
    );
    let read = |text: Option<&Value>| -> Value {
        serde_json::from_str(text.and_then(Value::as_str).unwrap_or_default()).unwrap_or_default()
    };
    assert_eq!(
        read(value.get("media")),
        json!({ "type": "<known>", "value": body })
    );
    assert_eq!(
        read(value.get("url")),
        json!({ "url": format!("data:text/<known>;<known>,{body}") })
    );
}

/// What the redactor keeps is kept where it is, not wherever an equal value
/// is: a plain field beside a kept one of the same value is searched in the
/// JSON text around it. A kept field whose key is redacted stays kept.
#[test]
fn what_is_kept_is_kept_where_it_is_and_under_a_new_key() {
    let known = r#":"YWJjZGVm"}"#;
    let media = json!({ "type": "base64", "value": "YWJjZGVm", "DB_PASSWORD": "correct-horse" });
    let mut value = json!({ "args": json!([media, { "value": "YWJjZGVm" }]).to_string() });
    let mut watching = Watching {
        known,
        seen: Vec::new(),
    };
    assert!(json_with(&mut value, &mut watching));
    let args = value
        .get("args")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        args.matches("YWJjZGVm").count() == 1 && args.contains("<known>"),
        "{args}"
    );

    let body = "AKIA0123456789ABCDEF";
    let mut value = json!({ "args": json!({ "kept": body }).to_string() });
    assert!(json_with(&mut value, &mut Knowing("kept")));
    assert_eq!(
        value,
        json!({ "args": json!({ "<known>": body }).to_string() })
    );
}
