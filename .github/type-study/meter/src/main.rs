use proc_macro2::{LineColumn, Span, TokenStream, TokenTree};
use quote::ToTokens;
use std::{collections::BTreeMap, io::Read, ops::Range};
use syn::{spanned::Spanned, visit::{self, Visit}, *};

macro_rules! metrics {
    ($($field:ident),+) => {
        #[derive(Default)]
        struct Counts { $($field: usize),+ }
        impl Counts {
            fn header() { println!(concat!("kind\tpath\tline\tname\tvis", $("\t", stringify!($field)),+)); }
            fn emit(&self, kind: &str, path: &str, line: usize, name: &str, vis: &str) {
                print!("{kind}\t{}\t{line}\t{}\t{vis}", clean(path), clean(name));
                $(print!("\t{}", self.$field);)+
                println!();
            }
        }
    }
}
metrics!(lines, public_types, restricted_types, private_types, traits, aliases, associated,
    functions, sig_tokens, args, params, lifetime_params, bounds, lifetimes, predicates,
    types, type_depth, sig_depth, projections, block_depth, dyn_types, boxes, arcs, sync,
    send, locks, target_cfg, target_fn, duplicate_fn, conversions, constructors, clones,
    collects, owned, alloc_macros, occurrences, files);

fn clean(s: &str) -> String { s.replace(['\n', '\t', '\r'], " ") }
fn text(t: &impl ToTokens) -> String { t.to_token_stream().to_string() }
fn visibility(vis: &Visibility) -> &'static str {
    match vis {
        Visibility::Public(_) => "pub",
        Visibility::Restricted(_) => "restricted",
        Visibility::Inherited => "private",
    }
}
fn consumer(path: &str) -> bool {
    // Out-of-line cfg(test) modules without the tests.rs suffix on b7ff6685c.
    matches!(path,
        "crates/rig-cassette/src/http/paths.rs" |
        "crates/rig-core/src/loaders/test_fixtures.rs" |
        "crates/rig-core/src/kit/ending.rs" |
        "crates/rig-core/src/test_utils/provider_extensions.rs" |
        "crates/rig-core/src/providers/gemini/completion/cached_content_conflict_matrix.rs" |
        "crates/rig-core/src/session/units/leak.rs"
    ) || path.ends_with("tests.rs") ||
        path.split('/').any(|p| matches!(p, "tests" | "test" | "examples" | "benches" | "test-support"))
}
fn test_only(a: &Attribute) -> bool {
    if a.path().segments.last().is_some_and(|s| s.ident == "test") { return true; }
    if !a.path().is_ident("cfg") { return false; }
    let Ok(meta) = a.parse_args::<Meta>() else { return false; };
    if meta.path().is_ident("test") { return true; }
    meta.path().is_ident("all") && meta.require_list().ok().and_then(|l|
        l.parse_args_with(punctuated::Punctuated::<Meta, Token![,]>::parse_terminated).ok()
    ).is_some_and(|terms| terms.iter().any(|t| t.path().is_ident("test")))
}
fn target(a: &Attribute) -> bool {
    (a.path().is_ident("cfg") || a.path().is_ident("cfg_attr")) &&
        text(a).split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|s| s.starts_with("target_") || matches!(s, "unix" | "windows"))
}

// Work from original tokens, not syn's reconstructed whitespace or comments.
fn tokens(stream: TokenStream, push: &mut impl FnMut(Span)) {
    for token in stream {
        if let TokenTree::Group(g) = token {
            push(g.span_open());
            tokens(g.stream(), push);
            push(g.span_close());
        } else { push(token.span()); }
    }
}
fn extent(node: &impl Spanned) -> Range<LineColumn> {
    let span = node.span();
    span.start()..span.end()
}

struct Function {
    kind: &'static str,
    name: String,
    vis: &'static str,
    line: usize,
    range: Range<LineColumn>,
    counts: Counts,
}
#[derive(Default)]
struct Meter {
    consumers: bool,
    file: Counts,
    rows: Vec<Function>,
    active: Option<usize>,
    scope: String,
    gated: bool,
    signature: bool,
    depth: usize,
    blocks: usize,
    skip: Vec<Range<LineColumn>>,
    patterns: BTreeMap<String, usize>,
}
impl Meter {
    fn count(&mut self, f: impl Fn(&mut Counts)) {
        f(&mut self.file);
        if let Some(i) = self.active { f(&mut self.rows[i].counts); }
    }
    fn declaration(&mut self, v: &Visibility) {
        self.count(|c| match v {
            Visibility::Public(_) => c.public_types += 1,
            Visibility::Restricted(_) => c.restricted_types += 1,
            Visibility::Inherited => c.private_types += 1,
        });
    }
    fn function(&mut self, kind: &'static str, vis: &'static str, sig: &Signature, range: Range<LineColumn>) {
        self.active = Some(self.rows.len());
        self.rows.push(Function {
            kind, vis, name: format!("{}{}", self.scope, sig.ident), line: sig.ident.span().start().line,
            range, counts: Counts::default(),
        });
        let gated = usize::from(self.gated);
        self.count(|c| { c.functions += 1; c.target_fn += gated; });
        self.scope.push_str(&format!("{}::", sig.ident));
    }
    fn finish(&mut self, source: TokenStream) {
        self.skip.sort_by_key(|s| s.start);
        let mut skip = self.skip.iter().peekable();
        let mut positions = Vec::new();
        tokens(source, &mut |s| {
            let p = s.start();
            while skip.peek().is_some_and(|r| r.end <= p) { skip.next(); }
            if !skip.peek().is_some_and(|r| r.contains(&p)) { positions.push(p); }
        });
        let lines = |positions: &[LineColumn]| positions.first().is_some() as usize +
            positions.windows(2).filter(|w| w[0].line != w[1].line).count();
        self.file.lines = lines(&positions);
        let mut names = BTreeMap::new();
        for r in &self.rows {
            if r.counts.target_fn > 0 { *names.entry(r.name.clone()).or_insert(0) += 1; }
        }
        for r in &mut self.rows {
            let start = positions.partition_point(|p| *p < r.range.start);
            let end = positions.partition_point(|p| *p < r.range.end);
            r.counts.lines = lines(&positions[start..end]);
            if r.counts.target_fn > 0 && names.get(&r.name).is_some_and(|n| *n > 1) {
                r.counts.duplicate_fn = 1;
                self.file.duplicate_fn += 1;
            }
        }
    }
}

// Gate before descending. Restore the enclosing scope after nested declarations.
macro_rules! nodes {
    ($($method:ident $node:ident $(|$m:ident, $n:ident| $body:block)?;)+) => {$(
        fn $method(&mut self, node: &'a $node) {
            if !self.consumers && node.attrs.iter().any(test_only) {
                self.skip.push(extent(node));
                return;
            }
            let saved = (self.active, self.scope.len(), self.gated, self.blocks);
            self.gated |= node.attrs.iter().any(target);
            $(let ($m, $n) = (&mut *self, node); $body)?
            if self.active != saved.0 { self.blocks = 0; }
            visit::$method(self, node);
            self.active = saved.0;
            self.scope.truncate(saved.1);
            self.gated = saved.2;
            self.blocks = saved.3;
        }
    )+};
}
impl<'a> Visit<'a> for Meter {
    nodes! {
        visit_item_fn ItemFn |m, n| { m.function("fn", visibility(&n.vis), &n.sig, extent(n)); };
        visit_impl_item_fn ImplItemFn |m, n| { m.function("method", visibility(&n.vis), &n.sig, extent(n)); };
        visit_trait_item_fn TraitItemFn |m, n| { m.function("trait_fn", "trait", &n.sig, extent(n)); };
        visit_item_mod ItemMod |m, n| { m.scope.push_str(&format!("{}::", n.ident)); };
        visit_item_impl ItemImpl |m, n| {
            let mut label = text(&n.self_ty);
            if let Some((_, p, _)) = &n.trait_ {
                if p.segments.last().is_some_and(|s| matches!(s.ident.to_string().as_str(),
                    "From" | "TryFrom" | "Into" | "TryInto" | "AsRef" | "AsMut" | "FromStr")) {
                    m.count(|c| c.conversions += 1);
                }
                label.push_str(&format!(" as {}", text(p)));
            }
            m.scope.push_str(&format!("<{label}>::"));
        };
        visit_item_trait ItemTrait |m, n| {
            m.declaration(&n.vis);
            m.count(|c| c.traits += 1);
            m.scope.push_str(&format!("{}::", n.ident));
        };
        visit_item_struct ItemStruct |m, n| { m.declaration(&n.vis); };
        visit_item_union ItemUnion |m, n| { m.declaration(&n.vis); };
        visit_item_enum ItemEnum |m, n| { m.declaration(&n.vis); };
        visit_item_type ItemType |m, n| { m.declaration(&n.vis); m.count(|c| c.aliases += 1); };
        visit_trait_item_type TraitItemType |m, _n| { m.count(|c| c.associated += 1); };
        visit_impl_item_type ImplItemType |m, _n| { m.count(|c| c.associated += 1); };
        visit_item_const ItemConst; visit_item_static ItemStatic; visit_item_use ItemUse;
        visit_item_macro ItemMacro; visit_item_foreign_mod ItemForeignMod; visit_item_extern_crate ItemExternCrate;
        visit_impl_item_const ImplItemConst; visit_trait_item_const TraitItemConst;
        visit_impl_item_macro ImplItemMacro; visit_trait_item_macro TraitItemMacro;
        visit_variant Variant; visit_field Field; visit_field_value FieldValue; visit_local Local;
        visit_arm Arm; visit_expr_if ExprIf; visit_expr_block ExprBlock; visit_stmt_macro StmtMacro;
        visit_expr_method_call ExprMethodCall |m, n| {
            match n.method.to_string().as_str() {
                "clone" => m.count(|c| c.clones += 1),
                "collect" | "try_collect" => m.count(|c| c.collects += 1),
                "to_owned" | "to_string" | "to_vec" | "into_owned" | "boxed" | "boxed_local" => m.count(|c| c.owned += 1),
                _ => (),
            }
        };
        visit_expr_call ExprCall |m, n| {
            if let Expr::Path(p) = &*n.func {
                let mut tail = p.path.segments.iter().rev();
                if let (Some(f), Some(t)) = (tail.next(), tail.next()) {
                    if f.ident == "clone" { m.count(|c| c.clones += 1); }
                    if matches!(t.ident.to_string().as_str(), "Box" | "Arc" | "Rc" | "String" | "Vec" | "HashMap" | "HashSet") &&
                        matches!(f.ident.to_string().as_str(), "new" | "pin" | "with_capacity" | "from") {
                        m.count(|c| c.constructors += 1);
                    }
                }
            }
        };
    }
    fn visit_attribute(&mut self, n: &'a Attribute) {
        if n.path().is_ident("doc") { self.skip.push(extent(n)); }
        if target(n) { self.count(|c| c.target_cfg += 1); }
    }
    fn visit_signature(&mut self, n: &'a Signature) {
        let mut size = 0;
        tokens(n.to_token_stream(), &mut |_| size += 1);
        self.count(|c| { c.sig_tokens += size; c.args += n.inputs.len(); });
        self.signature = true;
        visit::visit_signature(self, n);
        self.signature = false;
    }
    fn visit_generic_param(&mut self, n: &'a GenericParam) {
        self.count(|c| { c.params += 1; c.lifetime_params += usize::from(matches!(n, GenericParam::Lifetime(_))); });
        visit::visit_generic_param(self, n);
    }
    fn visit_where_predicate(&mut self, n: &'a WherePredicate) {
        self.count(|c| c.predicates += 1);
        visit::visit_where_predicate(self, n);
    }
    fn visit_type_param_bound(&mut self, n: &'a TypeParamBound) {
        self.count(|c| c.bounds += 1);
        visit::visit_type_param_bound(self, n);
    }
    fn visit_lifetime(&mut self, _: &'a Lifetime) { self.count(|c| c.lifetimes += 1); }
    fn visit_type(&mut self, n: &'a Type) {
        self.depth += 1;
        let depth = self.depth;
        let sig = self.signature;
        self.count(|c| {
            c.types += 1;
            c.type_depth = c.type_depth.max(depth);
            if sig { c.sig_depth = c.sig_depth.max(depth); }
        });
        if let Type::TraitObject(t) = n {
            if t.dyn_token.is_some() { self.count(|c| c.dyn_types += 1); }
        }
        if let Type::Path(p) = n {
            if p.qself.is_some() || (p.path.segments.len() > 1 && p.path.segments.first().is_some_and(|s| {
                let name = s.ident.to_string();
                name == "Self" || (name.len() == 1 && name.starts_with(char::is_uppercase))
            })) { self.count(|c| c.projections += 1); }
        }
        visit::visit_type(self, n);
        self.depth -= 1;
        let key = text(n);
        if key.contains('<') || key.contains(',') || key.starts_with("dyn ") || key.starts_with("impl ") {
            *self.patterns.entry(key).or_default() += 1;
        }
    }
    fn visit_path_segment(&mut self, n: &'a PathSegment) {
        match n.ident.to_string().as_str() {
            "Box" => self.count(|c| c.boxes += 1),
            "Arc" => self.count(|c| c.arcs += 1),
            "Sync" | "WasmSync" | "WasmCompatSync" => self.count(|c| c.sync += 1),
            "Send" | "WasmSend" | "WasmCompatSend" => self.count(|c| c.send += 1),
            "Mutex" | "RwLock" => self.count(|c| c.locks += 1),
            _ => (),
        }
        visit::visit_path_segment(self, n);
    }
    fn visit_block(&mut self, n: &'a Block) {
        self.blocks += 1;
        let depth = self.blocks;
        self.count(|c| c.block_depth = c.block_depth.max(depth));
        visit::visit_block(self, n);
        self.blocks -= 1;
    }
    fn visit_macro(&mut self, n: &'a Macro) {
        if n.path.segments.last().is_some_and(|s| matches!(s.ident.to_string().as_str(), "vec" | "format")) {
            self.count(|c| c.alloc_macros += 1);
        }
    }
}

fn analyze(source: &str, consumers: bool) -> syn::Result<Meter> {
    let stream: TokenStream = source.parse()?;
    let file = syn::parse2::<File>(stream.clone())?;
    let mut m = Meter { consumers, ..Meter::default() };
    if consumers || !file.attrs.iter().any(test_only) {
        m.gated = file.attrs.iter().any(target);
        m.visit_file(&file);
        m.finish(stream);
    }
    Ok(m)
}
fn controls() -> syn::Result<()> {
    let src = "/// Docs\n// ignored\n\n#[cfg(all(test, unix))] mod tests { struct Hidden; }\n\
        pub trait A { type Out; fn f<'a, T: Send>(&self, x: &'a T) -> Box<dyn Sync>; }\n\
        #[cfg(unix)] fn g() { if true { Arc::new(0); } }\n\
        #[cfg(not(unix))] fn g() {}\n#[cfg(not(test))] struct Visible;";
    let m = analyze(src, false)?;
    assert_eq!((m.file.lines, m.file.public_types, m.file.private_types), (4, 1, 1));
    assert_eq!((m.file.associated, m.file.aliases, m.file.duplicate_fn), (1, 0, 2));
    assert_eq!((m.file.constructors, m.file.block_depth, m.file.type_depth), (1, 2, 2));
    let f = &m.rows[0].counts;
    assert_eq!((f.params, f.lifetime_params, f.dyn_types, f.boxes, f.lines), (2, 1, 1, 1, 1));
    assert_eq!(analyze(src, true)?.file.private_types, 2);
    assert!(consumer("src/foo_tests.rs") && !consumer("src/lib.rs"));
    assert!(analyze("fn broken(", false).is_err());
    Ok(())
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    controls()?;
    let (mut consumers, mut files_only, mut top) = (false, false, 200usize);
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--consumers" => consumers = true,
            "--files-only" => files_only = true,
            "--check" => return Ok(()),
            _ => top = arg.strip_prefix("--top=").ok_or_else(|| format!("unknown option: {arg}"))?.parse()?,
        }
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let mut patterns = BTreeMap::new();
    Counts::header();
    for path in input.split('\0').filter(|s| !s.is_empty() && consumer(s) == consumers) {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let m = analyze(&src, consumers).map_err(|e| format!("{path}:{:?}: {e}", e.span().start()))?;
        m.file.emit("file", path, 0, "", "");
        if !files_only {
            for r in m.rows { r.counts.emit(r.kind, path, r.line, &r.name, r.vis); }
        }
        for (key, n) in m.patterns {
            let entry = patterns.entry(key).or_insert((0usize, 0usize));
            entry.0 += n;
            entry.1 += 1;
        }
    }
    let mut ranked: Vec<_> = patterns.into_iter().filter(|(_, (n, _))| *n > 1).collect();
    ranked.sort_by_key(|(_, pair)| std::cmp::Reverse(*pair));
    for (key, (occurrences, files)) in ranked.into_iter().take(top) {
        Counts { occurrences, files, ..Counts::default() }.emit("pattern", "*", 0, &key, "");
    }
    Ok(())
}
