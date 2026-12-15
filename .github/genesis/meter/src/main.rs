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
    collects, owned, alloc_macros, occurrences, files,
    source_tokens, imports, globs, typed_lets, typed_closure_args, casts, turbofish,
    calls, method_calls, macros, fields, variants, struct_exprs, conversion_calls);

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
    edges: Vec<(usize, String, &'static str, String)>,
}
impl Meter {
    fn count(&mut self, f: impl Fn(&mut Counts)) {
        f(&mut self.file);
        if let Some(i) = self.active { f(&mut self.rows[i].counts); }
    }
    fn edge(&mut self, span: Span, relation: &'static str, target: String) {
        self.edges.push((span.start().line, self.scope.trim_end_matches("::").to_owned(), relation, target));
    }
    fn imports(&mut self, prefix: &str, tree: &UseTree) {
        match tree {
            UseTree::Path(p) => self.imports(&format!("{prefix}{}::", p.ident), &p.tree),
            UseTree::Group(g) => {
                for child in &g.items { self.imports(prefix, child); }
            }
            leaf => {
                self.count(|c| {
                    c.imports += 1;
                    c.globs += usize::from(matches!(leaf, UseTree::Glob(_)));
                });
                self.edge(leaf.span(), "use", format!("{prefix}{}", text(leaf)));
            }
        }
    }
    fn call(&mut self, name: &Ident, relation: &'static str, target: String) {
        if matches!(name.to_string().as_str(), "into" | "from" | "try_into" | "try_from" |
            "parse" | "from_str" | "from_slice" | "from_value" | "to_value" | "to_string" |
            "to_vec" | "serialize" | "deserialize") {
            self.count(|c| c.conversion_calls += 1);
        }
        self.edge(name.span(), relation, target);
    }
    fn declaration(&mut self, v: &Visibility, ident: &Ident) {
        self.scope.push_str(&format!("{ident}::"));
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
        self.file.source_tokens = positions.len();
        let mut names = BTreeMap::new();
        for r in &self.rows {
            if r.counts.target_fn > 0 { *names.entry(r.name.clone()).or_insert(0) += 1; }
        }
        for r in &mut self.rows {
            let start = positions.partition_point(|p| *p < r.range.start);
            let end = positions.partition_point(|p| *p < r.range.end);
            r.counts.lines = lines(&positions[start..end]);
            r.counts.source_tokens = end - start;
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
            m.declaration(&n.vis, &n.ident);
            m.count(|c| c.traits += 1);
        };
        visit_item_struct ItemStruct |m, n| { m.declaration(&n.vis, &n.ident); };
        visit_item_union ItemUnion |m, n| { m.declaration(&n.vis, &n.ident); };
        visit_item_enum ItemEnum |m, n| { m.declaration(&n.vis, &n.ident); };
        visit_item_type ItemType |m, n| { m.declaration(&n.vis, &n.ident); m.count(|c| c.aliases += 1); };
        visit_trait_item_type TraitItemType |m, _n| { m.count(|c| c.associated += 1); };
        visit_impl_item_type ImplItemType |m, _n| { m.count(|c| c.associated += 1); };
        visit_item_const ItemConst; visit_item_static ItemStatic; visit_item_use ItemUse |m, n| {
            m.imports(if n.leading_colon.is_some() { "::" } else { "" }, &n.tree);
        };
        visit_item_macro ItemMacro; visit_item_foreign_mod ItemForeignMod; visit_item_extern_crate ItemExternCrate;
        visit_impl_item_const ImplItemConst; visit_trait_item_const TraitItemConst;
        visit_impl_item_macro ImplItemMacro; visit_trait_item_macro TraitItemMacro;
        visit_variant Variant |m, _n| { m.count(|c| c.variants += 1); };
        visit_field Field |m, _n| { m.count(|c| c.fields += 1); };
        visit_field_value FieldValue;
        visit_local Local |m, n| {
            if matches!(&n.pat, Pat::Type(_)) { m.count(|c| c.typed_lets += 1); }
        };
        visit_expr_closure ExprClosure |m, n| {
            m.count(|c| c.typed_closure_args += n.inputs.iter().filter(|p| matches!(p, Pat::Type(_))).count());
        };
        visit_expr_cast ExprCast |m, _n| { m.count(|c| c.casts += 1); };
        visit_expr_struct ExprStruct |m, n| {
            m.count(|c| c.struct_exprs += 1);
            m.edge(n.path.span(), "literal", text(&n.path));
        };
        visit_arm Arm; visit_expr_if ExprIf; visit_expr_block ExprBlock; visit_stmt_macro StmtMacro;
        visit_expr_method_call ExprMethodCall |m, n| {
            m.count(|c| c.method_calls += 1);
            m.call(&n.method, "method", n.method.to_string());
            match n.method.to_string().as_str() {
                "clone" => m.count(|c| c.clones += 1),
                "collect" | "try_collect" => m.count(|c| c.collects += 1),
                "to_owned" | "to_string" | "to_vec" | "into_owned" | "boxed" | "boxed_local" => m.count(|c| c.owned += 1),
                _ => (),
            }
        };
        visit_expr_call ExprCall |m, n| {
            m.count(|c| c.calls += 1);
            if let Expr::Path(p) = &*n.func {
                if let Some(f) = p.path.segments.last() { m.call(&f.ident, "call", text(p)); }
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
    fn visit_angle_bracketed_generic_arguments(&mut self, n: &'a AngleBracketedGenericArguments) {
        if n.colon2_token.is_some() { self.count(|c| c.turbofish += 1); }
        visit::visit_angle_bracketed_generic_arguments(self, n);
    }
    fn visit_trait_bound(&mut self, n: &'a TraitBound) {
        self.edge(n.span(), "bound", text(&n.path));
        visit::visit_trait_bound(self, n);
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
            self.edge(n.span(), if sig { "signature" } else { "type" }, text(p));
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
        self.count(|c| c.macros += 1);
        self.edge(n.span(), "macro", text(&n.path));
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
    let probe = analyze("use a::{b::{C as D, *}, E}; struct S { v: D } enum T { A, B(E) }
        fn f(x: D) { let y: S = S { v: x.into() }; let g = |z: E| z as u8;
        g(parse::<E>()); x.collect::<Vec<_>>(); fake!(hidden.clone()); }", false)?;
    let p = &probe.file;
    assert_eq!((p.imports, p.globs, p.fields, p.variants, p.struct_exprs), (3, 1, 2, 2, 1));
    assert_eq!((p.typed_lets, p.typed_closure_args, p.casts, p.turbofish), (1, 1, 1, 2));
    assert_eq!((p.calls, p.method_calls, p.conversion_calls, p.macros, p.clones), (2, 2, 2, 1, 0));
    for (owner, kind, target) in [("", "use", "a::b::C as D"), ("S", "type", "D"),
        ("f", "signature", "D"), ("f", "method", "into"), ("f", "macro", "fake")] {
        assert!(probe.edges.iter().any(|(_, s, k, t)| s == owner && *k == kind && t == target));
    }
    let plain = analyze("fn f() { let v = 1; }", false)?.file;
    let bait = analyze("/// use foo::*;\nfn f() {\nlet v = \"x.into()\"; /* : X */ }", false)?.file;
    assert_eq!(plain.source_tokens, bait.source_tokens);
    assert_eq!((bait.imports, bait.typed_lets, bait.method_calls, bait.conversion_calls), (0, 0, 0, 0));
    Ok(())
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    controls()?;
    let mut edges_only = false;
    let (mut consumers, mut files_only, mut top) = (false, false, 200usize);
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--consumers" => consumers = true,
            "--files-only" => files_only = true,
            "--edges-only" => edges_only = true,
            "--check" => return Ok(()),
            _ => top = arg.strip_prefix("--top=").ok_or_else(|| format!("unknown option: {arg}"))?.parse()?,
        }
    }
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let mut patterns = BTreeMap::new();
    if edges_only { println!("path\tline\tsource\trelation\ttarget"); } else { Counts::header(); }
    for path in input.split('\0').filter(|s| !s.is_empty() && consumer(s.trim_start_matches("./")) == consumers) {
        let src = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let m = analyze(&src, consumers).map_err(|e| format!("{path}:{:?}: {e}", e.span().start()))?;
        if edges_only {
            for (line, source, relation, target) in m.edges {
                println!("{}\t{line}\t{}\t{relation}\t{}", clean(path), clean(&source), clean(&target));
            }
            continue;
        }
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
