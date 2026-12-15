//! Vector-search requests and composable metadata filters.
//!
//! ```
//! use rig_core::vector_store::request::{VectorSearchRequest, Filter, SearchFilter};
//!
//! let request: VectorSearchRequest = VectorSearchRequest::new("guide", 5)
//!     .with_filter(Filter::eq("category", serde_json::json!("manual")));
//! assert_eq!(request.samples(), 5);
//! ```

use std::ops::Range;

use serde::{Deserialize, Serialize};

/// A search for [`super::VectorStoreIndex`] with backend filter type `F`.
///
/// [`Self::new`] supplies both required fields. In a [`Self::template`], `()`
/// stands for a field not yet supplied. Only a complete request can be searched.
///
/// ```compile_fail,E0308
/// use rig_core::vector_store::{VectorStoreIndex, request::VectorSearchRequest};
/// async fn search<I: VectorStoreIndex>(index: &I) {
///     let request = VectorSearchRequest::<I::Filter>::template().with_samples(3);
///     let _ = index.top_n_ids(request).await;
/// }
/// ```
///
/// ```compile_fail,E0308
/// use rig_core::vector_store::{VectorStoreIndex, request::VectorSearchRequest};
/// async fn search<I: VectorStoreIndex>(index: &I) {
///     let request = VectorSearchRequest::<I::Filter>::template().with_query("guide");
///     let _ = index.top_n::<String>(request).await;
/// }
/// ```
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct VectorSearchRequest<F = Filter<serde_json::Value>, Q = String, S = u64> {
    query: Q,
    samples: S,
    #[serde(default, deserialize_with = "crate::json_utils::floats")]
    threshold: Option<f64>,
    filter: Option<F>,
}

impl<F> Default for VectorSearchRequest<F, (), ()> {
    fn default() -> Self {
        Self {
            query: (),
            samples: (),
            threshold: None,
            filter: None,
        }
    }
}

impl<F> VectorSearchRequest<F> {
    /// Creates a search without checking query emptiness or sample count.
    pub fn new(query: impl Into<String>, samples: u64) -> Self
    where
        F: SearchFilter,
    {
        Self::template().with_query(query).with_samples(samples)
    }

    /// Starts a reusable search with neither query nor sample count set.
    ///
    /// ```
    /// use rig_core::vector_store::request::VectorSearchRequest;
    ///
    /// let template = VectorSearchRequest::template().with_samples(5);
    /// let first: VectorSearchRequest = template.clone().with_query("guide");
    /// let second = template.with_query("manual");
    /// assert_eq!(first.samples(), second.samples());
    /// ```
    pub fn template() -> VectorSearchRequest<F, (), ()> {
        VectorSearchRequest::default()
    }

    /// The query to be embedded and used in similarity search.
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Embeds the query for a backend that uses single-precision vectors.
    pub async fn embed_f32(
        &self,
        model: &crate::DynModel<crate::operation::Embedding>,
    ) -> Result<Vec<f32>, super::VectorStoreError> {
        let embedding = model.embed_text(self.query()).await?;
        Ok(embedding.vec.into_iter().map(|x| x as f32).collect())
    }

    /// Returns the maximum number of results to return.
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Returns the optional similarity threshold.
    pub fn threshold(&self) -> Option<f64> {
        self.threshold
    }

    /// Returns a reference to the optional filter expression.
    pub fn filter(&self) -> Option<&F> {
        self.filter.as_ref()
    }

    /// Consume the request and move its filter into a backend query.
    pub fn into_filter(self) -> Option<F> {
        self.filter
    }

    /// Transforms the filter type using the provided function.
    ///
    /// This is useful for converting between filter representations, such as
    /// translating the canonical [`super::request::Filter`] to a backend-specific filter type.
    pub fn map_filter<T, M>(self, f: M) -> VectorSearchRequest<T>
    where
        M: Fn(F) -> T,
    {
        VectorSearchRequest {
            query: self.query,
            samples: self.samples,
            threshold: self.threshold,
            filter: self.filter.map(f),
        }
    }

    /// Transforms the filter type using a provided function which can additionally return a result.
    ///
    /// Useful for converting between filter representations where the conversion can potentially fail (eg, unrepresentable or invalid values).
    pub fn try_map_filter<T, M>(self, f: M) -> Result<VectorSearchRequest<T>, FilterError>
    where
        M: Fn(F) -> Result<T, FilterError>,
    {
        let filter = self.filter.map(f).transpose()?;

        Ok(VectorSearchRequest {
            query: self.query,
            samples: self.samples,
            threshold: self.threshold,
            filter,
        })
    }
}

impl<F, Q, S> VectorSearchRequest<F, Q, S>
where
    F: SearchFilter,
{
    /// Sets or replaces the query text.
    pub fn with_query(self, query: impl Into<String>) -> VectorSearchRequest<F, String, S> {
        VectorSearchRequest {
            query: query.into(),
            samples: self.samples,
            threshold: self.threshold,
            filter: self.filter,
        }
    }

    /// Sets or replaces the maximum number of results.
    pub fn with_samples(self, samples: u64) -> VectorSearchRequest<F, Q, u64> {
        VectorSearchRequest {
            query: self.query,
            samples,
            threshold: self.threshold,
            filter: self.filter,
        }
    }

    /// Sets or replaces the minimum similarity score without validating it.
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    /// Sets or replaces the metadata filter.
    pub fn with_filter(mut self, filter: F) -> Self {
        self.filter = Some(filter);
        self
    }
}

/// Errors from constructing or converting filter expressions.
#[derive(Debug, Clone, thiserror::Error)]
pub enum FilterError {
    #[error("Expected: {expected}, got: {got}")]
    Expected { expected: String, got: String },

    #[error("Cannot compile '{0}' to the backend's filter type")]
    TypeError(String),

    #[error("Missing field '{0}'")]
    MissingField(String),

    #[error("'{0}' must {1}")]
    Must(String, String),

    // NOTE: Uses String because `serde_json::Error` is not `Clone`.
    #[error("Filter serialization failed: {0}")]
    Serialization(String),
}

/// Trait for constructing filter expressions in vector search queries.
///
/// Uses [tagless final](https://nrinaudo.github.io/articles/tagless_final.html) encoding
/// for backend-agnostic filters. Use `SearchFilter::eq(...)` etc. directly and let
/// type inference resolve the concrete filter type.
pub trait SearchFilter {
    type Value;

    fn eq(key: impl AsRef<str>, value: Self::Value) -> Self;
    fn gt(key: impl AsRef<str>, value: Self::Value) -> Self;
    fn lt(key: impl AsRef<str>, value: Self::Value) -> Self;
    fn and(self, rhs: Self) -> Self;
    fn or(self, rhs: Self) -> Self;
}

/// Implements [`SearchFilter`] for predicates with infix comparisons and joins.
/// Operators are trusted syntax, never user input. Each implementation owns
/// identifier handling, value escaping or binding, and grouping.
pub trait InfixFilter: Sized {
    /// The backend's comparison values.
    type Operand;
    /// The equality token for this dialect.
    const EQUALS: &'static str = "=";

    /// Compares a field to a value using a static operator.
    fn compare(key: impl AsRef<str>, op: &'static str, value: Self::Operand) -> Self;
    /// Combines two predicates, grouping each and retaining left-to-right bind order.
    fn join(self, op: &'static str, rhs: Self) -> Self;
}

impl<F: InfixFilter> SearchFilter for F {
    type Value = F::Operand;

    fn eq(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::compare(key, Self::EQUALS, value)
    }

    fn gt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::compare(key, ">", value)
    }

    fn lt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::compare(key, "<", value)
    }

    fn and(self, rhs: Self) -> Self {
        self.join("AND", rhs)
    }

    fn or(self, rhs: Self) -> Self {
        self.join("OR", rhs)
    }
}

/// A rendered SQL-style condition together with its positional bind parameters.
///
/// Parameters retain left-to-right placeholder order. Keys, operators, and
/// placeholders are interpolated verbatim; callers must validate or quote them
/// for the target backend. Only values are separated as bind parameters. The
/// condition records where each placeholder token sits, so
/// [`SqlCondition::render_placeholders`] rewrites placeholders without touching
/// spliced text that happens to contain the same characters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SqlCondition<P> {
    condition: String,
    params: Vec<P>,
    #[serde(default)]
    placeholders: Vec<Range<usize>>,
}

/// Hand-written so that `P` needs no [`Default`] of its own: a parameterless
/// empty condition is meaningful for every parameter type.
impl<P> Default for SqlCondition<P> {
    fn default() -> Self {
        Self::raw(String::new())
    }
}

impl<P> SqlCondition<P> {
    /// Renders `<key> <op> <placeholder>` bound to a single parameter, e.g.
    /// `price >= $`.
    pub fn binary(key: impl AsRef<str>, op: &str, placeholder: &str, value: P) -> Self {
        let mut this = Self::raw(format!("{} {op} ", key.as_ref()));
        this.push_placeholder(placeholder);
        this.params.push(value);
        this
    }

    /// Renders `<key> <op> (<placeholder>, ...)` with one placeholder per value,
    /// e.g. `id IN (?, ?)`.
    pub fn list(key: impl AsRef<str>, op: &str, placeholder: &str, values: Vec<P>) -> Self {
        let mut this = Self::raw(format!("{} {op} (", key.as_ref()));
        for i in 0..values.len() {
            if i > 0 {
                this.condition.push_str(", ");
            }
            this.push_placeholder(placeholder);
        }
        this.condition.push(')');
        this.params = values;
        this
    }

    /// Renders `<key> >= <placeholder> AND <key> <= <placeholder>` bound to
    /// `lo` then `hi`, e.g. `price >= ? AND price <= ?`.
    pub fn range(key: impl AsRef<str>, placeholder: &str, lo: P, hi: P) -> Self {
        let key = key.as_ref();
        let mut this = Self::raw(format!("{key} >= "));
        this.push_placeholder(placeholder);
        this.condition.push_str(&format!(" AND {key} <= "));
        this.push_placeholder(placeholder);
        this.params = vec![lo, hi];
        this
    }

    /// Renders `<key> between <placeholder> and <placeholder>` bound to `lo`
    /// then `hi`, e.g. `price between ? and ?`.
    pub fn between(key: impl AsRef<str>, placeholder: &str, lo: P, hi: P) -> Self {
        let mut this = Self::raw(format!("{} between ", key.as_ref()));
        this.push_placeholder(placeholder);
        this.condition.push_str(" and ");
        this.push_placeholder(placeholder);
        this.params = vec![lo, hi];
        this
    }

    /// Wraps an already-rendered, parameterless condition such as `id is null`.
    /// The text holds no placeholders, whatever characters it contains.
    pub fn raw(condition: impl Into<String>) -> Self {
        Self {
            condition: condition.into(),
            params: Vec::new(),
            placeholders: Vec::new(),
        }
    }

    /// Conjoins two conditions as `(lhs) AND (rhs)`, concatenating their parameters.
    pub fn and(self, rhs: Self) -> Self {
        self.combine("AND", rhs)
    }

    /// Disjoins two conditions as `(lhs) OR (rhs)`, concatenating their parameters.
    pub fn or(self, rhs: Self) -> Self {
        self.combine("OR", rhs)
    }

    /// Negates the condition as `NOT (condition)`, keeping its parameters.
    pub fn not(self) -> Self {
        let mut this = Self::raw("NOT (");
        this.append(self);
        this.condition.push(')');
        this
    }

    /// Combines grouped conditions using a trusted static operator. The operator
    /// is spliced verbatim and must not contain placeholders.
    pub fn combine(self, joiner: &'static str, rhs: Self) -> Self {
        let mut this = Self::raw("(");
        this.append(self);
        this.condition.push_str(&format!(") {joiner} ("));
        this.append(rhs);
        this.condition.push(')');
        this
    }

    fn push_placeholder(&mut self, placeholder: &str) {
        let start = self.condition.len();
        self.condition.push_str(placeholder);
        self.placeholders.push(start..self.condition.len());
    }

    fn append(&mut self, other: Self) {
        let offset = self.condition.len();
        self.condition.push_str(&other.condition);
        self.params.extend(other.params);
        self.placeholders.extend(
            other
                .placeholders
                .into_iter()
                .map(|range| range.start + offset..range.end + offset),
        );
    }

    /// The rendered condition, with placeholders as the caller supplied them.
    pub fn condition(&self) -> &str {
        &self.condition
    }

    /// The bind parameters, in placeholder order.
    pub fn params(&self) -> &[P] {
        &self.params
    }

    /// Returns the condition with the placeholder for parameter `i` (zero-based,
    /// in [`SqlCondition::params`] order) replaced by `placeholder(i)`, e.g.
    /// `|i| format!("${}", i + 1)` for Postgres. Only tokens emitted by the
    /// constructors are replaced; keys and [`SqlCondition::raw`] text are
    /// copied verbatim.
    pub fn render_placeholders<D: std::fmt::Display>(
        &self,
        mut placeholder: impl FnMut(usize) -> D,
    ) -> String {
        use std::fmt::Write as _;

        let mut out = String::with_capacity(self.condition.len() + 2 * self.placeholders.len());
        let mut copied = 0;
        for (i, range) in self.placeholders.iter().enumerate() {
            // Ranges only come from the constructors or deserialization; skip
            // any that do not fit the text rather than panic.
            let (Some(before), Some(_)) = (
                self.condition.get(copied..range.start),
                self.condition.get(range.clone()),
            ) else {
                continue;
            };
            out.push_str(before);
            let _ = write!(out, "{}", placeholder(i));
            copied = range.end;
        }
        out.push_str(self.condition.get(copied..).unwrap_or_default());
        out
    }

    /// Consumes the condition, returning the rendered text and its parameters.
    pub fn into_parts(self) -> (String, Vec<P>) {
        (self.condition, self.params)
    }
}

/// Converts the canonical JSON-valued [`Filter`] used by type-erased vector
/// searches into a backend's native filter representation.
///
/// JSON-valued [`SearchFilter`] implementations receive this automatically.
/// Backends with native value types implement the conversion once here rather
/// than hand-writing both the `RetrieveAdapter`
/// methods.
pub trait DynamicSearchFilter: SearchFilter + Sized {
    /// Converts a canonical dynamic filter into this backend's filter type.
    fn from_dynamic_filter(filter: Filter<serde_json::Value>) -> Result<Self, FilterError>;

    /// Normalizes a document returned through the type-erased search surface.
    ///
    /// The default retains documents unchanged. The JSON-valued blanket
    /// implementation recursively removes arrays longer than 400 elements;
    /// a removed root array becomes null.
    fn normalize_dynamic_document(document: serde_json::Value) -> serde_json::Value {
        document
    }
}

impl<F> DynamicSearchFilter for F
where
    F: SearchFilter<Value = serde_json::Value>,
{
    fn from_dynamic_filter(filter: Filter<serde_json::Value>) -> Result<Self, FilterError> {
        Ok(filter.interpret())
    }

    fn normalize_dynamic_document(mut document: serde_json::Value) -> serde_json::Value {
        fn keep(value: &mut serde_json::Value) -> bool {
            match value {
                serde_json::Value::Object(map) => map.retain(|_, item| keep(item)),
                serde_json::Value::Array(items) if items.len() > 400 => return false,
                serde_json::Value::Array(items) => items.retain_mut(keep),
                _ => {}
            }
            true
        }
        if keep(&mut document) {
            document
        } else {
            serde_json::Value::Null
        }
    }
}

/// Canonical, serializable filter representation.
///
/// Use for serialization, runtime inspection, or translating between backends via
/// [`Filter::interpret`]. Prefer [`SearchFilter`] trait methods for writing queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Filter<V>
where
    V: std::fmt::Debug + Clone,
{
    Eq(String, V),
    Gt(String, V),
    Lt(String, V),
    And(Box<Self>, Box<Self>),
    Or(Box<Self>, Box<Self>),
}

impl<V> SearchFilter for Filter<V>
where
    V: std::fmt::Debug + Clone + Serialize + serde::de::DeserializeOwned,
{
    type Value = V;

    /// Select values where the entry at `key` is equal to `value`
    fn eq(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::Eq(key.as_ref().to_owned(), value)
    }

    /// Select values where the entry at `key` is greater than `value`
    fn gt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::Gt(key.as_ref().to_owned(), value)
    }

    /// Select values where the entry at `key` is less than `value`
    fn lt(key: impl AsRef<str>, value: Self::Value) -> Self {
        Self::Lt(key.as_ref().to_owned(), value)
    }

    /// Select values where the entry satisfies `self` *and* `rhs`
    fn and(self, rhs: Self) -> Self {
        Self::And(self.into(), rhs.into())
    }

    /// Select values where the entry satisfies `self` *or* `rhs`
    fn or(self, rhs: Self) -> Self {
        Self::Or(self.into(), rhs.into())
    }
}

impl<V> Filter<V>
where
    V: std::fmt::Debug + Clone,
{
    /// Converts this filter into a backend-specific filter type.
    pub fn interpret<F>(self) -> F
    where
        F: SearchFilter<Value = V>,
    {
        self.interpret_with(|v| v)
    }

    /// Converts this filter into a backend-specific filter type, converting
    /// each leaf value with `conv`.
    pub fn interpret_with<F, W>(self, conv: impl Fn(V) -> W + Copy) -> F
    where
        F: SearchFilter<Value = W>,
    {
        match self.try_interpret(|v| Ok::<W, std::convert::Infallible>(conv(v))) {
            Ok(filter) => filter,
            Err(never) => match never {},
        }
    }

    /// Converts this filter into a backend-specific filter type, converting
    /// each leaf value with `conv`. Fails on the first value that fails to convert.
    pub fn try_interpret<F, W, E>(self, conv: impl Fn(V) -> Result<W, E> + Copy) -> Result<F, E>
    where
        F: SearchFilter<Value = W>,
    {
        Ok(match self {
            Self::Eq(key, val) => F::eq(key, conv(val)?),
            Self::Gt(key, val) => F::gt(key, conv(val)?),
            Self::Lt(key, val) => F::lt(key, conv(val)?),
            Self::And(lhs, rhs) => F::and(lhs.try_interpret(conv)?, rhs.try_interpret(conv)?),
            Self::Or(lhs, rhs) => F::or(lhs.try_interpret(conv)?, rhs.try_interpret(conv)?),
        })
    }
}

impl Filter<serde_json::Value> {
    /// Tests whether a JSON document satisfies this filter.
    ///
    /// Looks up top-level object fields. Missing fields fail all leaves.
    /// Equality accepts numeric comparison or structural JSON equality; ordering
    /// compares only number, string, boolean, or null pairs of the same kind.
    /// `And` and `Or` short-circuit.
    pub fn satisfies(&self, value: &serde_json::Value) -> bool {
        use Filter::*;
        use serde_json::{Value, Value::*};
        use std::cmp::Ordering;

        fn compare_pair(l: &Value, r: &Value) -> Option<Ordering> {
            match (l, r) {
                (Number(l), Number(r)) => crate::json_utils::compare_numbers(l, r),
                (String(l), String(r)) => Some(l.cmp(r)),
                (Null, Null) => Some(Ordering::Equal),
                (Bool(l), Bool(r)) => Some(l.cmp(r)),
                _ => None,
            }
        }

        match self {
            // Numbers compare numerically so `5` matches `5.0`, consistent with
            // `Gt`/`Lt`; other JSON types fall back to structural equality so
            // strings/bools/arrays/objects still match exactly.
            Eq(k, v) => value
                .get(k)
                .is_some_and(|field| compare_pair(field, v) == Some(Ordering::Equal) || field == v),
            Gt(k, v) => value
                .get(k)
                .and_then(|field| compare_pair(field, v))
                .is_some_and(|ord| ord == Ordering::Greater),
            Lt(k, v) => value
                .get(k)
                .and_then(|field| compare_pair(field, v))
                .is_some_and(|ord| ord == Ordering::Less),
            And(l, r) => l.satisfies(value) && r.satisfies(value),
            Or(l, r) => l.satisfies(value) || r.satisfies(value),
        }
    }
}

#[cfg(test)]
mod tests;
