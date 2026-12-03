//! Model listing: one call per page, and [`Model::list`] to follow the
//! cursors.
//!
//! ```
//! use rig_core::model::ModelList;
//!
//! let page = ModelList { data: Vec::new(), next: None };
//! assert!(page.next.is_none());
//! ```

use super::Whole;
use crate::driver::{Model, Transport};
use crate::error::ProviderError;
use crate::model::ModelList;
use crate::wire::{Call, Free, Operation, Wire};

/// Lists provider models, one page per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelListing;

impl Operation for ModelListing {
    /// The cursor of the page to read: `None` for the first.
    type Request = Option<String>;
    type Event = std::convert::Infallible;
    type End = ModelList;
    type Response = ModelList;
    type Fold = Whole<Self>;
    type Emit = Free;

    fn fold(_request: &Self::Request, _call: &mut Call<'_>) -> Self::Fold {
        Whole::new()
    }
}

impl<W, T> Model<W, T>
where
    W: Wire<Op = ModelListing>,
    T: Transport<W>,
{
    /// Every model the provider lists, every page followed in order.
    ///
    /// A failed page names the provider and its request path. Paging stops
    /// at a cursor that repeats the one just answered, and after a bounded
    /// number of pages.
    pub async fn list(&self) -> Result<ModelList, ProviderError> {
        let provider = self.name();
        let pages = crate::driver::follow_cursors(provider, "model_listing", |cursor| async move {
            let page = self
                .call_routed(cursor, http::Extensions::new())
                .await
                .map_err(|(error, path)| {
                    crate::model::listing::with_route(error, provider, &path)
                })?;
            Ok((page.data, page.next))
        })
        .await?;
        Ok(ModelList::new(pages.into_iter().flatten().collect()))
    }
}

#[cfg(test)]
mod tests;
