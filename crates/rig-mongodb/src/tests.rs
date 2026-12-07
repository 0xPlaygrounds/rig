use super::{
    MongoDbSearchFilter, SearchIndex, SearchParams, embedded_document, search_bounds,
    search_pipeline,
};
use anyhow::Context;
use mongodb::bson::{self, Bson, Document, doc};
use rig_core::embeddings::Embedding;
use rig_core::vector_store::request::{SearchFilter, VectorSearchRequest};

/// Atlas lists `filter` fields with only a type and a path, in any order
/// relative to the vector field.
#[test]
fn index_with_filter_fields_selects_its_vector_field() -> anyhow::Result<()> {
    let index: SearchIndex = bson::from_document(doc! {
        "id": "index-1",
        "name": "vector_index",
        "type": "vectorSearch",
        "status": "READY",
        "queryable": true,
        "latestDefinition": { "fields": [
            { "type": "filter", "path": "tenant" },
            { "type": "vector", "path": "embedding", "numDimensions": 3, "similarity": "cosine" },
        ] },
    })?;
    let path = index.latest_definition.vector_path()?;
    anyhow::ensure!(path == "embedding", "selected {path}");
    Ok(())
}

/// A search's `$vectorSearch` stage body, and all its stages.
type Searched = anyhow::Result<(Document, Vec<Document>)>;

fn searched(params: SearchParams, threshold: Option<f64>) -> Searched {
    let mut request = VectorSearchRequest::builder().query("q").samples(3);
    request = request.filter(MongoDbSearchFilter::eq("tenant", "a".into()));
    if let Some(threshold) = threshold {
        request = request.threshold(threshold);
    }
    let project = doc! { "$project": { "features": 0 } };
    let (search, request) = (("idx", "features"), request.build());
    let bounds = search_bounds(&params, request.samples())?;
    let stages = search_pipeline(search, bounds, vec![0.5], &request, project);
    let search = stages.first().context("no stages")?;
    Ok((search.get_document("$vectorSearch")?.clone(), stages))
}

/// A threshold is matched once `$addFields` has made the score.
#[test]
fn a_threshold_is_matched_on_the_score_once_it_exists() -> anyhow::Result<()> {
    let (search, stages) = searched(SearchParams::new(), Some(0.8))?;
    anyhow::ensure!(search.get_document("filter")? == &doc! { "tenant": "a" });
    anyhow::ensure!(search.get_str("path")? == "features" && search.get_i32("limit")? == 3);
    let names: Vec<_> = stages.iter().flat_map(Document::keys).collect();
    let expected = ["$vectorSearch", "$addFields", "$match", "$project"];
    let matched = doc! { "$match": { "score": { "$gte": 0.8 } } };
    anyhow::ensure!(
        names == expected && stages.get(2) == Some(&matched),
        "{stages:?}"
    );
    anyhow::ensure!(searched(SearchParams::new(), None)?.1.len() == 3);
    Ok(())
}

/// Only an approximate search sends a candidate count, the one set or ten
/// times the limit, and a count the stage cannot hold or that is under the
/// limit is an error.
#[test]
fn only_an_approximate_search_sends_a_candidate_count_in_range() -> anyhow::Result<()> {
    let new = SearchParams::new;
    for (params, candidates) in [
        (new().exact(true).num_candidates(50), None),
        (new(), Some(30)),
        (new().exact(false).num_candidates(7), Some(7)),
    ] {
        let (search, _) = searched(params, None)?;
        let exact = search.get_bool("exact")?;
        anyhow::ensure!(exact == candidates.is_none(), "{search}");
        anyhow::ensure!(search.get("numCandidates") == candidates.map(Bson::Int32).as_ref());
    }
    let most = u64::from(u32::MAX);
    anyhow::ensure!(search_bounds(&new(), most + 1).is_err());
    anyhow::ensure!(search_bounds(&new(), most).is_err());
    anyhow::ensure!(search_bounds(&new().num_candidates(9), most).is_err());
    let all = new().num_candidates(u32::MAX);
    anyhow::ensure!(search_bounds(&all, most)? == (u32::MAX, Some(u32::MAX)));
    anyhow::ensure!(search_bounds(&new().exact(true), most)? == (u32::MAX, None));
    anyhow::ensure!(search_bounds(&new().num_candidates(2), 3).is_err());
    anyhow::ensure!(search_bounds(&new().num_candidates(3), 3)? == (3, Some(3)));
    let exact = new().exact(true).num_candidates(2);
    anyhow::ensure!(search_bounds(&exact, 3)? == (3, None));
    Ok(())
}

/// The vector is stored at the indexed path, its dots as nesting, and never
/// over a field already stored nor at a path with an empty segment.
#[test]
fn the_vector_is_stored_at_the_indexed_path() -> anyhow::Result<()> {
    let stored = |path: &str| {
        let (document, vec) = ("text".to_owned(), vec![0.5, 0.25]);
        let embedding = Embedding { document, vec };
        embedded_document(path, doc! { "title": "t" }.into(), embedding)
    };
    let vector = [Bson::Double(0.5), Bson::Double(0.25)];
    let top = stored("features")?;
    anyhow::ensure!(top.get_array("features")? == &vector, "{top}");
    anyhow::ensure!(!top.contains_key("embedding") && top.get_str("embedded_text")? == "text");
    let nested = stored("vectors.text")?;
    anyhow::ensure!(nested.get_document("vectors")?.get_array("text")? == &vector);
    let beside = stored("document.vector")?;
    let inside = beside.get_document("document")?;
    anyhow::ensure!(inside.get_array("vector")? == &vector && inside.get_str("title")? == "t");
    anyhow::ensure!(stored("embedded_text.vector").is_err());
    for taken in ["document", "embedded_text", "document.title"] {
        let refused = stored(taken).err().map(|error| error.to_string());
        let refused = refused.unwrap_or_default();
        anyhow::ensure!(refused.contains("already has"), "{taken}: {refused}");
    }
    for path in ["", ".", "a..b", ".a", "a."] {
        let refused = stored(path).err().map(|error| error.to_string());
        let refused = refused.unwrap_or_default();
        anyhow::ensure!(refused.contains("empty segment"), "{path}: {refused}");
    }
    Ok(())
}
