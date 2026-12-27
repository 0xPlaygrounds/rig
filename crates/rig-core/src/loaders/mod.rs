//! Local document loaders for model and embedding input, with optional error skipping.
//! [`FileLoader`] reads paths or bytes. The `pdf` and `epub` features enable
//! extraction by page or chapter with source numbering.
//!
//! ```
//! use rig_core::loaders::FileLoader;
//!
//! let documents: Vec<_> = FileLoader::from_bytes(b"document".to_vec()).into_iter().collect();
//! assert_eq!(documents.len(), 1);
//! ```

use std::path::PathBuf;

/// Why a document could not be loaded.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum LoaderError {
    /// A file or directory could not be read.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
    /// The glob pattern is not one.
    #[error("Pattern error: {0}")]
    Pattern(#[from] glob::PatternError),
    /// A path the glob matched could not be read.
    #[error("Glob error: {0}")]
    Glob(#[from] glob::GlobError),
    /// The document is not UTF-8.
    #[error("String conversion error: {0}")]
    Utf8(#[from] std::string::FromUtf8Error),
    /// The PDF does not parse, or has a page with no readable text.
    #[cfg(feature = "pdf")]
    #[error("PDF error: {0}")]
    Pdf(#[from] lopdf::Error),
    /// The EPUB does not parse.
    #[cfg(feature = "epub")]
    #[error("EPUB error: {0}")]
    Epub(#[from] ::epub::doc::DocError),
    /// The [`TextProcessor`] refused a chapter.
    #[cfg(feature = "epub")]
    #[error("Text processor error: {0}")]
    Text(
        #[cfg(not(target_family = "wasm"))]
        #[source]
        Box<dyn std::error::Error + Send + Sync>,
        #[cfg(target_family = "wasm")]
        #[source]
        Box<dyn std::error::Error>,
    ),
}

trait Source<D>: Sized {
    fn open(self) -> Result<(impl Into<PathBuf>, D), LoaderError>;

    fn load(self) -> Result<D, LoaderError> {
        self.open().map(|(_, doc)| doc)
    }

    fn load_with_path(self) -> Result<(PathBuf, D), LoaderError> {
        let (path, doc) = self.open()?;
        Ok((path.into(), doc))
    }
}

impl<D, T: Source<D>> Source<D> for Result<T, LoaderError> {
    fn open(self) -> Result<(impl Into<PathBuf>, D), LoaderError> {
        self?.open()
    }
}

#[cfg(any(feature = "pdf", feature = "epub"))]
fn successful(
    (path, items): (PathBuf, Vec<(usize, Result<String, LoaderError>)>),
) -> (PathBuf, Vec<(usize, String)>) {
    let items = items
        .into_iter()
        .filter_map(|(index, text)| Some((index, text.ok()?)))
        .collect();
    (path, items)
}

/// The `with_dir` doc line matching each `loader_dir_entries!` kind.
macro_rules! loader_dir_doc {
    (files_only) => {
        "Creates a new loader on all files within a directory (ignores subdirectories)."
    };
    (all_entries) => {
        "Creates a new loader on all entries within a directory. Entries are not \
         filtered: a non-file entry's path is yielded too and surfaces as an error \
         when loaded."
    };
}

/// Expands to the directory-entry iterator used by a loader's `with_dir`.
///
/// - `files_only`: skips unreadable entries and non-files (the [`file::FileLoader`]
///   behavior).
/// - `all_entries`: yields every entry's path, surfacing entry errors as items
///   (the pdf/epub behavior).
macro_rules! loader_dir_entries {
    (files_only, $entries:expr) => {
        $entries.filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.is_file() { Some(Ok(path)) } else { None }
        })
    };
    (all_entries, $entries:expr) => {
        $entries.map(|entry| Ok(entry.map_err(LoaderError::Io)?.path()))
    };
}

/// Generates the shared typestate plumbing for a loader struct with a boxed
/// `iterator` field: its `IntoIterator` impl, `ignore_errors` on `Result`
/// states, and the `with_glob`/`with_dir` constructors. Pass `extra: P` for
/// loaders carrying an extra type parameter held in a `_processor:
/// PhantomData<P>` field.
macro_rules! loader_scaffold {
    ($Loader:ident, dir: $dir_kind:ident $(, extra: $P:ident)?) => {
        impl<'a, T $(, $P)?> IntoIterator for $Loader<'a, T $(, $P)?> {
            type Item = T;
            type IntoIter = Box<dyn Iterator<Item = T> + 'a>;

            fn into_iter(self) -> Self::IntoIter {
                self.iterator
            }
        }

        impl<'a, T: 'a $(, $P)?> $Loader<'a, Result<T, LoaderError> $(, $P)?> {
            /// Discards error items and yields unwrapped successful values.
            pub fn ignore_errors(self) -> $Loader<'a, T $(, $P)?> {
                $Loader {
                    iterator: Box::new(self.iterator.filter_map(|res| res.ok())),
                    $(_processor: std::marker::PhantomData::<$P>,)?
                }
            }
        }

        impl<'a $(, $P)?> $Loader<'a, Result<std::path::PathBuf, LoaderError> $(, $P)?> {
            /// Creates a loader over glob matches. Invalid patterns fail immediately;
            /// traversal errors are yielded during iteration.
            pub fn with_glob(
                pattern: &str,
            ) -> Result<$Loader<'_, Result<std::path::PathBuf, LoaderError> $(, $P)?>, LoaderError> {
                let paths = ::glob::glob(pattern)?;
                Ok($Loader {
                    iterator: Box::new(paths.map(|path| path.map_err(LoaderError::Glob))),
                    $(_processor: std::marker::PhantomData::<$P>,)?
                })
            }

            #[doc = loader_dir_doc!($dir_kind)]
            pub fn with_dir(
                directory: &str,
            ) -> Result<$Loader<'_, Result<std::path::PathBuf, LoaderError> $(, $P)?>, LoaderError> {
                let entries = std::fs::read_dir(directory)?;
                Ok($Loader {
                    iterator: Box::new(loader_dir_entries!($dir_kind, entries)),
                    $(_processor: std::marker::PhantomData::<$P>,)?
                })
            }
        }
    };
}

/// Generates the byte-ingestion constructors for a loader (file and pdf).
macro_rules! loader_from_bytes {
    ($Loader:ident) => {
        impl<'a> $Loader<'a, Vec<u8>> {
            /// Ingest a document as a byte array.
            pub fn from_bytes(bytes: Vec<u8>) -> $Loader<'a, Vec<u8>> {
                $Loader {
                    iterator: Box::new(std::iter::once(bytes)),
                }
            }

            /// Ingest multiple byte arrays.
            pub fn from_bytes_multi(bytes_vec: Vec<Vec<u8>>) -> $Loader<'a, Vec<u8>> {
                $Loader {
                    iterator: Box::new(bytes_vec.into_iter()),
                }
            }
        }
    };
}

pub mod file;

pub use file::FileLoader;

// Test-only helpers for resolving on-disk fixtures in a CWD-independent way.
// Gated to the features whose tests use them so it never warns as dead code.
#[cfg(all(test, any(feature = "pdf", feature = "epub")))]
mod test_fixtures;

#[cfg(feature = "pdf")]
#[cfg_attr(docsrs, doc(cfg(feature = "pdf")))]
pub mod pdf;

#[cfg(feature = "pdf")]
pub use pdf::PdfFileLoader;

#[cfg(feature = "epub")]
#[cfg_attr(docsrs, doc(cfg(feature = "epub")))]
pub mod epub;

#[cfg(feature = "epub")]
pub use epub::{EpubFileLoader, RawTextProcessor, StripXmlProcessor, TextProcessor};
