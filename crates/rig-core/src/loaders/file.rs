//! Lazy UTF-8 loading from filesystem paths or in-memory bytes.
//!
//! ```
//! use rig_core::loaders::FileLoader;
//!
//! let documents = FileLoader::from_bytes(b"hello".to_vec())
//!     .read().into_iter().collect::<Result<Vec<_>, _>>()?;
//! assert_eq!(documents, vec!["hello"]);
//! # Ok::<(), rig_core::loaders::file::FileLoaderError>(())
//! ```

use std::{fs, path::PathBuf, string::FromUtf8Error};

use thiserror::Error;

use super::Source;

#[derive(Error, Debug)]
pub enum FileLoaderError {
    #[error("Invalid glob pattern: {0}")]
    InvalidGlobPattern(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Pattern error: {0}")]
    PatternError(#[from] glob::PatternError),

    #[error("Glob error: {0}")]
    GlobError(#[from] glob::GlobError),

    #[error("String conversion error: {0}")]
    StringUtf8Error(#[from] FromUtf8Error),
}

impl Source<String, FileLoaderError> for PathBuf {
    fn open(self) -> Result<(impl Into<PathBuf>, String), FileLoaderError> {
        let doc = fs::read_to_string(&self)?;
        Ok((self, doc))
    }
}

impl Source<String, FileLoaderError> for Vec<u8> {
    fn open(self) -> Result<(impl Into<PathBuf>, String), FileLoaderError> {
        Ok(("<memory>", String::from_utf8(self)?))
    }
}

/// Iterator pipeline for loading UTF-8 documents. Reads happen synchronously
/// during iteration; per-item I/O and decoding errors are yielded unless filtered.
pub struct FileLoader<'a, T> {
    iterator: Box<dyn Iterator<Item = T> + 'a>,
}

#[allow(private_bounds)] // `Source` deliberately seals which states expose these methods
impl<'a, T: Source<String, FileLoaderError> + 'a> FileLoader<'a, T> {
    /// Decodes each input as UTF-8 during iteration, yielding I/O or decoding errors.
    ///
    /// ```no_run
    /// # use rig_core::loaders::FileLoader;
    /// # fn run() -> Result<(), Box<dyn std::error::Error>> {
    /// let content = FileLoader::with_glob("files/*.txt")?.read();
    /// for result in content {
    ///     match result {
    ///         Ok(content) => println!("{content}"),
    ///         Err(e) => eprintln!("Error reading file: {e}"),
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn read(self) -> FileLoader<'a, Result<String, FileLoaderError>> {
        FileLoader {
            iterator: Box::new(self.iterator.map(Source::load)),
        }
    }
    /// Decodes each input as UTF-8 and pairs it with its source path, yielding
    /// I/O or decoding errors. In-memory inputs use the path `<memory>`.
    ///
    /// ```no_run
    /// # use rig_core::loaders::FileLoader;
    /// # fn run() -> Result<(), Box<dyn std::error::Error>> {
    /// let content = FileLoader::with_glob("files/*.txt")?.read_with_path();
    /// for result in content {
    ///     match result {
    ///         Ok((path, content)) => println!("{path:?} {content}"),
    ///         Err(e) => eprintln!("Error reading file: {e}"),
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn read_with_path(self) -> FileLoader<'a, Result<(PathBuf, String), FileLoaderError>> {
        FileLoader {
            iterator: Box::new(self.iterator.map(Source::load_with_path)),
        }
    }
}

loader_scaffold!(FileLoader, FileLoaderError, dir: files_only);
loader_from_bytes!(FileLoader);

#[cfg(test)]
mod tests;
