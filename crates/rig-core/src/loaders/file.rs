//! Lazy UTF-8 loading from filesystem paths or in-memory bytes.
//!
//! ```
//! use rig_core::loaders::FileLoader;
//!
//! let documents = FileLoader::from_bytes(b"hello".to_vec())
//!     .read().into_iter().collect::<Result<Vec<_>, _>>()?;
//! assert_eq!(documents, vec!["hello"]);
//! # Ok::<(), rig_core::loaders::LoaderError>(())
//! ```

use std::{fs, path::PathBuf};

use super::{LoaderError, Source};

impl Source<String> for PathBuf {
    fn open(self) -> Result<(impl Into<PathBuf>, String), LoaderError> {
        let doc = fs::read_to_string(&self)?;
        Ok((self, doc))
    }
}

impl Source<String> for Vec<u8> {
    fn open(self) -> Result<(impl Into<PathBuf>, String), LoaderError> {
        Ok(("<memory>", String::from_utf8(self)?))
    }
}

/// Iterator pipeline for loading UTF-8 documents. Reads happen synchronously
/// during iteration; per-item I/O and decoding errors are yielded unless filtered.
pub struct FileLoader<'a, T> {
    iterator: Box<dyn Iterator<Item = T> + 'a>,
}

#[allow(private_bounds)] // `Source` deliberately seals which states expose these methods
impl<'a, T: Source<String> + 'a> FileLoader<'a, T> {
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
    pub fn read(self) -> FileLoader<'a, Result<String, LoaderError>> {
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
    pub fn read_with_path(self) -> FileLoader<'a, Result<(PathBuf, String), LoaderError>> {
        FileLoader {
            iterator: Box::new(self.iterator.map(Source::load_with_path)),
        }
    }
}

loader_scaffold!(FileLoader, dir: files_only);
loader_from_bytes!(FileLoader);

#[cfg(test)]
mod tests;
