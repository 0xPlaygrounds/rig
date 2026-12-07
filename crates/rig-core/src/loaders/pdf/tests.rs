use crate::loaders::test_fixtures::{fixture_glob, fixture_path};

use super::PdfFileLoader;

#[test]
fn test_pdf_loader() {
    let glob = fixture_glob("*.pdf");
    let loader = PdfFileLoader::with_glob(&glob).unwrap();
    let actual = loader
        .load_with_path()
        .ignore_errors()
        .by_page()
        .ignore_errors()
        .into_iter()
        .collect::<Vec<_>>();

    let mut actual = actual
        .into_iter()
        .map(|result| {
            let (path, pages) = result;
            pages.iter().for_each(|(page_no, content)| {
                println!("{path:?} Page {page_no}: {content:?}");
            });
            (path, pages)
        })
        .collect::<Vec<_>>();

    let mut expected = vec![
        (
            fixture_path("dummy.pdf"),
            vec![(0, "Test\nPDF\nDocument\n".to_string())],
        ),
        (
            fixture_path("file-id-verifiers.pdf"),
            vec![
                (0, "rig-file-id-page-one-verifier-3a91\n".to_string()),
                (1, "rig-file-id-page-two-verifier-8c27\n".to_string()),
                (2, "rig-file-id-page-three-verifier-f54e\n".to_string()),
            ],
        ),
        (
            fixture_path("pages.pdf"),
            vec![
                (0, "Page\n1\n".to_string()),
                (1, "Page\n2\n".to_string()),
                (2, "Page\n3\n".to_string()),
            ],
        ),
    ];

    actual.sort();
    expected.sort();

    assert!(!actual.is_empty());
    assert!(expected == actual);
}

#[test]
fn test_pdf_loader_bytes() {
    // this should never fail!
    let bytes = std::fs::read(fixture_path("dummy.pdf")).unwrap();

    let loader = PdfFileLoader::from_bytes(bytes);

    let actual = loader
        .load()
        .ignore_errors()
        .by_page()
        .ignore_errors()
        .into_iter()
        .collect::<Vec<_>>();

    assert_eq!(actual.len(), 1);
    assert_eq!(actual, vec!["Test\nPDF\nDocument\n".to_string()]);

    // this should never fail!
    let bytes = std::fs::read(fixture_path("pages.pdf")).unwrap();

    let loader = PdfFileLoader::from_bytes(bytes);

    let actual = loader
        .load()
        .ignore_errors()
        .by_page()
        .ignore_errors()
        .into_iter()
        .collect::<Vec<_>>();

    assert_eq!(actual.len(), 3);
    assert_eq!(
        actual,
        vec![
            "Page\n1\n".to_string(),
            "Page\n2\n".to_string(),
            "Page\n3\n".to_string(),
        ]
    );
}

#[test]
fn test_pdf_loader_bytes_multi() {
    let dummy = std::fs::read(fixture_path("dummy.pdf")).unwrap();
    let pages = std::fs::read(fixture_path("pages.pdf")).unwrap();

    let loader = PdfFileLoader::from_bytes_multi(vec![dummy, pages]);

    let actual = loader
        .load()
        .ignore_errors()
        .by_page()
        .ignore_errors()
        .into_iter()
        .collect::<Vec<_>>();

    assert_eq!(
        actual,
        vec![
            "Test\nPDF\nDocument\n".to_string(),
            "Page\n1\n".to_string(),
            "Page\n2\n".to_string(),
            "Page\n3\n".to_string(),
        ]
    );
}

/// A whole read is decided by its first unreadable page, so page text is
/// extracted on demand: asking for the first page's result reads no other,
/// and a whole read extracts nothing past the page that failed.
#[test]
fn a_whole_read_stops_at_the_first_unreadable_page() {
    let mut doc = lopdf::Document::load(fixture_path("pages.pdf")).unwrap();
    let first = doc.page_iter().next().unwrap();
    for content in doc.get_page_contents(first) {
        let stream = doc
            .get_object_mut(content)
            .unwrap()
            .as_stream_mut()
            .unwrap();
        stream.dict.remove(b"Filter");
        stream.set_plain_content(b"BT Tf ET".to_vec());
    }

    let mut pages = super::page_texts(&doc);
    assert!(matches!(pages.next(), Some((0, Err(_)))));
    assert!(matches!(pages.next(), Some((1, Ok(text))) if text == "Page\n2\n"));
    assert!(super::all_text(&doc).is_err());

    assert_eq!(doc.get_pages().len(), 3);
    let extracted = std::cell::Cell::new(0);
    let counting = |page| {
        extracted.set(extracted.get() + 1);
        doc.extract_text(&[page])
    };

    let mut pages = super::page_texts_with(&doc, counting);
    assert!(matches!(pages.next(), Some((0, Err(_)))));
    assert_eq!(extracted.get(), 1);

    extracted.set(0);
    assert!(super::all_text_with(&doc, counting).is_err());
    assert_eq!(extracted.get(), 1);
}
