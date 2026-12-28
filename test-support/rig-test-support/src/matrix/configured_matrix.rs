//! Shared matrix execution for suites that pass each row its configured cell.

/// Run the declared cell through the wire and retain its complete observation assertions.
#[macro_export]
macro_rules! configured_matrix_case {
    ($(#[$attribute:meta])* $name:ident, $wrapper:path, $scenario:literal, configured, $cell:expr) => {
        $(#[$attribute])*
        async fn $name() -> Result<()> {
            const SCENARIO: &str = $scenario;
            let cell = $cell;
            let observed = Arc::new(Mutex::new(None));
            let capture = Arc::clone(&observed);
            $wrapper($scenario, |client| async move {
                run_cell(client, cell, capture).await
            })
            .await?;
            assert_cell(SCENARIO, cell, observed);
            Ok(())
        }
    };
}

pub use configured_matrix_case;
