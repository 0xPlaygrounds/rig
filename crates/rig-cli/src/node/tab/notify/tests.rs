#[test]
fn a_name_cannot_format_a_notification_or_add_a_link() {
    let name = r#"<b>tea</b> & <a href="https://example.org/">coffee</a>"#;
    let message = format!("office / {name} finished.");
    let command = super::notification(&message);
    #[cfg(not(target_os = "macos"))]
    let expected = r#"office / &lt;b&gt;tea&lt;/b&gt; &amp; &lt;a href="https://example.org/"&gt;coffee&lt;/a&gt; finished."#;
    #[cfg(target_os = "macos")]
    let expected = message.as_str();
    assert!(command.get_args().any(|arg| arg == expected));
}
