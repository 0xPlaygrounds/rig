use super::*;

fn need<T>(value: Option<T>, what: &str) -> T {
    assert!(value.is_some(), "{what}");
    value.unwrap_or_else(|| std::process::abort())
}

#[test]
fn an_idle_desktop_waits_and_a_replacement_does_not_reuse_the_cursor() {
    let screen = Screen::default();
    screen.show(vec![1, 2, 3, 255], [1, 1]);
    let first = need(screen.after(0), "first picture");
    let start = std::time::Instant::now();
    assert_eq!(
        screen.after(first.frame).map(|p| p.frame),
        Some(first.frame)
    );
    assert!(start.elapsed() >= Duration::from_millis(950));
    let next = Screen::default();
    next.show(vec![3, 2, 1, 255], [1, 1]);
    assert!(
        next.after(first.frame)
            .is_some_and(|p| p.frame != first.frame)
    );
}

#[test]
fn noisy_pixels_fit_the_link_as_one_png() {
    let mut seed = 1u32;
    let pixels = (0..1280 * 800 * 4)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    let image = encode(&Picture::new(pixels, [1280, 800])).unwrap_or_default();
    assert!(image.starts_with("iVBOR") && image.len() <= 500 * 1024);
}

#[test]
fn the_socket_only_shows_the_named_agent_of_this_run_and_skips_intermediate_frames() {
    let runtime = need(
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok(),
        "runtime",
    );
    runtime.block_on(async {
        let screens = Arc::new(Mutex::new(HashMap::new()));
        let screen = Arc::new(Screen::default());
        lock(&screens).insert("chosen".into(), Arc::downgrade(&screen));
        let request = |body: &'static [u8]| {
            let screens = screens.clone();
            async move {
                let (mut client, server) = need(UnixStream::pair().ok(), "pair");
                assert!(client.write_all(body).await.is_ok());
                assert!(client.shutdown().await.is_ok());
                let _ = answer(server, &screens, "live").await;
                let mut bytes = Vec::new();
                assert!(client.read_to_end(&mut bytes).await.is_ok());
                bytes
            }
        };
        screen.show(vec![0; 4], [1, 1]);
        assert!(request(br#"["old","chosen",0]"#).await.is_empty());
        assert!(request(br#"["live","other",0]"#).await.is_empty());
        screen.show(vec![1; 4], [1, 1]);
        screen.show(vec![2; 4], [1, 1]);
        let bytes = request(br#"["live","chosen",0]"#).await;
        let now = need(screen.picture().ok(), "latest picture");
        assert!(bytes.starts_with(&now.frame.to_le_bytes()));
        assert!(bytes.ends_with(need(encode(&now), "encoded").as_bytes()));
        drop(screen);
        assert!(request(br#"["live","chosen",0]"#).await.is_empty());
    });
}
