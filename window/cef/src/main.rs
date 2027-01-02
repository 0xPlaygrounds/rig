//! Rig's page in a window of its own, drawn by Chromium. It opens the address it is given
//! and nothing else, and knows nothing of agents. Closing it ends nothing.
//!
//! Chromium starts this program again for each of its processes.

use std::cell::RefCell;
use std::process::ExitCode;

use cef::{args::Args, *};
use url::Url;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("rig-window-cef: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let _ = api_hash(sys::CEF_API_VERSION_LAST, 0);
    let args = Args::new();
    let line = args.as_cmd_line().ok_or("no command line")?;
    let kind = CefString::from("type");
    let mut app = RigApp::new(RefCell::new(None));
    let code = execute_process(
        Some(args.as_main_args()),
        Some(&mut app),
        std::ptr::null_mut(),
    );
    if line.has_switch(Some(&kind)) == 1 {
        return Ok(u8::try_from(code).map_or(ExitCode::FAILURE, ExitCode::from));
    }
    if smoke() {
        return smoke_test(args.as_main_args(), &mut app);
    }
    address()?;
    let home = std::env::var("RIG_HOME").map_err(|_| "RIG_HOME is not set")?;
    let settings = Settings {
        // Without it the program has to be owned by root, or the kernel has to allow namespaces.
        no_sandbox: std::env::var_os("RIG_WINDOW_NO_SANDBOX").is_some().into(),
        root_cache_path: CefString::from(format!("{home}/window").as_str()),
        background_color: 0xFF05_0404,
        log_severity: LogSeverity::ERROR,
        ..Default::default()
    };
    if initialize(
        Some(args.as_main_args()),
        Some(&settings),
        Some(&mut app),
        std::ptr::null_mut(),
    ) != 1
    {
        return Err("Chromium did not start".to_owned());
    }
    run_message_loop();
    shutdown();
    Ok(ExitCode::SUCCESS)
}

/// Whether it is only to say that Chromium starts here, without a window.
fn smoke() -> bool {
    std::env::args().any(|arg| arg == "--smoke")
}

/// What the page of the smoke test does: script that gets compiled, and a picture.
const SMOKE: &str = "data:text/html,<body style='background:rgb(5,4,4)'><canvas id=c></canvas><script>\
let n=0;for(let i=0;i<3e7;i++)n=(n+i*7)%25251;const p=c.getContext('2d');p.fillRect(0,0,9,9);\
document.title='ran '+n+' '+p.getImageData(1,1,1,1).data[3]</script>";

static SAID: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
static PAINTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn smoke_test(args: &MainArgs, app: &mut App) -> Result<ExitCode, String> {
    let began = std::time::Instant::now();
    let home = std::env::temp_dir().join(format!("rig-window-smoke-{}", std::process::id()));
    let settings = Settings {
        no_sandbox: i32::from(std::env::var_os("RIG_WINDOW_NO_SANDBOX").is_some()),
        windowless_rendering_enabled: 1,
        root_cache_path: CefString::from(home.to_string_lossy().as_ref()),
        ..Default::default()
    };
    if initialize(Some(args), Some(&settings), Some(app), std::ptr::null_mut()) != 1 {
        return Err("Chromium did not start".to_owned());
    }
    let started = began.elapsed().as_millis();
    let window = WindowInfo {
        windowless_rendering_enabled: 1,
        runtime_style: RuntimeStyle::ALLOY,
        ..Default::default()
    };
    let mut client = SmokeClient::new();
    browser_host_create_browser(
        Some(&window),
        Some(&mut client),
        Some(&CefString::from(SMOKE)),
        Some(&BrowserSettings::default()),
        None,
        None,
    );
    let said = loop {
        do_message_loop_work();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let said = SAID.lock().ok().and_then(|said| said.clone());
        let painted = PAINTED.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(said) = said.filter(|_| painted > 0) {
            break Some(said);
        }
        if began.elapsed().as_secs() > 45 {
            break None;
        }
    };
    let why = said
        .is_none()
        .then_some("its page did not run and paint in 45 s");
    println!(
        "{{\"smoke\":{{\"why\":{},\"page\":{},\"started_ms\":{started},\"painted_ms\":{}}}}}",
        why.map_or("null".to_owned(), |why| format!("\"{why}\"")),
        said.map_or("null".to_owned(), |said| format!("\"{said}\"")),
        began.elapsed().as_millis(),
    );
    let _ = std::fs::remove_dir_all(home);
    // Not a shutdown: this is over, and its processes go with it.
    std::process::exit(i32::from(why.is_some()));
}

wrap_client! {
    struct SmokeClient;

    impl Client {
        fn display_handler(&self) -> Option<DisplayHandler> {
            Some(SmokeTitle::new())
        }

        fn render_handler(&self) -> Option<RenderHandler> {
            Some(SmokePaint::new())
        }
    }
}

wrap_display_handler! {
    struct SmokeTitle;

    impl DisplayHandler {
        fn on_title_change(&self, _browser: Option<&mut Browser>, title: Option<&CefString>) {
            let title = title.map(|title| title.to_string()).unwrap_or_default();
            if title.starts_with("ran ")
                && let Ok(mut said) = SAID.lock()
            {
                *said = Some(title);
            }
        }
    }
}

wrap_render_handler! {
    struct SmokePaint;

    impl RenderHandler {
        fn view_rect(&self, _browser: Option<&mut Browser>, rect: Option<&mut Rect>) {
            if let Some(rect) = rect {
                (rect.width, rect.height) = (640, 400);
            }
        }

        fn on_paint(
            &self,
            _browser: Option<&mut Browser>,
            _kind: PaintElementType,
            _dirty: Option<&[Rect]>,
            _pixels: *const u8,
            _width: i32,
            _height: i32,
        ) {
            PAINTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// The page of this machine, and no other.
fn address() -> Result<Url, String> {
    let given = std::env::args().next_back().unwrap_or_default();
    let url = Url::parse(&given).map_err(|why| format!("no address of a page: {why}"))?;
    match url.host_str() {
        Some("127.0.0.1") => Ok(url),
        _ => Err("only the page of this machine is shown".to_owned()),
    }
}

wrap_app! {
    struct RigApp {
        client: RefCell<Option<Client>>,
    }

    impl App {
        fn on_before_command_line_processing(&self, _kind: Option<&CefString>, line: Option<&mut CommandLine>) {
            let Some(line) = line else { return };
            for name in ["disable-background-networking", "disable-component-update", "disable-sync", "no-first-run", "disable-extensions"] {
                line.append_switch(Some(&CefString::from(name)));
            }
            if smoke() {
                let [name, value] = ["ozone-platform", "headless"].map(CefString::from);
                line.append_switch_with_value(Some(&name), Some(&value));
            } else if std::env::var_os("WAYLAND_DISPLAY").is_some() {
                let [name, value] = ["ozone-platform", "wayland"].map(CefString::from);
                line.append_switch_with_value(Some(&name), Some(&value));
                line.append_switch(Some(&CefString::from("enable-wayland-ime")));
            }
            let [name, value] = ["password-store", "basic"].map(CefString::from);
            line.append_switch_with_value(Some(&name), Some(&value));
        }

        fn browser_process_handler(&self) -> Option<BrowserProcessHandler> {
            Some(Started::new(self.client.clone()))
        }
    }
}

wrap_browser_process_handler! {
    struct Started {
        client: RefCell<Option<Client>>,
    }

    impl BrowserProcessHandler {
        fn on_context_initialized(&self) {
            if smoke() {
                return;
            }
            let Ok(url) = address() else { return };
            let mut client = RigClient::new(url.port());
            *self.client.borrow_mut() = Some(client.clone());
            let url = CefString::from(url.as_str());
            let settings = BrowserSettings { background_color: 0xFF05_0404, ..Default::default() };
            let mut views = Views::new(RuntimeStyle::ALLOY);
            let view = browser_view_create(Some(&mut client), Some(&url), Some(&settings), None, None, Some(&mut views));
            let mut window = RigWindow::new(RefCell::new(view));
            window_create_top_level(Some(&mut window));
        }
    }
}

wrap_browser_view_delegate! {
    struct Views {
        style: RuntimeStyle,
    }

    impl ViewDelegate {}

    impl BrowserViewDelegate {
        fn browser_runtime_style(&self) -> RuntimeStyle {
            self.style
        }
    }
}

wrap_window_delegate! {
    struct RigWindow {
        view: RefCell<Option<BrowserView>>,
    }

    impl ViewDelegate {
        fn preferred_size(&self, _view: Option<&mut View>) -> Size {
            Size { width: 1280, height: 800 }
        }
    }

    impl PanelDelegate {}

    impl WindowDelegate {
        fn on_window_created(&self, window: Option<&mut Window>) {
            let view = self.view.borrow();
            let (Some(window), Some(view)) = (window, view.as_ref()) else { return };
            window.set_title(Some(&CefString::from("Rig")));
            window.add_child_view(Some(&mut View::from(view)));
            window.show();
            view.request_focus();
        }

        fn on_window_destroyed(&self, _window: Option<&mut Window>) {
            *self.view.borrow_mut() = None;
        }

        fn can_close(&self, _window: Option<&mut Window>) -> i32 {
            let host = self.view.borrow().as_ref().and_then(|view| view.browser()?.host());
            host.map_or(1, |host| host.try_close_browser())
        }

        fn window_runtime_style(&self) -> RuntimeStyle {
            RuntimeStyle::ALLOY
        }
    }
}

wrap_client! {
    struct RigClient {
        port: Option<u16>,
    }

    impl Client {
        fn life_span_handler(&self) -> Option<LifeSpanHandler> {
            Some(Life::new())
        }

        fn request_handler(&self) -> Option<RequestHandler> {
            Some(Requests::new(self.port))
        }

        fn context_menu_handler(&self) -> Option<ContextMenuHandler> {
            None
        }
    }
}

wrap_life_span_handler! {
    struct Life;

    impl LifeSpanHandler {
        fn on_before_close(&self, _browser: Option<&mut Browser>) {
            quit_message_loop();
        }
    }
}

wrap_request_handler! {
    struct Requests {
        port: Option<u16>,
    }

    impl RequestHandler {
        /// Only Rig's own page, and the versions of it that it shows in frames.
        fn on_before_browse(
            &self,
            _browser: Option<&mut Browser>,
            _frame: Option<&mut Frame>,
            request: Option<&mut Request>,
            _user_gesture: i32,
            _is_redirect: i32,
        ) -> i32 {
            let url = request.map(|it| CefString::from(&it.url()).to_string());
            let url = url.and_then(|url| Url::parse(&url).ok());
            let ours = url.is_some_and(|url| {
                let host = url.host_str().unwrap_or_default();
                url.scheme() == "http" && url.port() == self.port && (host == "127.0.0.1" || host.ends_with(".localhost"))
            });
            i32::from(!ours)
        }

        fn on_render_process_terminated(
            &self,
            browser: Option<&mut Browser>,
            _status: TerminationStatus,
            _code: i32,
            _text: Option<&CefString>,
        ) {
            if let Some(browser) = browser {
                browser.reload();
            }
        }
    }
}
