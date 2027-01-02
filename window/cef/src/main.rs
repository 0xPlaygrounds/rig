//! Rig's page in a window of its own, drawn by Chromium. It asks the node of this home for
//! the page, as `rig node open` does, shows that and nothing else, and knows nothing of
//! agents. Closing it ends nothing. A second start shows the window there is.
//!
//! Chromium starts this program again for each of its processes.

mod lock;
mod signals;

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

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
    if blocked() {
        eprintln!(
            "rig-window-cef: this system does not let the window shut its page in, so it is not \
             opened. The page opens in your browser."
        );
        let opens = std::process::Command::new("xdg-open")
            .arg(page_file(false)?)
            .status();
        let opens = opens.map_err(|why| why.to_string())?;
        return Ok(if opens.success() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        });
    }
    let home = home()?.join("window");
    lock::free(&home).map_err(|why| format!("the window before left its mark: {why}"))?;
    let settings = Settings {
        // Without it the program has to be owned by root, or the kernel has to allow namespaces.
        no_sandbox: std::env::var_os("RIG_WINDOW_NO_SANDBOX").is_some().into(),
        root_cache_path: CefString::from(home.to_string_lossy().as_ref()),
        background_color: 0xFF05_0404,
        #[cfg(feature = "inspect")]
        remote_debugging_port: 9333,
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
        // Another one runs, and was told to show itself.
        return match get_exit_code()
            == sys::cef_resultcode_t::CEF_RESULT_CODE_NORMAL_EXIT_PROCESS_NOTIFIED as i32
        {
            true => Ok(ExitCode::SUCCESS),
            false => Err("Chromium did not start".to_owned()),
        };
    }
    signals::on_end(home.clone(), || {
        post_task(ThreadId::UI, Some(&mut Close::new()));
    })
    .map_err(|why| why.to_string())?;
    run_message_loop();
    shutdown();
    lock::leave(&home);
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

thread_local! {
    /// The one window, on the thread that draws it.
    static WINDOW: RefCell<Option<Window>> = const { RefCell::new(None) };
}

static SAID: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
static PAINTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn smoke_test(args: &MainArgs, app: &mut App) -> Result<ExitCode, String> {
    let began = Instant::now();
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
        std::thread::sleep(Duration::from_millis(5));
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

/// Whether this system keeps Chromium from shutting its pages in, as Ubuntu does. No window is
/// opened then: a page that an agent wrote would run with all that the person may do.
fn blocked() -> bool {
    let on = |name: &str| std::fs::read_to_string(format!("/proc/sys/{name}")).unwrap_or_default();
    on("kernel/apparmor_restrict_unprivileged_userns").trim() == "1"
        || on("user/max_user_namespaces").trim() == "0"
}

/// The name of the window, for the desktop. Of the strings in an answer this library passes on
/// only those that are lent to it.
fn lent() -> sys::_cef_string_utf16_t {
    static NAME: [u16; 10] = {
        let (text, mut name, mut at) = (b"rig-window", [0; 10], 0);
        while at < name.len() {
            name[at] = text[at] as u16;
            at += 1;
        }
        name
    };
    sys::_cef_string_utf16_t {
        str_: NAME.as_ptr().cast_mut().cast(),
        length: NAME.len(),
        dtor: None,
    }
}

/// The home that the node belongs to.
fn home() -> Result<PathBuf, String> {
    let set = std::env::var_os("RIG_HOME").map(PathBuf::from);
    let usual = || Some(PathBuf::from(std::env::var_os("HOME")?).join(".rig"));
    set.or_else(usual).ok_or_else(|| "no home".to_owned())
}

/// Asks the node for its page, or for the one that is built in. It comes in a private file, as
/// its address has a code that works once, which no list of processes may show.
fn page_file(built_in: bool) -> Result<PathBuf, String> {
    let open = || -> std::io::Result<PathBuf> {
        let home = home().map_err(std::io::Error::other)?;
        let mut node = UnixStream::connect(home.join("node/control.sock"))?;
        node.set_read_timeout(Some(Duration::from_secs(5)))?;
        let which = if built_in { "built-in" } else { "current" };
        node.write_all(format!("{{\"open\":\"{which}\"}}\n").as_bytes())?;
        let mut file = String::new();
        BufReader::new(node).read_line(&mut file)?;
        Ok(file.trim().trim_matches('"').into())
    };
    open().map_err(|why| format!("the node does not answer ({why}). Start it with rig node serve"))
}

/// The address in that file.
fn address(built_in: bool) -> Result<Url, String> {
    let page = std::fs::read_to_string(page_file(built_in)?).map_err(|why| why.to_string())?;
    let url = page
        .split("url=")
        .nth(1)
        .and_then(|rest| rest.split('"').next());
    let url = Url::parse(url.unwrap_or_default())
        .map_err(|why| format!("no address of a page: {why}"))?;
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
            for name in ["disable-background-networking", "disable-component-update", "disable-sync", "no-first-run", "disable-extensions", "disable-accelerated-video-decode", "disable-accelerated-video-encode"] {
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
            // The tab uses 127.0.0.1 and each page has its own name under .localhost.
            for (name, value) in [
                ("password-store", "basic"),
                ("host-resolver-rules", "MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost, EXCLUDE *.localhost"),
                ("webrtc-ip-handling-policy", "disable_non_proxied_udp"),
            ] {
                line.append_switch_with_value(Some(&CefString::from(name)), Some(&CefString::from(value)));
            }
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
        /// Somebody started this program again: the window there is comes to the front.
        fn on_already_running_app_relaunch(&self, _line: Option<&mut CommandLine>, _folder: Option<&CefString>) -> i32 {
            if let Some(window) = WINDOW.with_borrow(Clone::clone) {
                window.restore();
                window.activate();
            }
            1
        }

        fn on_context_initialized(&self) {
            if smoke() {
                return;
            }
            let url = match address(false) {
                Ok(url) => url,
                Err(why) => {
                    eprintln!("rig-window-cef: {why}");
                    return quit_message_loop();
                }
            };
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

wrap_task! {
    struct Close;

    impl Task {
        /// Ends the window there is, whatever its page says to that, or the start of one.
        fn execute(&self) {
            let host = WINDOW.with_borrow(|window| {
                let view = window.as_ref()?.child_view_at(0)?.as_browser_view()?;
                view.browser()?.host()
            });
            match host {
                Some(host) => host.close_browser(1),
                None => quit_message_loop(),
            }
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

/// Ink, as the page draws her head. A desktop that knows `rig-window` by an entry of its own
/// takes the icon of that.
fn icon() -> Option<Image> {
    let icon = image_create()?;
    for (scale, png) in [
        (1., &include_bytes!("../icon-64.png")[..]),
        (2., include_bytes!("../icon-128.png")),
        (4., include_bytes!("../icon-256.png")),
    ] {
        icon.add_png(scale, Some(png));
    }
    Some(icon)
}

wrap_window_delegate! {
    struct RigWindow {
        view: RefCell<Option<BrowserView>>,
    }

    impl ViewDelegate {
        fn preferred_size(&self, _view: Option<&mut View>) -> Size {
            Size { width: 1280, height: 800 }
        }

        fn minimum_size(&self, _view: Option<&mut View>) -> Size {
            Size { width: 360, height: 240 }
        }
    }

    impl PanelDelegate {}

    impl WindowDelegate {
        // The binding answers no for what is left out, and a desktop that tiles lets a window
        // of a fixed size float.
        fn can_resize(&self, _window: Option<&mut Window>) -> i32 {
            1
        }

        fn can_maximize(&self, _window: Option<&mut Window>) -> i32 {
            1
        }

        fn can_minimize(&self, _window: Option<&mut Window>) -> i32 {
            1
        }

        fn on_window_created(&self, window: Option<&mut Window>) {
            let view = self.view.borrow();
            let (Some(window), Some(view)) = (window, view.as_ref()) else { return };
            window.set_title(Some(&CefString::from("Rig")));
            if let Some(mut icon) = icon() {
                window.set_window_icon(Some(&mut icon));
                window.set_window_app_icon(Some(&mut icon));
            }
            window.add_child_view(Some(&mut View::from(view)));
            window.show();
            view.request_focus();
            WINDOW.set(Some(window.clone()));
        }

        fn on_window_destroyed(&self, _window: Option<&mut Window>) {
            *self.view.borrow_mut() = None;
            WINDOW.set(None);
        }

        fn can_close(&self, _window: Option<&mut Window>) -> i32 {
            let host = self.view.borrow().as_ref().and_then(|view| view.browser()?.host());
            host.map_or(1, |host| host.try_close_browser())
        }

        /// The name that the desktop knows it by, for its icon.
        fn linux_window_properties(&self, _window: Option<&mut Window>, properties: Option<&mut LinuxWindowProperties>) -> i32 {
            if let Some(properties) = properties {
                let name = || CefString::from(lent());
                properties.wayland_app_id = name();
                properties.wm_class_class = name();
                properties.wm_class_name = name();
            }
            1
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

        fn keyboard_handler(&self) -> Option<KeyboardHandler> {
            Some(Keys::new(()))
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

wrap_keyboard_handler! {
    struct Keys {
        nothing: (),
    }

    impl KeyboardHandler {
        /// Ctrl+Shift+Backspace brings back the page that is built in, whatever the one in
        /// use does with its keys and buttons. F5 loads it anew.
        fn on_pre_key_event(
            &self,
            browser: Option<&mut Browser>,
            event: Option<&KeyEvent>,
            _os_event: Option<&mut sys::XEvent>,
            _is_shortcut: Option<&mut i32>,
        ) -> i32 {
            let (Some(browser), Some(event)) = (browser, event) else { return 0 };
            const SHIFT_AND_CONTROL: u32 = 1 << 1 | 1 << 2;
            if event.type_ != KeyEventType::RAWKEYDOWN {
                return 0;
            }
            match event.windows_key_code {
                0x74 => browser.reload(),
                8 if event.modifiers & SHIFT_AND_CONTROL == SHIFT_AND_CONTROL => match address(true) {
                    Ok(url) => {
                        if let Some(frame) = browser.main_frame() {
                            frame.load_url(Some(&CefString::from(url.as_str())));
                        }
                    }
                    Err(why) => eprintln!("rig-window-cef: {why}"),
                },
                _ => return 0,
            }
            1
        }
    }
}
