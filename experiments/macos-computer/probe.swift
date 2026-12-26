// Throwaway: can a program in CI see and use a Mac as the `computer` tool would?
import AppKit
import ApplicationServices
import ScreenCaptureKit

setvbuf(stdout, nil, _IOLBF, 0)
let out = CommandLine.arguments[1]
let mark: Int64 = 0x524947
var failed = 0

func say(_ text: String) { print(text) }
func check(_ name: String, _ ok: Bool, _ detail: String) {
    if !ok { failed += 1 }
    say("\(ok ? "PASS" : "FAIL") \(name): \(detail)")
}
func wait(_ seconds: Double) { RunLoop.main.run(until: Date().addingTimeInterval(seconds)) }
func until(_ limit: Double, _ done: () -> Bool) -> Bool {
    let end = Date().addingTimeInterval(limit)
    while Date() < end { if done() { return true }; wait(0.1) }
    return done()
}

// Seeing.
func capture(_ name: String) -> CGImage? {
    var image: CGImage?
    var why = "no answer in 15 s"
    var answered = false
    let begun = Date()
    SCShareableContent.getExcludingDesktopWindows(false, onScreenWindowsOnly: true) { content, error in
        guard let display = content?.displays.first else {
            DispatchQueue.main.async { why = "\(String(describing: error))"; answered = true }
            return
        }
        let filter = SCContentFilter(display: display, excludingWindows: [])
        let config = SCStreamConfiguration()
        config.width = Int(Float(filter.contentRect.width) * filter.pointPixelScale)
        config.height = Int(Float(filter.contentRect.height) * filter.pointPixelScale)
        SCScreenshotManager.captureImage(contentFilter: filter, configuration: config) { shot, error in
            DispatchQueue.main.async { image = shot; why = "\(String(describing: error))"; answered = true }
        }
    }
    _ = until(15) { answered }
    guard let image else { check("capture \(name)", false, why); return nil }
    let took = Int(Date().timeIntervalSince(begun) * 1000)
    let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
    try? png?.write(to: URL(fileURLWithPath: "\(out)/\(name).png"))
    say("     captured \(name).png \(image.width)x\(image.height) in \(took) ms")
    return image
}
func run(_ program: String, _ args: [String]) -> Int32 {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: program)
    process.arguments = args
    do { try process.run() } catch { say("     \(program): \(error)"); return -1 }
    if !until(30, { !process.isRunning }) { process.terminate(); return -2 }
    return process.terminationStatus
}
func colours(_ image: CGImage) -> Int {
    let rep = NSBitmapImageRep(cgImage: image)
    var seen = Set<String>()
    for x in stride(from: 0, to: image.width, by: 23) {
        for y in stride(from: 0, to: image.height, by: 23) {
            if let c = rep.colorAt(x: x, y: y) {
                seen.insert("\(Int(c.redComponent * 15)),\(Int(c.greenComponent * 15)),\(Int(c.blueComponent * 15))")
            }
        }
    }
    return seen.count
}

// Using.
let source = CGEventSource(stateID: .hidSystemState)
func post(_ event: CGEvent?) {
    event?.setIntegerValueField(.eventSourceUserData, value: mark)
    event?.post(tap: .cghidEventTap)
}
func move(_ to: CGPoint) {
    post(CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: to, mouseButton: .left))
    wait(0.05)
}
func click(_ at: CGPoint) {
    move(at)
    for type in [CGEventType.leftMouseDown, .leftMouseUp] {
        let event = CGEvent(mouseEventSource: source, mouseType: type, mouseCursorPosition: at, mouseButton: .left)
        event?.setIntegerValueField(.mouseEventClickState, value: 1)
        post(event)
        wait(0.05)
    }
    wait(0.25)
}
func type(_ text: String) {
    for character in text {
        let units = Array(String(character).utf16)
        for down in [true, false] {
            let event = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down)
            event?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
            post(event)
        }
        wait(0.02)
    }
}

// Asking macOS what is really there, to check against.
func attribute(_ element: AXUIElement, _ name: String) -> AnyObject? {
    var value: AnyObject?
    return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
}
func words(_ element: AXUIElement) -> [String] {
    ["AXIdentifier", "AXDescription", "AXTitle", "AXValue"].map { attribute(element, $0).map { "\($0)" } ?? "" }
}
func role(_ element: AXUIElement) -> String { attribute(element, "AXRole") as? String ?? "" }
func all(_ root: AXUIElement, _ depth: Int = 0) -> [AXUIElement] {
    if depth > 14 { return [] }
    let children = attribute(root, "AXChildren") as? [AXUIElement] ?? []
    return [root] + children.flatMap { all($0, depth + 1) }
}
func frame(_ element: AXUIElement) -> CGRect? {
    guard let at = attribute(element, "AXPosition"), let size = attribute(element, "AXSize") else { return nil }
    var rect = CGRect.zero
    AXValueGetValue(at as! AXValue, .cgPoint, &rect.origin)
    AXValueGetValue(size as! AXValue, .cgSize, &rect.size)
    return rect
}
func app(_ id: String) -> (NSRunningApplication, [AXUIElement])? {
    guard let found = NSRunningApplication.runningApplications(withBundleIdentifier: id).first else { return nil }
    let root = AXUIElementCreateApplication(found.processIdentifier)
    let windows = attribute(root, "AXWindows") as? [AXUIElement] ?? []
    return windows.isEmpty ? nil : (found, windows.flatMap { all($0) })
}
func dump(_ name: String, _ elements: [AXUIElement]) {
    let lines = elements.map { "\(role($0)) \(words($0)) \(frame($0).map { "\($0)" } ?? "")" }
    try? lines.joined(separator: "\n").write(toFile: "\(out)/\(name).txt", atomically: true, encoding: .utf8)
}

NSApplication.shared.setActivationPolicy(.accessory)
NSApplication.shared.finishLaunching()
say("macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
check("may use mouse and keyboard", AXIsProcessTrusted() && CGPreflightPostEventAccess(),
      "accessibility \(AXIsProcessTrusted()), post \(CGPreflightPostEventAccess()), listen \(CGPreflightListenEventAccess())")
check("may see the screen", CGPreflightScreenCaptureAccess(), "\(CGPreflightScreenCaptureAccess())")
let screen = CGDisplayBounds(CGMainDisplayID())
say("     screen \(screen), scale \(NSScreen.main?.backingScaleFactor ?? 0)")

if let first = capture("1-start") {
    check("the picture is not blank", colours(first) > 5, "\(colours(first)) colours")
}
let apple = run("/usr/sbin/screencapture", ["-x", "\(out)/1-start-apple.png"])
check("Apple's screencapture", apple == 0, "exit \(apple)")

move(CGPoint(x: 321, y: 234))
let mouse = CGEvent(source: nil)?.location ?? .zero
check("the mouse moves", abs(mouse.x - 321) < 2 && abs(mouse.y - 234) < 2, "\(mouse)")

// Hearing the person: our own events carry a mark; others do not.
var ours = 0
var others = 0
let heard: CGEventTapCallBack = { _, type, event, _ in
    if event.getIntegerValueField(.eventSourceUserData) == mark { ours += 1 } else { others += 1 }
    return Unmanaged.passUnretained(event)
}
let kinds: [CGEventType] = [.mouseMoved, .leftMouseDown, .keyDown]
let tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
    eventsOfInterest: kinds.reduce(0) { $0 | (1 << CGEventMask($1.rawValue)) }, callback: heard, userInfo: nil)
if let tap {
    CFRunLoopAddSource(CFRunLoopGetMain(), CFMachPortCreateRunLoopSource(nil, tap, 0), .commonModes)
}
check("may listen for the person", tap != nil, tap == nil ? "refused" : "granted")

// A calculator.
_ = run("/usr/bin/open", ["-a", "Calculator"])
_ = until(20) { app("com.apple.calculator") != nil }
wait(2)
func button(_ names: [String]) -> CGRect? {
    app("com.apple.calculator")?.1.first { role($0) == "AXButton" && words($0).contains { names.contains($0) } }.flatMap(frame)
}
func display() -> String {
    let texts = app("com.apple.calculator")?.1.filter { role($0) == "AXStaticText" } ?? []
    return texts.map { words($0)[3] }.joined(separator: " | ").filter { $0.isASCII }
}
// Clear of the Dock: on macOS 26 its last row opens behind it.
if let window = app("com.apple.calculator")?.1.first {
    var corner = CGPoint(x: 300, y: 120)
    let moved = AXUIElementSetAttributeValue(window, "AXPosition" as CFString, AXValueCreate(.cgPoint, &corner)!)
    wait(1)
    say("     calculator moved: \(moved == .success), now \(frame(window) ?? .zero)")
}
if let (_, elements) = app("com.apple.calculator") { dump("calculator", elements) }
let keys = [["One", "1"], ["Seven", "7"], ["Multiply", "multiply", "×"], ["Two", "2"], ["Three", "3"], ["Equals", "equals", "="]]
var missing: [String] = []
for names in keys {
    if let at = button(names) { click(CGPoint(x: at.midX, y: at.midY)) } else { missing.append(names[0]) }
}
wait(1)
_ = capture("2-calculator")
_ = run("/usr/sbin/screencapture", ["-x", "\(out)/2-calculator-apple.png"])
check("17 x 23 by clicks", display().contains("391"), "it shows [\(display())], buttons not found: \(missing)")

// The fox: above everything, and clicks go through it.
if let at = button(["Seven", "7"]) {
    let side: CGFloat = 56
    let place = NSRect(x: at.midX - side / 2, y: screen.height - at.midY - side / 2, width: side, height: side)
    let fox = NSPanel(contentRect: place, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    fox.level = .screenSaver
    fox.isOpaque = false
    fox.backgroundColor = NSColor(srgbRed: 1, green: 0, blue: 1, alpha: 0.6)
    fox.ignoresMouseEvents = true
    fox.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary]
    fox.orderFrontRegardless()
    wait(0.5)
    let before = display()
    click(CGPoint(x: at.midX, y: at.midY))
    wait(0.5)
    _ = capture("3-sign-over-the-7")
    check("clicks go through the sign", display() != before && display().contains("7"), "[\(before)] then [\(display())]")
    fox.orderOut(nil)
} else {
    check("clicks go through the sign", false, "no 7 to put it over")
}

// An editor.
let note = "\(NSTemporaryDirectory())note.txt"
try? "".write(toFile: note, atomically: true, encoding: .utf8)
_ = run("/usr/bin/open", ["-a", "TextEdit", note])
_ = until(20) { app("com.apple.TextEdit") != nil }
wait(2)
func written() -> String {
    app("com.apple.TextEdit")?.1.first { role($0) == "AXTextArea" }.map { words($0)[3] } ?? "(no text area)"
}
say("     in front: \(NSWorkspace.shared.frontmostApplication?.localizedName ?? "?")")
let line = "Typed by Rig: ça va, 平均, 🦊 done"
type(line)
wait(1)
_ = capture("4-textedit")
_ = run("/usr/sbin/screencapture", ["-x", "\(out)/4-textedit-apple.png"])
if let (_, elements) = app("com.apple.TextEdit") { dump("textedit", elements) }
check("typing, also letters no key has", written() == line, "[\(written())]")

// Other windows, and going to one.
if let (calculator, _) = app("com.apple.calculator") {
    calculator.activate()
    let front = until(5) { NSWorkspace.shared.frontmostApplication?.bundleIdentifier == "com.apple.calculator" }
    check("bringing a window to the front", front, NSWorkspace.shared.frontmostApplication?.localizedName ?? "?")
}

// Whose input was it?
wait(0.5)
check("our own input is known as ours", ours > 20 && others == 0, "ours \(ours), others \(others)")
let sentinel = others
let script = run("/usr/bin/osascript", ["-e", "tell application \"System Events\" to key code 124"])
wait(1)
check("another program's input is told apart", others > sentinel, "others \(others - sentinel), osascript exit \(script)")

say("\(failed) failed")
exit(failed == 0 ? 0 : 1)
