// The fox in the corner while an agent has the person's computer. Given its folder, Rig's process,
// its size, its margin and the number of a screen, it shows the picture named in the folder's `mood`, and ends once that is
// gone or Rig is.
ObjC.import('Cocoa');
ObjC.bindFunction('getppid', ['int', []]);

function run([folder, rig, size, margin, on]) {
  const side = Number(size);
  $.NSApplication.sharedApplication.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
  // That screen, or else the first, but for the menu bar and the Dock.
  const screens = $.NSScreen.screens;
  let screen = screens.objectAtIndex(0);
  for (let i = 0; i < screens.count; i++) {
    const number = screens.objectAtIndex(i).deviceDescription.objectForKey('NSScreenNumber');
    if (number.js === Number(on)) screen = screens.objectAtIndex(i);
  }
  const free = screen.visibleFrame;
  const right = free.origin.x + free.size.width;
  const place = $.NSMakeRect(right - side - margin, free.origin.y + Number(margin), side, side);
  // Without a frame, and never in front of the program the person or the agent works in.
  const panel = $.NSPanel.alloc.initWithContentRectStyleMaskBackingDefer(place, 128, 2, false);
  panel.level = 1000;
  panel.opaque = false;
  panel.hasShadow = false;
  panel.hidesOnDeactivate = false;
  panel.ignoresMouseEvents = true;
  panel.backgroundColor = $.NSColor.clearColor;
  // On every space, still, and beside programs that fill the screen.
  panel.collectionBehavior = 1 | 16 | 256;
  const view = $.NSImageView.alloc.initWithFrame($.NSMakeRect(0, 0, side, side));
  view.imageScaling = 3;
  panel.contentView = view;

  let shown = '';
  while ($.getppid() === Number(rig)) {
    const mood = $.NSString.stringWithContentsOfFileEncodingError(folder + '/mood', 4, null);
    if (mood.isNil()) break;
    if (mood.js !== shown) {
      shown = mood.js;
      view.image = $.NSImage.alloc.initWithContentsOfFile(folder + '/' + shown + '.png');
      panel.orderFrontRegardless;
    }
    const soon = $.NSDate.dateWithTimeIntervalSinceNow(0.05);
    $.NSRunLoop.currentRunLoop.runModeBeforeDate($.NSDefaultRunLoopMode, soon);
  }
}
