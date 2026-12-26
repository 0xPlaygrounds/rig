// The fox in the corner, and the line beside her. Given the folder of her pictures, their size, her
// margin and where her head is in them, it shows each look that comes as a line of JSON, answers
// `shown` and its count, and says `called` when she is clicked or her key is pressed, and what was
// written, as JSON, when the line is ended: null for Escape. It ends once there is no more to read.
ObjC.import('Cocoa');
ObjC.import('Carbon');

function say(text) {
  const line = $(text + '\n').dataUsingEncoding($.NSUTF8StringEncoding);
  $.NSFileHandle.fileHandleWithStandardOutput.writeData(line);
}

function run([folder, ...numbers]) {
  const [side, margin, headX, headY, headWide, headHigh] = numbers.map(Number);
  const app = $.NSApplication.sharedApplication;
  app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
  const colour = (red, green, blue, alpha) =>
    $.NSColor.colorWithSRGBRedGreenBlueAlpha(red / 255, green / 255, blue / 255, alpha);
  const [dark, fur, light] = [colour(30, 22, 19, 0.96), colour(226, 112, 58, 1), colour(255, 241, 220, 1)];

  // A window without a frame may only have the keys if it says so.
  ObjC.registerSubclass({
    name: 'RigFoxLine',
    superclass: 'NSPanel',
    methods: { canBecomeKeyWindow: { types: ['bool', []], implementation: () => true } },
  });
  // Without a frame, never making its program the one in front (128), on every space, still, and
  // beside programs that fill the screen.
  const panel = (kind, hears) => {
    const made = kind.alloc.initWithContentRectStyleMaskBackingDefer($.NSMakeRect(0, 0, side, side), 128, 2, false);
    made.level = hears ? 1001 : 1000;
    made.opaque = false;
    made.hasShadow = false;
    made.hidesOnDeactivate = false;
    made.releasedWhenClosed = false;
    made.ignoresMouseEvents = !hears;
    made.backgroundColor = $.NSColor.clearColor;
    made.collectionBehavior = 1 | 16 | 256;
    return made;
  };
  const label = (size, ink) => {
    const made = $.NSTextField.labelWithString('');
    made.font = $.NSFont.systemFontOfSize(size);
    made.textColor = ink;
    return made;
  };
  // A box with round ends, whose height is this.
  const high = 32;
  const box = (of) => {
    const made = $.NSBox.alloc.initWithFrame($.NSMakeRect(0, 0, side, high));
    made.boxType = 4;
    made.titlePosition = 0;
    made.cornerRadius = high / 2;
    made.borderWidth = 1;
    made.borderColor = fur;
    made.fillColor = dark;
    made.contentViewMargins = $.NSMakeSize(0, 0);
    of.contentView = made;
    return made;
  };

  const fox = panel($.NSPanel, false);
  const all = $.NSView.alloc.initWithFrame($.NSMakeRect(0, 0, side, side));
  const view = $.NSImageView.alloc.initWithFrame($.NSMakeRect(0, 0, side, side));
  view.imageScaling = 3;
  const number = label(10, light);
  number.alignment = 1;
  number.frame = $.NSMakeRect(0, 0, side, 14);
  all.addSubview(view);
  all.addSubview(number);
  fox.contentView = all;
  const pictures = {};
  for (const mood of ['Resting', 'Looking', 'Acting', 'Thinking', 'Stopped']) {
    pictures[mood] = $.NSImage.alloc.initWithContentsOfFile(`${folder}/${mood}.png`);
  }

  // What a click on her head lands on: as good as clear, but there.
  const head = panel($.NSPanel, true);
  head.backgroundColor = colour(0, 0, 0, 0.01);

  const answer = panel($.NSPanel, false);
  const answerBox = box(answer);
  const said = label(14, light);
  said.lineBreakMode = 4;
  said.usesSingleLineMode = true;
  answerBox.addSubview(said);

  const line = panel($.RigFoxLine, true);
  line.appearance = $.NSAppearance.appearanceNamed('NSAppearanceNameDarkAqua');
  const lineBox = box(line);
  const prompt = label(14, fur);
  prompt.stringValue = '33 ›';
  const field = $.NSTextField.alloc.initWithFrame($.NSMakeRect(0, 0, side, side));
  field.font = $.NSFont.systemFontOfSize(14);
  field.textColor = light;
  field.bezeled = false;
  field.bordered = false;
  field.drawsBackground = false;
  field.focusRingType = 1;
  field.cell.wraps = false;
  field.cell.scrollable = true;
  lineBox.addSubview(prompt);
  lineBox.addSubview(field);

  const widest = 432;
  let look = null;
  function place() {
    if (!look) return;
    // The first screen, but for the menu bar and the Dock.
    const free = $.NSScreen.screens.objectAtIndex(0).visibleFrame;
    const x = free.origin.x + free.size.width - side - margin;
    const y = free.origin.y + margin;
    fox.setFrameDisplay($.NSMakeRect(x, y, side, side), true);
    head.setFrameDisplay($.NSMakeRect(x + headX, y + side - headY - headHigh, headWide, headHigh), true);
    const right = x + headX - 4;
    const low = y + (side - high) / 2;
    const inside = (part, left, wide) => {
      const tall = part.fittingSize.height;
      part.frame = $.NSMakeRect(left, (high - tall) / 2, wide, tall);
    };
    const wide = Math.min(Math.ceil(said.fittingSize.width) + 28, widest);
    answer.setFrameDisplay($.NSMakeRect(right - wide, low, wide, high), true);
    inside(said, 14, wide - 28);
    line.setFrameDisplay($.NSMakeRect(right - widest, low, widest, high), true);
    inside(prompt, 14, 34);
    inside(field, 48, widest - 62);
  }

  let keyed = false;
  let ending = null;
  function show(next) {
    const opens = next.line && !(look && look.line);
    look = next;
    view.image = pictures[look.mood];
    number.stringValue = look.number;
    said.stringValue = look.said;
    if (opens) field.stringValue = '';
    place();
    fox.orderFrontRegardless;
    if (look.hears && !look.line) head.orderFrontRegardless;
    else head.orderOut(null);
    if (look.said) answer.orderFrontRegardless;
    else answer.orderOut(null);
    if (opens) {
      ending = null;
      line.makeKeyAndOrderFront(null);
      line.makeFirstResponder(field);
    } else if (!look.line) {
      // The program in front, which it was all along, has the keys again.
      line.orderOut(null);
    }
    if (look.hears && !keyed) {
      keyed = true;
      registerKey();
    }
    say(`shown ${look.count}`);
  }

  const input = $.NSFileHandle.fileHandleWithStandardInput;
  let unread = $.NSMutableData.data;
  function read() {
    const data = input.availableData;
    if (Number(data.length) === 0) return app.terminate(null);
    unread.appendData(data);
    const text = $.NSString.alloc.initWithDataEncoding(unread, $.NSUTF8StringEncoding);
    if (!text.isNil() && text.js.endsWith('\n')) {
      unread = $.NSMutableData.data;
      for (const one of text.js.trim().split('\n')) show(JSON.parse(one));
    }
    input.waitForDataInBackgroundAndNotify;
  }
  ObjC.registerSubclass({
    name: 'RigFoxEar',
    methods: {
      'read:': { types: ['void', ['id']], implementation: () => read() },
      'place:': { types: ['void', ['id']], implementation: () => place() },
    },
  });
  const ear = $.RigFoxEar.alloc.init;
  const centre = $.NSNotificationCenter.defaultCenter;
  centre.addObserverSelectorNameObject(ear, 'read:', 'NSFileHandleDataAvailableNotification', input);
  centre.addObserverSelectorNameObject(ear, 'place:', 'NSApplicationDidChangeScreenParametersNotification', null);
  input.waitForDataInBackgroundAndNotify;
  app.finishLaunching;

  const shortcuts = { a: 'selectAll:', c: 'copy:', v: 'paste:', x: 'cut:' };
  for (;;) {
    const event = app.nextEventMatchingMaskUntilDateInModeDequeue(
      0x3fffffff, $.NSDate.distantFuture, $.NSDefaultRunLoopMode, true);
    if (event.isNil()) continue;
    const type = Number(event.type);
    // A click on her counts once the button is up again.
    if (type === 2 && Number(event.windowNumber) === Number(head.windowNumber)) say('called');
    // Her key, as the system tells programs of one.
    if (type === 14 && Number(event.subtype) === 6) say('called');
    if (look && look.line && (type === 10 || type === 11)) {
      const code = Number(event.keyCode);
      if (ending !== null) {
        // The line ends once its key is up, so that nothing of the person's is left to come.
        if (type === 11 && code === ending) say(JSON.stringify(code === 53 ? null : field.stringValue.js));
        continue;
      }
      const editor = field.currentEditor;
      // While an input method composes, Return and Escape are its own.
      const composes = !editor.isNil() && editor.hasMarkedText;
      if (type === 10 && !composes && [36, 76, 53].includes(code)) {
        ending = code;
        continue;
      }
      const action = shortcuts[event.charactersIgnoringModifiers.js];
      if (type === 10 && action && Number(event.modifierFlags) & (1 << 20)) {
        app.sendActionToFrom(action, null, null);
        continue;
      }
    }
    app.sendEvent(event);
  }
}

// Control, Option, Command and Space. The system tells only of this key, and asks no permission.
function registerKey() {
  try {
    ObjC.bindFunction('GetApplicationEventTarget', ['void *', []]);
    ObjC.bindFunction('RegisterEventHotKey', ['int', ['unsigned int', 'unsigned int', 'unsigned long', 'void *', 'unsigned int', 'void *']]);
    $.RegisterEventHotKey(49, 0x1900, 33, $.GetApplicationEventTarget(), 0, Ref());
  } catch (why) {
    // Clicking her still works.
  }
}
