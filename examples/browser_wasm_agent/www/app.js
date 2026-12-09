const byId = (id) => document.getElementById(id);
const transcript = byId("transcript");
const prompt = byId("prompt");
const status = byId("status");
const notes = byId("notes");
const sendButton = byId("send");
const stopButton = byId("stop");
const clearButton = byId("clear");
const helpButton = byId("help");
let interval;
let shownNotes;

function line(label, text) {
  const row = document.createElement("span");
  row.textContent = `${label}: ${text}\n\n`;
  transcript.append(row);
  transcript.scrollTop = transcript.scrollHeight;
}

function render({ type, data }) {
  switch (type) {
    case "User": line("You", data); break;
    case "Assistant": line("Agent", data); break;
    case "ToolCall": line("Tool call", data.function.name); break;
    case "ToolResult": {
      const content = data.content.map((part) => {
        if (part.type === "text") return part.text;
        if (part.type === "json") return JSON.stringify(part.value);
        return "[image]";
      });
      line(data.is_error ? "Tool error" : "Tool result", `${data.name}\n${content.join("\n")}`);
      break;
    }
    case "Notice": line("Notice", data); break;
    case "Recalled": {
      const [text, why] = data;
      line("Recalled", why ? `${text}: ${why}` : text);
      if (!prompt.value) prompt.value = text;
      break;
    }
    case "Cleared": transcript.textContent = ""; break;
    default: line("Unknown event", type);
  }
}

try {
  const wasm = await import("./pkg/browser_wasm_agent.js");
  await wasm.default();
  wasm.init();

  function syncControls(busy) {
    sendButton.disabled = clearButton.disabled = helpButton.disabled = busy;
    stopButton.disabled = !busy;
    if (busy && interval === undefined) interval = setInterval(drive, 50);
    if (!busy && interval !== undefined) {
      clearInterval(interval);
      interval = undefined;
    }
  }

  function drive(action = wasm.tick) {
    try {
      for (const event of JSON.parse(action())) render(event);
      const snapshot = wasm.notes_json();
      if (snapshot !== shownNotes) {
        const entries = Object.entries(JSON.parse(snapshot));
        notes.textContent = "";
        for (const [name, content] of entries) {
          const heading = document.createElement("h3");
          heading.textContent = name;
          const body = document.createElement("pre");
          body.textContent = content;
          notes.append(heading, body);
        }
        shownNotes = snapshot;
      }
      const busy = wasm.is_busy();
      syncControls(busy);
      status.textContent = busy ? "Turn in progress…" : "Ready";
    } catch (error) {
      let busy = false;
      try {
        busy = wasm.is_busy();
      } catch {
        clearInterval(interval);
        interval = undefined;
        sendButton.disabled = stopButton.disabled = clearButton.disabled = helpButton.disabled = true;
      }
      if (!stopButton.disabled || busy) syncControls(busy);
      status.textContent = "Agent error";
      line("Error", String(error));
    }
  }

  let scheduled;
  window.addEventListener("rig-agent-wake", () => {
    scheduled ??= setTimeout(() => {
      scheduled = undefined;
      drive();
    }, 0);
  });
  byId("form").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = prompt.value;
    if (!input.trim() || wasm.is_busy()) return;
    prompt.value = "";
    drive(() => wasm.send(input));
  });
  stopButton.addEventListener("click", () => drive(wasm.stop));
  clearButton.addEventListener("click", () => drive(() => wasm.send("/clear")));
  helpButton.addEventListener("click", () => drive(() => wasm.send("/help")));
  helpButton.disabled = false;
  drive();
} catch (error) {
  clearInterval(interval);
  sendButton.disabled = stopButton.disabled = clearButton.disabled = helpButton.disabled = true;
  status.textContent = "Could not load the agent. Run build.sh, then reload this page.";
  line("Error", String(error));
}
