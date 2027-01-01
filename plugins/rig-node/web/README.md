# The page

One small HTML, CSS and JavaScript client for the agents of several machines.
It knows no protocol and no network. `Page` of `rig-nodes` does: it says what to
tell the page and takes what the page asks for. An agent can edit the page, and
an edit is shown only after it passed the traces in `traces/`.

```sh
node run.js plain                 # no browser, no dependency
npm install --no-package-lock
node run.js chrome                # the one installed
```

`serve.js` runs the client for another program, as its first lines say. Three
rules keep the page apart from what is behind it:

- A target is an opaque string that `Page` made up. It refuses any other.
- `Page` keeps all that must outlive the page: cursors, drafts, and the messages
  on their way with their ids.
- The page cannot approve a call, pair a machine or change its own version.

`Action` and `Tell` in `crates/rig-nodes/src/page.rs` are all that is said
between the two.
