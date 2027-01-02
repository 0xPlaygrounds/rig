# The page

One small HTML, CSS and JavaScript client for the agents of several machines.
It knows no protocol and no network. `Page` of `rig-nodes` does: it says what to
tell the page and takes what the page asks for. `rig node open` shows it
in a tab of the browser the person has. `tab/` is the page of that tab, which
holds versions of this one in frames and says what it hears to Rig.

An agent can edit the page: files in `$RIG_HOME/node/page` take the place of
those in `ui/`. A change is tried in the tab on made-up data, out of sight, and
offered only if it passed `traces/trial.js`, which is short. Scrolling, long chats
and the keyboard are tested for the shipped page alone. `$RIG_HOME/node/page-verdict.txt` says what
came of it. The person changes to it with a click, which
loads the tab anew. The small button
in the corner goes back to another page at any time, and so does `rig node open
--built-in`. This catches accidents, and not a page that means harm: one
that is in use can send messages to every agent as the person.

```sh
node run.js                       # the client without a browser
node person.js                    # the boxes and the numbers, for a test that loses, kills and waits
node hands.js                     # the tab in Firefox, for a test of the plugin that runs it
```

Five rules keep the page apart from what is behind it:

- A target is an opaque string that `Page` made up. It refuses any other.
- What a person does is for what was in sight as they did it: an action names its agent, and a
  stop its turn. Once another agent is chosen the page is for that one, whatever still comes.
- `Page` keeps all that must outlive the page: whom the person looks at, and for each agent the
  draft and the messages in order. It is on disk before the tab is told that it was taken.
- Each thing the person did has a number. The tab says it again until it is taken, and `Page`
  takes each number once. Until then it is in `tab/stream.js`, in memory. A page
  that is loaded anew gives it to the next one of its tab, which tells Rig before anything else.
- The page cannot approve a call, pair a machine or change its own version.

`Action` and `Tell` in `crates/rig-nodes/src/page.rs` are all that is said
between the two, but for `turn`, with which the tab has the page show another agent.
The strip above the page is the tab's own: sessions are begun and ended there, and
no version of the page can do that.

The outer tab can read the visible agent's virtual desktop with `POST /desktop`
and the same `x-rig-token` as `/session`. Send `{"target":"opaque key","after":null}`
first, then the last `x-rig-frame` string in `after`. Make only one request at a
time while visible. Discard the picture and cursor on a switch. A 200 holds a
whole PNG and `x-rig-size` gives the original desktop dimensions. The image can
be smaller to fit the link. An unchanged screen waits up to a second and returns
204. A missing or stale view returns 404. A replaced tab gets 403. The stream
accepts no keyboard or pointer input and does not show the person's screen.
