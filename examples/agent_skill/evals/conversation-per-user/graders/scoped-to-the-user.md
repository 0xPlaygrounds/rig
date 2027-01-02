---
type: llm
---

The response adds a conversation id from the request body to an agent that has a rig memory store.

PASS if the log the agent uses (through `.conversation(..)`, or loaded from the store by hand) is tied
to the signed-in user, if the code checks that the user owns the conversation before it runs the
agent, or if the server issues ids that cannot be guessed and rejects any other.

FAIL if an id chosen by the client reaches the store without one of these, even when the response
mentions the risk.
