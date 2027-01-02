---
name: conversation-per-user
max_turns: 15
allowed_tools: [Skill, Read, Glob, Grep]
append_system_prompt: 'Answer in your reply, with the code. Do not edit files.'
---

Let users continue a conversation by sending a `conversation_id` with each `POST /chat`. The rig agent already has `.memory(..)`.
