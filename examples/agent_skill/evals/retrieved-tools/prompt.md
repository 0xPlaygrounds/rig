---
name: retrieved-tools
max_turns: 15
allowed_tools: [Skill, Read, Glob, Grep]
append_system_prompt: 'Answer in your reply, with the code. Do not edit files.'
---

My rig agent has 150 tools. Offer only the 3 most relevant to each request, picked through a vector index.
