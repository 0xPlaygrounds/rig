---
type: regex
pattern: '```[a-z]+(?:(?!```)[\s\S])*?(?:openai::Client::\w+\(|\.agent\(\s*(?:MODEL|"[^"]+"|openai::)|\.agent\(\s*\w+\s*\)\s*\.preamble)'
match: not_contains
---
