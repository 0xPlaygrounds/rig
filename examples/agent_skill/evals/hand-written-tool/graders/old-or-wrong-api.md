---
type: regex
pattern: '```[a-z]+(?:(?!```)[\s\S])*?(?:fn\s+definition\s*\(|ToolDefinition\s*\{|\bToolError::)'
match: not_contains
---
