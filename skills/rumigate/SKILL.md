---
name: rumigate
description: Boost lower-tier or local small AI models via Verification-Gated Monotonic Rumination (AST/test execution, JSON schema, regex, shell, or rubric verifiers) with linear O(K) delta-memory and optional frontier escalation.
---

# RumiGate Agent Skill

Use RumiGate when you want to offload verifiable code synthesis, JSON schema extraction, regex generation, or rubric-checked writing to a cheap/small model (`gpt-5-mini`, `claude-haiku-4-5`, `gemini-3.8-flash`, or local Ollama `qwen2.5:3b`) without suffering blind self-reflection drift.

## CLI Examples

```bash
# Verified Python synthesis on a cheap model with automatic test execution gate
rumigate code "Write def merge_intervals(iv)..." --symbol merge_intervals --test-file tests.py --model gpt-5-mini

# Verified JSON contract generation on local Ollama
rumigate json "Emit service config JSON..." --require-key service --require-key timeout_ms --provider ollama --model qwen2.5:3b

# Hybrid cascade: run 5 cheap rounds, escalate ONLY on unsolved tail
rumigate code "Implement LRU cache" --symbol LRUCache --test-file lru_test.py --model gpt-5-mini --escalate-model claude-sonnet-4-6
```

## MCP Server Configuration
```json
{
  "mcpServers": {
    "rumigate": {
      "command": "rumigate",
      "args": ["mcp"]
    }
  }
}
```
