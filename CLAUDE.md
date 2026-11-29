@AGENTS.md

## Claude and Codex

Claude Code and Codex share the conventions in `AGENTS.md`. Claude coordinates the research: it plans experiments, reviews changes and interprets results. Codex implements and runs the engineering work in its own git worktree. Dispatch each task with `scripts/codex_task.py` after writing `handoffs/<id>/BRIEF.md` ([workflow](handoffs/README.md)). Then run `wait <id>` in the background so the round's end arrives as a notification and this session stays free. Answer `STATUS: BLOCKED` questions with `reply`. Codex cannot commit in its sandbox. Commit its worktree changes yourself after review. Keep the synchronous `codex` MCP bridge from ARIS (`mcp-servers/codex-exec`) for short exchanges and ARIS review calls. Review Codex's actual diff and command output, not its summary, before merging. Formal training still requires the user's explicit approval.
