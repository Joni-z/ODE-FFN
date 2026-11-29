# Claude–Codex handoffs

Each engineering task has one folder. Claude (PI) writes the brief and reviews the result. Codex implements it in its own worktree and reports back. The folder is the shared record: any later session, Claude or Codex, can pick up a task from it without the chat history.

```
handoffs/<YYYYMMDD>-<slug>/
  BRIEF.md              Claude: the task, in the template below
  round-<n>-report.md   Codex: the final report of round n, saved by the script
  round-<n>-prompt.md   Claude: the follow-up that started round n (n ≥ 2)
  REVIEW.md             Claude: the verdict on the reviewed commits
  run/                  raw events, full prompts, stderr and state (not in Git)
```

## Workflow

1. **Brief.** Claude writes `BRIEF.md` and commits it to `main` (no push needed yet). The worktree is cut from `main`, so it sees only committed files, and `start` refuses a brief that is not committed.
2. **Start.** Run `python3 scripts/codex_task.py start <id> --worktree` for a code change. Codex then works in `~/Projects/ODEFFN-worktrees/<id>` on branch `codex/<id>`, under the `workspace-write` sandbox. That sandbox lets it edit files there and run local checks. It cannot commit (`.git` stays read-only) or use the network. Without `--worktree`, Codex audits the main checkout read-only. With `--thread <name or id>`, Codex continues an existing conversation instead of starting a new one. Claude uses the Codex conversation that has the same name as its own chat. Only one task runs on a conversation at a time. If the conversation changed in the last five minutes, someone may still have it open, and `start` refuses unless given `--force`. A wider sandbox, for example to SSH to Torch, needs the user's approval for that task. Codex runs detached, so it survives the session that started it. Claude runs `wait <id>` in the background and is notified when the round ends.
3. **Follow.** `python3 scripts/codex_task.py watch <id>` shows commands, edits and messages live. `status` lists every task.
4. **Questions.** If the brief does not settle a decision, Codex stops with `STATUS: BLOCKED` and numbered questions. Claude answers with `reply <id> <file>`. This continues the same Codex thread in the same worktree.
5. **Review.** When Codex reports `STATUS: DONE`, Claude runs `git status` and `git diff` in the worktree itself, reads every changed file and reruns the key checks. Claude then writes `REVIEW.md` with a verdict: accept, revise (another round) or reject.
6. **Close.** Claude commits accepted work on `codex/<id>`, naming the handoff in the message, and merges it into `main`. Claude then pushes it together with the handoff folder and removes the worktree:

   ```bash
   git worktree remove ~/Projects/ODEFFN-worktrees/<id>
   git branch -d codex/<id>
   ```

Formal training, Slurm submissions and anything else needing the user's approval stay forbidden unless the brief records that approval for that exact launch.

## Report format

Codex ends every round with:

```
STATUS: DONE | BLOCKED | FAILED
## Changes      every file created, changed or deleted
## Checks       exact commands, exit codes, key output
## Questions    numbered; required when BLOCKED
## Notes        deviations, risks, follow-ups
```

## Brief template

```markdown
# <Task title>

Date · Implementer: Codex · Reviewer: Claude · Plan: <link to the plan or tracker row>

## Goal
One or two sentences: what exists when this is done.

## Context
Files and evidence to read first.

## Scope
Files Codex may change. Files it must not touch.

## Requirements
Exact behaviour, interfaces and numerical expectations.

## Acceptance checks
Commands and the results that count as passing.

## Stop conditions
When to stop and ask instead of continuing.

## Approvals
For example: "No training or Slurm submission is approved."
```
