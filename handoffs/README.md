# Agent handoffs

Each engineering task has one folder. Claude (PI) writes the brief and reviews the result. A worker (Codex, Claude or Antigravity) implements it in its own worktree and reports back. The folder is the shared record: any later session can pick up a task from it without the chat history.

```
handoffs/<YYYYMMDD>-<slug>/
  BRIEF.md              Claude: the task, in the template below
  round-<n>-report.md   worker: the final report of round n
  round-<n>-prompt.md   Claude: the follow-up that started round n (n ≥ 2)
  REVIEW.md             Claude: the verdict on the reviewed commits
  run/                  raw events, full prompts, stderr and state (not in Git)
```

## Workflow

1. **Brief.** Claude writes `BRIEF.md` and commits it to `main` (no push needed yet). The worktree is cut from `main`, so it sees only committed files.
2. **Start.** Load the `orchestration` skill, which prints the guide for the installed Orca version. Then start one worker per task:

   ```bash
   orca orchestration worker-start --environment local --spec-file <spec> --agent <claude|codex|antigravity> \
     --worktree current
   ```

   The spec points at `handoffs/<id>/BRIEF.md` and states what the worker owns, what it must not touch and what it reports. A wider sandbox than the agent's default needs the user's approval.

   **Isolation.** Orca lists ODEFFN as a folder project, so `--worktree new-child` fails. Until ODEFFN is a Git project there, a worker that changes code gets an existing Git worktree that is merged and clean, fast-forwarded to `main`. The spec names that directory as the only place it may edit. A read-only task writes one report file in the shared checkout. Once Orca lists it as Git, use `--worktree new-child --name <id> --base-branch main`.
3. **Follow.** Claude ends its turn and Orca wakes it. Use `orca orchestration worker-read --dispatch <id>` for recent output. Do not poll.
4. **Questions.** The worker asks through Orca. Claude answers with `orca orchestration reply --id <message>` when the answer follows from the brief, the plan or the user's instructions. Otherwise Claude asks the user. `orca orchestration send --to dispatch:<id>` starts a further round in the same worktree.
5. **Review.** When the worker reports `STATUS: DONE`, Claude runs `git status` and `git diff` in the worktree itself, reads every changed file and reruns the key checks. Claude then writes `REVIEW.md` with a verdict: accept, revise (another round) or reject.
6. **Close.** Claude commits accepted work on the worker's branch, naming the handoff in the message, and merges it into `main`. Claude then pushes it together with the handoff folder and releases the worker through Orca.

**Retired on 2 December 2026:** `scripts/codex_task.py`, which sent briefs into the Codex conversation ODEFFN. It is kept because tasks started before that date finish on it, and because it reads their records. Those tasks use branches `codex/<id>` under `~/Projects/ODEFFN-worktrees/`.

A worker submits only the jobs its brief names. Claude launches training after review; since 1 December 2026 that needs no approval from the user (see `AGENTS.md`).

## Report format

A worker ends every round with:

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

Date · Implementer: <agent> · Reviewer: Claude · Plan: <link to the plan or tracker row>

## Goal
One or two sentences: what exists when this is done.

## Context
Files and evidence to read first.

## Scope
Files the worker may change. Files it must not touch.

## Requirements
Exact behaviour, interfaces and numerical expectations.

## Acceptance checks
Commands and the results that count as passing.

## Stop conditions
When to stop and ask instead of continuing.

## Approvals
For example: "No training or Slurm submission is approved."
```
