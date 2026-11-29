#!/usr/bin/env python3
"""Run Codex engineering tasks in the background, follow them and continue them.

Claude (PI) writes handoffs/<id>/BRIEF.md. This script starts Codex on it as a
detached `codex exec`, so neither agent blocks and the run survives the calling
session. Each round keeps its raw events under handoffs/<id>/run/ (ignored by
Git). Codex's final message is saved as handoffs/<id>/round-<n>-report.md.

  codex_task.py start <id> [--worktree] [--thread NAME] [--sandbox MODE] [--effort E]
  codex_task.py wait <id>                 block until the current round ends
  codex_task.py reply <id> <file|->       continue the same Codex thread
  codex_task.py watch <id>                live, readable view of the events
  codex_task.py status [<id>]             one line per task

The workflow and the brief template are in handoffs/README.md.
Standard library only.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CODEX = os.environ.get('CODEX_BIN', 'codex')
SANDBOXES = ['read-only', 'workspace-write', 'danger-full-access']
CODEX_HOME = Path(os.environ.get('CODEX_HOME', Path.home() / '.codex'))
IDLE_SECONDS = 300  # a thread written more recently may be in use by someone else


def git(*args, cwd=None):
    return subprocess.run(['git', *args], cwd=cwd, check=True, text=True,
                          capture_output=True).stdout.strip()


# The main checkout, even when this file is run from a worktree copy.
COMMON_GIT = Path(git('rev-parse', '--path-format=absolute', '--git-common-dir',
                      cwd=Path(__file__).resolve().parent))
ROOT = COMMON_GIT.parent
HANDOFFS = ROOT / 'handoffs'
WORKTREES = Path(os.environ.get('ODEFFN_WORKTREES', ROOT.parent / 'ODEFFN-worktrees'))

PREAMBLE = """\
You are the implementing engineer for ODE-FFN task `{id}`. Claude, the PI,
wrote the brief below. Claude will review your actual diff and command output,
not your summary.

Working directory: {cwd}
{where}

Rules for this task:
- Follow AGENTS.md. Stay inside the brief's scope and the files it assigns you.
- Never launch formal training or submit Slurm jobs unless the brief states
  that the user approved that exact launch.
- If the brief and the repository do not settle a decision, stop and ask. This
  covers design choices, scope, ambiguous specifications and checks you cannot
  fix within scope. Do not guess. The `claude-review` tool is an independent
  reviewer without project context. Do not use it for PI decisions.
- End your final message with this report, filled in:

STATUS: DONE | BLOCKED | FAILED
## Changes
Every file you created, changed or deleted.
## Checks
The exact commands, their exit codes and the key output lines.
## Questions
Numbered. Required when BLOCKED.
## Notes
Anything the reviewer must know: deviations, risks, follow-ups.

----- BRIEF -----
"""

WHERE_WORKTREE = ("This is your own git worktree on branch `{branch}`, created from `{base}`.\n"
                  "Your sandbox keeps Git metadata read-only. Do not commit, push or merge, and do\n"
                  "not touch `main`. Leave every change in this worktree. Claude commits it after review.")
WHERE_READONLY = "This is the main checkout, read-only for you. Report findings; change nothing."

ATTACHED_NOTE = ("A new task, `{id}`, starts here. Earlier messages in this conversation\n"
                 "do not change its scope, working directory or rules.\n\n")

REPLY_HEADER ="Follow-up from Claude (PI), round {n} of task `{id}`. Same rules and report format.\n\n"


def die(message):
    sys.exit(f'codex_task: {message}')


def task_dir(task_id):
    path = HANDOFFS / task_id
    if not path.is_dir():
        die(f'no handoff folder {path}')
    return path


def load_state(task):
    path = task / 'run' / 'state.json'
    if not path.exists():
        die(f'{task.name} has not been started')
    return json.loads(path.read_text())


def save_state(task, state):
    path = task / 'run' / 'state.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(path)


def files(task, n):
    run = task / 'run'
    return {
        'prompt': run / f'prompt-{n}.md',
        'events': run / f'events-{n}.jsonl',
        'stderr': run / f'stderr-{n}.txt',
        'last': run / f'last-{n}.txt',
        'exit': run / f'exit-{n}',
        'report': task / f'round-{n}-report.md',
    }


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def round_state(task, state, n=None):
    """Return (n, 'running' | 'done' | 'interrupted', exit code or None)."""
    n = n or state['rounds'][-1]['n']
    f = files(task, n)
    if f['exit'].exists():
        return n, 'done', int(f['exit'].read_text().strip() or -1)
    pid = state['rounds'][n - 1]['pid']
    return n, ('running' if alive(pid) else 'interrupted'), None


def finalize(task, state, n):
    """Write the round report once Codex has stopped, even when it failed."""
    f = files(task, n)
    if f['report'].exists():
        return
    _, phase, code = round_state(task, state, n)
    if phase == 'running':
        return
    if f['last'].exists() and f['last'].read_text().strip():
        shutil.copyfile(f['last'], f['report'])
        return
    tail = f['stderr'].read_text(errors='replace')[-3000:] if f['stderr'].exists() else ''
    why = f'codex exited {code}' if phase == 'done' else 'the process was interrupted'
    f['report'].write_text(f'STATUS: FAILED\n\nNo final message: {why}.\n\n'
                           f'stderr tail:\n```\n{tail}\n```\n')


def thread_id_from(events_path, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if events_path.exists():
            for line in events_path.read_text(errors='replace').splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get('type') == 'thread.started':
                    return event.get('thread_id')
        time.sleep(1)
    return None


def resolve_thread(name):
    """Return the id of the Codex thread whose current name (or id) is `name`."""
    latest = {}
    index = CODEX_HOME / 'session_index.jsonl'
    if index.exists():
        for line in index.read_text(errors='replace').splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            latest[entry.get('id')] = entry.get('thread_name')
    if name in latest or rollout_age(name) is not None:
        return name  # already an id; unnamed threads are not in the index
    ids = [thread for thread, current in latest.items() if current == name]
    if len(ids) != 1:
        die(f'Codex thread name {name!r} matches {len(ids)} threads {ids}; pass the id instead')
    return ids[0]


def rollout_age(thread_id):
    """Seconds since the thread's record was last written, or None if it is not found."""
    hits = list(CODEX_HOME.glob(f'sessions/*/*/*/rollout-*-{thread_id}.jsonl'))
    return time.time() - max(p.stat().st_mtime for p in hits) if hits else None


def running_on(thread_id):
    """Names of started tasks with a running round on this thread."""
    busy = []
    for path in HANDOFFS.glob('*/run/state.json'):
        other = json.loads(path.read_text())
        if other.get('thread_id') == thread_id and other.get('rounds'):
            if round_state(path.parent.parent, other)[1] == 'running':
                busy.append(path.parent.parent.name)
    return busy


def launch(task, state, n, prompt):
    f = files(task, n)
    f['prompt'].write_text(prompt)
    argv = [CODEX, 'exec']
    # An attached thread is resumed from round 1; resume takes no --cd and
    # works in the process directory, which the wrapper sets to state['cwd'].
    resume = n > 1 or state.get('attached')
    if resume:
        argv += ['resume', state['thread_id']]
    argv += ['--json', '--skip-git-repo-check', '-o', str(f['last']),
             '-c', f'sandbox_mode="{state["sandbox"]}"']
    if state.get('model'):
        argv += ['-m', state['model']]
    if state.get('effort'):
        argv += ['-c', f'model_reasoning_effort="{state["effort"]}"']
    if not resume:
        argv += ['--cd', state['cwd']]
    argv.append('-')
    # The shell records the exit code, so a finished round is visible to any
    # later session even after this process and its caller are gone.
    wrapper = 'cd "$CWD" || exit 1; "$@" < "$PROMPT" > "$EVENTS" 2> "$STDERR"; echo $? > "$EXIT"'
    env = dict(os.environ, CWD=state['cwd'], PROMPT=str(f['prompt']), EVENTS=str(f['events']),
               STDERR=str(f['stderr']), EXIT=str(f['exit']))
    proc = subprocess.Popen(['/bin/sh', '-c', wrapper, 'sh', *argv], env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    state['rounds'].append({'n': n, 'pid': proc.pid, 'started': datetime.now().isoformat(timespec='seconds'),
                            'argv': argv})
    save_state(task, state)
    if not resume:
        state['thread_id'] = thread_id_from(f['events'], 90)
        save_state(task, state)
        if not state['thread_id']:
            print('warning: no thread id yet; check', f['stderr'])
    print(f'task {task.name} round {n}: pid {proc.pid}, thread {state["thread_id"]}')
    print(f'cwd {state["cwd"]}  sandbox {state["sandbox"]}')
    print(f'watch:  python3 {ROOT}/scripts/codex_task.py watch {task.name}')
    print(f'wait:   python3 {ROOT}/scripts/codex_task.py wait {task.name}')


def cmd_start(args):
    task = task_dir(args.id)
    if not (task / 'BRIEF.md').exists():
        die(f'write {task}/BRIEF.md first')
    (task / 'run').mkdir(exist_ok=True)
    if (task / 'run' / 'state.json').exists():
        die(f'{args.id} already started; use reply')
    thread_id = resolve_thread(args.thread) if args.thread else None
    if thread_id:
        busy = running_on(thread_id)
        if busy:
            die(f'thread {thread_id} is running task(s) {busy}; one task per thread at a time')
        age = rollout_age(thread_id)
        if age is None:
            die(f'no record of Codex thread {thread_id} under {CODEX_HOME}/sessions')
        if age < IDLE_SECONDS and not args.force:
            die(f'thread {thread_id} was written {int(age)}s ago and may be open elsewhere; '
                'wait, or pass --force')
    if args.worktree:
        # The worktree is cut from the base commit and sees nothing uncommitted.
        rel = f'handoffs/{args.id}/BRIEF.md'
        committed = subprocess.run(['git', 'show', f'{args.base}:{rel}'], cwd=ROOT,
                                   capture_output=True, text=True)
        if committed.returncode or committed.stdout != (task / 'BRIEF.md').read_text():
            die(f'commit {rel} to {args.base} first, so that the worktree holds the same brief')
        dirty = git('status', '--porcelain', '--untracked-files=no', cwd=ROOT)
        if dirty:
            print(f'warning: these uncommitted changes in {ROOT} are not in the worktree:\n{dirty}')
        branch = f'codex/{args.id}'
        cwd = WORKTREES / args.id
        WORKTREES.mkdir(parents=True, exist_ok=True)
        git('worktree', 'add', '-b', branch, str(cwd), args.base, cwd=ROOT)
        # workspace-write keeps .git read-only and turns off the network: Codex
        # edits files only, and Claude commits after review.
        sandbox = args.sandbox or 'workspace-write'
        where = WHERE_WORKTREE.format(branch=branch, base=args.base)
    else:
        branch, cwd = None, ROOT
        sandbox = args.sandbox or 'read-only'
        where = WHERE_READONLY
    state = {'id': args.id, 'cwd': str(cwd), 'branch': branch, 'base': args.base if branch else None,
             'base_sha': git('rev-parse', args.base, cwd=ROOT) if branch else None,
             'sandbox': sandbox, 'model': args.model, 'effort': args.effort,
             'thread_id': thread_id, 'attached': bool(thread_id), 'rounds': []}
    prompt = PREAMBLE.format(id=args.id, cwd=cwd, where=where) + (task / 'BRIEF.md').read_text()
    if thread_id:
        prompt = ATTACHED_NOTE.format(id=args.id) + prompt
    launch(task, state, 1, prompt)


def cmd_reply(args):
    task = task_dir(args.id)
    state = load_state(task)
    n, phase, _ = round_state(task, state)
    if phase == 'running':
        die(f'round {n} is still running')
    state['thread_id'] = state.get('thread_id') or thread_id_from(files(task, 1)['events'], 1)
    if not state['thread_id']:
        die('no thread id recorded; cannot resume')
    busy = [other for other in running_on(state['thread_id']) if other != args.id]
    if busy:
        die(f'thread {state["thread_id"]} is running task(s) {busy}; one task per thread at a time')
    finalize(task, state, n)
    if args.sandbox:
        state['sandbox'] = args.sandbox
    text = sys.stdin.read() if args.prompt == '-' else Path(args.prompt).read_text()
    (task / f'round-{n + 1}-prompt.md').write_text(text)
    launch(task, state, n + 1, REPLY_HEADER.format(n=n + 1, id=args.id) + text)


def cmd_wait(args):
    task = task_dir(args.id)
    state = load_state(task)
    n, phase, code = round_state(task, state)
    while phase == 'running':
        time.sleep(args.interval)
        n, phase, code = round_state(task, state)
    finalize(task, state, n)
    report = files(task, n)['report']
    print(f'task {args.id} round {n}: {phase}, exit {code}. Report: {report}\n')
    print(report.read_text())
    sys.exit(0 if phase == 'done' and code == 0 else 1)


def last_agent_message(events_path):
    text = ''
    if events_path.exists():
        for line in events_path.read_text(errors='replace').splitlines():
            try:
                item = json.loads(line).get('item') or {}
            except json.JSONDecodeError:
                continue
            if item.get('type') == 'agent_message':
                text = item.get('text', '')
    return ' '.join(text.split())


def cmd_status(args):
    tasks = [task_dir(args.id)] if args.id else sorted(p.parent.parent for p in HANDOFFS.glob('*/run/state.json'))
    if not tasks:
        print('no started tasks')
    for task in tasks:
        state = load_state(task)
        n, phase, code = round_state(task, state)
        finalize(task, state, n)
        f = files(task, n)
        age = ''
        if f['events'].exists():
            age = f'{int(time.time() - f["events"].stat().st_mtime)}s since last event'
        status = ''
        if f['report'].exists():
            status = next((l for l in f['report'].read_text().splitlines() if l.startswith('STATUS:')), '')
        exit_text = f' exit {code}' if code is not None else ''
        print(f'{task.name}  round {n}  {phase}{exit_text}  {age}  {status}')
        message = last_agent_message(f['events'])
        if message and phase == 'running':
            print(f'    last: {message[:160]}')


def short_command(command):
    for prefix in ("/bin/zsh -lc ", "/bin/bash -lc ", "bash -lc ", "zsh -lc "):
        if command.startswith(prefix):
            command = command[len(prefix):]
            if command[:1] == command[-1:] and command[:1] in "'\"":
                command = command[1:-1]
    return command


def render(event, verbose):
    kind = event.get('type', '')
    item = event.get('item') or {}
    itype = item.get('type', '')
    stamp = datetime.now().strftime('%H:%M:%S')
    if kind == 'thread.started':
        return f'{stamp} thread {event.get("thread_id")}'
    if kind == 'item.completed' and itype == 'agent_message':
        return f'{stamp} codex: {item.get("text", "")}'
    if kind == 'item.started' and itype == 'command_execution':
        return f'{stamp} $ {short_command(item.get("command", ""))}'
    if kind == 'item.completed' and itype == 'command_execution':
        output = (item.get('aggregated_output') or '').strip().splitlines()
        shown = output if verbose else output[-3:]
        lines = [f'         exit {item.get("exit_code")}'] + [f'         | {l[:200]}' for l in shown]
        return '\n'.join(lines)
    if kind == 'item.completed' and itype == 'file_change':
        changes = item.get('changes') or []
        paths = ', '.join(f'{c.get("kind", "")} {c.get("path", "")}'.strip() for c in changes)
        return f'{stamp} edit {paths}'
    if kind == 'item.completed' and itype == 'mcp_tool_call':
        return f'{stamp} tool {item.get("server", "")}.{item.get("tool", "")} {item.get("status", "")}'
    if kind == 'item.completed' and itype == 'reasoning' and verbose:
        return f'{stamp} (thinking) {" ".join((item.get("text") or "").split())[:300]}'
    if kind == 'turn.completed':
        usage = event.get('usage') or {}
        return f'{stamp} turn completed, tokens in {usage.get("input_tokens")} out {usage.get("output_tokens")}'
    if kind in ('turn.failed', 'error'):
        return f'{stamp} ERROR {event.get("message") or (event.get("error") or {}).get("message")}'
    return None


def cmd_watch(args):
    task = task_dir(args.id)
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    state = load_state(task)
    n = state['rounds'][-1]['n'] if args.round is None else args.round
    while True:
        f = files(task, n)
        print(f'===== {task.name} round {n} =====', flush=True)
        while not f['events'].exists():
            time.sleep(1)
        with f['events'].open(errors='replace') as stream:
            while True:
                line = stream.readline()
                if line:
                    try:
                        text = render(json.loads(line), args.verbose)
                    except json.JSONDecodeError:
                        text = None
                    if text:
                        print(text, flush=True)
                    continue
                _, phase, code = round_state(task, load_state(task), n)
                if phase != 'running':
                    print(f'===== round {n} {phase}, exit {code} =====', flush=True)
                    break
                time.sleep(1)
        if args.once:
            return
        print('waiting for the next round (Ctrl-C to stop)', flush=True)
        while len(load_state(task)['rounds']) <= n:
            time.sleep(2)
        n += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    start = sub.add_parser('start', help='start Codex on handoffs/<id>/BRIEF.md')
    start.add_argument('id')
    start.add_argument('--worktree', action='store_true',
                       help='work on branch codex/<id> in its own worktree; otherwise read-only in main')
    start.add_argument('--base', default='main')
    start.add_argument('--sandbox', choices=SANDBOXES,
                       help='default: workspace-write with --worktree, otherwise read-only; '
                            'anything wider needs the user\'s approval')
    start.add_argument('--model')
    start.add_argument('--effort', help='model_reasoning_effort, e.g. high or xhigh')
    start.add_argument('--thread', help='continue this existing Codex thread (name or id) '
                                        'instead of starting a new one')
    start.add_argument('--force', action='store_true',
                       help='attach even if the thread was written in the last five minutes')
    start.set_defaults(func=cmd_start)
    reply = sub.add_parser('reply', help='continue the task thread with a follow-up prompt')
    reply.add_argument('id')
    reply.add_argument('prompt', help='file with the follow-up, or - for stdin')
    reply.add_argument('--sandbox', choices=SANDBOXES, help='change the sandbox from this round on')
    reply.set_defaults(func=cmd_reply)
    wait = sub.add_parser('wait', help='block until the current round ends, then print its report')
    wait.add_argument('id')
    wait.add_argument('--interval', type=float, default=10)
    wait.set_defaults(func=cmd_wait)
    watch = sub.add_parser('watch', help='follow the events in readable form')
    watch.add_argument('id')
    watch.add_argument('--round', type=int)
    watch.add_argument('--once', action='store_true', help='stop after this round')
    watch.add_argument('--verbose', action='store_true', help='full command output and reasoning')
    watch.set_defaults(func=cmd_watch)
    status = sub.add_parser('status', help='one line per started task')
    status.add_argument('id', nargs='?')
    status.set_defaults(func=cmd_status)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
