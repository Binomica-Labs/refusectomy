import type { EngineInterface, Register } from 'claude-code'

/*
 * refusectomy in Claude Code.
 *
 * After every turn (Stop, and StopFailure, which is how a turn ends when a refusal ended
 * it) and on a resume, the engine checks this session for new declines. Its warning is a
 * line in the transcript for the person, which the model never reads, and the status line
 * keeps the count: feeding "you were just declined" back into the context that declined
 * is how one decline becomes a run of them. Installed or reloaded mid-session, the plugin
 * puts the session's count on the status line straight away.
 *
 * /excise writes a clean copy of the session (the decline's debris removed, your messages
 * and work kept) and moves this window to it. There is no session id to copy.
 *
 * The work is done by the Python engine this plugin carries (src/refusectomy, standard
 * library only), through ./launch.py. This module runs it and shows what it says.
 */

type Ran = { exitCode: number; stdout: string }

// copyDeclined: this session is a clean copy /excise wrote, and it declined too. The debris
// was not the cause, so no further copy is offered: the engine says to start fresh.
type Counts = { declines?: number; subagentDeclines?: number; copyDeclined?: boolean }

// A window open beside this one that refusectomy is not running in: it started before the
// plugin was installed or updated. The engine finds it, and says what to tell.
type Elsewhere = { text?: unknown }

type GuardSaid = {
  systemMessage?: unknown
  refusectomy?: Counts
  elsewhere?: unknown
}

type Excised = {
  error?: string
  busy?: boolean
  problems?: string[]
  written?: boolean
  fork_session?: string
  source_session?: string
  summary?: string
}

type HookPayload = {
  session_id: string
  transcript_path: string
  cwd: string
  hook_event_name: string
  source?: string
}

const GUARD_TIMEOUT_MS = 9_000
const EXCISE_TIMEOUT_MS = 300_000
const MOVE_TRIES = 40
const MOVE_WAIT_MS = 250
// A plugin installed or reloaded mid-session hears no SessionStart: its start looks at the
// session itself, unless a check has begun by then (a new or resumed session has one).
const START_LOOK_MS = 2_000

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? '' : 's'}`
}

// `$.ui.log` draws one line, under the plugin's name: the engine's warning is written for
// a terminal, several indented lines that begin with that name.
function oneLine(text: string): string {
  return text
    .replace(/^refusectomy: /, '')
    .split('\n')
    .map(part => part.trim())
    .filter(part => part !== '')
    .join(' ')
}

function shown(text: string) {
  // The person's alone: it goes in no request, so the model never reads it. Claude Code
  // draws it under the plugin's name, as it does the status line and toasts.
  return { text, isTextDisplayOnly: true as const }
}

// undefined: not looked for yet; null: none found on PATH (said once).
let python: string[] | null | undefined
let saidNoPython = false
// Checks begun since this module loaded: one at every turn's end and every session start.
let checks = 0
// Each /excise's move; a newer /excise supersedes an older one still waiting to move.
let moves = 0

// The names a Python 3.9+ goes by, in order. On Windows `python3` and `python` can be the
// Store's placeholders, which exit non-zero, and the launcher `py -3` is the one installed.
const PYTHONS: readonly (readonly string[])[] = [['python3'], ['python'], ['py', '-3']]

async function findPython($: EngineInterface): Promise<string[] | null> {
  for (const exe of PYTHONS) {
    try {
      const ran = await $.process.run(
        [...exe, '-I', '-c', 'import sys; sys.exit(sys.version_info < (3, 9))'],
        { timeoutMs: 10_000 },
      )
      if (ran.exitCode === 0) return [...exe, '-I']
    } catch {
      // not on PATH under this name
    }
  }
  return null
}

async function engine(
  $: EngineInterface,
  args: string[],
  stdin: string | undefined,
  timeoutMs: number,
): Promise<Ran | undefined> {
  if (python === undefined) python = await findPython($)
  if (python === null) {
    if (!saidNoPython) {
      saidNoPython = true
      $.ui.toast('needs Python 3.9 or newer on your PATH.', { timeoutMs: 10_000 })
    }
    return undefined
  }
  const env = await $.process.hookEnv().catch(() => ({}))
  const argv = [...python, `${$.plugin.root}/hooks/launch.py`, ...args]
  return $.process.run(argv, stdin === undefined ? { env, timeoutMs } : { env, stdin, timeoutMs })
}

// /excise is a terminal command: in the desktop app, VS Code or a -p run it is not there
// to offer.
async function canExcise($: EngineInterface): Promise<boolean> {
  try {
    return (await $.session.surfaces()).includes('terminal')
  } catch {
    return true
  }
}

function parsed(ran: Ran | undefined): GuardSaid | undefined {
  if (ran === undefined || ran.exitCode !== 0 || ran.stdout.trim() === '') return undefined
  try {
    const said: unknown = JSON.parse(ran.stdout)
    return typeof said === 'object' && said !== null ? (said as GuardSaid) : undefined
  } catch {
    return undefined
  }
}

// Lines for the person, in this window, about other open windows refusectomy does not run in:
// the first time each is seen, and each decline there. Like every line here, the model
// never reads them.
function tellElsewhere($: EngineInterface, said: GuardSaid): void {
  const ws: unknown[] = Array.isArray(said.elsewhere) ? said.elsewhere : []
  for (const w of ws) {
    const text = typeof w === 'object' && w !== null ? (w as Elsewhere).text : undefined
    if (typeof text === 'string' && text !== '') $.ui.log(oneLine(text))
  }
}

function showCounts($: EngineInterface, counts: Counts, offer: boolean): void {
  const declines = counts.declines ?? 0
  const subagent = counts.subagentDeclines ?? 0
  let text: string | undefined
  if (declines > 0 && counts.copyDeclined === true) {
    text = `${plural(declines, 'decline')} in this copy · /clear to start fresh`
  } else if (declines > 0) {
    text = `${plural(declines, 'decline')} in this session${offer ? ' · /excise for a clean copy' : ''}`
  } else if (subagent > 0) {
    text = `${plural(subagent, 'subagent decline')} in this session`
  }
  $.ui.status(text)
}

async function guard($: EngineInterface, e: HookPayload): Promise<void> {
  checks++
  // Only what the engine reads: not the last message, which may be the declined one.
  const payload: HookPayload = {
    session_id: e.session_id,
    transcript_path: e.transcript_path,
    cwd: e.cwd,
    hook_event_name: e.hook_event_name,
  }
  if (typeof e.source === 'string') payload.source = e.source
  const offer = await canExcise($)
  const said = parsed(
    await engine(
      $,
      ['hook', 'claude-code', '--surface', 'mod', ...(offer ? [] : ['--excise-command', ''])],
      JSON.stringify(payload),
      GUARD_TIMEOUT_MS,
    ),
  )
  if (said === undefined) return
  if (said.refusectomy !== undefined) showCounts($, said.refusectomy, offer)
  // A line in the transcript for the person: Claude Code keeps it as a notice the model
  // never reads, and /excise leaves it out of the clean copy.
  if (typeof said.systemMessage === 'string' && said.systemMessage !== '') {
    $.ui.log(oneLine(said.systemMessage))
  }
  tellElsewhere($, said)
}

// The count alone, for the status line: what is new stays new, for the next turn's check
// to say.
async function look($: EngineInterface): Promise<void> {
  const sid = await $.session.id()
  const said = parsed(
    await engine(
      $,
      ['hook', 'claude-code', '--surface', 'mod', '--peek', '--session', sid, '--no-stdin'],
      undefined,
      GUARD_TIMEOUT_MS,
    ),
  )
  if (said === undefined) return
  if (said.refusectomy !== undefined) showCounts($, said.refusectomy, await canExcise($))
  tellElsewhere($, said)
}

// Where /excise left the window: its session, which /excise it was, and the checks by then.
type From = { session: string; move: number; checks: number }

async function moveTo($: EngineInterface, id: string, res: Excised, from: From): Promise<void> {
  for (let attempt = 0; attempt < MOVE_TRIES; attempt++) {
    // The window may have moved on while this waited for it to be free. A newer /excise
    // moves it instead; in another session now, the person went there themselves.
    if (from.move !== moves) return
    if ((await $.session.id().catch(() => from.session)) !== from.session) return
    if (checks !== from.checks) {
      // A turn ended here since the copy was cut, so the copy lacks it.
      $.ui.toast('a turn ran here after the copy was made, so it lacks that turn. Type /excise again for a copy that has it.', {
        timeoutMs: 20_000,
      })
      return
    }
    let moved: Awaited<ReturnType<EngineInterface['session']['load']>>
    try {
      moved = await $.session.load({ id })
    } catch {
      // Still under the command, a turn or a dialog: wait for the window to be free.
      await $.clock.sleep(MOVE_WAIT_MS)
      continue
    }
    if (moved.skip !== undefined) {
      $.ui.toast(`the move was stopped (${moved.skip}). Type /excise again to move to a clean copy.`, {
        timeoutMs: 20_000,
      })
      return
    }
    $.ui.status(undefined)
    const said = `this window is now a clean copy of session ${res.source_session ?? ''}.`
    $.ui.log(res.summary ? `${said} ${res.summary}` : said)
    return
  }
  $.ui.toast('could not move this window just now. Type /excise again to move to a clean copy.', {
    timeoutMs: 20_000,
  })
}


export const register: Register = on => {
  // Every check runs before the settings hooks (`next`). An older refusectomy hook among
  // them shares this state, finds nothing new and says nothing, so a decline is told once,
  // here, with /excise. These hooks only watch, so a failure passes the event through
  // untouched: `next` in a `.catch` replays what the hook's own call settled, or runs the
  // chain if it never did.
  on('classic.Stop', async ($, e, next) => {
    await guard($, e).catch(() => undefined)
    return next(e)
  }).catch(($, e, next) => next(e))

  on('classic.StopFailure', async ($, e, next) => {
    await guard($, e).catch(() => undefined)
    return next(e)
  }).catch(($, e, next) => next(e))

  on('classic.SessionStart', async ($, e, next) => {
    // Another session in this window now; after a compaction it is still the same one.
    if (e.source !== 'compact') $.ui.status(undefined)
    await guard($, e).catch(() => undefined)
    return next(e)
  }).catch(($, e, next) => next(e))

  on('session.start', async ($, e, next) => {
    const started = await next(e)
    await $.command
      .register({
        name: 'excise',
        description: "Continue in a clean copy of this session, without the declines' debris",
        isTerminalOnly: true,
      })
      .catch(() => undefined)
    if (e.isInteractive) {
      const before = checks
      $.clock.after(START_LOOK_MS, () => {
        if (checks === before) void look($).catch(() => undefined)
      })
    }
    return started
  })

  on('command.run', { command: 'excise' }, async $ => {
    const sid = await $.session.id()
    const from: From = { session: sid, move: ++moves, checks }
    let ran: Ran | undefined
    try {
      ran = await engine($, ['excise', '--session', sid, '--json'], undefined, EXCISE_TIMEOUT_MS)
    } catch {
      return shown('no clean copy written (the engine did not finish).')
    }
    if (ran === undefined) {
      return shown('no clean copy written (it needs Python 3.9 or newer on your PATH).')
    }
    let res: Excised
    try {
      res = JSON.parse(ran.stdout) as Excised
    } catch {
      return shown(`no clean copy written (the engine exited with ${ran.exitCode}).`)
    }
    if (res.error) return shown(`no clean copy written (${res.error}).`)
    if (res.busy) {
      return shown('a clean copy of this session is being written now; try /excise again shortly.')
    }
    if (res.problems && res.problems.length > 0) {
      return shown(`no clean copy written: ${res.problems[0]}`)
    }
    const id = res.fork_session
    if (!res.written || !id) {
      return shown('this session has no declines, so there is nothing to excise.')
    }
    // Moved once this command has finished, so its own output stays in this session's
    // transcript and none of it lands in the copy.
    $.clock.after(0, () => void moveTo($, id, res, from).catch(() => undefined))
    return shown(`moving this window to a clean copy of the session (${id}).`)
  })
}
