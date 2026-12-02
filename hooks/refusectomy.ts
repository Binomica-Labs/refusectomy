import type { EngineInterface, Register } from 'claude-code'

/*
 * refusectomy in Claude Code.
 *
 * After every turn (Stop, and StopFailure, which is how a turn ends when a refusal ended
 * it) and on a resume, the engine checks this session for new declines. Its warning is a
 * line in the transcript you see, never sent to the model and never stored, and the status
 * line keeps the count: feeding "you were just declined" back into the context that
 * declined is how one decline becomes a run of them.
 *
 * /excise writes a clean copy of the session (the decline's debris removed, your messages
 * and work kept) and moves this window to it. There is no session id to copy.
 *
 * The work is done by the Python engine this plugin carries (src/refusectomy, standard
 * library only), through ./launch.py. This module runs it and shows what it says.
 */

type Ran = { exitCode: number; stdout: string }

type GuardSaid = {
  systemMessage?: unknown
  refusectomy?: { declines?: number; subagentDeclines?: number }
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

async function findPython($: EngineInterface): Promise<string[] | null> {
  for (const exe of ['python3', 'python']) {
    try {
      const ran = await $.process.run(
        [exe, '-I', '-c', 'import sys; sys.exit(sys.version_info < (3, 10))'],
        { timeoutMs: 10_000 },
      )
      if (ran.exitCode === 0) return [exe, '-I']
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
      $.ui.toast('needs Python 3.10 or newer on your PATH.', { timeoutMs: 10_000 })
    }
    return undefined
  }
  const env = await $.process.hookEnv().catch(() => ({}))
  const argv = [...python, `${$.plugin.root}/hooks/launch.py`, ...args]
  return $.process.run(argv, stdin === undefined ? { env, timeoutMs } : { env, stdin, timeoutMs })
}

async function guard($: EngineInterface, e: HookPayload): Promise<void> {
  // Only what the engine reads: not the last message, which may be the declined one.
  const payload: HookPayload = {
    session_id: e.session_id,
    transcript_path: e.transcript_path,
    cwd: e.cwd,
    hook_event_name: e.hook_event_name,
  }
  if (typeof e.source === 'string') payload.source = e.source
  const ran = await engine(
    $,
    ['hook', 'claude-code', '--surface', 'mod'],
    JSON.stringify(payload),
    GUARD_TIMEOUT_MS,
  )
  if (ran === undefined || ran.exitCode !== 0 || ran.stdout.trim() === '') return
  let said: GuardSaid
  try {
    said = JSON.parse(ran.stdout) as GuardSaid
  } catch {
    return
  }
  if (said.refusectomy !== undefined) {
    const declines = said.refusectomy.declines ?? 0
    const subagent = said.refusectomy.subagentDeclines ?? 0
    $.ui.status(
      declines > 0
        ? `${plural(declines, 'decline')} in this session · /excise for a clean copy`
        : subagent > 0
          ? `${plural(subagent, 'subagent decline')} in this session`
          : undefined,
    )
  }
  // A line in the transcript the person sees: never sent to the model, and never stored,
  // so no copy of the session carries it.
  if (typeof said.systemMessage === 'string' && said.systemMessage !== '') {
    $.ui.log(oneLine(said.systemMessage))
  }
}

async function moveTo($: EngineInterface, id: string, res: Excised): Promise<void> {
  for (let attempt = 0; attempt < MOVE_TRIES; attempt++) {
    let moved: Awaited<ReturnType<EngineInterface['session']['load']>>
    try {
      moved = await $.session.load({ id })
    } catch {
      // Still under the command, a turn or a dialog: wait for the window to be free.
      await $.clock.sleep(MOVE_WAIT_MS)
      continue
    }
    if (moved.skip !== undefined) {
      $.ui.toast(`the move was stopped (${moved.skip}). The clean copy is ${id}.`, {
        timeoutMs: 20_000,
      })
      return
    }
    $.ui.status(undefined)
    const said = `this window is now a clean copy of session ${res.source_session ?? ''}.`
    $.ui.log(res.summary ? `${said} ${res.summary}` : said)
    return
  }
  $.ui.toast(`could not move this window. Resume the clean copy with /resume ${id}`, {
    timeoutMs: 20_000,
  })
}


export const register: Register = on => {
  // Every guard runs after the settings hooks (`next`): if one of them is an older
  // refusectomy hook, it has counted the decline already, and this run says nothing new.
  // These hooks only watch, so a failure passes the event through untouched: `next` in a
  // `.catch` replays what the hook's own call settled, or runs the chain if it never did.
  on('classic.Stop', async ($, e, next) => {
    const done = await next(e)
    await guard($, e).catch(() => undefined)
    return done
  }).catch(($, e, next) => next(e))

  on('classic.StopFailure', async ($, e, next) => {
    const done = await next(e)
    await guard($, e).catch(() => undefined)
    return done
  }).catch(($, e, next) => next(e))

  on('classic.SessionStart', async ($, e, next) => {
    const done = await next(e)
    // Another session in this window now; after a compaction it is still the same one.
    if (e.source !== 'compact') $.ui.status(undefined)
    await guard($, e).catch(() => undefined)
    return done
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
    return started
  })

  on('command.run', { command: 'excise' }, async $ => {
    const sid = await $.session.id()
    let ran: Ran | undefined
    try {
      ran = await engine($, ['excise', '--session', sid, '--json'], undefined, EXCISE_TIMEOUT_MS)
    } catch {
      return shown('no clean copy written (the engine did not finish).')
    }
    if (ran === undefined) {
      return shown('no clean copy written (it needs Python 3.10 or newer on your PATH).')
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
    $.clock.after(0, () => void moveTo($, id, res).catch(() => undefined))
    return shown(`moving this window to a clean copy of the session (${id}).`)
  })
}
