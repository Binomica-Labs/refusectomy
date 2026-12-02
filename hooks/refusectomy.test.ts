import { expect, mock, test } from 'claude-code/testing'
import type { On } from 'claude-code'

// The engine is stubbed: each test says what `launch.py <args>` prints. The plugin's own
// logic is what is under test -- what it passes the engine, and what it shows whom.

type Out = { exitCode: number; stdout: string }
type Engine = (args: readonly string[], stdin: string | undefined) => Out

const WARNING = 'refusectomy: 2nd decline in this session (bio).\n  Or carry on ...'

// only: the one interpreter name that answers the probe (default: any).
// sid: the window's session, which a test may change under the plugin.
type Opts = { python?: boolean; only?: string; loads?: (id: string) => object; surfaces?: string[]; sid?: { now: string } }

function world(on: On, engine: Engine, opts: Opts = {}) {
  const seen = {
    runs: [] as { args: readonly string[]; stdin: string | undefined }[],
    // The interpreter each engine run went through: what comes before launch.py.
    via: [] as string[][],
    status: [] as (string | undefined)[],
    toasts: [] as string[],
    logs: [] as string[],
    loads: [] as string[],
    // What ran, in order: the engine, or the settings hooks beneath the plugin.
    order: [] as string[],
  }
  on('ui.log', (_, e) => {
    seen.logs.push(e.text)
    return { value: undefined }
  })
  on('process.run', (_, e) => {
    if (e.argv.includes('-c')) {
      // the interpreter probe
      const ok = opts.python !== false && (opts.only === undefined || e.argv[0] === opts.only)
      return { value: ran({ exitCode: ok ? 0 : 1, stdout: '' }) }
    }
    const at = e.argv.findIndex(a => a.endsWith('/hooks/launch.py'))
    const args = e.argv.slice(at + 1)
    seen.via.push(e.argv.slice(0, at))
    seen.runs.push({ args, stdin: e.init?.stdin })
    seen.order.push('engine')
    return { value: ran(engine(args, e.init?.stdin)) }
  })
  on('process.hookEnv', () => ({ value: {} }))
  on('ui.status', (_, e) => {
    seen.status.push(e.text)
    return { value: undefined }
  })
  on('ui.toast', (_, e) => {
    seen.toasts.push(e.text)
    return { value: undefined }
  })
  on('session.id', () => ({ value: opts.sid?.now ?? 'source-sid' }))
  on('session.surfaces', () => ({ value: (opts.surfaces ?? ['terminal']) as never }))
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  // Only the engine can bind a session (a test's hook may answer { skip } alone), so here
  // every move is held; the move itself is exercised end to end, in a real terminal.
  on('session.load', (_, e) => {
    seen.loads.push(e.id ?? '')
    if (opts.loads) opts.loads(e.id ?? '')
    return { skip: 'held by the test' }
  })
  // Nothing sits beneath the plugin in a test: these stand for the settings hooks and the
  // engine's own session start, answering as an empty chain does.
  const settings = () => {
    seen.order.push('settings')
    return {}
  }
  on('classic.Stop', settings)
  on('classic.StopFailure', settings)
  on('classic.SessionStart', settings)
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  return seen
}

const said = (o: object): Out => ({ exitCode: 0, stdout: JSON.stringify(o) })
const ran = (out: Out) => ({ ...out, stderr: '', isStdoutTruncated: false, isStderrTruncated: false })
// What the person typing /excise at the prompt sends.
const typed = {
  command: 'excise',
  args: '',
  origin: { kind: 'composer' as const },
  presentation: { isFullscreen: false, columns: 120 },
}
const silent: Out = { exitCode: 0, stdout: '' }

test('a decline at the end of a turn is shown to the person, ahead of the settings hooks', async ($, on) => {
  const seen = world(on, () =>
    said({ systemMessage: WARNING, refusectomy: { declines: 2, subagentDeclines: 0 } }),
  )
  const rows = mock.session(on)
  await $.classic.Stop({ stop_hook_active: false, last_assistant_message: 'the declined text' })

  expect(seen.runs).toHaveLength(1)
  expect(seen.runs[0]?.args).toEqual(['hook', 'claude-code', '--surface', 'mod'])
  const payload = JSON.parse(seen.runs[0]?.stdin ?? '{}')
  expect(payload.hook_event_name).toBe('Stop')
  // Only what the engine reads goes to it: never the last message, which may be the declined one.
  expect(payload.last_assistant_message).toBeUndefined()
  expect(Object.keys(payload).sort()).toEqual(['cwd', 'hook_event_name', 'session_id', 'transcript_path'])

  // A transcript line for the person: nothing is appended for the model to read.
  expect(seen.logs).toEqual(['2nd decline in this session (bio). Or carry on ...'])
  expect(rows.appended()).toHaveLength(0)
  expect(seen.status.at(-1)).toBe('2 declines in this session · /excise for a clean copy')
  // First, so an older refusectomy hook beneath, sharing the state, has nothing new to say.
  expect(seen.order).toEqual(['engine', 'settings'])
})

test('outside a terminal /excise is not there, so nothing offers it', async ($, on) => {
  const seen = world(on, () => said({ systemMessage: WARNING, refusectomy: { declines: 2 } }), {
    surfaces: ['vscode'],
  })
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.runs[0]?.args).toEqual(['hook', 'claude-code', '--surface', 'mod', '--excise-command', ''])
  expect(seen.status.at(-1)).toBe('2 declines in this session')
})

test('installed or reloaded mid-session: the count is on the status line straight away', async ($, on) => {
  const clock = mock.clock(on)
  const seen = world(on, () => said({ refusectomy: { declines: 5, subagentDeclines: 0 } }))
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  expect(seen.runs).toHaveLength(0)
  await clock.advance(2_000)
  expect(seen.runs.map(r => r.args)).toEqual([
    ['hook', 'claude-code', '--surface', 'mod', '--peek', '--session', 'source-sid', '--no-stdin'],
  ])
  expect(seen.status).toEqual(['5 declines in this session · /excise for a clean copy'])
  // The count only: the warning is the next turn's check's to give.
  expect(seen.logs).toHaveLength(0)
})

test('a session that starts with its own SessionStart check is not looked at twice', async ($, on) => {
  const clock = mock.clock(on)
  const seen = world(on, () => silent)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  await $.classic.SessionStart({ source: 'startup' })
  await clock.advance(10_000)
  expect(seen.runs).toHaveLength(1)
  expect(seen.runs[0]?.args).not.toContain('--peek')
})

test('a -p run has no status line to fill', async ($, on) => {
  const clock = mock.clock(on)
  const seen = world(on, () => said({ refusectomy: { declines: 5 } }))
  await $.session.start({ cwd: '/', surface: null, isInteractive: false })
  await clock.advance(10_000)
  expect(seen.runs).toHaveLength(0)
})

test('a turn a refusal ended (StopFailure) is shown the same way, at once', async ($, on) => {
  const seen = world(on, () => said({ systemMessage: WARNING, refusectomy: { declines: 1 } }))
  const rows = mock.session(on)
  await $.classic.StopFailure({ error: 'invalid_request' })

  expect(JSON.parse(seen.runs[0]?.stdin ?? '{}').hook_event_name).toBe('StopFailure')
  expect(seen.logs).toEqual(['2nd decline in this session (bio). Or carry on ...'])
  expect(rows.appended()).toHaveLength(0)
  expect(seen.status.at(-1)).toBe('1 decline in this session · /excise for a clean copy')
})

test('nothing new: nothing said, and the status line keeps the count', async ($, on) => {
  let declines = 2
  const seen = world(on, () => said({ refusectomy: { declines, subagentDeclines: 0 } }))
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.logs).toHaveLength(0)
  expect(seen.status).toEqual(['2 declines in this session · /excise for a clean copy'])

  declines = 0
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.status.at(-1)).toBeUndefined()
})

test('an engine with nothing to say leaves the status line alone', async ($, on) => {
  const seen = world(on, () => silent)
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.runs).toHaveLength(1)
  expect(seen.logs).toHaveLength(0)
  expect(seen.status).toHaveLength(0)
})

test('subagent-only declines name no /excise', async ($, on) => {
  const seen = world(on, () =>
    said({ systemMessage: 'refusectomy: 1 subagent request declined', refusectomy: { declines: 0, subagentDeclines: 1 } }),
  )
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.status.at(-1)).toBe('1 subagent decline in this session')
})

test('a clean copy that declined too points to /clear, never to another copy', async ($, on) => {
  const seen = world(on, () =>
    said({ systemMessage: WARNING, refusectomy: { declines: 1, subagentDeclines: 0, copyDeclined: true } }),
  )
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.status.at(-1)).toBe('1 decline in this copy · /clear to start fresh')
  expect(seen.status.join(' ')).not.toContain('/excise')
})

test('a window refusectomy is not running in is told here, at a turn end and at a look', async ($, on) => {
  const clock = mock.clock(on)
  const line =
    'refusectomy: 2 declines in the window in ~/x, with no warning: it started before refusectomy was installed or updated, so refusectomy is not running there. Type /reload-plugins in it.'
  const seen = world(on, () => said({ refusectomy: { declines: 0 }, elsewhere: [{ text: line }, { text: 7 }, 'junk'] }))
  const rows = mock.session(on)
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.logs).toEqual([line.replace(/^refusectomy: /, '')])
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  await clock.advance(2_000)                  // the look a load makes
  expect(seen.runs.at(-1)?.args).toContain('--peek')
  expect(seen.logs).toHaveLength(2)
  expect(rows.appended()).toHaveLength(0)     // for the person: nothing goes to the model
  expect(seen.status).toEqual([undefined, undefined])
})

test('an elsewhere of the wrong shape shows nothing', async ($, on) => {
  const seen = world(on, () => said({ elsewhere: 'not a list' }))
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.logs).toHaveLength(0)
})

test('an engine that fails or prints nonsense shows nothing and passes the event through', async ($, on) => {
  const outs: Out[] = [{ exitCode: 1, stdout: '' }, { exitCode: 0, stdout: 'not json' }, said({ systemMessage: 42 })]
  let out: Out = { exitCode: 1, stdout: '' }
  const seen = world(on, () => out)
  const rows = mock.session(on)
  for (out of outs) {
    expect(await $.classic.Stop({ stop_hook_active: false })).toEqual({})
  }
  expect(seen.runs).toHaveLength(3)
  expect(rows.appended()).toHaveLength(0)
  expect(seen.logs).toHaveLength(0)
  expect(seen.status).toHaveLength(0)
})

test('a new or resumed session clears the status line; a compaction keeps it', async ($, on) => {
  const seen = world(on, () => silent)
  await $.classic.SessionStart({ source: 'resume' })
  expect(seen.status).toEqual([undefined])
  const payload = JSON.parse(seen.runs[0]?.stdin ?? '{}')
  expect(payload.source).toBe('resume')

  await $.classic.SessionStart({ source: 'compact' })
  expect(seen.status).toEqual([undefined])
})

test('no Python: said once, and the guard stays out of the way', async ($, on) => {
  const seen = world(on, () => said({ systemMessage: WARNING }), { python: false })
  const rows = mock.session(on)
  await $.classic.Stop({ stop_hook_active: false })
  await $.classic.Stop({ stop_hook_active: false })

  expect(seen.runs).toHaveLength(0)
  expect(rows.appended()).toHaveLength(0)
  expect(seen.logs).toHaveLength(0)
  expect(seen.toasts).toEqual(['needs Python 3.9 or newer on your PATH.'])
})

test('where only the py launcher answers (Windows), the engine runs through it', async ($, on) => {
  const seen = world(on, () => silent, { only: 'py' })
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.via).toEqual([['py', '-3', '-I']])
})

test('python3 is preferred where it answers', async ($, on) => {
  const seen = world(on, () => silent)
  await $.classic.Stop({ stop_hook_active: false })
  expect(seen.via).toEqual([['python3', '-I']])
})

test('/excise writes the copy, then asks to move the window to it', async ($, on) => {
  const clock = mock.clock(on)
  const seen = world(on, args =>
    args[0] === 'excise'
      ? said({ written: true, fork_session: 'copy-sid', source_session: 'source-sid', summary: 'clean copy copy-sid -- removed 2 ...' })
      : silent,
  )
  const rows = mock.session(on)
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })

  const ran = await $.command.run(typed)
  expect(seen.runs.at(-1)?.args).toEqual(['excise', '--session', 'source-sid', '--json'])
  expect(ran.text).toContain('moving this window to a clean copy')
  // The command's own output is for the person alone.
  expect(ran.isTextDisplayOnly).toBe(true)
  // Not moved inside the command: its output belongs to the session it ran in.
  expect(seen.loads).toHaveLength(0)

  await clock.advance(0)
  expect(seen.loads).toEqual(['copy-sid'])
  // Held: nothing is said in the session, and there is no id to copy: /excise again.
  expect(rows.appended()).toHaveLength(0)
  expect(seen.logs).toHaveLength(0)
  expect(seen.toasts.at(-1)).toBe('the move was stopped (held by the test). Type /excise again to move to a clean copy.')
})

test('/excise with nothing to remove, busy, a failed copy, no transcript, or a declined copy says so and stays', async ($, on) => {
  const clock = mock.clock(on)
  const cases: [object, string][] = [
    [{ written: false, problems: [] }, 'nothing to excise'],
    [{ busy: true, problems: ['another copy of this session is being written'] }, 'being written now'],
    [{ written: false, problems: ['not enough free disk space for a copy'] }, 'not enough free disk space'],
    [{ error: 'no such session transcript' }, 'no such session transcript'],
    // A clean copy that declined too: the engine makes no copy of it, and says why.
    [
      { written: false, declined_again: true, problems: ['this session is a clean copy, and it declined too ... start fresh with /clear'] },
      'start fresh with /clear',
    ],
  ]
  let out: object = {}
  const seen = world(on, () => said(out))
  for (const [answer, words] of cases) {
    out = answer
    const ran = await $.command.run(typed)
    expect(ran.text).toContain(words)
    expect(ran.isTextDisplayOnly).toBe(true)
    await clock.advance(1000)
  }
  expect(seen.loads).toHaveLength(0)
})

const busy = () => {
  throw new Error('under a turn')
}

test('a turn that ends here before the window moves stops the move: the copy lacks it', async ($, on) => {
  const clock = mock.clock(on)
  const seen = world(on, args => (args[0] === 'excise' ? said({ written: true, fork_session: 'copy-sid' }) : silent), {
    loads: busy,
  })
  await $.command.run(typed)
  await clock.advance(0)                      // first try: the window is busy
  await $.classic.Stop({ stop_hook_active: false })   // a turn ran and ended here
  await clock.advance(5_000)
  expect(seen.loads).toEqual(['copy-sid'])    // never tried again
  expect(seen.toasts.at(-1)).toContain('Type /excise again for a copy that has it')
})

test('a window that went to another session meanwhile is left there', async ($, on) => {
  const clock = mock.clock(on)
  const sid = { now: 'source-sid' }
  const seen = world(on, args => (args[0] === 'excise' ? said({ written: true, fork_session: 'copy-sid' }) : silent), {
    loads: busy,
    sid,
  })
  await $.command.run(typed)
  await clock.advance(0)
  sid.now = 'other-sid'                       // /resume or /clear, typed while it waited
  await clock.advance(20_000)
  expect(seen.loads).toEqual(['copy-sid'])
  expect(seen.toasts).toEqual([])             // the person chose to be there: nothing to say
})

test('a newer /excise takes over from an older one still waiting to move', async ($, on) => {
  const clock = mock.clock(on)
  let n = 0
  const seen = world(on, args => (args[0] === 'excise' ? said({ written: true, fork_session: `copy-${++n}` }) : silent), {
    loads: busy,
  })
  await $.command.run(typed)
  await clock.advance(0)
  await clock.advance(1_000)
  await $.command.run(typed)
  const at = seen.loads.length
  await clock.advance(20_000)
  expect(seen.loads.slice(at).every(id => id === 'copy-2')).toBe(true)
  expect(seen.toasts.filter(t => t.startsWith('could not move'))).toHaveLength(1)
})

test('/excise when the window will not move: /excise again, never an id to copy', async ($, on) => {
  const clock = mock.clock(on)
  const seen = world(
    on,
    () => said({ written: true, fork_session: 'copy-sid', source_session: 'source-sid' }),
    { loads: () => { throw new Error('under a dialog') } },
  )
  await $.command.run(typed)
  await clock.advance(60_000)
  expect(seen.loads.length).toBeGreaterThan(1)
  expect(seen.toasts.at(-1)).toBe('could not move this window just now. Type /excise again to move to a clean copy.')
  expect(seen.toasts.join(' ')).not.toContain('copy-sid')
})
