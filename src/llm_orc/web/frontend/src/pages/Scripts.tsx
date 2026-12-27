import { signal } from '@preact/signals'
import { useEffect } from 'preact/hooks'
import { api, ApiError, Script, ScriptDetail, ScriptTestResult } from '../api/client'
import { SlidePanel } from '../components/SlidePanel'

const scripts = signal<Script[]>([])
const loading = signal(true)
const error = signal<string | null>(null)
const picked = signal<Script | null>(null)
const detail = signal<ScriptDetail | null>(null)
const detailError = signal<string | null>(null)
const testInput = signal('')
const testParameters = signal('')
const testResult = signal<ScriptTestResult | null>(null)
const testError = signal<string | null>(null)
const testing = signal(false)

function reason(e: unknown): string {
  if (e instanceof ApiError && e.reason) return e.reason
  return e instanceof Error ? e.message : 'Unknown error'
}

async function loadScripts() {
  loading.value = true
  error.value = null
  try {
    const result = await api.scripts.list()
    scripts.value = result.scripts
  } catch (e) {
    error.value = reason(e)
  } finally {
    loading.value = false
  }
}

async function selectScript(script: Script) {
  picked.value = script
  detail.value = null
  detailError.value = null
  testInput.value = ''
  testParameters.value = ''
  testResult.value = null
  testError.value = null
  testing.value = false
  try {
    const read = await api.scripts.get(script.name)
    if (picked.value === script) detail.value = read
  } catch (e) {
    if (picked.value === script) detailError.value = reason(e)
  }
}

function parsedParameters(): Record<string, unknown> | undefined {
  if (!testParameters.value.trim()) return undefined
  let parsed: unknown
  try {
    parsed = JSON.parse(testParameters.value)
  } catch {
    throw new Error('Parameters must be a JSON object')
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error('Parameters must be a JSON object')
  }
  return parsed as Record<string, unknown>
}

async function runTest() {
  const script = picked.value
  if (!script) return

  testing.value = true
  testResult.value = null
  testError.value = null
  try {
    const result = await api.scripts.test(script.name, testInput.value, parsedParameters())
    if (picked.value === script) testResult.value = result
  } catch (e) {
    if (picked.value === script) testError.value = reason(e)
  } finally {
    if (picked.value === script) testing.value = false
  }
}

const SCOPES: { scope: string; label: string }[] = [
  { scope: 'project', label: 'Project Scripts' },
  { scope: 'global', label: 'Global' },
  { scope: 'library', label: 'Library' },
  { scope: 'packaged', label: 'Packaged' },
]

function byCategory(list: Script[]): Record<string, Script[]> {
  const grouped: Record<string, Script[]> = {}
  for (const script of list) {
    const cat = script.category || 'top level'
    if (!grouped[cat]) grouped[cat] = []
    grouped[cat].push(script)
  }
  return grouped
}

function ScriptCard({ script }: { script: Script }) {
  return (
    <article
      className={`card${picked.value?.name === script.name ? ' selected' : ''}`}
      onClick={() => selectScript(script)}
    >
      <header><strong className="wrap-anywhere">{script.name}</strong></header>
      <p><small><code className="wrap-anywhere">{script.path}</code></small></p>
    </article>
  )
}

function ScopeGroup({ scope, label }: { scope: string; label: string }) {
  const list = scripts.value.filter((script) => script.scope === scope)
  if (list.length === 0) return null
  const grouped = byCategory(list)

  return (
    <details open={scope !== 'packaged'}>
      <summary>
        <strong>{label}</strong>{' '}
        <span className="badge badge-primary">{list.length}</span>
      </summary>
      <div className="spaced">
        {Object.keys(grouped).sort().map((category) => (
          <div key={category}>
            <p className="muted-label">{category}</p>
            <div className="card-grid">
              {grouped[category].map((script) => (
                <ScriptCard key={script.name} script={script} />
              ))}
            </div>
          </div>
        ))}
      </div>
    </details>
  )
}

function Block({ label, text, color }: { label: string; text: string; color?: string }) {
  return (
    <div style={{ marginTop: '1rem' }}>
      <p className="muted-label">{label}</p>
      <pre style={{ maxHeight: '200px', overflow: 'auto', borderColor: color }}>
        <code>{text}</code>
      </pre>
    </div>
  )
}

function TestResult({ result }: { result: ScriptTestResult }) {
  const color = result.success ? '#3fb950' : '#f85149'
  return (
    <>
      <p style={{ marginTop: '1rem', color }}>
        {result.success ? 'Passed' : 'Failed'}
        {!result.success && result.return_code === 0 && ': the script reports failure'}
        {result.return_code !== undefined && ` (exit code ${result.return_code})`}
      </p>
      <p className="muted-label">Ran</p>
      <code className="wrap-anywhere">{result.path}</code>
      {result.error && <Block label="Error" text={result.error} color={color} />}
      {result.stdout !== undefined && (
        <Block label="Output (stdout)" text={result.stdout || '(nothing)'} color={color} />
      )}
      {result.stderr && <Block label="Errors (stderr)" text={result.stderr} color={color} />}
    </>
  )
}

function ScriptDetailPanel() {
  const script = picked.value
  const read = detail.value

  return (
    <SlidePanel
      open={script !== null}
      onClose={() => (picked.value = null)}
      title={script?.name || ''}
      subtitle={`Scope: ${script?.scope}`}
      width="lg"
    >
      {script ? (
        <>
          <div style={{ marginBottom: '1rem' }}>
            <p className="muted-label">Path</p>
            <code className="wrap-anywhere">{script.path}</code>
          </div>

          {detailError.value && (
            <p style={{ color: '#f85149' }}>Error: {detailError.value}</p>
          )}
          {!read && !detailError.value && <p aria-busy="true">Loading...</p>}
          {read && <Block label="Source" text={read.source} />}

          <hr />

          <p className="muted-label">Test Script</p>
          <label>
            Input
            <textarea
              placeholder="Input text, as an ensemble would be given (may be empty)"
              value={testInput.value}
              onInput={(e) => (testInput.value = (e.target as HTMLTextAreaElement).value)}
              rows={3}
            />
          </label>
          <label>
            Parameters
            <textarea
              placeholder='JSON object, such as {"path": "example.txt"}'
              value={testParameters.value}
              onInput={(e) => (testParameters.value = (e.target as HTMLTextAreaElement).value)}
              rows={2}
            />
          </label>
          <button onClick={runTest} disabled={testing.value} aria-busy={testing.value}>
            {testing.value ? 'Running...' : 'Run Test'}
          </button>

          {testError.value && <Block label="Error" text={testError.value} color="#f85149" />}
          {testResult.value && <TestResult result={testResult.value} />}
        </>
      ) : null}
    </SlidePanel>
  )
}

export function ScriptsPage() {
  useEffect(() => {
    loadScripts()
  }, [])

  if (loading.value) {
    return <p aria-busy="true">Loading scripts...</p>
  }

  if (error.value) {
    return <p style={{ color: '#f85149' }}>Error: {error.value}</p>
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Scripts</h1>
          <p>{scripts.value.length} script{scripts.value.length !== 1 ? 's' : ''} available</p>
        </div>
      </div>

      {scripts.value.length === 0 ? (
        <div className="empty-state">
          <p>No scripts found.</p>
          <p><small>Add scripts to .llm-orc/scripts/</small></p>
        </div>
      ) : (
        <div className="spaced">
          {SCOPES.map(({ scope, label }) => (
            <ScopeGroup key={scope} scope={scope} label={label} />
          ))}
        </div>
      )}

      <ScriptDetailPanel />
    </div>
  )
}
