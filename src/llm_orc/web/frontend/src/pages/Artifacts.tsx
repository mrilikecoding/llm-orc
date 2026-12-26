import { signal } from '@preact/signals'
import { useEffect } from 'preact/hooks'
import {
  api,
  ApiError,
  Artifact,
  ArtifactDetail as ArtifactDetailType,
  ArtifactRun,
} from '../api/client'
import { SlidePanel } from '../components/SlidePanel'

const artifacts = signal<Artifact[]>([])
const loading = signal(true)
const error = signal<string | null>(null)
const selectedArtifact = signal<Artifact | null>(null)
const runs = signal<ArtifactRun[]>([])
const loadingRuns = signal(false)
const runsError = signal<string | null>(null)
const pickedRun = signal<string | null>(null)
const execution = signal<ArtifactDetailType | null>(null)
const executionError = signal<string | null>(null)

async function loadArtifacts() {
  loading.value = true
  error.value = null
  try {
    artifacts.value = await api.artifacts.list()
  } catch (e) {
    error.value = e instanceof Error ? e.message : 'Failed to load artifacts'
  } finally {
    loading.value = false
  }
}

function reason(e: unknown): string {
  if (e instanceof ApiError && e.reason) return e.reason
  return e instanceof Error ? e.message : 'Failed to load'
}

async function pickRun(artifactId: string) {
  pickedRun.value = artifactId
  execution.value = null
  executionError.value = null
  try {
    const read = await api.artifacts.get(artifactId)
    if (pickedRun.value === artifactId) execution.value = read
  } catch (e) {
    if (pickedRun.value === artifactId) executionError.value = reason(e)
  }
}

async function selectArtifact(artifact: Artifact) {
  selectedArtifact.value = artifact
  runs.value = []
  runsError.value = null
  pickedRun.value = null
  execution.value = null
  executionError.value = null
  loadingRuns.value = true
  try {
    const listed = await api.artifacts.runs(artifact.name)
    if (selectedArtifact.value !== artifact) return
    runs.value = listed
    if (listed.length > 0) pickRun(listed[0].artifact_id)
  } catch (e) {
    if (selectedArtifact.value === artifact) runsError.value = reason(e)
  } finally {
    if (selectedArtifact.value === artifact) loadingRuns.value = false
  }
}

function formatDuration(duration: string | number | null): string {
  if (duration === null) return '-'
  return typeof duration === 'number' ? `${duration.toFixed(1)}s` : duration
}

function printable(value: unknown): string {
  if (value === null || value === undefined) return ''
  return typeof value === 'string' ? value : JSON.stringify(value, null, 2)
}

function formatTimestamp(ts: string): string {
  // A time with no offset is a clock time from an unknown zone: name none.
  const zoned = /(Z|[+-]\d{2}:?\d{2})$/.test(ts)
  return new Date(ts).toLocaleString(undefined, zoned ? { timeZoneName: 'short' } : undefined)
}

function runTitle(run: ArtifactRun): string {
  const when = run.timestamp ? formatTimestamp(run.timestamp) : run.artifact_id
  return [when, run.status].filter(Boolean).join(', ')
}

function ArtifactCard({ artifact }: { artifact: Artifact }) {
  const isSelected = selectedArtifact.value?.name === artifact.name

  return (
    <article
      className={`card${isSelected ? ' selected' : ''}`}
      onClick={() => selectArtifact(artifact)}
    >
      <header>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <strong>{artifact.name}</strong>
          <span className="badge badge-primary">
            {artifact.executions_count} run{artifact.executions_count !== 1 ? 's' : ''}
          </span>
        </div>
      </header>
      <p><small>Latest: {artifact.latest_execution}</small></p>
    </article>
  )
}

const AGENT_BADGES: Record<string, string> = {
  success: 'badge-success',
  failed: 'badge-error',
}

function ExecutionMetrics({ execution }: { execution: ArtifactDetailType }) {
  const successCount = execution.agents.filter((a) => a.status === 'success').length
  const totalAgents = execution.agents.length

  return (
    <div className="metrics-grid">
      <div className="metric">
        <div className="value">{formatDuration(execution.duration)}</div>
        <div className="label">Duration</div>
      </div>
      <div className="metric">
        <div className="value">{successCount}/{totalAgents}</div>
        <div className="label">Succeeded</div>
      </div>
      <div className="metric">
        <div className="value" style={execution.status === 'completed_with_errors' ? { color: '#f85149' } : undefined}>
          {execution.status ?? '-'}
        </div>
        <div className="label">Status</div>
      </div>
    </div>
  )
}

function AgentResults({ execution }: { execution: ArtifactDetailType }) {
  return (
    <div>
      <p className="muted-label">Agent Results</p>
      <div className="spaced-sm">
        {execution.agents.map((agent) => (
          <details key={agent.name}>
            <summary>
              <span style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <strong>{agent.name}</strong>
                <span className={`badge ${AGENT_BADGES[agent.status ?? ''] ?? 'badge-primary'}`}>
                  {agent.status}
                </span>
              </span>
            </summary>
            <pre><code>{[printable(agent.error), printable(agent.result)].filter(Boolean).join('\n') || 'No output'}</code></pre>
          </details>
        ))}
      </div>
    </div>
  )
}

function SynthesisResult({ execution }: { execution: ArtifactDetailType }) {
  const text = printable(execution.deliverable ?? execution.synthesis)
  if (!text) return null

  return (
    <div style={{ marginTop: '1rem' }}>
      <p className="muted-label">Synthesis</p>
      <article style={{ borderColor: 'var(--pico-primary)' }}>
        <pre style={{ whiteSpace: 'pre-wrap' }}><code>{text}</code></pre>
      </article>
    </div>
  )
}

function RunPicker() {
  return (
    <div style={{ marginBottom: '1rem' }}>
      <p className="muted-label">Select Execution</p>
      <div role="group" style={{ flexWrap: 'wrap', maxHeight: '10rem', overflowY: 'auto' }}>
        {runs.value.map((run, idx) => (
          <button
            key={run.artifact_id}
            className={pickedRun.value === run.artifact_id ? '' : 'outline secondary'}
            onClick={() => pickRun(run.artifact_id)}
            title={runTitle(run)}
            style={{ padding: '0.25rem 0.75rem', fontSize: '0.75rem' }}
          >
            #{runs.value.length - idx}{' '}
            <span
              className={`status-dot ${run.status === 'completed_with_errors' || run.status === 'unreadable' ? 'error' : 'neutral'}`}
            />
          </button>
        ))}
      </div>
    </div>
  )
}

function PickedRun() {
  if (executionError.value) {
    return <p style={{ color: '#f85149' }}>{executionError.value}</p>
  }
  const read = execution.value
  if (!read) return <p aria-busy="true">Loading execution...</p>

  return (
    <>
      <p><small>{read.timestamp ? formatTimestamp(read.timestamp) : read.artifact_id}</small></p>
      <ExecutionMetrics execution={read} />
      <AgentResults execution={read} />
      <SynthesisResult execution={read} />
    </>
  )
}

function ArtifactDetailPanel() {
  const artifact = selectedArtifact.value

  return (
    <SlidePanel
      open={artifact !== null}
      onClose={() => (selectedArtifact.value = null)}
      title={artifact?.name || ''}
      subtitle={`${artifact?.executions_count || 0} execution${artifact?.executions_count !== 1 ? 's' : ''}`}
      width="xl"
    >
      {loadingRuns.value ? (
        <p aria-busy="true">Loading executions...</p>
      ) : runsError.value ? (
        <p style={{ color: '#f85149' }}>{runsError.value}</p>
      ) : runs.value.length === 0 ? (
        <p>No executions found</p>
      ) : (
        <>
          <RunPicker />
          <PickedRun />
        </>
      )}
    </SlidePanel>
  )
}

export function ArtifactsPage() {
  useEffect(() => {
    loadArtifacts()
  }, [])

  if (loading.value) {
    return <p aria-busy="true">Loading artifacts...</p>
  }

  if (error.value) {
    return <p style={{ color: '#f85149' }}>Error: {error.value}</p>
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Execution Artifacts</h1>
          <p>{artifacts.value.length} ensemble{artifacts.value.length !== 1 ? 's' : ''} with artifacts</p>
        </div>
      </div>

      {artifacts.value.length === 0 ? (
        <div className="empty-state">
          <p>No execution artifacts yet.</p>
          <p><small>Run an ensemble to create artifacts.</small></p>
        </div>
      ) : (
        <div className="card-grid">
          {artifacts.value.map((a) => (
            <ArtifactCard key={a.name} artifact={a} />
          ))}
        </div>
      )}

      <ArtifactDetailPanel />
    </div>
  )
}
