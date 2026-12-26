const BASE_URL = '/api'

export interface Agent {
  name: string
  model_profile: string
  role?: string
  depends_on?: string[]
  script?: string
}

export interface Ensemble {
  name: string
  description: string
  source: string
  relative_path?: string
  agents?: Agent[]
  synthesis_prompt?: string
}

export interface EnsembleDetail extends Ensemble {
  agents: Agent[]
  file_path?: string
}

export interface Profile {
  name: string
  provider: string
  model: string
  system_prompt?: string
  timeout_seconds?: number
}

export interface CreateProfileInput {
  name: string
  provider: string
  model: string
  system_prompt?: string
  timeout_seconds?: number
}

export interface UpdateProfileInput {
  provider?: string
  model?: string
  system_prompt?: string
  timeout_seconds?: number
}

export interface Script {
  name: string
  category: string
  path: string
  scope: string
}

export interface ScriptDetail {
  name: string
  path: string
  source: string
  description: string
}

export interface ScriptTestResult {
  success: boolean
  path: string
  stdout?: string
  stderr?: string
  return_code?: number
  error?: string
}

export interface Artifact {
  name: string
  executions_count: number
  latest_execution: string
}

export interface ArtifactRun {
  id: string
  artifact_id: string
  timestamp: string | null
  status: string
}

export interface ArtifactDetail {
  artifact_id: string
  timestamp: string | null
  status?: string
  duration: string | number | null
  agents: {
    name: string
    status: string | null
    result?: unknown
    error?: unknown
  }[]
  deliverable?: unknown
  synthesis?: unknown
}

export interface ExecutionResult {
  status: string
  has_errors?: boolean
  results: Record<string, { response?: string; error?: string }>
  deliverable?: string
  synthesis?: string
}

export interface AgentRunnableStatus {
  name: string
  profile: string
  provider: string
  status: 'available' | 'provider_unavailable' | 'missing_profile' | 'model_not_found'
  alternatives: string[]
}

export interface RunnableStatus {
  ensemble: string
  runnable: boolean
  agents: AgentRunnableStatus[]
}

export class ApiError extends Error {
  /** What the server said was wrong, when it said. */
  reason?: string

  constructor(message: string, reason?: string) {
    super(message)
    this.reason = reason
  }
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
    ...options,
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(`HTTP ${response.status}: ${response.statusText}`, body?.error)
  }
  return response.json()
}

export const api = {
  ensembles: {
    list: () => fetchJson<Ensemble[]>(`${BASE_URL}/ensembles`),
    get: (name: string) => fetchJson<EnsembleDetail>(`${BASE_URL}/ensembles/${name}`),
    execute: (name: string, input: string) =>
      fetchJson<ExecutionResult>(
        `${BASE_URL}/ensembles/${name}/execute`,
        { method: 'POST', body: JSON.stringify({ input }) }
      ),
    validate: (name: string) =>
      fetchJson<{ valid: boolean; details: { errors: string[] } }>(
        `${BASE_URL}/ensembles/${name}/validate`,
        { method: 'POST' }
      ),
    checkRunnable: (name: string) =>
      fetchJson<RunnableStatus>(`${BASE_URL}/ensembles/${name}/runnable`),
  },
  profiles: {
    list: () => fetchJson<Profile[]>(`${BASE_URL}/profiles`),
    create: (input: CreateProfileInput) =>
      fetchJson<Profile>(`${BASE_URL}/profiles`, {
        method: 'POST',
        body: JSON.stringify(input),
      }),
    update: (name: string, input: UpdateProfileInput) =>
      fetchJson<Profile>(`${BASE_URL}/profiles/${name}`, {
        method: 'PUT',
        body: JSON.stringify(input),
      }),
    delete: (name: string) =>
      fetchJson<{ deleted: boolean }>(`${BASE_URL}/profiles/${name}`, {
        method: 'DELETE',
      }),
  },
  scripts: {
    list: () => fetchJson<{ scripts: Script[] }>(`${BASE_URL}/scripts`),
    // a name holds slashes, so it is sent as one encoded segment
    get: (name: string) =>
      fetchJson<ScriptDetail>(`${BASE_URL}/scripts/${encodeURIComponent(name)}`),
    test: (name: string, input: string, parameters?: Record<string, unknown>) =>
      fetchJson<ScriptTestResult>(`${BASE_URL}/scripts/${encodeURIComponent(name)}/test`, {
        method: 'POST',
        body: JSON.stringify({ input, parameters }),
      }),
  },
  artifacts: {
    list: () => fetchJson<Artifact[]>(`${BASE_URL}/artifacts`),
    // names and ids hold slashes, so each is sent as one encoded segment
    runs: (ensemble: string) =>
      fetchJson<ArtifactRun[]>(`${BASE_URL}/artifacts/${encodeURIComponent(ensemble)}`),
    get: (artifactId: string) =>
      fetchJson<ArtifactDetail>(`${BASE_URL}/artifacts/${encodeURIComponent(artifactId)}`),
  },
}
