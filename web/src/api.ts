function getOrCreateTabSessionId(): string {
  try {
    const existing = window.sessionStorage.getItem('figdock_tab_session_id');
    if (existing) return existing;
    const created =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `tab_${Math.random().toString(36).slice(2, 12)}`;
    window.sessionStorage.setItem('figdock_tab_session_id', created);
    return created;
  } catch {
    return `tab_${Math.random().toString(36).slice(2, 12)}`;
  }
}

const TAB_SESSION_ID = getOrCreateTabSessionId();

function getLocalToken(): string {
  const meta = document.querySelector('meta[name="figdock-token"]');
  return meta?.getAttribute('content') || '';
}

export async function apiFetch<T = unknown>(
  path: string,
  options: { method?: string; body?: unknown; formData?: FormData } = {}
): Promise<T> {
  const headers: Record<string, string> = {
    'X-FigDock-Token': getLocalToken(),
    'X-FigDock-Session': TAB_SESSION_ID,
  };
  let bodyPayload: BodyInit | undefined;
  if (options.formData) {
    bodyPayload = options.formData;
  } else if (options.body !== undefined) {
    headers['Content-Type'] = 'application/json';
    bodyPayload = JSON.stringify(options.body);
  }
  const resp = await fetch(path, {
    method: options.method || (bodyPayload ? 'POST' : 'GET'),
    headers,
    body: bodyPayload,
  });
  const data = await resp.json().catch(() => ({ detail: `HTTP ${resp.status}` }));
  if (!resp.ok) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : `Request failed (${resp.status})`);
  }
  return data as T;
}
