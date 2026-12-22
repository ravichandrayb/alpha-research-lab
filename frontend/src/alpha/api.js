import { useCallback, useEffect, useRef, useState } from 'react'

// Same origin through the Vite proxy by default. Set VITE_ALPHA_API_URL to point elsewhere.
const BASE = `${import.meta.env.VITE_ALPHA_API_URL || ''}/api/alpha`

async function call(path, options) {
  let r
  try {
    r = await fetch(BASE + path, options)
  } catch {
    throw new Error('The research server is not reachable. Start it with: python -m alpha_lab.cli serve')
  }
  const body = await r.json().catch(() => null)
  if (!r.ok) throw new Error(body?.error || (r.status >= 500 ? 'The research server is not responding. Check that it is running.' : `Request failed (${r.status})`))
  return body
}

export const get = (path) => call(path)
export const post = (path, data = {}) =>
  call(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) })

/** Load `path`, optionally again every `every` ms. Keeps the last good data if a refresh fails. */
export function useData(path, every = 0) {
  const [state, set] = useState({ data: null, error: null, loading: true })
  const current = useRef(path)
  current.current = path
  const load = useCallback(async () => {
    if (!path) return
    try {
      const data = await get(path)
      if (current.current === path) set({ data, error: null, loading: false })
    } catch (e) {
      if (current.current === path) set((s) => ({ ...s, error: e.message, loading: false }))
    }
  }, [path])
  useEffect(() => {
    if (!path) { set({ data: null, error: null, loading: false }); return undefined }
    set({ data: null, error: null, loading: true })
    load()
    if (!every) return undefined
    const t = setInterval(load, every)
    return () => clearInterval(t)
  }, [load, every])
  return { ...state, reload: load }
}
