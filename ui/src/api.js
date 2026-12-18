import { useEffect, useState } from 'react'

// Ask the Python API for some JSON. The page and the API share one address,
// so a path like "/api/leaderboard" is enough.
export async function getJson(path) {
  const response = await fetch(path)
  if (!response.ok) throw new Error(`${path} answered ${response.status}`)
  return response.json()
}

// A React hook: load `path` once (and again if it changes).
// Gives back { data, error }. data is null while it is still loading.
export function useApi(path) {
  // Remember which path each answer belongs to, so an old answer is never shown
  // for a new path while the new one is still loading.
  const [state, setState] = useState({ path: null, data: null, error: null })
  useEffect(() => {
    let stillWanted = true
    getJson(path)
      .then((data) => stillWanted && setState({ path, data, error: null }))
      .catch((error) => stillWanted && setState({ path, data: null, error: error.message }))
    return () => { stillWanted = false } // the user moved on before the answer came
  }, [path])
  if (state.path !== path) return { data: null, error: null }
  return { data: state.data, error: state.error }
}

// +1.53% style: always show the sign, two decimals.
export function pct(value) {
  if (value === null || value === undefined) return '-'
  return `${value > 0 ? '+' : ''}${value.toFixed(2)}%`
}
