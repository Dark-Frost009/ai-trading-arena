// Shown while a request is on its way, or when it failed.
export default function Loading({ error }) {
  if (error) return <p className="error">Could not load this: {error}</p>
  return <p className="muted">Loading...</p>
}
