import { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { useApi } from '../api'
import Loading from './Loading'

// The reports are the same Markdown files that are in the repo.
// ReactMarkdown never runs HTML found inside the text, so a report can't inject a script.
export default function Reports() {
  const list = useApi('/api/reports')
  const [name, setName] = useState('rising-q4-2023')
  const report = useApi(`/api/reports/${name}`)

  if (!list.data) return <Loading error={list.error} />
  return (
    <section>
      <h2>Reports</h2>
      <div className="controls">
        {list.data.map((r) => (
          <button key={r.name} className={r.name === name ? 'active' : ''}
            onClick={() => setName(r.name)}>{r.title}</button>
        ))}
      </div>
      {!report.data ? <Loading error={report.error} /> : (
        <article className="report">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{report.data.markdown}</ReactMarkdown>
        </article>
      )}
    </section>
  )
}
