import { useState } from 'react'
import { useApi } from '../api'
import Loading from './Loading'

const STRATEGIES = ['llm_cautious', 'llm_momentum', 'rule_cautious', 'rule_momentum',
  'buy-and-hold', 'all-cash']

export default function Decisions() {
  const [strategy, setStrategy] = useState('llm_cautious')
  const [tradesOnly, setTradesOnly] = useState(true)
  const path = `/api/decisions?strategy=${encodeURIComponent(strategy)}&trades_only=${tradesOnly}`
  const { data, error } = useApi(path)

  return (
    <section>
      <h2>Decisions, day by day</h2>
      <p className="muted">
        What each agent asked to do, its own reason, and what the risk manager (plain
        code, not the AI) actually allowed. Rows where the risk manager changed the
        decision are marked.
      </p>
      <div className="controls">
        <label>
          Strategy{' '}
          <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            {STRATEGIES.map((name) => <option key={name}>{name}</option>)}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={tradesOnly}
            onChange={(e) => setTradesOnly(e.target.checked)} />
          {' '}Hide quiet "hold" days
        </label>
      </div>
      {!data ? <Loading error={error} /> : (
        <>
          <p className="muted small">{data.length} days shown.</p>
          <table>
            <thead>
              <tr><th>Date</th><th>Asked</th><th>Allowed</th><th>Reason given</th><th>Risk note</th></tr>
            </thead>
            <tbody>
              {data.map((row) => {
                const changed = row.asked_action !== row.approved_action
                  || row.asked_size !== row.approved_size
                return (
                  <tr key={row.date} className={changed ? 'changed' : ''}>
                    <td>{row.date}</td>
                    <td>{row.asked_action ?? 'unreadable'} {row.asked_size ?? ''}</td>
                    <td>{row.approved_action} {row.approved_size}</td>
                    <td>{row.reason || <span className="muted">-</span>}</td>
                    <td>{row.risk_note || ''}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </>
      )}
    </section>
  )
}
