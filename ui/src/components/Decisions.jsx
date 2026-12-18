import { useState } from 'react'
import { useApi } from '../api'
import { describeMove, explainRiskNote, readableReason } from './decisionText'
import Loading from './Loading'

const STRATEGIES = ['llm_cautious', 'llm_momentum', 'rule_cautious', 'rule_momentum',
  'buy-and-hold', 'all-cash']

export default function Decisions() {
  const [strategy, setStrategy] = useState('llm_cautious')
  const [tradesOnly, setTradesOnly] = useState(true)
  const path = `/api/decisions?strategy=${encodeURIComponent(strategy)}&trades_only=${tradesOnly}`
  const { data, error } = useApi(path)

  const changed = (row) => row.asked_action !== row.approved_action
    || row.asked_size !== row.approved_size

  return (
    <section>
      <h2>Decisions, day by day</h2>
      <div className="help">
        <p>Every day, each player looked at the price and chose to buy, sell or hold.
          This table shows <b>what it wanted</b>, <b>what actually happened</b>, and the
          reason it wrote at the time.</p>
        <p>Between the two sits a <b>safety guard</b>: plain code, not AI, with fixed rules
          (for example, never more than 75% of the money in Bitcoin). Rows the guard
          changed are <span className="swatch">red</span>.</p>
        <p className="small">Why the prices in the reasons look odd: the AI was never told
          the real date or the real price. Prices were rescaled so the first day is 100,
          and days are counted back from today ("day 0" = today, "day -1" = yesterday).
          That stops the AI from remembering what Bitcoin did next in 2025.</p>
      </div>
      <div className="controls">
        <label>
          Player{' '}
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
          <p className="muted small">
            {data.length} days shown, {data.filter(changed).length} changed by the safety guard.
          </p>
          {data.some((row) => readableReason(row.reason).cutOff) && (
            <p className="small warn">
              Known bug, kept on purpose: this 2025 season was played before I fixed a
              bug where long AI answers were cut off (70 of llm_cautious's 365 days). The
              fix came later and was tested on other date ranges, but this year was not
              re-run, so the cut-off days stay here and are counted as errors.
            </p>
          )}
          <table>
            <thead>
              <tr><th>Date</th><th>Wanted to</th><th>What happened</th>
                <th>Reason it gave</th><th>Safety guard</th></tr>
            </thead>
            <tbody>
              {data.map((row) => {
                const reason = readableReason(row.reason)
                return (
                  <tr key={row.date} className={changed(row) ? 'changed' : ''}>
                    <td className="nowrap">{row.date}</td>
                    <td>{describeMove(row.asked_action, row.asked_size)}</td>
                    <td>{describeMove(row.approved_action, row.approved_size)}</td>
                    <td>
                      {reason.cutOff && <span className="tag">cut off</span>}
                      {reason.text || <span className="muted">no reason (plain-code player)</span>}
                    </td>
                    <td>{explainRiskNote(row.risk_note)}</td>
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
