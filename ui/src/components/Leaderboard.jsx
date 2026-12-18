import { pct, useApi } from '../api'
import Loading from './Loading'

export default function Leaderboard() {
  const { data, error } = useApi('/api/leaderboard')
  if (!data) return <Loading error={error} />

  return (
    <section>
      <h2>Leaderboard, 2025</h2>
      <p className="muted">
        Every strategy started with $10,000 of fake money on 1 January 2025 and traded
        BTC once a day until 31 December. Buy-and-hold (buy on day one, sell on the last
        day) is the number to beat. Bitcoin fell in 2025, so most strategies lost money.
      </p>
      <table>
        <thead>
          <tr>
            <th>#</th><th>Strategy</th><th>Kind</th><th>Return</th>
            <th>vs buy-and-hold</th><th>Worst fall</th><th>Sharpe</th>
            <th>Trades</th><th>Fees</th>
          </tr>
        </thead>
        <tbody>
          {data.map((row) => (
            <tr key={row.strategy} className={row.kind === 'baseline' ? 'baseline' : ''}>
              <td>{row.rank}</td>
              <td>{row.strategy}</td>
              <td>{row.kind}</td>
              <td className={row['total_return_%'] < 0 ? 'loss' : 'gain'}>
                {pct(row['total_return_%'])}
              </td>
              <td>{row.vs_buy_and_hold_pts > 0 ? '+' : ''}{row.vs_buy_and_hold_pts.toFixed(2)} pts</td>
              <td>{row['max_drawdown_%'].toFixed(2)}%</td>
              <td>{row.sharpe.toFixed(2)}</td>
              <td>{row.num_trades}</td>
              <td>${row.fees_paid.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted small">
        Worst fall = max drawdown, the biggest drop from a previous high. Sharpe = return
        divided by how bumpy the ride was. The random trader row is the average of 20 seeds.
      </p>
    </section>
  )
}
