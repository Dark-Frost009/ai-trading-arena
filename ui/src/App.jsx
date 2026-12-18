import { useState } from 'react'
import Decisions from './components/Decisions'
import EquityChart from './components/EquityChart'
import Leaderboard from './components/Leaderboard'
import Reports from './components/Reports'

const TABS = {
  Leaderboard: Leaderboard,
  'Value over time': EquityChart,
  Decisions: Decisions,
  Reports: Reports,
}

export default function App() {
  const [tab, setTab] = useState('Leaderboard')
  const Page = TABS[tab]
  return (
    <main>
      <header>
        <h1>AI Trading Arena</h1>
        <p className="disclaimer">
          An experiment: AI agents trade historical Bitcoin prices with fake money.
          Not financial advice, and no real trades are ever placed.
        </p>
        <nav>
          {Object.keys(TABS).map((name) => (
            <button key={name} className={name === tab ? 'active' : ''}
              onClick={() => setTab(name)}>{name}</button>
          ))}
        </nav>
      </header>
      <Page />
      <footer className="muted small">
        Source code and the full write-up:{' '}
        <a href="https://github.com/Dark-Frost009/ai-trading-arena">github.com/Dark-Frost009/ai-trading-arena</a>
      </footer>
    </main>
  )
}
