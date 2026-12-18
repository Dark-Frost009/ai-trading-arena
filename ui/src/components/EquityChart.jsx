import {
  CategoryScale, Chart as ChartJS, Legend, LinearScale, LineElement, PointElement, Tooltip,
} from 'chart.js'
import { Line } from 'react-chartjs-2'
import { useApi } from '../api'
import Loading from './Loading'

// Chart.js only bundles the pieces you register, which keeps the page small.
ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Tooltip, Legend)

const COLOURS = ['#2563eb', '#94a3b8', '#16a34a', '#dc2626', '#9333ea', '#ea580c', '#0891b2']

export default function EquityChart() {
  const { data, error } = useApi('/api/equity')
  if (!data) return <Loading error={error} />

  const chartData = {
    labels: data.dates,
    datasets: Object.entries(data.series).map(([name, values], i) => ({
      label: name,
      data: values,
      borderColor: COLOURS[i % COLOURS.length],
      backgroundColor: COLOURS[i % COLOURS.length],
      borderWidth: name === 'buy-and-hold' ? 3 : 1.5,
      pointRadius: 0,
    })),
  }
  const options = {
    animation: false,
    interaction: { mode: 'index', intersect: false },
    scales: {
      x: { ticks: { maxTicksLimit: 12 } },
      y: { title: { display: true, text: 'Fake portfolio value ($)' } },
    },
  }

  return (
    <section>
      <h2>Portfolio value over 2025</h2>
      <p className="muted">
        Each line is one strategy's fake money, day by day. Click a name in the legend
        to hide or show its line. Hover to see every value on that day.
      </p>
      <Line data={chartData} options={options} />
    </section>
  )
}
