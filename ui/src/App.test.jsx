// Tests for the dashboard. fetch is replaced with a fake that returns small
// made-up answers, so the tests don't need the Python API running.
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import App from './App'
import { pct } from './api'

const FAKE = {
  '/api/leaderboard': [
    { rank: 1, strategy: 'all-cash', kind: 'baseline', 'total_return_%': 0,
      vs_buy_and_hold_pts: 7.53, 'max_drawdown_%': 0, sharpe: 0, num_trades: 0, fees_paid: 0 },
    { rank: 2, strategy: 'llm_cautious', kind: 'LLM agent', 'total_return_%': -1.53,
      vs_buy_and_hold_pts: 6, 'max_drawdown_%': 2, sharpe: -0.86, num_trades: 19, fees_paid: 5.85 },
  ],
  '/api/decisions?strategy=llm_cautious&trades_only=true': [
    { date: '2025-03-01', asked_action: 'buy', asked_size: 1, approved_action: 'buy',
      approved_size: 0.75, reason: 'Price is rising.', risk_note: 'capped at 75%' },
  ],
}

beforeEach(() => {
  vi.stubGlobal('fetch', vi.fn(async (path) => {
    if (!(path in FAKE)) return { ok: false, status: 404 }
    return { ok: true, json: async () => FAKE[path] }
  }))
})
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('the disclaimer is always on the page', () => {
  render(<App />)
  expect(screen.getByText(/fake money/)).toBeTruthy()
  expect(screen.getByText(/Not financial advice/)).toBeTruthy()
})

test('leaderboard shows each strategy and its return', async () => {
  render(<App />)
  expect(await screen.findByText('llm_cautious')).toBeTruthy()
  expect(screen.getByText('-1.53%')).toBeTruthy()
})

test('decisions tab shows the reason and marks a risk-manager change', async () => {
  render(<App />)
  fireEvent.click(screen.getByText('Decisions'))
  const reason = await screen.findByText('Price is rising.')
  expect(reason.closest('tr').className).toBe('changed')
  expect(screen.getByText('capped at 75%')).toBeTruthy()
})

test('a failed request shows an error, not a blank page', async () => {
  render(<App />)
  fireEvent.click(screen.getByText('Reports'))
  expect(await screen.findByText(/Could not load this/)).toBeTruthy()
})

test('pct always shows the sign', () => {
  expect(pct(1.5)).toBe('+1.50%')
  expect(pct(-7.534)).toBe('-7.53%')
  expect(pct(null)).toBe('-')
})
