import { expect, test } from 'vitest'
import { describeMove, explainRiskNote, readableReason } from './decisionText'

test('moves are said in plain words', () => {
  expect(describeMove('buy', 0.3)).toBe('Buy with 30% of its cash')
  expect(describeMove('sell', 0.5)).toBe('Sell 50% of its Bitcoin')
  expect(describeMove('hold', 0)).toBe('Hold (do nothing)')
  expect(describeMove(null, null)).toBe('No clear answer')
})

test('risk notes are explained', () => {
  expect(explainRiskNote('position limit: buy shrunk from 1.00 to 0.75'))
    .toContain('cut from 100% to 75%')
  expect(explainRiskNote('position limit: already at 76% BTC')).toContain('Already 76% in Bitcoin')
  expect(explainRiskNote("bad answer, holding: Unknown action None; expected one of ('buy', 'sell', 'hold')"))
    .toContain('cut off')
  expect(explainRiskNote(null)).toBe('')
})

test('a cut-off answer shows the reason the AI had started to write', () => {
  const raw = `unreadable answer: '{\\n "action": "hold",\\n "confidence": 0.95,\\n "reason": "The price has been volatile, holding avoids expos'`
  expect(readableReason(raw)).toEqual({ text: 'The price has been volatile, holding avoids expos...', cutOff: true })
  expect(readableReason('Price is rising.')).toEqual({ text: 'Price is rising.', cutOff: false })
})
