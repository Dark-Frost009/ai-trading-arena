// Turns the raw decision log into plain sentences for the Decisions tab.

// "buy 0.3" -> "Buy with 30% of its cash", "sell 0.5" -> "Sell 50% of its Bitcoin".
// (In the season code, a buy size is a share of the cash and a sell size is a
// share of the Bitcoin held.)
export function describeMove(action, size) {
  if (action === null || action === undefined) return 'No clear answer'
  const pct = `${Math.round((size ?? 0) * 100)}%`
  if (action === 'buy') return size > 0 ? `Buy with ${pct} of its cash` : 'Buy nothing'
  if (action === 'sell') return size > 0 ? `Sell ${pct} of its Bitcoin` : 'Sell nothing'
  return 'Hold (do nothing)'
}

// The risk manager's short notes, said in plain words.
export function explainRiskNote(note) {
  if (!note) return ''
  if (note.startsWith('bad answer')) {
    return "The AI's answer was cut off before it finished, so the safety rules counted it as \"hold\"."
  }
  let m = note.match(/^position limit: buy shrunk from ([\d.]+) to ([\d.]+)/)
  if (m) {
    return `Too big. At most 75% of the money may be in Bitcoin, so the buy was cut from ${Math.round(m[1] * 100)}% to ${Math.round(m[2] * 100)}% of its cash.`
  }
  m = note.match(/^position limit: already at (\d+)% BTC/)
  if (m) return `Already ${m[1]}% in Bitcoin, at the 75% limit, so no more buying.`
  return note
}

// A cut-off answer is logged as "unreadable answer: '{ ...json... }'".
// Pull out the reason the AI had started to write, if there is one.
export function readableReason(reason) {
  if (!reason) return { text: '', cutOff: false }
  if (!reason.startsWith('unreadable answer')) return { text: reason, cutOff: false }
  const m = reason.match(/"reason":\s*"(.*)$/s)
  const start = m ? m[1].replace(/\\n/g, ' ').replace(/'$/, '') : ''
  return { text: start ? `${start}...` : '', cutOff: true }
}
