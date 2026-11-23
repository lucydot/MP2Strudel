

// Sharpness of a peak: Q = freq / width.
const sharpness = (p, i) => p.freq[i] / p.width[i]

// Ring time correlates with sharpness, and is capped.
const ringTime = (p, i) => Math.min(2, Math.max(0.05, 0.04 * sharpness(p, i)))

// Width as a pitch wobble: vibrato depth in semitones covering half the peak width.
const wobble = (p, i) => 12 * Math.log2(1 + p.width[i] / (2 * p.freq[i]))

// arp - peaks one after another, low to high, in one cycle.
function arp(p) {
  const notes = []
  for (let i = 0; i < p.freq.length; i++) {
    const note = freq(p.freq[i])
      .s("sine")
      .gain(p.D[i])
      .decay(ringTime(p, i))
      .sustain(0)
    notes.push(note)
  }
  return seq(...notes)
}

// chord - all peaks sounding together as sine tones.
function chord(p) {
  const notes = []
  for (let i = 0; i < p.freq.length; i++) {
    const note = freq(p.freq[i])
      .s("sine")
      .gain(0.6 * p.D[i] / Math.sqrt(p.freq.length))
      .vib(4)
      .vibmod(wobble(p, i))
    notes.push(note)
  }
  return stack(...notes)
}

// pluck - the chord struck and with a decay
function pluck(p) {
  const notes = []
  for (let i = 0; i < p.freq.length; i++) {
    const note = freq(p.freq[i])
      .s("triangle")
      .gain(0.6 * p.D[i] / Math.sqrt(p.freq.length))
      .decay(ringTime(p, i))
      .sustain(0)
    notes.push(note)
  }
  return stack(...notes)
}

// spectrum - each peak is a band of filtered noise centred on freq with bandwidth = width.
function spectrum(p) {
  const notes = []
  for (let i = 0; i < p.freq.length; i++) {
    const note = s("pink")
      .bpf(p.freq[i])
      .bpq(sharpness(p, i))
      .gain(p.D[i])
    notes.push(note)
  }
  return stack(...notes)
}


