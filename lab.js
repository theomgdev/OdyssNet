// Tensor order matches tools/train.py. The transposed matrix stores each dot product contiguously.
export function predict(weights, pixels) {
  const n = 794,
    w = n * n
  let state = new Float32Array(n)
  const steps = []
  for (let t = 0; t < 10; t++) {
    const next = new Float32Array(n)
    let energy = 0
    for (let i = 0; i < n; i++) {
      let signal = weights[w + i] + Math.tanh(state[i] * weights[w + n + i]) * weights[w + 2 * n + i]
      if (!t && i < 784) signal += ((pixels[i] - 0.1307) / 0.3081) * weights[w + 4 * n + i]
      if (t) for (let j = 0; j < n; j++) signal += state[j] * weights[i * n + j]
      next[i] = Math.tanh(signal)
      energy += next[i] ** 2
    }
    const rms = Math.sqrt(energy / n + 2 ** -23)
    for (let i = 0; i < n; i++) next[i] *= weights[w + 3 * n + i] / rms
    state = next
    const scores = next.slice(784).map((v, i) => v * weights[w + 4 * n + 784 + i])
    steps.push({ state, scores })
  }
  return steps
}

export async function start(tr) {
  const $ = (s) => document.querySelector(s)
  const pad = $('#pad'),
    pen = pad.getContext('2d', { willReadFrequently: true })
  const map = $('#map').getContext('2d')
  const step = $('#step'),
    answer = $('#answer'),
    bars = $('#scores')
  const input = document.createElement('canvas')
  input.width = input.height = 28
  const ctx = input.getContext('2d', { willReadFrequently: true })
  ctx.imageSmoothingQuality = 'high'
  let weights,
    history = [],
    drawing = false,
    fresh = true,
    sample = 0
  pad.ariaLabel = tr ? 'Rakam çiz' : 'Draw a digit'
  pen.strokeStyle = '#191916'
  pen.lineWidth = 25
  pen.lineCap = pen.lineJoin = 'round'
  for (let i = 0; i < 10; i++)
    bars.insertAdjacentHTML('beforeend', '<div>' + i + '<b><i></i></b><span>—</span></div>')
  let timer
  const replay = $('#replay')
  function stop() {
    clearInterval(timer)
    timer = undefined
    replay.querySelector('use').setAttribute('href','#play')
    replay.querySelector('span').textContent = tr ? 'Oynat' : 'Replay'
  }
  replay.onclick = () => {
    if (timer) return stop()
    step.value = 1
    show()
    replay.querySelector('use').setAttribute('href','#pause')
    replay.querySelector('span').textContent = tr ? 'Duraklat' : 'Pause'
    timer = setInterval(() => {
      step.stepUp()
      show()
      if (step.value === '10') stop()
    }, 460)
  }
  function show() {
    replay.disabled = step.disabled = !history.length
    $('output').value = step.value
    const frame = history[step.value - 1]
    const scores = frame?.scores
    const best = scores ? scores.indexOf(Math.max(...scores)) : -1
    const scale = scores ? Math.max(1, ...scores.map(Math.abs)) : 1
    map.clearRect(0, 0, 280, 280)
    if (frame)
      for (let i = 0; i < 784; i++) {
        const v = frame.state[i]
        map.fillStyle = v < 0 ? '#fffaf0' : '#ff601c'
        map.globalAlpha = Math.min(1, 0.08 + Math.abs(v) * 0.65)
        map.fillRect((i % 28) * 10, Math.floor(i / 28) * 10, 9, 9)
      }
    Array.from(bars.children).forEach((row, i) => {
      const bar = row.querySelector('i')
      const val = scores ? (scores[i] / scale) * 50 : 0
      bar.style.width = Math.abs(val) + '%'
      bar.style.marginLeft = 50 + Math.min(0, val) + '%'
      bar.style.backgroundColor = i === best ? '#ff601c' : ''
      row.classList.toggle('best', i === best)
      row.lastChild.textContent = scores ? scores[i].toFixed(2) : '—'
    })
    if (weights)
      answer.textContent = frame
        ? (tr ? 'Tahmin · ' : 'Prediction · ') + best
        : tr
          ? 'Bir rakam çiz'
          : 'Draw a digit'
  }
  function run() {
    if (!weights) return
    const rgba = pen.getImageData(0, 0, 280, 280).data
    let x0 = 280,
      y0 = 280,
      x1 = 0,
      y1 = 0
    for (let i = 0; i < 280 * 280; i++)
      if (rgba[4 * i + 3]) {
        const x = i % 280,
          y = Math.floor(i / 280)
        x0 = Math.min(x0, x)
        x1 = Math.max(x1, x)
        y0 = Math.min(y0, y)
        y1 = Math.max(y1, y)
      }
    if (x1 < x0) {
      history = []
      show()
      return
    }
    const w = x1 - x0 + 1,
      h = y1 - y0 + 1,
      s = 20 / Math.max(w, h)
    ctx.clearRect(0, 0, 28, 28)
    ctx.drawImage(pad, x0, y0, w, h, 14 - (s * w) / 2, 14 - (s * h) / 2, s * w, s * h)
    const small = ctx.getImageData(0, 0, 28, 28).data
    history = predict(
      weights,
      Float32Array.from({ length: 784 }, (_, i) => small[4 * i + 3] / 255),
    )
    show()
  }
  function clear() {
    stop()
    pen.clearRect(0, 0, 280, 280)
    history = []
    fresh = false
    step.value = 10
    show()
  }
  function example() {
    clear()
    const shapes = [
      'M66 64 Q135 55 209 57 L107 232',
      'M64 83 C123 16 266 40 136 130 C263 106 209 264 70 214',
      'M135 44 C42 46 30 247 133 234 C222 235 242 20 135 44',
      'M90 105 L148 53 L140 230',
    ]
    pen.stroke(new Path2D(shapes[sample++ % shapes.length]))
    fresh = true
    run()
  }
  function line(e) {
    const r = pad.getBoundingClientRect()
    pen.lineTo(((e.clientX - r.left) * 280) / r.width, ((e.clientY - r.top) * 280) / r.height)
    pen.stroke()
  }
  pad.onpointerdown = (e) => {
    if (!e.isPrimary) return
    stop()
    if (fresh) clear()
    drawing = true
    pad.setPointerCapture(e.pointerId)
    pen.beginPath()
    line(e)
  }
  pad.onpointermove = (e) => {
    if (drawing && e.isPrimary) line(e)
  }
  pad.onlostpointercapture = () => {
    drawing = false
    run()
  }
  $('#clear').onclick = clear
  $('#sample').onclick = example
  step.oninput = () => { stop(); show() }
  example()
  answer.textContent = tr ? 'Model yükleniyor…' : 'Loading model…'
  try {
    const res = await fetch('assets/mnist.bin')
    const buffer = await res.arrayBuffer()
    if (!res.ok || buffer.byteLength !== 2537624) throw Error('Invalid weights')
    weights = new Float32Array(buffer)
  } catch {
    answer.innerHTML = tr
      ? '<a href="">Yüklenemedi. Tekrar dene ↻</a>'
      : '<a href="">Load failed. Retry ↻</a>'
    return
  }
  run()
}
