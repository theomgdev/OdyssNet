const canvas = document.querySelector('#field')
const ctx = canvas.getContext('2d')
const button = document.querySelector('#motion')
const { sin, cos, PI, exp } = Math
const tau = PI * 2
const reduced = matchMedia('(prefers-reduced-motion: reduce)')
let playing = !reduced.matches,
  visible = false,
  frame,
  time = 0,
  last = 0
let targetX = 0,
  targetY = 0,
  dx = 0,
  dy = 0
const colors = ['#ff5318', '#ff711d', '#ff9b55', '#f9caa0', '#f8e9d6', '#f8f7f2']
const base = document.createElement('canvas')
const ink = base.getContext('2d')

// A corrugated torus in oblique projection. The tracer particles follow its surface.
function point(u, v, spread = 0) {
  const r = 75 + 14 * sin(3 * u + v) + 13 * cos(5 * u - v * 2) + spread
  const R = 188 + r * cos(v) + 19 * sin(3 * u + 0.6)
  const x = R * cos(u),
    y = 0.67 * R * sin(u) + 0.8 * r * sin(v) + 26 * cos(2 * u + 0.3)
  return [x * 0.91 + y * 0.42, y * 0.91 - x * 0.42]
}
function tint(x) {
  return colors[Math.min(5, Math.max(0, Math.floor(2.85 + x / 83)))]
}
function dot(c, x, y, r, color, opacity) {
  c.globalAlpha = opacity
  c.fillStyle = color
  c.fillRect(x, y, r, r)
}
function glow(c, x, y, r, color, opacity) {
  const g = c.createRadialGradient(x, y, 0, x, y, r)
  g.addColorStop(0, color)
  g.addColorStop(1, color + '00')
  dot(c, x - r, y - r, r * 2, g, opacity)
}
function render() {
  let seed = 7
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  const scale = Math.min(canvas.clientWidth / 768, canvas.clientHeight / 611)
  const dpr = Math.min(2, devicePixelRatio)
  canvas.width = base.width = canvas.clientWidth * dpr
  canvas.height = base.height = canvas.clientHeight * dpr
  for (const c of [ctx, ink]) {
    c.translate(canvas.width * 0.5, canvas.height * 0.5)
    c.scale(scale * dpr, scale * dpr)
  }
  ink.globalCompositeOperation = 'lighter'
  for (let j = 0; j < 2400; j++) {
    const x = random() * 736 - 368,
      y = random() * 540 - 270
    dot(ink, x, y, random() * 1.5, tint(x), random() * 0.6 * exp(-((x / 340) ** 6 + (y / 235) ** 6)))
  }
  for (let j = 0; j < 75; j++) {
    const [x, y] = point(random() * tau, random() * tau)
    glow(ink, x, y, 80 + random() * 70, tint(x), 0.032)
  }
  const spectrum = ink.createLinearGradient(-248, 50, 240, -22)
  colors.forEach((color, i) => spectrum.addColorStop(i / 5, color))
  ink.strokeStyle = spectrum
  for (let j = 0; j < 152; j++) {
    const phase = (tau * j) / 152
    ink.beginPath()
    for (let k = 0; k <= 550; k++) {
      const u = (tau * k) / 550
      const [x, y] = point(u, phase + 2 * u)
      ink.lineTo(x, y)
      if (k % 2 === 0) dot(ink, x, y, random() * 1.5 + 0.3, spectrum, 0.14 + random() * 0.6)
    }
    ink.lineWidth = 0.55
    ink.globalAlpha = 0.08 + 0.2 * (0.5 + 0.5 * sin(phase * 6))
    ink.stroke()
  }
  for (let i = 0; i < 32000; i++) {
    const spread = (random() - 0.5) * random() ** 3 * 150
    const [x, y] = point(random() * tau, random() * tau, spread)
    const r = random() ** 4 * 1.9 + 0.35
    dot(ink, x, y, r, spectrum, 0.15 + random() * 0.55)
    if (i % 214 === 0) glow(ink, x, y, 8, tint(x), 0.5)
  }
  for (const angle of [-0.5, -0.2, -0.87]) {
    ink.beginPath()
    ink.ellipse(0, 0, 325, 145, angle, 0, tau)
    ink.lineWidth = 0.65
    ink.globalAlpha = 0.38
    ink.stroke()
    for (let i = 0; i < 6; i++) {
      const a = random() * tau
      const x = 325 * cos(a) * cos(angle) - 145 * sin(a) * sin(angle)
      const y = 325 * cos(a) * sin(angle) + 145 * sin(a) * cos(angle)
      glow(ink, x, y, 11, tint(x), 0.6)
      dot(ink, x - 1.5, y - 1.5, 3, '#ffe8e8', 1)
    }
  }
  paint()
}
function paint() {
  ctx.save()
  ctx.resetTransform()
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  ctx.restore()
  ctx.save()
  ctx.translate(dx, dy + 4 * sin(time * 0.65))
  ctx.rotate(0.022 * sin(time * 0.45) + dx * 0.002)
  const unit = Math.hypot(ctx.getTransform().a, ctx.getTransform().b)
  ctx.scale(1 / unit, 1 / unit)
  ctx.drawImage(base, -canvas.width / 2, -canvas.height / 2)
  ctx.globalCompositeOperation = 'lighter'
  for (let i = 0; i < 370; i++) {
    const u = i * 6.34 + time * (0.19 + (i % 7) * 0.034)
    const [x, y] = point(u, 2 * u + i * 1.38)
    const intensity = 0.55 + 0.44 * sin(3 * u + i)
    dot(ctx, x, y, 1.9, '#fff1cf', intensity)
    if (i % 4 === 0) glow(ctx, x, y, 12, tint(x), intensity * 0.9)
  }
  ctx.restore()
}
function tick(now) {
  frame = requestAnimationFrame(tick)
  if (now - last < 32) return
  time += Math.min(50, now - last) / 1000
  last = now
  dx += (targetX - dx) * 0.08
  dy += (targetY - dy) * 0.08
  paint()
}
function sync() {
  cancelAnimationFrame(frame)
  if (visible && playing) frame = requestAnimationFrame(tick)
  button.querySelector('use').setAttribute('href', playing ? '#pause' : '#play')
  button.ariaLabel =
    document.documentElement.lang === 'tr' ? (playing ? 'Duraklat' : 'Oynat') : playing ? 'Pause' : 'Play'
}
canvas.onpointermove = (e) => {
  targetX = (e.offsetX / canvas.clientWidth - 0.5) * 36
  targetY = (e.offsetY / canvas.clientHeight - 0.5) * 26
}
canvas.onpointerleave = () => {
  targetX = targetY = 0
}
button.onclick = () => {
  playing = !playing
  sync()
}
reduced.onchange = () => {
  playing = !reduced.matches
  sync()
}
new ResizeObserver(render).observe(canvas)
new IntersectionObserver(([item]) => {
  visible = item.isIntersecting
  sync()
}).observe(canvas)
