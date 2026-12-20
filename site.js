const $ = (s) => document.querySelector(s)
const tr = new URLSearchParams(location.search).get('lang') === 'tr'
if (tr) {
  document.documentElement.lang = 'tr'
  for (const link of document.querySelectorAll('[data-tr-path]'))
    link.pathname = link.dataset.trPath
  document.title = 'OdyssNet — Gizli katman zamandır'
  for (const el of document.querySelectorAll('[data-tr]')) el.textContent = el.dataset.tr
  for (const el of document.querySelectorAll('a[href*="/wiki"]'))
    el.href += el.href.endsWith('/wiki') ? '/TR' : '-TR'
  $('#lang span').textContent = 'EN'
  $('#lang').ariaLabel = 'English'
  $('#lang').hreflang = 'en'
  $('#menu').ariaLabel = 'Menü'
}
function setLanguageLink() {
  $('#lang').href = (tr ? './' : '?lang=tr') + location.hash
}
setLanguageLink()
window.addEventListener('hashchange', setLanguageLink)
function menu(open) {
  $('#nav').classList.toggle('open', open)
  $('#menu').ariaExpanded = String(open)
}
$('#menu').onclick = () => menu(!$('#nav').classList.contains('open'))
document.addEventListener('click', (e) => {
  if (!e.target.closest('#menu')) menu(false)
})
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') menu(false)
})
$('#copy').onclick = async (e) => {
  const b = e.currentTarget
  try {
    await navigator.clipboard.writeText($('code').textContent)
    b.textContent = tr ? 'Kopyalandı' : 'Copied'
  } catch {
    const r = new Range()
    r.selectNodeContents($('code'))
    getSelection().removeAllRanges()
    getSelection().addRange(r)
    b.textContent = tr ? 'Elle kopyala' : 'Copy manually'
  }
  setTimeout(() => (b.textContent = tr ? 'Kopyala' : 'Copy'), 2200)
}
const points = [
  [65, 74],
  [65, 120],
  [65, 166],
  [415, 98],
  [415, 142],
]
for (let i = 0; i < 10; i++) {
  const a = (i * Math.PI) / 5
  points.push([240 + 96 * Math.cos(a), 120 + 96 * Math.sin(a)])
}
let edges = '',
  nodes = ''
points.forEach(([x, y], i) => {
  points.slice(5).forEach(([a, b], j) => {
    if (i < 5 || j + 5 > i) edges += '<path d="M' + x + ' ' + y + 'L' + a + ' ' + b + '"/>'
  })
  nodes +=
    '<circle cx="' +
    x +
    '" cy="' +
    y +
    '" r="6" fill="' +
    (i < 3 ? '#ff9d7c' : i < 5 ? '#9891fa' : '#ebb2de') +
    '"/>'
})
$('.matrix').innerHTML =
  '<svg viewBox="0 0 480 260"><g stroke="#e999cc" stroke-width=".85" opacity=".36">' +
  edges +
  '</g>' +
  nodes +
  '</svg>'
import('./field.js')
new IntersectionObserver(
  ([entry], observer) => {
    if (!entry.isIntersecting) return
    observer.disconnect()
    import('./lab.js').then((module) => module.start(tr))
  },
  { rootMargin: '450px' },
).observe($('#playground'))
