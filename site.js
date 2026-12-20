const $ = (s) => document.querySelector(s)
const tr = new URLSearchParams(location.search).get('lang') === 'tr'
if (tr) {
  document.documentElement.lang = 'tr'
  for (const link of document.querySelectorAll('[data-tr-path]'))
    link.pathname = link.dataset.trPath
  document.title = 'OdyssNet · On adımda rakam tanıma | Cahit Karahan'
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
import('./lab.js?v=2').then(module => module.start(tr))
new IntersectionObserver(([entry], observer) => {
  if (!entry.isIntersecting) return
  observer.disconnect()
  import('./field.js?v=2')
}).observe($('#field'))
