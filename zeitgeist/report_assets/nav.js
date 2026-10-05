
const links = [...document.querySelectorAll('nav a')];
const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
const obs = new IntersectionObserver((entries) => {
  entries.forEach(e => { if (e.isIntersecting) {
    links.forEach(a => a.classList.remove('active'));
    const a = map.get(e.target.id); if (a) a.classList.add('active');
  }});
}, { rootMargin: '-40% 0px -55% 0px' });
document.querySelectorAll('section[id]').forEach(s => obs.observe(s));
