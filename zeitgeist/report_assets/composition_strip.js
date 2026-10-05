
function el(tag, cls, text) {
  var node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
function pct(x) { return (100 * x).toFixed(x >= 0.1 ? 0 : 1) + '%'; }

// `segments`: one {frac, cls, title, text?, idx?, onClick?} per drawn segment, in draw order.
// `drawn` is the total share every passed segment accounts for — not always 1, since a caller may
// have already dropped tiny or low-ranked clusters — so the hatched tail always means "not drawn
// at all". `tailTitle(rest)` builds the tail segment's tooltip text from the leftover share.
function compositionStrip(segments, drawn, ariaLabel, tailTitle) {
  var wrap = el('div', 'strip');
  wrap.setAttribute('role', 'img');
  if (ariaLabel) wrap.setAttribute('aria-label', ariaLabel);
  segments.forEach(function (seg) {
    var node = el('div', 'strip-seg ' + seg.cls, seg.text);
    node.style.width = (100 * seg.frac).toFixed(2) + '%';
    if (seg.title) node.title = seg.title;
    if (seg.idx !== undefined) node.dataset.idx = String(seg.idx);
    if (seg.onClick) node.addEventListener('click', seg.onClick);
    wrap.appendChild(node);
  });
  var rest = 1 - drawn;
  if (rest > 0.001) {
    var tail = el('div', 'strip-seg strip-rest');
    tail.style.width = (100 * rest).toFixed(2) + '%';
    tail.title = tailTitle(rest);
    wrap.appendChild(tail);
  }
  return wrap;
}
