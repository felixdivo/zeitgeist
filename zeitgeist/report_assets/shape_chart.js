
  function xAt(i, n) { return PADX + (W - 2 * PADX) * (n > 1 ? i / (n - 1) : 0.5); }
  function yAt(v, b) { return H - PADY - (H - 2 * PADY) * (v - b[0]) / ((b[1] - b[0]) || 1); }
  function points(arr, b) {
    var out = '';
    for (var i = 0; i < arr.length; i++) {
      out += (i ? ' ' : '') + xAt(i, arr.length).toFixed(1) + ',' + yAt(arr[i], b).toFixed(1);
    }
    return out;
  }
  function band(lo, hi, b) {
    var out = points(lo, b);
    for (var i = hi.length - 1; i >= 0; i--) out += ' ' + xAt(i, hi.length).toFixed(1) + ',' + yAt(hi[i], b).toFixed(1);
    return out;
  }
  function setHashState(state) {
    // replaceState, not location.hash: a new history entry per interaction is hostile. But a page
    // opened from disk has an opaque origin, where browsers refuse replaceState outright, so
    // fall back to a fragment-only location.replace — which also leaves the history alone.
    try {
      window.history.replaceState(null, '', window.location.pathname + window.location.search + '#' + state);
    } catch (err) {
      try { window.location.replace('#' + state); } catch (ignored) { /* not linkable here */ }
    }
  }
