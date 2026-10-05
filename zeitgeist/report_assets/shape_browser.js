
(function () {
  'use strict';
  // SECURITY (rule 2 of 2 — see _json_script for rule 1). Captions, titles and merged-group
  // descriptions are LLM output: they reach the DOM only through textContent (via el(), shared
  // from report_html.COMPOSITION_STRIP_JS) or setAttribute, neither of which parses HTML. The
  // single innerHTML assignment in this file is handed the string svg() builds, which is nothing
  // but numbers formatted here and class names spelled out here.
  var PAGE = {{page_size}};
  var F_ID=0, F_GEO=1, F_SCOPE=2, F_GST=3, F_CST=4, F_TITLE=5, F_NP=6, F_CL=7, F_IM=8, F_DROP=9, F_FREQ=10, F_GROUP=11;
  var C_LAB=0, C_FRAC=1, C_N=2, C_MED=3, C_CAP=4, C_GRP=5, C_SPR=6, C_LO=7, C_HI=8;
  var M_SEED=0, M_TOK=1, M_OBJ=2, M_PATCH=3;
  var W=620, H=190, PADX=32, PADY=14;

  var root = document.getElementById('sb-root');
  var holder = document.getElementById('shape-data');
  if (!root || !holder) return;

  // `el`, `pct` and `compositionStrip` come from report_html.COMPOSITION_STRIP_JS, concatenated
  // into this page's one script tag ahead of this IIFE.

  function fallback(message) {
    root.classList.remove('needs-js');
    root.textContent = '';
    root.appendChild(el('p', 'note', message));
  }

  var D;
  try {
    D = JSON.parse(holder.textContent);
  } catch (err) {
    fallback('The shape browser could not read its embedded data; the aggregate charts and per-class ID lists above cover the same run.');
    return;
  }

  var byId = function (id) { return document.getElementById(id); };
  var feats = D.features || [];
  var GEO = D.geo || [''], SCOPE = D.scopes || [''], GST = D.status || [''], CST = D.cstat || [''];
  var GROUPS = D.groups || [];
  var FREQ = D.freq || [''];
  var freqCommonIdx = FREQ.indexOf('common'), freqDenseIdx = FREQ.indexOf('dense');
  function isFrequentIdx(idx) { return idx === freqCommonIdx || idx === freqDenseIdx; }
  var isLocal = {};
  (D.local_scopes || []).forEach(function (i) { isLocal[i] = true; });

  function clabel(v) { return (typeof v === 'number') ? ('cluster ' + v) : String(v); }
  function isDiverse(c) { return typeof c[C_LAB] !== 'number'; }
  function fx(x, d) { return Number(x).toFixed(d); }

  // Search haystack, built here rather than shipped: every string in it is already in the payload.
  var hay = feats.map(function (f) {
    var parts = ['#' + f[F_ID], String(f[F_ID]), GEO[f[F_GEO]] || '', SCOPE[f[F_SCOPE]] || '',
                 GST[f[F_GST]] || '', CST[f[F_CST]] || '', f[F_TITLE] || '', FREQ[f[F_FREQ]] || ''];
    var cl = f[F_CL] || [];
    for (var i = 0; i < cl.length; i++) parts.push(clabel(cl[i][C_LAB]), cl[i][C_CAP] || '', cl[i][C_GRP] || '');
    return parts.join(' ').toLowerCase();
  });
  var topShare = feats.map(function (f) {
    var cl = f[F_CL] || [], best = 0;
    for (var i = 0; i < cl.length; i++) if (!isDiverse(cl[i]) && cl[i][C_FRAC] > best) best = cl[i][C_FRAC];
    return best;
  });

  var qIn=byId('sb-q'), geoSel=byId('sb-geo'), scopeSel=byId('sb-scope'), groupSel=byId('sb-group'),
      sortSel=byId('sb-sort'), imCb=byId('sb-im-only'), freqSel=byId('sb-freq'), listEl=byId('sb-list'),
      countEl=byId('sb-count'), freqNoteEl=byId('sb-freqnote'), headEl=byId('sb-head'),
      badgeEl=byId('sb-badges'), stripEl=byId('sb-strip'), tabsEl=byId('sb-tabs'), panelEl=byId('sb-panel'), imEl=byId('sb-imblock');
  var filtered = [], pages = 1, cur = -1, tab = -1, seedIdx = 0, hiddenByFreq = 0;
  // A value no real scope index can equal (they are all >= 0): "any hop scope", the one thing a
  // single specific-scope selection can't express. Folded into the scope dropdown itself rather
  // than a separate "local only" checkbox, since the two were never orthogonal — "local" already
  // names a set of scope values, not an independent axis to filter on.
  var LOCAL_ANY = '-2';
  // Same idea, for the frequency dropdown: "common + dense" (the default view) can't be expressed
  // as equality against one FREQ index, since it is two of them.
  var FREQ_COMMON_DENSE = '-3';

  function fillSelect(sel, values, anyLabel) {
    sel.appendChild(new Option(anyLabel, '-1'));
    values.forEach(function (v, i) { if (v) sel.appendChild(new Option(v, String(i))); });
  }

  // "common + dense" first, so it is the default-selected option -- the same default view as
  // when this was a single "include dead" checkbox. "all" second, then the four classes
  // individually.
  function fillFreqSelect(sel) {
    sel.appendChild(new Option('common + dense', FREQ_COMMON_DENSE));
    sel.appendChild(new Option('all', '-1'));
    FREQ.forEach(function (v, i) { if (v) sel.appendChild(new Option(v, String(i))); });
  }

  // Dead and rare latents are most of a real SAE's rows, so they are out of the list by default.
  // This is the only filter whose exclusions are counted and named below the list: every latent
  // is still in the payload, and searching a dead or rare one must say so rather than come up
  // blank.
  function freqExcluded(i) {
    if (!D.has_freq || freqSel.value === '-1') return false;
    var idx = feats[i][F_FREQ];
    return freqSel.value === FREQ_COMMON_DENSE ? !isFrequentIdx(idx) : idx !== Number(freqSel.value);
  }
  function freqPoolCount() {
    if (!D.has_freq || freqSel.value === '-1') return feats.length;
    var count = 0;
    for (var i = 0; i < feats.length; i++) if (!freqExcluded(i)) count += 1;
    return count;
  }

  // Every filter except frequency, so applyFilters can tell a latent the frequency filter is
  // hiding from one that simply does not match.
  function matches(i) {
    var f = feats[i];
    if (geoSel.value !== '-1' && f[F_GEO] !== Number(geoSel.value)) return false;
    if (scopeSel.value === LOCAL_ANY) { if (!isLocal[f[F_SCOPE]]) return false; }
    else if (scopeSel.value !== '-1' && f[F_SCOPE] !== Number(scopeSel.value)) return false;
    if (groupSel.value !== '-1' && f[F_GROUP] !== Number(groupSel.value)) return false;
    if (imCb.checked && !(f[F_IM] && f[F_IM].length)) return false;
    var q = qIn.value.trim().toLowerCase();
    return !q || hay[i].indexOf(q) >= 0;
  }
  function passes(i) { return matches(i) && !freqExcluded(i); }

  function applyFilters() {
    filtered = [];
    hiddenByFreq = 0;
    for (var i = 0; i < feats.length; i++) {
      if (passes(i)) filtered.push(i);
      else if (matches(i) && freqExcluded(i)) hiddenByFreq += 1;
    }
    var mode = sortSel.value;
    if (mode === 'patches') filtered.sort(function (a, b) { return feats[b][F_NP] - feats[a][F_NP] || feats[a][F_ID] - feats[b][F_ID]; });
    else if (mode === 'share') filtered.sort(function (a, b) { return topShare[b] - topShare[a] || feats[a][F_ID] - feats[b][F_ID]; });
    else filtered.sort(function (a, b) { return feats[a][F_ID] - feats[b][F_ID]; });
    pages = 1;
    renderList();
  }

  // Only PAGE rows are in the DOM at a time, plus a "show more" row: at 10k latents a full list
  // would cost more layout than the whole rest of the report.
  function makeRow(i) {
    var f = feats[i];
    var li = el('li');
    li.setAttribute('role', 'option');
    li.setAttribute('aria-selected', i === cur ? 'true' : 'false');
    li.id = 'sb-opt-' + f[F_ID];
    li.tabIndex = i === cur ? 0 : -1;
    li.dataset.i = String(i);
    var head = '#' + f[F_ID];
    if (GEO[f[F_GEO]]) head += ' · ' + GEO[f[F_GEO]];
    if (SCOPE[f[F_SCOPE]]) head += ' · ' + SCOPE[f[F_SCOPE]];
    li.appendChild(el('span', 'sb-top', head));
    var sub = f[F_TITLE];
    if (!sub) sub = (GST[f[F_GST]] && GST[f[F_GST]] !== 'ok') ? '(' + GST[f[F_GST]] + ')' : '(not captioned)';
    li.appendChild(el('span', 'sb-sub', sub));
    li.addEventListener('click', function () { select(i, false); });
    return li;
  }

  function renderList() {
    listEl.textContent = '';
    var limit = Math.min(filtered.length, pages * PAGE);
    for (var k = 0; k < limit; k++) listEl.appendChild(makeRow(filtered[k]));
    if (limit < filtered.length) {
      var li = el('li', 'sb-more');
      li.setAttribute('role', 'presentation');
      var more = el('button', null, 'show more… (' + (filtered.length - limit) + ' left)');
      more.type = 'button';
      more.addEventListener('click', function () { pages += 1; renderList(); });
      li.appendChild(more);
      listEl.appendChild(li);
    }
    if (cur < 0 && listEl.firstChild && listEl.firstChild.dataset) listEl.firstChild.tabIndex = 0;
    // The denominator is the pool actually being searched, so the default never claims to have
    // looked at every latent while listing only common/dense ones.
    countEl.textContent = filtered.length + ' of ' + freqPoolCount() +
      ' latents match' + (hiddenByFreq ? ' · ' + hiddenByFreq + ' more match outside the frequency filter' : '') +
      (limit < filtered.length ? ' · ' + limit + ' listed' : '');
    // Keeps the "searching #712 tells you why it is empty" promise under the default filter: a
    // query whose only hits are dead or rare says so instead of looking like a miss.
    if (hiddenByFreq) {
      freqNoteEl.textContent = hiddenByFreq + (hiddenByFreq === 1 ? ' more latent matches' : ' more latents match') +
        ' outside the current frequency filter — choose "all" to show ' + (hiddenByFreq === 1 ? 'it' : 'them') + '.';
      freqNoteEl.hidden = false;
    } else {
      freqNoteEl.textContent = '';
      freqNoteEl.hidden = true;
    }
  }

  function select(i, focus) {
    cur = i; tab = -1; seedIdx = 0;
    var kids = listEl.children;
    for (var k = 0; k < kids.length; k++) {
      var node = kids[k];
      if (!node.dataset || node.dataset.i === undefined) continue;
      var on = Number(node.dataset.i) === i;
      node.setAttribute('aria-selected', on ? 'true' : 'false');
      node.tabIndex = on ? 0 : -1;
      if (on && focus) node.focus();
    }
    renderDetail();
  }

  // ---- state in the URL, so a particular latent/cluster view can be linked ------------------
  // Same idea as clustering/sweep_report.py's readHash()/writeHash() (see the cross-reference by
  // buildStrip() above), simplified: this widget's search/filter/sort state is not worth
  // encoding, so the hash only ever names a feature id and, optionally, its selected cluster.
  function readHash() {
    var match = /(?:^|[#&])sb=([^&]*)/.exec(window.location.hash || '');
    if (!match) return null;
    var parts = match[1].split(',');
    var id = parseInt(parts[0], 10);
    if (isNaN(id)) return null;
    var t = parts.length > 1 ? parseInt(parts[1], 10) : NaN;
    return { id: id, tab: isNaN(t) ? -1 : t };
  }
  function writeHash() {
    if (cur < 0) return;
    setHashState('sb=' + feats[cur][F_ID] + ',' + tab);
  }
  // Returns whether the hash named a latent that is actually shown right now; a hash pointing at
  // a latent the current filters hide is left alone rather than fought with a forced selection.
  function restoreFromHash() {
    var h = readHash();
    if (!h) return false;
    for (var i = 0; i < feats.length; i++) {
      if (feats[i][F_ID] !== h.id) continue;
      if (!passes(i)) return false;
      var pos = filtered.indexOf(i);
      if (pos >= 0) { pages = Math.max(pages, Math.floor(pos / PAGE) + 1); renderList(); }
      select(i, false);
      var cl = feats[i][F_CL] || [];
      if (h.tab === -1 || (h.tab >= 0 && h.tab < cl.length)) {
        tab = h.tab; syncTabs(); renderPanel(); renderInputMax();
      }
      var li = byId('sb-opt-' + h.id);
      if (li) li.scrollIntoView({ block: 'nearest' });
      return true;
    }
    return false;
  }

  listEl.addEventListener('keydown', function (ev) {
    var limit = Math.min(filtered.length, pages * PAGE);
    if (!limit) return;
    var at = filtered.indexOf(cur), next;
    if (ev.key === 'ArrowDown') next = Math.min(limit - 1, at + 1);
    else if (ev.key === 'ArrowUp') next = at <= 0 ? 0 : at - 1;
    else if (ev.key === 'Home') next = 0;
    else if (ev.key === 'End') next = limit - 1;
    else return;
    ev.preventDefault();
    select(filtered[next], true);
  });

  // ---- chart -------------------------------------------------------------------------------
  // One shared y-domain per feature across everything drawn (every cluster, its envelope, every
  // input-max seed) so switching tabs never rescales and cross-cluster comparison stays honest.
  function bounds(f) {
    var lo = 0, hi = 0, seen = false;
    function upd(arr) {
      if (!arr) return;
      for (var k = 0; k < arr.length; k++) {
        var v = arr[k];
        if (!seen) { lo = hi = v; seen = true; }
        else { if (v < lo) lo = v; if (v > hi) hi = v; }
      }
    }
    var cl = f[F_CL] || [];
    for (var i = 0; i < cl.length; i++) { upd(cl[i][C_MED]); upd(cl[i][C_LO]); upd(cl[i][C_HI]); }
    var im = f[F_IM] || [];
    for (var j = 0; j < im.length; j++) upd(im[j][M_PATCH]);
    if (!seen) { lo = -1; hi = 1; }
    if (lo > 0) lo = 0;
    if (hi < 0) hi = 0;
    var pad = (hi - lo) * 0.08 || 1;
    return [lo - pad, hi + pad];
  }
  // xAt/yAt/points/band/setHashState come from report_html.SHAPE_CHART_JS, spliced in here.
  {{shape_chart_js}}
  // A cluster with no caption slot (too small or too fragmented for the LLM to name) keeps its
  // own color and stroke width but goes finely dotted — a different rhythm from the input-max
  // overlay's coarse dashes, so "this cluster, uncertain" never reads as "optimized input". The
  // returned string is a class name spelled out here, never payload text (see the innerHTML rule).
  function nocap(c) { return c[C_CAP] ? '' : ' sb-nocap'; }
  function uncaptionedDrawn(cl, sel) {
    if (sel >= 0) return !!(cl[sel] && cl[sel][C_MED] && !cl[sel][C_CAP]);
    for (var i = 0; i < cl.length; i++) if (cl[i][C_MED] && !cl[i][C_CAP]) return true;
    return false;
  }
  function svg(f, sel, patch, b) {
    var cl = f[F_CL] || [], i;
    var out = '<svg class="sb-svg" viewBox="0 0 ' + W + ' ' + H + '">';
    if (b[0] <= 0 && b[1] >= 0) {
      var y0 = yAt(0, b).toFixed(1);
      out += '<line class="sb-zero" x1="' + PADX + '" y1="' + y0 + '" x2="' + (W - PADX) + '" y2="' + y0 + '"/>';
    }
    if (sel >= 0 && cl[sel] && cl[sel][C_LO] && cl[sel][C_HI]) {
      out += '<polygon class="sb-band ' + paletteCls('sb-f', cl[sel], sel) + '" points="' + band(cl[sel][C_LO], cl[sel][C_HI], b) + '"/>';
    }
    for (i = 0; i < cl.length; i++) {
      if (!cl[i][C_MED]) continue;  // shape dropped by a size mitigation; the row still carries its share
      if (sel < 0) out += '<polyline class="' + paletteCls('sb-c', cl[i], i) + nocap(cl[i]) + '" points="' + points(cl[i][C_MED], b) + '"/>';
      else if (i !== sel) out += '<polyline class="sb-ghost" points="' + points(cl[i][C_MED], b) + '"/>';
    }
    if (sel >= 0 && cl[sel] && cl[sel][C_MED]) out += '<polyline class="sb-sel ' + paletteCls('sb-c', cl[sel], sel) + nocap(cl[sel]) + '" points="' + points(cl[sel][C_MED], b) + '"/>';
    if (patch) out += '<polyline class="sb-im" points="' + points(patch, b) + '"/>';
    out += '<text class="sb-ax" x="2" y="' + (PADY + 4) + '">' + fx(b[1], 1) + '</text>';
    out += '<text class="sb-ax" x="2" y="' + (H - PADY) + '">' + fx(b[0], 1) + '</text>';
    return out + '</svg>';
  }
  function chartLabel(f, sel, im, b) {
    var cl = f[F_CL] || [];
    var text = 'Line chart of latent ' + f[F_ID] + ': ';
    if (sel >= 0 && cl[sel][C_MED]) {
      var med = cl[sel][C_MED];
      text += clabel(cl[sel][C_LAB]) + ' medoid over ' + med.length + ' points, starting at ' + fx(med[0], 2) +
        ' and ending at ' + fx(med[med.length - 1], 2) + ', with ' + (cl.length - 1) + ' other cluster(s) in grey';
    } else if (sel >= 0) {
      text += 'no shape is stored for ' + clabel(cl[sel][C_LAB]) + '; the other cluster medoids are shown in grey';
    } else {
      text += 'all ' + cl.length + ' cluster medoid(s) over ' + (D.patch_size || 0) + ' points';
    }
    if (uncaptionedDrawn(cl, sel)) text += '; a dotted line marks a cluster that was not captioned';
    text += '; shared y-axis from ' + fx(b[0], 2) + ' to ' + fx(b[1], 2);
    if (im) text += '; the optimized input patch is overlaid as a dashed line';
    return text + '. Every value is also listed as text below the chart.';
  }

  // Pearson correlation. Shape-normalized patches are ~zero-mean unit-variance, so this is the
  // cosine similarity the eye estimates when comparing the dashed line against a medoid.
  function corr(a, b) {
    var n = Math.min(a.length, b.length), i, ma = 0, mb = 0, num = 0, da = 0, db = 0;
    if (!n) return 0;
    for (i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    for (i = 0; i < n; i++) { var x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
    var den = Math.sqrt(da * db);
    return den > 0 ? num / den : 0;
  }
  function closest(f, patch) {
    var cl = f[F_CL] || [], best = null, bestR = -2;
    for (var i = 0; i < cl.length; i++) {
      if (isDiverse(cl[i]) || !cl[i][C_MED]) continue;
      var r = corr(patch, cl[i][C_MED]);
      if (r > bestR) { bestR = r; best = i; }
    }
    return best === null ? null : { index: best, r: bestR };
  }

  // ---- detail ------------------------------------------------------------------------------
  function chip(text, cls) { return el('span', 'sb-chip' + (cls ? ' ' + cls : ''), text); }
  function fact(dl, term, value, cls) {
    dl.appendChild(el('dt', cls || null, term));
    dl.appendChild(el('dd', null, value));
  }
  // Same ``--fill``-driven share bar as clustering/sweep_report.py's ``.cs-cap`` caption (see the
  // cross-reference by ``buildStrip()`` above): the term itself is the proportion bar.
  function factShare(dl, cls, term, value, tintCls, frac) {
    var dt = el('dt', (cls ? cls + ' ' : '') + 'sb-tinted ' + tintCls, term);
    dt.style.setProperty('--sb-fill', (100 * frac).toFixed(2) + '%');
    dl.appendChild(dt);
    dl.appendChild(el('dd', null, value));
  }
  // Every per-cluster label below the chart — tab, facts-list term — takes its medoid's color, so
  // "cluster 2" and the line it draws are the same color. The diverse cluster has no medoid color
  // identity, so it keeps its muted-italic styling instead of borrowing one.
  function clusterClass(c, index) { return isDiverse(c) ? 'sb-diverse' : 'sb-t' + (index % 6); }
  // Same rule for every other place a cluster gets a palette color — the SVG line and its
  // envelope band (prefix 'sb-c'/'sb-f') and the legend swatch (prefix 'sb-sw') — so the diverse
  // cluster is exactly as gray in the chart as it already is in the strip and the facts list,
  // instead of borrowing whatever numbered cluster happens to share its array index.
  function paletteCls(prefix, c, index) { return isDiverse(c) ? 'sb-strip-div' : prefix + (index % 6); }

  function renderDetail() {
    headEl.textContent = ''; badgeEl.textContent = ''; stripEl.textContent = ''; tabsEl.textContent = '';
    panelEl.textContent = ''; imEl.textContent = '';
    if (cur < 0) {
      headEl.appendChild(el('p', 'note', 'Pick a latent from the list to see its activating-patch shapes.'));
      return;
    }
    var f = feats[cur];
    var head = el('h3', 'sb-h');
    head.appendChild(el('span', 'sb-fid', '#' + f[F_ID]));
    head.appendChild(el('span', 'sb-name', f[F_TITLE] || '(not captioned)'));
    headEl.appendChild(head);

    var freqCls = FREQ[f[F_FREQ]];
    if (freqCls) badgeEl.appendChild(chip(freqCls, 'sb-freq-' + freqCls));
    var g = GEO[f[F_GEO]];
    if (g) badgeEl.appendChild(chip(g, 'sb-geo-' + g));
    var scope = SCOPE[f[F_SCOPE]];
    if (scope) badgeEl.appendChild(chip(scope + (isLocal[f[F_SCOPE]] ? ' · local' : ' · global'), isLocal[f[F_SCOPE]] ? 'sb-on' : ''));
    var group = GROUPS[f[F_GROUP]];
    if (group) badgeEl.appendChild(chip(group));
    if (f[F_NP] > 0) badgeEl.appendChild(chip(f[F_NP] + ' activating patches'));
    if (CST[f[F_CST]]) badgeEl.appendChild(chip('caption: ' + CST[f[F_CST]]));
    if (GST[f[F_GST]]) badgeEl.appendChild(chip('geometricity: ' + GST[f[F_GST]]));

    var cl = f[F_CL] || [];
    if (!cl.length) {
      panelEl.appendChild(el('p', 'note', 'No shape clusters were stored for this latent (' +
        (GST[f[F_GST]] || 'not clustered') + '), so there is nothing to draw.'));
      renderInputMax();  // an unclustered latent can still have an optimized input worth reading
      writeHash();
      return;
    }
    stripEl.appendChild(buildStrip(f));
    mkTab('all', -1);
    for (var i = 0; i < cl.length; i++) mkTab(clabel(cl[i][C_LAB]) + ' · ' + pct(cl[i][C_FRAC]), i);
    renderPanel();
    renderInputMax();
  }

  // Composition strip: the scaffold (compositionStrip, from report_html.COMPOSITION_STRIP_JS) is
  // shared with clustering/sweep_report.py's strip() for its own per-configuration cards; only the
  // per-cluster colour tint and click-to-select below are specific to this report, since here
  // (unlike the sweep's column headers) there is already a notion of "the selected cluster" to
  // jump to.
  function buildStrip(f) {
    var cl = f[F_CL] || [];
    var drawn = 0;
    var segments = cl.map(function (c, i) {
      drawn += c[C_FRAC];
      return {
        frac: c[C_FRAC],
        cls: isDiverse(c) ? 'sb-strip-div sb-tint-div' : 'sb-sw' + (i % 6) + ' sb-tint' + (i % 6),
        title: clabel(c[C_LAB]) + ' · ' + c[C_N] + ' patches · ' + pct(c[C_FRAC]),
        text: c[C_FRAC] >= 0.12 ? (isDiverse(c) ? 'd' : String(i + 1)) : undefined,
        idx: i,
        onClick: function () { tab = i; syncTabs(); renderPanel(); renderInputMax(); },
      };
    });
    return compositionStrip(segments, drawn, 'share of activating patches held by each shape cluster', function (rest) {
      return pct(rest) + ' in clusters below ' + pct(D.caps.min_fraction) +
        ' of this latent\u2019s patches, or beyond its largest ' + D.caps.max_clusters + ' (see below)';
    });
  }

  function mkTab(text, index) {
    var b = el('button', index < 0 ? null : clusterClass(feats[cur][F_CL][index], index), text);
    b.type = 'button';
    b.id = 'sb-tab-' + index;
    b.setAttribute('role', 'tab');
    b.setAttribute('aria-controls', 'sb-panel');
    b.setAttribute('aria-selected', index === tab ? 'true' : 'false');
    b.tabIndex = index === tab ? 0 : -1;
    b.addEventListener('click', function () { tab = index; syncTabs(); renderPanel(); renderInputMax(); });
    tabsEl.appendChild(b);
  }
  function syncTabs(focus) {
    var kids = tabsEl.children;
    for (var k = 0; k < kids.length; k++) {
      var on = kids[k].id === 'sb-tab-' + tab;
      kids[k].setAttribute('aria-selected', on ? 'true' : 'false');
      kids[k].tabIndex = on ? 0 : -1;
      if (on && focus) kids[k].focus();
    }
    panelEl.setAttribute('aria-labelledby', 'sb-tab-' + tab);
    var segs = stripEl.children;
    for (var s = 0; s < segs.length; s++) {
      segs[s].classList.toggle('sb-strip-active', Number(segs[s].dataset.idx) === tab);
    }
  }
  tabsEl.addEventListener('keydown', function (ev) {
    var n = tabsEl.children.length;
    if (!n) return;
    var at = tab + 1, next;
    if (ev.key === 'ArrowRight') next = (at + 1) % n;
    else if (ev.key === 'ArrowLeft') next = (at - 1 + n) % n;
    else if (ev.key === 'Home') next = 0;
    else if (ev.key === 'End') next = n - 1;
    else return;
    ev.preventDefault();
    tab = next - 1;
    syncTabs(true); renderPanel(); renderInputMax();
  });

  function renderPanel() {
    panelEl.textContent = '';
    var f = feats[cur], cl = f[F_CL] || [];
    var im = (f[F_IM] || [])[seedIdx];
    var b = bounds(f);
    var box = el('div', 'sb-chart');
    // The one innerHTML in this file: svg() returns numbers and the class names spelled out
    // above, never payload text. Captions go through textContent; aria-label through setAttribute,
    // which does not parse HTML.
    box.innerHTML = svg(f, tab, im ? im[M_PATCH] : null, b);
    var node = box.querySelector('svg');
    if (node) {
      node.setAttribute('role', 'img');
      node.setAttribute('aria-label', chartLabel(f, tab, im, b));
    }
    panelEl.appendChild(box);

    var legend = el('div', 'sb-legend');
    function key(cls, text) {
      var span = el('span', 'sb-key');
      span.appendChild(el('span', 'sb-swatch ' + cls));
      span.appendChild(el('span', null, text));
      legend.appendChild(span);
    }
    if (tab >= 0) {
      if (cl[tab][C_MED]) key(paletteCls('sb-sw', cl[tab], tab), clabel(cl[tab][C_LAB]) + ' medoid');
      if (cl.length > 1) key('', 'other clusters');
      if (cl[tab][C_LO]) key(paletteCls('sb-sw', cl[tab], tab), 'shaded band: min-max envelope');
    } else {
      for (var i = 0; i < cl.length; i++) {
        if (cl[i][C_MED]) key(paletteCls('sb-sw', cl[i], i), clabel(cl[i][C_LAB]) + ' · ' + pct(cl[i][C_FRAC]));
      }
    }
    // Explained only when a dotted line is actually drawn, so the legend never names an absent mark.
    if (uncaptionedDrawn(cl, tab)) key('sb-dots', 'dotted: cluster not captioned');
    if (im) key('sb-dash', 'optimized input (seed ' + im[M_SEED] + ')');
    panelEl.appendChild(legend);

    // Everything drawn above also exists here as text, so a screen reader loses nothing and color
    // is never the only signal.
    var dl = el('dl', 'sb-facts');
    if (tab >= 0) {
      var c = cl[tab];
      fact(dl, 'cluster', clabel(c[C_LAB]) + ' · ' + pct(c[C_FRAC]) + ' of activating patches (' + c[C_N] + ')',
           clusterClass(c, tab));
      fact(dl, 'caption phrase', c[C_CAP] || '(this cluster was not captioned)');
      fact(dl, 'merged group', c[C_GRP] || '(not merged into a group)');
      fact(dl, 'spread', fx(c[C_SPR], 3) + ' (mean distance of members to the medoid)');
      if (c[C_MED]) {
        fact(dl, 'medoid range', fx(Math.min.apply(null, c[C_MED]), 2) + ' … ' + fx(Math.max.apply(null, c[C_MED]), 2));
      } else {
        fact(dl, 'medoid', 'not embedded in this report (dropped to keep the file small)');
      }
      panelEl.appendChild(dl);
      if (c[C_MED]) {
        var det = el('details');
        det.appendChild(el('summary', null, 'medoid values (the numbers the captioning LLM was shown)'));
        det.appendChild(el('p', 'sb-nums', c[C_MED].map(function (v) { return fx(v, 2); }).join(', ')));
        panelEl.appendChild(det);
      }
    } else {
      fact(dl, 'clusters drawn', cl.length + ' shape cluster(s), one line each, on one shared y-axis');
      for (var k = 0; k < cl.length; k++) {
        factShare(dl, clusterClass(cl[k], k),
             clabel(cl[k][C_LAB]) + ' · ' + pct(cl[k][C_FRAC]),
             (cl[k][C_CAP] || '(not captioned)') + ' — spread ' + fx(cl[k][C_SPR], 3),
             isDiverse(cl[k]) ? 'sb-tint-div' : 'sb-tint' + (k % 6),
             cl[k][C_FRAC]);
      }
      panelEl.appendChild(dl);
    }
    if (f[F_DROP] > 0) {
      panelEl.appendChild(el('p', 'note', f[F_DROP] + ' smaller cluster(s) are not shown (under ' +
        pct(D.caps.min_fraction) + ' of this latent\u2019s patches, or beyond its largest ' +
        D.caps.max_clusters + ').'));
    }
    syncTabs();
    writeHash();
  }

  function renderInputMax() {
    imEl.textContent = '';
    var f = feats[cur], runs = f[F_IM] || [];
    if (!runs.length) {
      if (D.has_input_max) imEl.appendChild(el('p', 'note', 'Input maximization did not cover this latent.'));
      return;
    }
    imEl.appendChild(el('h4', null, 'Input maximization'));
    if (runs.length > 1) {
      var seeds = el('div', 'sb-seeds');
      runs.forEach(function (run, i) {
        var b = el('button', null, 'seed ' + run[M_SEED]);
        b.type = 'button';
        b.setAttribute('aria-pressed', i === seedIdx ? 'true' : 'false');
        b.addEventListener('click', function () {
          seedIdx = i;
          if (f[F_CL] && f[F_CL].length) renderPanel();  // no clusters means no chart to redraw
          renderInputMax();
        });
        seeds.appendChild(b);
      });
      imEl.appendChild(seeds);
      imEl.appendChild(el('p', 'note', 'Seeds that disagree are signal: the optimization found more than one input this latent likes.'));
    }
    var run = runs[seedIdx];
    var dl = el('dl', 'sb-facts');
    fact(dl, 'seed / token', 'seed ' + run[M_SEED] + ', token ' + run[M_TOK]);
    fact(dl, 'best objective', fx(run[M_OBJ], 3));
    var near = closest(f, run[M_PATCH]);
    fact(dl, 'closest cluster', near
      ? 'closest to ' + clabel(f[F_CL][near.index][C_LAB]) + ' (r = ' + fx(near.r, 2) + ')'
      : 'no non-diverse cluster to compare against');
    imEl.appendChild(dl);
    imEl.appendChild(el('p', 'note', isLocal[f[F_SCOPE]]
      ? 'This latent is local (' + SCOPE[f[F_SCOPE]] + '): a patch optimized on its own should match one of its medoids, so a low r is evidence against the clustering story.'
      : 'This latent is global (' + (SCOPE[f[F_SCOPE]] || 'no scope measured') + '): it reads context beyond a single patch, so the optimized patch need not match any medoid and a low r means little.'));
    var det = el('details');
    det.appendChild(el('summary', null, 'optimized patch values'));
    det.appendChild(el('p', 'sb-nums', run[M_PATCH].map(function (v) { return fx(v, 2); }).join(', ')));
    imEl.appendChild(det);
  }

  try {
    fillSelect(geoSel, GEO, 'any geometricity');
    fillSelect(scopeSel, SCOPE, 'any scope');
    fillSelect(groupSel, GROUPS, 'all groups');
    fillFreqSelect(freqSel);
    // Inserted right after "any scope", before the first real hop option — only when some latent
    // actually has a local scope, matching how sb-imwrap/sb-freq hide filters that would
    // otherwise be no-ops.
    if ((D.local_scopes || []).length) scopeSel.add(new Option('local (any hop)', LOCAL_ANY), scopeSel.options[1]);
    if (!D.has_input_max) byId('sb-imwrap').hidden = true;
    // No frequency_class column means build-index never ran: everything reads as unclassified, so
    // a filter that could only ever be a no-op is hidden rather than shown doing nothing.
    if (!D.has_freq) freqSel.hidden = true;
    qIn.addEventListener('input', applyFilters);
    [geoSel, scopeSel, groupSel, sortSel, imCb, freqSel].forEach(function (node) {
      node.addEventListener('change', applyFilters);
    });
    applyFilters();
    if (!restoreFromHash()) renderDetail();
    root.classList.remove('needs-js');
  } catch (err) {
    fallback('The shape browser failed to start; the aggregate charts and per-class ID lists above cover the same run.');
  }
})();
