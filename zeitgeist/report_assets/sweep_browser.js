
(function () {
  'use strict';
  // SECURITY (rule 2 of 2 — see report_html.json_script for rule 1). Every label in this widget
  // reaches the DOM through textContent only; the single innerHTML assignment below is handed the
  // string svg() builds, which is nothing but numbers formatted here and class names spelled out
  // here. The share tint is set through a CSS custom property whose value is a number and a
  // percent sign, for the same reason.
  var root = document.getElementById('cs-root');
  var holder = document.getElementById('cs-data');
  if (!root || !holder) return;

  // `el`, `pct` and `compositionStrip` come from report_html.COMPOSITION_STRIP_JS, concatenated
  // into this page's one script tag ahead of this IIFE.

  var D;
  try {
    D = JSON.parse(holder.textContent);
  } catch (err) {
    // The widget is hidden until this point, so a silent return would leave a blank gap where a
    // section is meant to be.
    root.classList.remove('needs-js');
    root.textContent = '';
    root.appendChild(el('p', 'cs-note', 'The embedded cluster data could not be read.'));
    return;
  }
  root.classList.remove('needs-js');

  // Positional columns of a cluster row, as packed by _browser_payload — the row carries no keys,
  // so these indices are the only thing saying which array is which.
  var C_RANK=0, C_N=1, C_FRAC=2, C_MED=3, C_LO=4, C_HI=5, C_SAMP=6;
  var F_ID=0, F_SENS=1, F_POOL=2, F_COLS=3;
  var A_TITLE=0, A_NOTE=1, A_CONFIGS=2, A_LABELS=3;
  var RAMP = 6;
  var W=158, H=92, PADX=5, PADY=7;

  var featureSel = document.getElementById('cs-feature');
  var axisSel = document.getElementById('cs-axis');
  var sampleSel = document.getElementById('cs-samples');
  var chipsEl = document.getElementById('cs-chips');
  var noteEl = document.getElementById('cs-note');
  var gridEl = document.getElementById('cs-grid');
  function option(select, value, text) {
    var opt = document.createElement('option');
    opt.value = String(value);
    opt.textContent = text;
    select.appendChild(opt);
  }
  function fx(v, n) { return (typeof v === 'number' && isFinite(v)) ? v.toFixed(n) : '-'; }

  D.features.forEach(function (feature, index) {
    var sens = (typeof feature[F_SENS] === 'number') ? ' · agreement ' + fx(feature[F_SENS], 2) : '';
    option(featureSel, index, 'feature ' + feature[F_ID] + sens);
  });
  D.axes.forEach(function (axis, index) { option(axisSel, index, axis[A_TITLE]); });
  // `null` stands for "all"; every other entry is how many sampled members to overlay per cluster.
  var SAMPLE_OPTIONS = D.sample_options || [0, 4, 8, 16, 32, 64, null];
  SAMPLE_OPTIONS.forEach(function (limit, index) {
    option(sampleSel, index, limit === null ? 'all' : String(limit));
  });
  sampleSel.value = String(D.sample_default || 0);

  // --- which settings of the current knob are shown -----------------------------------------
  // Selection survives a change of feature (you are usually comparing the same few settings
  // across features) but resets when the knob changes, where it would mean nothing.
  var selected = [];
  var pendingMask = null;

  function buildChips() {
    var axis = D.axes[Number(axisSel.value) || 0];
    chipsEl.textContent = '';
    if (!axis) return;
    var count = axis[A_CONFIGS].length;
    selected = [];
    for (var i = 0; i < count; i++) {
      selected.push(pendingMask === null ? true : ((pendingMask >> i) & 1) === 1);
    }
    pendingMask = null;
    chipsEl.appendChild(el('span', 'cs-chips-label', 'show:'));
    axis[A_LABELS].forEach(function (label, index) {
      var chip = el('button', 'cs-chip', label);
      chip.type = 'button';
      chip.setAttribute('aria-pressed', selected[index] ? 'true' : 'false');
      chip.addEventListener('click', function () {
        selected[index] = !selected[index];
        chip.setAttribute('aria-pressed', selected[index] ? 'true' : 'false');
        update();
      });
      chipsEl.appendChild(chip);
    });
    [['all', true], ['none', false]].forEach(function (action) {
      var button = el('button', 'cs-chip cs-chip-act', action[0]);
      button.type = 'button';
      button.addEventListener('click', function () {
        for (var i = 0; i < selected.length; i++) selected[i] = action[1];
        var chips = chipsEl.querySelectorAll('.cs-chip:not(.cs-chip-act)');
        for (var j = 0; j < chips.length; j++) chips[j].setAttribute('aria-pressed', action[1] ? 'true' : 'false');
        update();
      });
      chipsEl.appendChild(button);
    });
  }

  // --- state in the URL, so a particular view can be linked ---------------------------------
  // Four fields: feature, knob, members, and the chip mask in base 36. Every index is bounds-checked
  // against the control it drives, so a link from a report with more features or settings than this
  // one opens on the defaults rather than on nothing.
  function readHash() {
    var match = /(?:^|[#&])cs=([^&]*)/.exec(window.location.hash || '');
    if (!match) return;
    var parts = match[1].split(',');
    var sets = [featureSel, axisSel, sampleSel];
    for (var i = 0; i < sets.length; i++) {
      var value = parseInt(parts[i], 10);
      if (!isNaN(value) && value >= 0 && value < sets[i].options.length) sets[i].value = String(value);
    }
    if (parts.length > 3 && parts[3] !== '') {
      var mask = parseInt(parts[3], 36);
      // An absent field means "all settings"; an explicit 0 means the reader deselected them all.
      if (!isNaN(mask) && mask >= 0) pendingMask = mask;
    }
  }
  function writeHash() {
    var mask = 0;
    for (var i = 0; i < selected.length; i++) if (selected[i]) mask |= (1 << i);
    setHashState('cs=' + [featureSel.value, axisSel.value, sampleSel.value, mask.toString(36)].join(','));
  }

  // `limit` is a `SAMPLE_OPTIONS` value: 0 draws none, null draws every member the cluster has,
  // any other number caps it. bounds() and svg() must slice identically or the axis leaves room
  // for curves that render() then does not draw.
  function samplesOf(cluster, limit) {
    var all = cluster[C_SAMP] || [];
    return limit === null ? all : all.slice(0, limit);
  }
  function bounds(columns, limit, pool) {
    var lo = null, hi = null;
    function upd(arr) {
      if (!arr) return;
      for (var i = 0; i < arr.length; i++) {
        var v = arr[i];
        if (v === null) continue;
        if (lo === null || v < lo) lo = v;
        if (hi === null || v > hi) hi = v;
      }
    }
    // One scale for the columns on screen: they are only comparable by eye if they share an axis,
    // and narrowing the grid should rescale to what is left rather than keep room for what is not.
    columns.forEach(function (column) {
      (column[2] || []).forEach(function (cluster) {
        upd(cluster[C_LO]); upd(cluster[C_HI]); upd(cluster[C_MED]);
        if (limit !== 0) samplesOf(cluster, limit).forEach(function (index) { upd(pool[index]); });
      });
    });
    if (lo === null) { lo = -1; hi = 1; }
    var pad = (hi - lo) * 0.08 || 1;
    return [lo - pad, hi + pad];
  }
  // xAt/yAt/points/band/setHashState come from report_html.SHAPE_CHART_JS, spliced in here.
  {{shape_chart_js}}
  function svg(cluster, b, limit, pool) {
    var out = '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img">';
    if (b[0] <= 0 && b[1] >= 0) {
      var y0 = yAt(0, b).toFixed(1);
      out += '<line class="cs-zero" x1="' + PADX + '" y1="' + y0 + '" x2="' + (W - PADX) + '" y2="' + y0 + '"/>';
    }
    if (cluster[C_LO] && cluster[C_HI]) out += '<polygon points="' + band(cluster[C_LO], cluster[C_HI], b) + '"/>';
    if (limit !== 0) {
      samplesOf(cluster, limit).forEach(function (index) {
        var curve = pool[index];
        if (curve) out += '<polyline class="cs-sample" points="' + points(curve, b) + '"/>';
      });
    }
    var shape = cluster[C_MED];
    if (shape) out += '<polyline class="cs-rep" points="' + points(shape, b) + '"/>';
    return out + '</svg>';
  }
  function rankLabel(rank) { return rank < 0 ? 'diverse (catch-all)' : 'cluster ' + (rank + 1); }

  // `drawn` is the total share every drawn cluster accounts for, ranked ones and diverse alike —
  // the strip's hatched tail means "not drawn at all", so diverse (always drawn) is not tail. The
  // scaffold itself (compositionStrip) is shared with features/shape_browser.py's buildStrip(), which draws
  // the same kind of strip for its own per-feature panel; only the per-segment colour ramp below
  // (and there, click-to-select and a share-tint gradient) is specific to this report.
  function strip(clusters, drawn) {
    var segments = clusters.map(function (cluster, index) {
      var rank = cluster[C_RANK];
      return {
        frac: cluster[C_FRAC],
        cls: rank < 0 ? 'cs-seg-div' : 'cs-seg-' + (index % RAMP),
        title: rankLabel(rank) + ' · ' + cluster[C_N] + ' patches · ' + pct(cluster[C_FRAC]),
        // Only a segment with room for it gets a numeral; a 3% sliver with a digit in it is noise.
        text: cluster[C_FRAC] >= 0.15 ? (rank < 0 ? 'd' : String(rank + 1)) : undefined,
      };
    });
    return compositionStrip(segments, drawn, 'composition of this feature under this setting', function (rest) {
      return pct(rest) + ' in clusters too small or too far down the ranking to draw';
    });
  }

  function card(cluster, b, limit, pool) {
    var wrap = el('div', 'cs-card' + (cluster[C_RANK] < 0 ? ' cs-card-div' : ''));
    var box = document.createElement('div');
    // The one innerHTML in this file: svg() returns numbers and the class names spelled out above.
    box.innerHTML = svg(cluster, b, limit, pool);
    var chart = box.firstChild;
    if (chart) {
      chart.setAttribute('aria-label', rankLabel(cluster[C_RANK]) + ', ' + cluster[C_N] +
        ' patches, medoid drawn over the 10/90 envelope');
    }
    wrap.appendChild(box);
    var head = el('p', 'cs-cap' + (cluster[C_RANK] < 0 ? '' : ' cs-cap-rank'));
    // The caption's own background is the share bar; only this number reaches the style.
    head.style.setProperty('--fill', (100 * cluster[C_FRAC]).toFixed(2) + '%');
    head.appendChild(el('b', null, rankLabel(cluster[C_RANK])));
    head.appendChild(document.createTextNode(' n=' + cluster[C_N] + ' · ' + pct(cluster[C_FRAC])));
    wrap.appendChild(head);
    return wrap;
  }

  function render() {
    gridEl.textContent = '';
    var feature = D.features[Number(featureSel.value) || 0];
    var axis = D.axes[Number(axisSel.value) || 0];
    var limit = SAMPLE_OPTIONS[Number(sampleSel.value) || 0];
    if (limit === undefined) limit = 0;
    // Overlaying more curves darkens the pile-up, so fade each one as the count grows — legible
    // at 8, still readable as a density rather than a smear at 'all'.
    var alpha = limit === 0 ? 0 : limit === null || limit > 32 ? 0.16 : limit > 8 ? 0.24 : 0.38;
    gridEl.style.setProperty('--cs-sample-alpha', alpha);
    if (!feature || !axis) return;
    var pool = feature[F_POOL] || [];
    var hidden = 0;
    for (var i = 0; i < selected.length; i++) if (!selected[i]) hidden++;
    noteEl.textContent = 'Feature ' + feature[F_ID] + ', one column per ' + axis[A_TITLE] + ' (' + axis[A_NOTE] +
      '); every other knob stays where it is. Rows are cluster ranks, so reading across a row follows ' +
      'the same rank from setting to setting.' +
      (hidden ? ' ' + hidden + ' setting(s) hidden.' : '');

    var byConfig = {};
    feature[F_COLS].forEach(function (column) { byConfig[column[0]] = column; });
    var shown = [];
    axis[A_CONFIGS].forEach(function (configIndex, position) {
      if (selected[position] === false) return;
      shown.push([byConfig[configIndex] || [configIndex, 0, []], position]);
    });
    if (!shown.length) {
      gridEl.appendChild(el('p', 'cs-empty', 'No settings selected — pick at least one above.'));
      return;
    }
    var b = bounds(shown.map(function (entry) { return entry[0]; }), limit, pool);

    shown.forEach(function (entry) {
      var column = entry[0], position = entry[1];
      // nTotal counts real clusters only — the diverse bucket is not a cluster, see _browser_payload.
      var configIndex = column[0], nTotal = column[1], clusters = column[2] || [];
      var col = el('div', 'cs-col');
      var head = el('div', 'cs-colhead');
      // The knob summary is a tooltip rather than a fourth line: the header is already the setting,
      // the full configuration name and the composition strip.
      head.title = D.configs[configIndex][1];
      head.appendChild(el('p', 'cs-setting', axis[A_LABELS][position]));
      head.appendChild(el('p', 'cs-colname', D.configs[configIndex][0]));

      // Diverse is unexplained leftover mass, not a ranked finding, so it is tracked separately
      // and never folded into "% of patches" — see the section prose above the grid.
      var covered = 0, diverse = 0, realShown = 0;
      clusters.forEach(function (cluster) {
        if (cluster[C_RANK] < 0) { diverse += cluster[C_FRAC]; }
        else { covered += cluster[C_FRAC]; realShown += 1; }
      });
      if (clusters.length) head.appendChild(strip(clusters, covered + diverse));
      col.appendChild(head);

      if (!clusters.length) {
        col.appendChild(el('p', 'cs-empty', nTotal
          ? 'No cluster here holds ' + (100 * D.min_fraction).toFixed(0) + '% of the patches.'
          : 'No partition: this metric was infeasible for this feature.'));
      } else {
        clusters.forEach(function (cluster) {
          col.appendChild(card(cluster, b, limit, pool));
        });
        col.appendChild(el('p', 'cs-foot', realShown + ' of ' + nTotal + ' clusters shown · ' +
          (100 * covered).toFixed(0) + '% of patches'));
        // Diverse's own share already sits on its card caption below (see card()); repeating it
        // here as a second, bolder line was redundant, not additive.
      }
      gridEl.appendChild(col);
    });
  }

  function update() { render(); writeHash(); }
  featureSel.addEventListener('change', update);
  axisSel.addEventListener('change', function () { buildChips(); update(); });
  sampleSel.addEventListener('change', update);
  readHash();
  buildChips();
  render();
})();
