// LIVE RECORD: every best bet locked before kickoff (board.record, written by make_board.py)
(function () {
  // ---------- LIVE RECORD: every best bet locked before kickoff (board.record, written by make_board.py)
  const S = window.EX;
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const pct = d3.format('.0%'), pct1 = d3.format('.1%'), f1 = d3.format('.1f'), sg = d3.format('+.2f'), sg1 = d3.format('+.1f');
  const amer = (d) => (d == null ? '—' : d >= 2 ? `+${Math.round((d - 1) * 100)}` : `${Math.round(-100 / (d - 1))}`);
  const R = S.RC = { week: 'all' };
  const NAMES = ['rc-week', 'rc-facts', 'rc-chart', 'rc-table'];
  const redraw = () => NAMES.forEach((n) => dash.draw(n));
  const val = (id) => { const e = document.getElementById(id); return e ? e.value : 'all'; };
  ['rc-result', 'rc-units', 'rc-side', 'rc-pos', 'rc-rule', 'rc-prov'].forEach((id) => document.querySelectorAll(`#${id}`).forEach((s) => s.addEventListener('change', redraw)));
  document.querySelectorAll('#rc-search').forEach((s) => s.addEventListener('input', redraw));
  const wk = (r) => `${r.season}-${String(r.week).padStart(2, '0')}`;
  const all = () => { const b = S.B ? S.B.board : null; return b && Array.isArray(b.record) ? b.record : null; };
  function rows(ignoreWeek) {
    const A = all(); if (!A) return null;
    const q = (document.getElementById('rc-search') || { value: '' }).value.trim().toLowerCase();
    return A.filter((r) => {
      if (!ignoreWeek && R.week !== 'all' && wk(r) !== R.week) return false;
      const res = val('rc-result');
      if (res === 'settled' && !['won', 'lost', 'push'].includes(r.result)) return false;
      if (res === 'pending' && r.result) return false;
      if (['won', 'lost', 'void'].includes(res) && r.result !== res) return false;
      if (val('rc-units') !== 'all' && +r.units !== +val('rc-units')) return false;
      if (val('rc-side') !== 'all' && r.pick !== val('rc-side')) return false;
      if (val('rc-pos') !== 'all' && r.position !== val('rc-pos')) return false;
      const ru = val('rc-rule');
      if (ru === 'r1' && !r.rule1) return false; if (ru === 'r2' && !r.rule2) return false; if (ru === 'evonly' && !r.ev_only) return false;
      if (val('rc-prov') === 'official' && r.provisional) return false; if (val('rc-prov') === 'prov' && !r.provisional) return false;
      if (q && !(r.player || '').toLowerCase().includes(q)) return false;
      return true;
    });
  }
  const settledOf = (P) => P.filter((r) => ['won', 'lost', 'push'].includes(r.result));
  const noData = (box) => {
    const st = dash.data('myboard').status;
    box.replaceChildren();
    box.textContent = st === 'loading' ? 'Loading your saved board…'
      : S.B && S.B.board ? 'This board has no live record yet.'
      : 'The board could not load. The first scheduled run may not have finished yet.';
  };

  dash.draw('rc-week', (sel) => {
    const A = all();
    const weeks = A ? [...new Set(A.map(wk))].sort() : [];
    sel.replaceChildren(new Option('All weeks', 'all'), ...weeks.map((w) => new Option(`${w.slice(0, 4)} week ${+w.slice(5)}`, w)));
    if (R.week !== 'all' && !weeks.includes(R.week)) R.week = 'all';
    sel.value = R.week;
    sel.onchange = () => { R.week = sel.value; redraw(); };
  });

  dash.draw('rc-facts', (F) => {
    F.replaceChildren();
    const P = rows(false); if (!P) { noData(F); return; }
    const S_ = settledOf(P), w = S_.filter((r) => r.result === 'won').length, l = S_.filter((r) => r.result === 'lost').length, pu = S_.length - w - l;
    const staked = d3.sum(S_.filter((r) => r.result !== 'push'), (r) => r.units), profit = d3.sum(S_, (r) => r.profit || 0);
    const tile = (lab, v, sub) => { const c = el('div', 'card fact'); c.append(el('span', 'muted', lab), el('span', 'big', v)); if (sub) c.append(el('span', 'muted', sub)); F.append(c); };
    const pend = P.filter((r) => !r.result).length, vd = P.filter((r) => r.result === 'void').length;
    tile('Bets', String(P.length), `${S_.length} settled${pend ? ` · ${pend} not graded yet` : ''}${vd ? ` · ${vd} void` : ''}`);
    tile('Won-lost', S_.length ? `${w}-${l}${pu ? `-${pu}` : ''}` : '—', w + l ? `win rate ${pct1(w / (w + l))} · break-even ≈ ${pct1(d3.mean(S_.filter((r) => r.price), (r) => 1 / r.price) || 0)}` : '');
    tile('Profit', S_.length ? `${sg1(profit)} u` : '—', `on ${staked} units staked`);
    tile('Return (ROI)', staked ? d3.format('+.1%')(profit / staked) : '—', S_.length ? `promised EV ${d3.format('+.1%')(d3.sum(S_, (r) => (r.ev || 0) * r.units) / d3.sum(S_, (r) => r.units))}` : '');
  });

  dash.draw('rc-chart', (box) => {
    box.replaceChildren();
    const P = rows(true); if (!P) { noData(box); return; }
    const S_ = settledOf(P);
    if (!S_.length) { box.textContent = 'No settled bets match these filters yet.'; return; }
    const by = d3.rollups(S_, (v) => ({ u: d3.sum(v, (r) => r.profit || 0), n: v.length, st: d3.sum(v.filter((r) => r.result !== 'push'), (r) => r.units) }), wk).sort((a, b) => (a[0] < b[0] ? -1 : 1));
    let c = 0; const data = by.map(([k, v]) => ({ k, ...v, cum: (c += v.u) }));
    const { svg, w, h } = S.svg(box, 260); const m = { t: 12, r: 12, b: 34, l: 44 };
    svg.attr('aria-label', 'Live profit by week in units, with the running total');
    const x = d3.scaleBand(data.map((d) => d.k), [m.l, w - m.r]).padding(0.25);
    const y = d3.scaleLinear([Math.min(0, d3.min(data, (d) => Math.min(d.u, d.cum))), Math.max(0, d3.max(data, (d) => Math.max(d.u, d.cum)))], [h - m.b, m.t]).nice();
    svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w - m.l - m.r)).tickFormat(''));
    const tip = S.tip(box);
    svg.append('g').selectAll('rect').data(data).join('rect').attr('x', (d) => x(d.k)).attr('width', x.bandwidth())
      .attr('y', (d) => y(Math.max(0, d.u))).attr('height', (d) => Math.abs(y(d.u) - y(0)))
      .style('fill', (d) => (d.u >= 0 ? dash.colors[0] : dash.colors[1])).style('opacity', 0.75)
      .style('stroke', (d) => (d.k === R.week ? 'var(--color-fg)' : 'none')).style('stroke-width', 2)
      .on('mousemove', (ev, d) => tip.show(ev, [`${d.k.slice(0, 4)} week ${+d.k.slice(5)}: ${d.n} settled bets`, `${sg(d.u)} u on ${d.st} u (${d.st ? d3.format('+.1%')(d.u / d.st) : '—'})`, `Running total ${sg(d.cum)} u`]))
      .on('mouseleave', () => tip.hide());
    svg.append('path').datum(data).attr('fill', 'none').style('stroke', 'var(--color-fg)').style('stroke-width', 2).attr('d', d3.line().x((d) => x(d.k) + x.bandwidth() / 2).y((d) => y(d.cum)));
    svg.append('g').selectAll('circle').data(data).join('circle').attr('cx', (d) => x(d.k) + x.bandwidth() / 2).attr('cy', (d) => y(d.cum)).attr('r', 3).style('fill', 'var(--color-fg)');
    svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis)');
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickFormat((k) => `Wk ${+k.slice(5)}`).tickSize(2));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));
  });

  dash.draw('rc-table', (T) => {
    T.replaceChildren();
    const P = rows(false); if (!P) { noData(T); return; }
    if (!P.length) { T.textContent = 'No bets match these filters.'; return; }
    const L = P.slice().sort((a, b) => (a.kickoff_et < b.kickoff_et ? 1 : a.kickoff_et > b.kickoff_et ? -1 : (a.player || '').localeCompare(b.player || '')));
    const cols = ['Week', 'Kickoff', 'Player', 'Bet', 'Odds @ book', 'Units', 'Model %', 'Market %', 'Blend %', 'EV', 'Rules', 'Actual', 'Result', 'Profit'];
    const right = new Set(['Units', 'Model %', 'Market %', 'Blend %', 'EV', 'Actual', 'Profit']);
    const wrap = el('div'); wrap.style.overflowX = 'auto';
    const tb = el('table', 'dash-table'), th = el('thead'), hr = el('tr');
    cols.forEach((c) => { const h = el('th', null, c); if (right.has(c)) h.style.textAlign = 'right'; hr.append(h); });
    th.append(hr); tb.append(th);
    const body = el('tbody');
    L.forEach((r) => {
      const tr = el('tr');
      const td = (c, rt) => { const d = el('td'); if (rt) d.style.textAlign = 'right'; if (c instanceof Node) d.append(c); else d.textContent = c; tr.append(d); return d; };
      const sideP = (p) => (p == null ? '—' : pct(r.pick === 'over' ? p : 1 - p));
      td(String(r.week), true); td((r.kickoff_et || '').slice(5, 16));
      const who = el('span', null, `${r.player || '?'} `); who.append(el('span', 'muted', `${r.position || ''} ${r.team || ''} · ${r.away} at ${r.home}`)); td(who);
      const bt = td(`${r.pick === 'over' ? 'Over' : 'Under'} ${f1(r.line)}${r.provisional ? ' (provisional)' : ''}`); bt.style.fontWeight = '600';
      if (r.provisional) bt.title = 'Priced without that game-day morning\u2019s odds.';
      td(`${amer(r.price)} ${r.book || ''}`); td(`${r.units}u`, true);
      td(sideP(r.model_over), true); td(sideP(r.mkt_over), true); td(sideP(r.blend_over), true);
      td(r.ev == null ? '—' : d3.format('+.1%')(r.ev), true);
      td([r.rule1 ? 'mean' : '', r.rule2 ? 'model%' : '', r.ev_only ? 'EV only' : ''].filter(Boolean).join(' + '));
      td(r.actual == null ? (r.result === 'void' ? 'DNP' : '') : String(r.actual), true);
      const res = td(r.result ? r.result[0].toUpperCase() + r.result.slice(1) : 'Not graded yet');
      res.style.color = r.result === 'won' ? dash.colors[0] : r.result === 'lost' ? dash.colors[1] : '';
      td(r.profit == null ? '' : sg(r.profit), true);
      body.append(tr);
    });
    tb.append(body); wrap.append(tb); T.append(wrap);
    T.append(el('p', 'note', `${L.length} bets, newest first. Odds are decimal prices converted to American; profit is in units (a 2-unit loser is −2).`));
  });
  S.recRedraw = redraw;
})();
