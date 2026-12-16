// RESULTS VS MARKET: every historical prop with a morning line, the model's pick and how it did
(function () {
  const S = window.EX;
  const R = S.R = S.R || { season: null, week: 'all', side: 'all', pos: 'all', minev: '0.03', price: 'best', prob: 'blend', qb: 'all', sort: 'ev', dir: 'desc' };
  S.props = () => { const g = dash.data('props'); return g.status === 'ok' ? g.data : null; };
  const amer = (d) => (d >= 2 ? `+${Math.round((d - 1) * 100)}` : `${Math.round(-100 / (d - 1))}`);
  S.amer = amer;
  // one pick per prop: the side with the higher model EV at the chosen price
  S.picks = (rows) => {
    const out = [];
    for (const r of rows) {
      const dO = +r[`${R.price}_over`], dU = +r[`${R.price}_under`];
      if (!(dO > 1) || !(dU > 1)) continue;
      const useB = R.prob === 'blend' && r.b_over !== null && r.b_over !== undefined && r.b_over !== '';
      const pP = useB ? 0 : +r.p_push;
      const pO = useB ? +r.b_over : +r.p_over, pU = useB ? 1 - +r.b_over : +r.p_under;
      const evO = pO * (dO - 1) - (1 - pO - pP), evU = pU * (dU - 1) - (1 - pU - pP);
      const side = evO >= evU ? 'over' : 'under';
      const dec = side === 'over' ? dO : dU, ev = Math.max(evO, evU);
      const pm = side === 'over' ? pO / Math.max(1 - pP, 1e-9) : pU / Math.max(1 - pP, 1e-9);
      const mk = side === 'over' ? +r.mkt_over : 1 - +r.mkt_over;
      const won = r.result === side, push = r.result === 'push';
      out.push({ r, side, dec, ev, pm, mk, edge: pm - mk, units: push ? 0 : (won ? dec - 1 : -1), outcome: push ? 'P' : (won ? 'W' : 'L'),
        book: side === 'over' ? r.best_over_book : r.best_under_book });
    }
    return out;
  };
  S.rFilter = (all, ignoreWeek) => S.picks(all.filter((r) => +r.season === +R.season && (ignoreWeek || R.week === 'all' || +r.week === +R.week)
      && (R.pos === 'all' || r.position === R.pos) && (R.qb === 'all' || !(r.qb_changed === true || r.qb_changed === 'true'))))
    .filter((p) => (R.side === 'all' || p.side === R.side) && (R.minev === 'all' || p.ev >= +R.minev));
  S.rRedraw = () => ['r-season', 'r-week', 'r-side', 'r-pos', 'r-minev', 'r-price', 'r-prob', 'r-qb', 'r-summary', 'r-weekly', 'r-evcheck', 'r-sort', 'r-dir', 'r-table'].forEach((n) => dash.draw(n));
  const simpleSelect = (name, opts, keyName) => dash.draw(name, (sel) => {
    sel.replaceChildren(...opts.map(([v, t]) => new Option(t, v)));
    sel.value = String(R[keyName]);
    sel.onchange = () => { R[keyName] = sel.value; S.rRedraw(); };
  });
  simpleSelect('r-side', [['all', 'Over and under'], ['over', 'Overs only'], ['under', 'Unders only']], 'side');
  simpleSelect('r-pos', [['all', 'All positions'], ['WR', 'WR'], ['TE', 'TE'], ['RB', 'RB']], 'pos');
  simpleSelect('r-minev', [['all', 'Any (every prop)'], ['0', '0% or more'], ['0.03', '3% or more'], ['0.05', '5% or more'], ['0.1', '10% or more'], ['0.2', '20% or more']], 'minev');
  simpleSelect('r-price', [['best', 'Best price'], ['med', 'Typical book']], 'price');
  simpleSelect('r-prob', [['blend', 'Blended with market'], ['model', 'Model alone']], 'prob');
  simpleSelect('r-qb', [['all', 'All games'], ['noqb', 'Leave out QB changes']], 'qb');
  simpleSelect('r-sort', [['ev', 'EV %'], ['diff', 'Sim minus line (receptions)'], ['pm', 'Model % for the pick'], ['edge', 'Model % minus market %'], ['week', 'Week']], 'sort');
  simpleSelect('r-dir', [['desc', 'Highest first'], ['asc', 'Lowest first']], 'dir');
})();

dash.draw('r-season', (sel) => {
  const S = window.EX, R = S.R, rows = S.props();
  if (!rows) { sel.replaceChildren(); return; }
  const seasons = [...new Set(rows.map((r) => +r.season))].sort((a, b) => b - a);
  if (!R.season) R.season = seasons[0];
  sel.replaceChildren(...seasons.map((s) => new Option(String(s), String(s))));
  sel.value = String(R.season);
  sel.onchange = () => { R.season = +sel.value; R.week = 'all'; S.rRedraw(); };
});
dash.draw('r-week', (sel) => {
  const S = window.EX, R = S.R, rows = S.props();
  if (!rows) { sel.replaceChildren(); return; }
  if (!R.season) R.season = d3.max(rows, (r) => +r.season);
  const weeks = [...new Set(rows.filter((r) => +r.season === +R.season).map((r) => +r.week))].sort((a, b) => a - b);
  sel.replaceChildren(new Option('All weeks', 'all'), ...weeks.map((w) => new Option(`Week ${w}`, String(w))));
  sel.value = String(R.week);
  sel.onchange = () => { R.week = sel.value; S.rRedraw(); };
});

dash.draw('r-summary', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['props'])) return;
  const all = S.props(); if (!S.R.season) S.R.season = d3.max(all, (r) => +r.season);
  const P = S.rFilter(all, false);
  const w = P.filter((p) => p.outcome === 'W').length, l = P.filter((p) => p.outcome === 'L').length, pu = P.length - w - l;
  const units = d3.sum(P, (p) => p.units), staked = w + l;
  const tile = (label, text, sub) => {
    const c = document.createElement('div'); c.className = 'card fact';
    const a = document.createElement('span'); a.className = 'muted'; a.textContent = label;
    const b = document.createElement('span'); b.className = 'big'; b.textContent = text;
    c.append(a, b);
    if (sub) { const s = document.createElement('span'); s.className = 'muted'; s.textContent = sub; c.append(s); }
    el.append(c);
  };
  tile('Picks', d3.format(',')(P.length), `${w} won · ${l} lost · ${pu} pushed`);
  tile('Win rate', staked ? d3.format('.1%')(w / staked) : '—', P.length ? `break-even at these prices ≈ ${d3.format('.1%')(d3.mean(P, (p) => 1 / p.dec))}` : '');
  tile('Profit', `${units >= 0 ? '+' : ''}${d3.format('.1f')(units)} u`, 'units, $1 per pick');
  tile('Return (ROI)', P.length ? d3.format('+.1%')(units / P.length) : '—', P.length ? `model promised ${d3.format('+.1%')(d3.mean(P, (p) => p.ev))}` : '');
});

dash.draw('r-weekly', (el) => {
  const S = window.EX, R = S.R; el.replaceChildren();
  if (!S.status(el, ['props'])) return;
  const all = S.props(); if (!R.season) R.season = d3.max(all, (r) => +r.season);
  const P = S.rFilter(all, true);
  if (!P.length) { el.textContent = 'No picks match these filters.'; return; }
  const wk = d3.rollups(P, (v) => ({ u: d3.sum(v, (p) => p.units), n: v.length }), (p) => +p.r.week).sort((a, b) => a[0] - b[0]);
  let c = 0; const data = wk.map(([k, v]) => ({ week: k, u: v.u, n: v.n, cum: (c += v.u) }));
  const { svg, w, h } = S.svg(el, 280);
  const m = { t: 12, r: 12, b: 34, l: 44 };
  svg.attr('aria-label', 'Profit by week in units, with the running season total');
  const x = d3.scaleBand(data.map((d) => d.week), [m.l, w - m.r]).padding(0.2);
  const lo = Math.min(0, d3.min(data, (d) => Math.min(d.u, d.cum))), hi = Math.max(0, d3.max(data, (d) => Math.max(d.u, d.cum)));
  const y = d3.scaleLinear([lo, hi], [h - m.b, m.t]).nice();
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w - m.l - m.r)).tickFormat(''));
  const tip = S.tip(el);
  svg.append('g').selectAll('rect').data(data).join('rect')
    .attr('x', (d) => x(d.week)).attr('width', x.bandwidth())
    .attr('y', (d) => y(Math.max(0, d.u))).attr('height', (d) => Math.abs(y(d.u) - y(0)))
    .style('fill', (d) => (d.u >= 0 ? dash.colors[0] : dash.colors[1])).style('opacity', 0.75)
    .style('stroke', (d) => (String(d.week) === String(R.week) ? 'var(--color-fg)' : 'none')).style('stroke-width', 2)
    .on('mousemove', (ev, d) => tip.show(ev, [`Week ${d.week}: ${d.n} picks`, `${d.u >= 0 ? '+' : ''}${d3.format('.1f')(d.u)} units (${d3.format('+.1%')(d.u / d.n)})`, `Season so far ${d3.format('+.1f')(d.cum)} units`]))
    .on('mouseleave', () => tip.hide());
  svg.append('path').datum(data).attr('fill', 'none').style('stroke', 'var(--color-fg)').style('stroke-width', 2)
    .attr('d', d3.line().x((d) => x(d.week) + x.bandwidth() / 2).y((d) => y(d.cum)));
  svg.append('g').selectAll('circle').data(data).join('circle').attr('cx', (d) => x(d.week) + x.bandwidth() / 2).attr('cy', (d) => y(d.cum)).attr('r', 2.5).style('fill', 'var(--color-fg)');
  svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis)');
  const every = Math.ceil(data.length / Math.max(4, Math.floor(w / 40)));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(data.map((d) => d.week).filter((_, i) => i % every === 0)).tickSize(2));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));
  svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text('Week');
});

dash.draw('r-evcheck', (el) => {
  const S = window.EX, R = S.R; el.replaceChildren();
  if (!S.status(el, ['props'])) return;
  const all = S.props(); if (!R.season) R.season = d3.max(all, (r) => +r.season);
  const P = S.rFilter(all, false);
  if (!P.length) { el.textContent = 'No picks match these filters.'; return; }
  const B = [[-1, 0, 'under 0%'], [0, 0.03, '0–3%'], [0.03, 0.05, '3–5%'], [0.05, 0.1, '5–10%'], [0.1, 0.2, '10–20%'], [0.2, 9, '20%+']];
  const data = B.map(([lo, hi, lab]) => { const v = P.filter((p) => p.ev >= lo && p.ev < hi); return { lab, n: v.length, prom: v.length ? d3.mean(v, (p) => p.ev) : 0, act: v.length ? d3.sum(v, (p) => p.units) / v.length : 0 }; }).filter((d) => d.n > 0);
  const { svg, w, h } = S.svg(el, 280);
  const m = { t: 12, r: 12, b: 34, l: 48 };
  svg.attr('aria-label', 'Promised EV versus actual return, by EV group');
  const x0 = d3.scaleBand(data.map((d) => d.lab), [m.l, w - m.r]).padding(0.2);
  const x1 = d3.scaleBand(['prom', 'act'], [0, x0.bandwidth()]).padding(0.08);
  const lo = Math.min(0, d3.min(data, (d) => Math.min(d.prom, d.act))), hi = Math.max(0.02, d3.max(data, (d) => Math.max(d.prom, d.act)));
  const y = d3.scaleLinear([lo, hi], [h - m.b, m.t]).nice();
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w - m.l - m.r)).tickFormat(''));
  const tip = S.tip(el);
  const g = svg.append('g').selectAll('g').data(data).join('g').attr('transform', (d) => `translate(${x0(d.lab)},0)`);
  g.selectAll('rect').data((d) => [{ k: 'prom', v: d.prom, d }, { k: 'act', v: d.act, d }]).join('rect')
    .attr('x', (e) => x1(e.k)).attr('width', x1.bandwidth()).attr('y', (e) => y(Math.max(0, e.v))).attr('height', (e) => Math.abs(y(e.v) - y(0)))
    .style('fill', (e) => (e.k === 'prom' ? 'var(--cds-chart-muted)' : dash.colors[0])).style('opacity', 0.85)
    .on('mousemove', (ev, e) => tip.show(ev, [`EV ${e.d.lab}: ${e.d.n} picks`, `Promised ${d3.format('+.1%')(e.d.prom)}`, `Actual ${d3.format('+.1%')(e.d.act)}`]))
    .on('mouseleave', () => tip.hide());
  svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis)');
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x0).tickSize(2));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')));
  const lg = document.createElement('div'); lg.className = 'legend';
  [['var(--cds-chart-muted)', 'Promised (model EV)'], [dash.colors[0], 'Actual return']].forEach(([c, t]) => {
    const s = document.createElement('span'); const sw = document.createElement('span'); sw.className = 'sw'; sw.style.background = c; s.append(sw, t); lg.append(s);
  });
  el.append(lg);
});

dash.draw('r-table', (el) => {
  const S = window.EX, R = S.R; el.replaceChildren();
  if (!S.status(el, ['props'])) return;
  const all = S.props(); if (!R.season) R.season = d3.max(all, (r) => +r.season);
  const P = S.rFilter(all, false);
  if (!P.length) { el.textContent = 'No picks match these filters.'; return; }
  const key = { ev: (p) => p.ev, diff: (p) => +p.r.diff, pm: (p) => p.pm, edge: (p) => p.edge, week: (p) => +p.r.week }[R.sort];
  P.sort((a, b) => (R.dir === 'desc' ? key(b) - key(a) : key(a) - key(b)));
  const LIMIT = 300, shown = P.slice(0, LIMIT);
  const note = document.createElement('p'); note.className = 'note';
  note.textContent = P.length > LIMIT ? `Showing the first ${LIMIT} of ${P.length.toLocaleString()} picks in this order. Totals above count all of them.` : `${P.length} picks.`;
  el.append(note);
  const wrap = document.createElement('div'); wrap.style.overflowX = 'auto';
  const t = document.createElement('table'); t.className = 'dash-table';
  const cols = [['Wk', null], ['Player', null], ['Line', null], ['Sim', null], ['Sim − line', 'diff'], ['Pick', null], ['Model %', 'pm'], ['Market %', null], ['Edge', 'edge'], ['Odds', null], ['EV', 'ev'], ['Actual', null], ['Result', null], ['Units', null]];
  const thead = document.createElement('thead'); const hr = document.createElement('tr');
  for (const [lab, sk] of cols) {
    const th = document.createElement('th'); th.textContent = lab + (sk && R.sort === sk ? (R.dir === 'desc' ? ' ▼' : ' ▲') : '');
    if (sk) { th.style.cursor = 'pointer'; th.title = 'Sort by this column'; th.onclick = () => { if (R.sort === sk) R.dir = R.dir === 'desc' ? 'asc' : 'desc'; else { R.sort = sk; R.dir = 'desc'; } dash.draw('r-sort'); dash.draw('r-dir'); dash.draw('r-table'); }; }
    if (lab !== 'Player' && lab !== 'Pick' && lab !== 'Result') th.style.textAlign = 'right';
    hr.append(th);
  }
  thead.append(hr); t.append(thead);
  const tb = document.createElement('tbody');
  const pct = d3.format('.1%'), f1 = d3.format('.1f'), sg = d3.format('+.1f');
  for (const p of shown) {
    const r = p.r, tr = document.createElement('tr');
    const td = (content, right) => {
      const c = document.createElement('td'); if (right) c.style.textAlign = 'right';
      c.append(content); tr.append(c); return c;
    };
    td(String(r.week), true);
    const pl = document.createElement('span'); pl.textContent = `${r.player} `;
    const sm = document.createElement('span'); sm.className = 'muted'; sm.textContent = `${r.position} ${r.team} v ${r.opp}`; pl.append(sm);
    td(pl, false);
    td(f1(+r.line), true);
    td(f1(+r.sim_mean), true);
    td(sg(+r.diff), true);
    td(p.side === 'over' ? 'Over' : 'Under', false);
    td(pct(p.pm), true);
    td(pct(p.mk), true);
    td(`${p.edge >= 0 ? '+' : ''}${d3.format('.1f')(p.edge * 100)} pts`, true);
    const od = td(S.amer(p.dec), true);
    if (R.price === 'best' && p.book) od.title = `at ${p.book}`;
    td(d3.format('+.1%')(p.ev), true);
    td(String(r.actual), true);
    const res = td(p.outcome === 'W' ? 'Won' : p.outcome === 'L' ? 'Lost' : 'Push', false);
    res.style.color = p.outcome === 'W' ? dash.colors[0] : p.outcome === 'L' ? dash.colors[1] : '';
    td(p.units === 0 ? '0' : sg(p.units), true);
    tb.append(tr);
  }
  t.append(tb); wrap.append(t); el.append(wrap);
});
