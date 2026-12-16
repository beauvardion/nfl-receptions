// GAME EXPLORER: past games, their simulations and where reality landed
dash.draw('season', (sel) => {
  const S = window.EX, rows = S.games();
  if (!rows) { sel.replaceChildren(); return; }
  S.current();
  const seasons = [...new Set(rows.map((r) => +r.season))].sort((a, b) => b - a);
  sel.replaceChildren(...seasons.map((s) => new Option(String(s), String(s))));
  sel.value = String(S.season);
  sel.onchange = () => { S.season = +sel.value; S.game = null; S.redrawAll(); };
});
dash.draw('game', (sel) => {
  const S = window.EX, rows = S.games();
  if (!rows) { sel.replaceChildren(); return; }
  const g = S.current();
  const list = rows.filter((r) => +r.season === +S.season).slice().reverse();
  sel.replaceChildren(...list.map((r) => new Option(`Week ${r.week}: ${r.away} at ${r.home}`, r.game_id)));
  sel.value = g ? g.game_id : '';
  sel.onchange = () => { S.game = sel.value; S.redrawAll(); };
});

dash.draw('result', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  el.append(`${g.away} ${g.away_score} – ${g.home_score} ${g.home}`);
});
dash.draw('pwin', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  el.append(`${g.home} ${d3.format('.0%')(+g.p_home_win)}`);
});
dash.draw('simavg', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const f = d3.format('.1f');
  el.append(`${g.away} ${f(+g.sim_away_pts)} – ${f(+g.sim_home_pts)} ${g.home}`);
});
dash.draw('market', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const sp = +g.market_spread_home;
  const fav = sp >= 0 ? g.home : g.away;
  el.append(`${fav} by ${d3.format('.1f')(Math.abs(sp))}, total ${d3.format('.1f')(+g.market_total)}`);
});

dash.draw('scores', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const H = S.asArr(g.sim_home), A = S.asArr(g.sim_away);
  const pts = H.map((h, i) => ({ h: +h, a: +A[i] }));
  const { svg, w, h } = S.svg(el, 300);
  const m = { t: 10, r: 14, b: 38, l: 44 };
  const mx = Math.max(10, d3.max(pts, (p) => Math.max(p.h, p.a)), +g.home_score, +g.away_score) + 3;
  const x = d3.scaleLinear([0, mx], [m.l, w - m.r]), y = d3.scaleLinear([0, mx], [h - m.b, m.t]);
  svg.attr('aria-label', `Scatter of 200 simulated final scores for ${g.away} at ${g.home}, with the actual score marked`);
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(w - m.l - m.r)).tickFormat(''));
  svg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(mx)).attr('y2', y(mx)).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(w / 70))));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6));
  svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text(`${g.away} points`);
  svg.append('text').attr('transform', `translate(12,${(m.t + h - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text(`${g.home} points`);
  const jit = (i, k) => (((i * 9301 + k * 49297) % 233280) / 233280 - 0.5) * 0.7;
  const tip = S.tip(el);
  svg.append('g').selectAll('circle').data(pts).join('circle')
    .attr('cx', (p, i) => x(p.a + jit(i, 1))).attr('cy', (p, i) => y(p.h + jit(i, 2))).attr('r', 3.2)
    .style('fill', (p) => (p.h > p.a ? dash.colors[0] : p.h < p.a ? dash.colors[1] : 'var(--cds-chart-muted)')).style('opacity', 0.55)
    .on('mousemove', (ev, p) => tip.show(ev, [`Simulated: ${g.away} ${p.a} – ${p.h} ${g.home}`]))
    .on('mouseleave', () => tip.hide());
  const ax = x(+g.away_score), ay = y(+g.home_score);
  svg.append('circle').attr('cx', ax).attr('cy', ay).attr('r', 8).style('fill', 'none').style('stroke', 'var(--color-fg)').style('stroke-width', 2.5);
  svg.append('circle').attr('cx', ax).attr('cy', ay).attr('r', 3).style('fill', 'var(--color-fg)')
    .on('mousemove', (ev) => tip.show(ev, [`Actual: ${g.away} ${g.away_score} – ${g.home_score} ${g.home}`])).on('mouseleave', () => tip.hide());
  const lg = document.createElement('div'); lg.className = 'legend';
  [[dash.colors[0], `${g.home} wins in simulation`], [dash.colors[1], `${g.away} wins in simulation`], ['var(--color-fg)', 'Actual result']].forEach(([c, t]) => {
    const s = document.createElement('span'); const sw = document.createElement('span'); sw.className = 'sw'; sw.style.background = c; s.append(sw, t); lg.append(s);
  });
  el.append(lg);
});

dash.draw('margin', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const H = S.asArr(g.sim_home), A = S.asArr(g.sim_away);
  const mg = H.map((h, i) => +h - +A[i]);
  const actual = +g.home_score - +g.away_score, mkt = +g.market_spread_home;
  const lo = Math.min(d3.min(mg), actual, mkt) - 2, hi = Math.max(d3.max(mg), actual, mkt) + 2;
  // one bar per exact margin: bins run k-0.5 .. k+0.5, so each holds one whole number
  const bins = d3.bin().domain([Math.floor(lo) - 0.5, Math.ceil(hi) + 0.5]).thresholds(d3.range(Math.floor(lo) - 0.5, Math.ceil(hi) + 1, 1))(mg);
  const { svg, w, h } = S.svg(el, 300);
  const m = { t: 22, r: 14, b: 38, l: 40 };
  svg.attr('aria-label', `Histogram of simulated home-minus-away margins for ${g.away} at ${g.home}`);
  const x = d3.scaleLinear([bins[0].x0, bins[bins.length - 1].x1], [m.l, w - m.r]);
  const y = d3.scaleLinear([0, d3.max(bins, (b) => b.length / mg.length)], [h - m.b, m.t]).nice();
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickSize(-(w - m.l - m.r)).tickFormat(''));
  const tip = S.tip(el);
  svg.append('g').selectAll('rect').data(bins).join('rect')
    .attr('x', (b) => x(b.x0) + 0.5).attr('width', (b) => Math.max(0.5, x(b.x1) - x(b.x0) - 1))
    .attr('y', (b) => y(b.length / mg.length)).attr('height', (b) => y(0) - y(b.length / mg.length))
    .style('fill', (b) => { const k = Math.round((b.x0 + b.x1) / 2); return k > 0 ? dash.colors[0] : k < 0 ? dash.colors[1] : 'var(--cds-chart-muted)'; }).style('opacity', 0.75)
    .on('mousemove', (ev, b) => { const k = Math.round((b.x0 + b.x1) / 2); tip.show(ev, [`${g.home} margin ${k > 0 ? '+' : ''}${k}`, `${d3.format('.1%')(b.length / mg.length)} of simulations`]); })
    .on('mouseleave', () => tip.hide());
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(w / 70))));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickFormat(d3.format('.0%')));
  svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text(`${g.home} margin (negative = ${g.away} won)`);
  const vline = (v, dash_, label, anchor) => {
    svg.append('line').attr('x1', x(v)).attr('x2', x(v)).attr('y1', m.t - 4).attr('y2', h - m.b).style('stroke', 'var(--color-fg)').style('stroke-width', 2).attr('stroke-dasharray', dash_);
    svg.append('text').attr('x', x(v) + (anchor === 'start' ? 4 : -4)).attr('y', m.t - 8).attr('text-anchor', anchor).style('fill', 'var(--color-fg)').text(label);
  };
  const actLeft = actual < mkt;
  vline(mkt, '5 4', `Market ${d3.format('+.1f')(mkt)}`, actLeft ? 'start' : 'end');
  vline(actual, null, `Actual ${d3.format('+d')(actual)}`, actLeft ? 'end' : 'start');
});

dash.draw('cover', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  if (g.p_home_cover === undefined || g.p_home_cover === null) { el.textContent = 'No spread for this game.'; return; }
  const sp = +g.market_spread_home, pct = d3.format('.0%');
  const hl = sp > 0 ? `-${d3.format('.1f')(sp)}` : `+${d3.format('.1f')(-sp)}`;
  const al = sp > 0 ? `+${d3.format('.1f')(sp)}` : `-${d3.format('.1f')(-sp)}`;
  const b = document.createElement('b'); b.textContent = 'Chance to cover (model, 500 simulations): ';
  el.append(b, `${g.home} ${hl} ${pct(+g.p_home_cover)} · ${g.away} ${al} ${pct(+g.p_away_cover)}`);
  if (+g.p_cover_push > 0) el.append(` · push ${pct(+g.p_cover_push)}`);
  const m = +g.home_score - +g.away_score;
  el.append(m > sp ? ` · ${g.home} covered` : m < sp ? ` · ${g.away} covered` : ' · push');
});

dash.draw('teamname', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const home = el.dataset.side === 'home';
  el.append(home ? `${g.home} (home) · QB ${g.home_qb}` : `${g.away} (away) · QB ${g.away_qb}`);
});

dash.draw('pmf', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games', 'team_games'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const team = el.dataset.side === 'home' ? g.home : g.away, metric = el.dataset.metric;
  const row = dash.data('team_games').data.find((r) => r.key === `${g.game_id}_${team}`);
  if (!row) { el.textContent = 'No forecast stored for this team-game.'; return; }
  const pmf = S.asArr(row[`${metric}_pmf`]).map(Number), start = +row[`${metric}_pmf_start`];
  const act = +row[metric], pct = +row[`${metric}_pct`];
  const pts = pmf.map((p, i) => ({ k: start + i, p }));
  const lo = Math.min(start, act) - 1, hi = Math.max(start + pmf.length, act + 1) + 1;
  const name = { plays: 'Plays', dropbacks: 'Dropbacks', targets: 'Targets' }[metric];
  const cap = document.createElement('div'); cap.className = 'note';
  const b = document.createElement('b'); b.textContent = name;
  cap.append(b, `: actual ${act}, forecast average ${d3.format('.1f')(+row[`${metric}_mean`])}, landed at the ${S.ordinal(pct)} percentile`);
  el.append(cap);
  const { svg, w, h } = S.svg(el, 150);
  const m = { t: 6, r: 8, b: 22, l: 8 };
  svg.attr('aria-label', `${team} ${name.toLowerCase()} forecast distribution with the actual value ${act} highlighted`);
  const x = d3.scaleBand(d3.range(lo, hi), [m.l, w - m.r]).padding(0.12);
  const y = d3.scaleLinear([0, d3.max(pts, (p) => p.p)], [h - m.b, m.t]);
  const tip = S.tip(el);
  svg.append('g').selectAll('rect').data(pts.filter((p) => p.k >= lo && p.k < hi)).join('rect')
    .attr('x', (p) => x(p.k)).attr('width', x.bandwidth()).attr('y', (p) => y(p.p)).attr('height', (p) => y(0) - y(p.p))
    .style('fill', (p) => (p.k === act ? 'var(--color-fg)' : dash.colors[0])).style('opacity', (p) => (p.k === act ? 1 : 0.6))
    .on('mousemove', (ev, p) => tip.show(ev, [`${p.k} ${name.toLowerCase()}`, `${d3.format('.1%')(p.p)} chance`]))
    .on('mouseleave', () => tip.hide());
  if (!pts.some((p) => p.k === act)) {
    svg.append('rect').attr('x', x(act)).attr('width', x.bandwidth()).attr('y', h - m.b - 3).attr('height', 3).style('fill', 'var(--color-fg)');
  }
  const ticks = x.domain().filter((k) => k % (hi - lo > 50 ? 10 : 5) === 0);
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(ticks).tickSize(3));
});

dash.draw('pmode', (sel) => {
  const S = window.EX; S.pmode = S.pmode || 'rec';
  sel.replaceChildren(new Option('Receptions', 'rec'), new Option('Targets', 'tgt'));
  sel.value = S.pmode;
  sel.onchange = () => { S.pmode = sel.value; dash.draw('players'); };
});

dash.draw('players', (el) => {
  const S = window.EX; S.pmode = S.pmode || 'rec';
  if (S.pmode === 'rec') return S.drawRec(el);
  el.replaceChildren();
  if (!S.status(el, ['games', 'players'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const team = el.dataset.side === 'home' ? g.home : g.away;
  const rows = dash.data('players').data.filter((r) => r.game_id === g.game_id && r.team === team)
    .sort((a, b) => +b.mean_if_plays - +a.mean_if_plays);
  if (!rows.length) { el.textContent = 'No player forecasts stored for this team-game.'; return; }
  for (const r of rows) {
    const card = document.createElement('div'); card.className = 'pcard';
    const nm = document.createElement('div'); nm.className = 'pname';
    nm.append(`${r.player} `);
    const pos = document.createElement('span'); pos.className = 'muted'; pos.textContent = r.position + (r.status ? ` · ${r.status}` : '');
    if (r.status) pos.classList.add('warn');
    nm.append(pos); card.append(nm);
    const meta = document.createElement('div'); meta.className = 'pmeta';
    meta.append('Forecast if he plays ');
    const b1 = document.createElement('b'); b1.textContent = d3.format('.1f')(+r.mean_if_plays); meta.append(b1);
    meta.append(` · chance he plays ${d3.format('.0%')(+r.p_plays)}`);
    meta.append(document.createElement('br'));
    if (r.played === true || r.played === 'true') {
      meta.append('Actual ');
      const b2 = document.createElement('b'); b2.textContent = r.actual; meta.append(b2);
      meta.append(` (${S.ordinal(+r.pct)} percentile)`);
    } else {
      meta.append('Did not play (bet void)');
    }
    card.append(meta);
    const holder = document.createElement('div'); holder.className = 'chart'; holder.style.minHeight = '110px';
    card.append(holder); el.append(card);
    const pmf = S.asArr(r.pmf).map(Number), start = +r.pmf_start;
    const act = (r.played === true || r.played === 'true') ? +r.actual : null;
    const pts = pmf.map((p, i) => ({ k: start + i, p }));
    const lo = Math.min(start, act ?? start), hi = Math.max(start + pmf.length, (act ?? 0) + 1);
    const { svg, w, h } = S.svg(holder, 100);
    const m = { t: 4, r: 4, b: 18, l: 4 };
    svg.attr('aria-label', `${r.player} targets forecast if he plays` + (act !== null ? `, actual ${act}` : ''));
    const x = d3.scaleBand(d3.range(lo, hi), [m.l, w - m.r]).padding(0.12);
    const y = d3.scaleLinear([0, d3.max(pts, (p) => p.p)], [h - m.b, m.t]);
    const tip = S.tip(holder);
    svg.append('g').selectAll('rect').data(pts).join('rect')
      .attr('x', (p) => x(p.k)).attr('width', x.bandwidth()).attr('y', (p) => y(p.p)).attr('height', (p) => y(0) - y(p.p))
      .style('fill', (p) => (p.k === act ? 'var(--color-fg)' : dash.colors[0])).style('opacity', (p) => (p.k === act ? 1 : 0.6))
      .on('mousemove', (ev, p) => tip.show(ev, [`${p.k} targets`, `${d3.format('.1%')(p.p)} chance`]))
      .on('mouseleave', () => tip.hide());
    if (act !== null && !pts.some((p) => p.k === act)) {
      svg.append('rect').attr('x', x(act)).attr('width', x.bandwidth()).attr('y', h - m.b - 3).attr('height', 3).style('fill', 'var(--color-fg)');
    }
    const step = hi - lo > 20 ? 5 : 2;
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`)
      .call(d3.axisBottom(x).tickValues(x.domain().filter((k) => k % step === 0)).tickSize(2));
  }
});

window.EX.drawRec = (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['games', 'players'])) return;
  const g = S.current(); if (!g) { el.textContent = '—'; return; }
  const team = el.dataset.side === 'home' ? g.home : g.away;
  const rows = dash.data('players').data.filter((r) => r.game_id === g.game_id && r.team === team && r.rec_pmf)
    .sort((a, b) => +b.rec_mean - +a.rec_mean);
  if (!rows.length) { el.textContent = 'No receptions forecasts stored for this team-game.'; return; }
  const pctf = d3.format('.0%');
  for (const r of rows) {
    const card = document.createElement('div'); card.className = 'pcard';
    const played = r.played === true || r.played === 'true';
    const nm = document.createElement('div'); nm.className = 'pname';
    nm.append(`${r.player} `);
    const pos = document.createElement('span'); pos.className = 'muted'; pos.textContent = r.position + (r.status ? ` · ${r.status}` : '');
    if (r.status) pos.classList.add('warn');
    nm.append(pos); card.append(nm);
    const meta = document.createElement('div'); meta.className = 'pmeta';
    meta.append('Receptions if he plays ');
    const b1 = document.createElement('b'); b1.textContent = d3.format('.1f')(+r.rec_mean); meta.append(b1);
    meta.append(` · catches ${pctf(+r.catch_prob)} of targets`);
    meta.append(document.createElement('br'));
    const hasLine = r.mkt_line !== null && r.mkt_line !== undefined && r.mkt_line !== '';
    if (hasLine) {
      meta.append('Line ');
      const b3 = document.createElement('b'); b3.textContent = r.mkt_line; meta.append(b3);
      meta.append(`: over ${pctf(+r.model_p_over)} model, ${pctf(+r.mkt_p_over)} market`);
      meta.append(document.createElement('br'));
    }
    if (played && r.rec_actual !== null && r.rec_actual !== undefined) {
      meta.append('Actual ');
      const b2 = document.createElement('b'); b2.textContent = r.rec_actual; meta.append(b2);
      meta.append(` (${S.ordinal(+r.rec_pct)} percentile)`);
      if (hasLine) meta.append(+r.rec_actual > +r.mkt_line ? ' · went over' : +r.rec_actual < +r.mkt_line ? ' · went under' : ' · push');
    } else {
      meta.append('Did not play (bet void)');
    }
    card.append(meta);
    const holder = document.createElement('div'); holder.className = 'chart'; holder.style.minHeight = '110px';
    card.append(holder); el.append(card);
    const pmf = S.asArr(r.rec_pmf).map(Number), start = +r.rec_pmf_start;
    const act = played && r.rec_actual !== null && r.rec_actual !== undefined ? +r.rec_actual : null;
    const pts = pmf.map((p, i) => ({ k: start + i, p }));
    const lo = Math.min(start, act ?? start), hi = Math.max(start + pmf.length, (act ?? 0) + 1, hasLine ? Math.ceil(+r.mkt_line) + 1 : 0);
    const { svg, w, h } = S.svg(holder, 100);
    const m = { t: 4, r: 4, b: 18, l: 4 };
    svg.attr('aria-label', `${r.player} receptions forecast if he plays` + (act !== null ? `, actual ${act}` : ''));
    const x = d3.scaleBand(d3.range(lo, hi), [m.l, w - m.r]).padding(0.12);
    const y = d3.scaleLinear([0, d3.max(pts, (p) => p.p)], [h - m.b, m.t]);
    const tip = S.tip(holder);
    svg.append('g').selectAll('rect').data(pts).join('rect')
      .attr('x', (p) => x(p.k)).attr('width', x.bandwidth()).attr('y', (p) => y(p.p)).attr('height', (p) => y(0) - y(p.p))
      .style('fill', (p) => (p.k === act ? 'var(--color-fg)' : dash.colors[1])).style('opacity', (p) => (p.k === act ? 1 : 0.6))
      .on('mousemove', (ev, p) => tip.show(ev, [`${p.k} receptions`, `${d3.format('.1%')(p.p)} chance`]))
      .on('mouseleave', () => tip.hide());
    if (act !== null && !pts.some((p) => p.k === act)) {
      svg.append('rect').attr('x', x(act)).attr('width', x.bandwidth()).attr('y', h - m.b - 3).attr('height', 3).style('fill', 'var(--color-fg)');
    }
    if (hasLine) {
      const L = +r.mkt_line, kf = Math.floor(L);
      const xl = Number.isInteger(L) ? x(L) + x.bandwidth() / 2 : x(kf) + x.step() - (x.step() - x.bandwidth()) / 2;
      if (Number.isFinite(xl)) svg.append('line').attr('x1', xl).attr('x2', xl).attr('y1', m.t).attr('y2', h - m.b)
        .style('stroke', 'var(--color-fg)').style('stroke-width', 1.5).attr('stroke-dasharray', '3 3');
    }
    const step = hi - lo > 20 ? 5 : 2;
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`)
      .call(d3.axisBottom(x).tickValues(x.domain().filter((k) => k % step === 0)).tickSize(2));
  }
};

dash.draw('pit', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['calibration'])) return;
  const rows = dash.data('calibration').data.filter((r) => r.kind === 'pit' && r.measure === el.dataset.measure);
  if (!rows.length) { el.textContent = '—'; return; }
  const cap = document.createElement('div'); cap.className = 'note';
  cap.append(`Inside the middle 80% of the forecast: ${d3.format('.1%')(+rows[0].cover80)} of ${d3.format(',')(+rows[0].n)} team-games (80% is perfect)`);
  el.append(cap);
  const { svg, w, h } = S.svg(el, 150);
  const m = { t: 8, r: 8, b: 30, l: 34 };
  svg.attr('aria-label', `Share of actual results in each tenth of the forecast, ${el.dataset.measure}`);
  const x = d3.scaleBand(rows.map((r) => r.decile), [m.l, w - m.r]).padding(0.15);
  const y = d3.scaleLinear([0, 0.15], [h - m.b, m.t]);
  const tip = S.tip(el);
  svg.append('g').selectAll('rect').data(rows).join('rect')
    .attr('x', (r) => x(r.decile)).attr('width', x.bandwidth()).attr('y', (r) => y(+r.share)).attr('height', (r) => y(0) - y(+r.share))
    .style('fill', dash.colors[0]).style('opacity', 0.75)
    .on('mousemove', (ev, r) => tip.show(ev, [`Forecast tenth ${r.decile}`, `${d3.format('.1%')(+r.share)} of actual results`]))
    .on('mouseleave', () => tip.hide());
  svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(0.1)).attr('y2', y(0.1)).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3').style('stroke-width', 1.5);
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).tickValues([0, 0.05, 0.1, 0.15]).tickFormat(d3.format('.0%')));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(['0-10%', '40-50%', '90-100%']).tickFormat((d) => ({ '0-10%': 'low end', '40-50%': 'middle', '90-100%': 'high end' }[d])));
});

dash.draw('winprob', (el) => {
  const S = window.EX; el.replaceChildren();
  if (!S.status(el, ['calibration'])) return;
  const rows = dash.data('calibration').data.filter((r) => r.kind === 'winprob');
  const { svg, w, h } = S.svg(el, 280);
  const m = { t: 10, r: 14, b: 40, l: 46 };
  svg.attr('aria-label', 'Predicted home win probability against actual home win rate, grouped in tenths');
  const x = d3.scaleLinear([0, 1], [m.l, w - m.r]), y = d3.scaleLinear([0, 1], [h - m.b, m.t]);
  const r = d3.scaleSqrt([0, d3.max(rows, (d) => +d.games)], [2, 14]);
  svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w - m.l - m.r)).tickFormat(''));
  svg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(1)).attr('y2', y(1)).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
  svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(5).tickFormat(d3.format('.0%')));
  svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.0%')));
  svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text('Model said (home win chance)');
  svg.append('text').attr('transform', `translate(12,${(m.t + h - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('Actually won');
  const tip = S.tip(el);
  svg.append('g').selectAll('circle').data(rows).join('circle')
    .attr('cx', (d) => x(+d.predicted)).attr('cy', (d) => y(+d.actual)).attr('r', (d) => r(+d.games))
    .style('fill', dash.colors[0]).style('opacity', 0.75)
    .on('mousemove', (ev, d) => tip.show(ev, [`Model said ${d.bin} (avg ${d3.format('.0%')(+d.predicted)})`, `Won ${d3.format('.0%')(+d.actual)} of ${d.games} games`]))
    .on('mouseleave', () => tip.hide());
});
