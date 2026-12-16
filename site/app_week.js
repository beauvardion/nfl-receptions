// THIS WEEK and PICKS: the week board written by make_board.py (data/week_board.json)
(function () {
  const S = window.EX;
  const B = S.B = { game: null, pmode: 'rec' };
  const pct = d3.format('.0%'), pct1 = d3.format('.1%'), f1 = d3.format('.1f');
  const amer = (d) => (d == null ? '—' : d >= 2 ? `+${Math.round((d - 1) * 100)}` : `${Math.round(-100 / (d - 1))}`);
  const evf = (v) => (v == null ? '—' : d3.format('+.1%')(v));
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const gameLabel = (g) => `${(g.kickoff_et || '').slice(5, 16)}  ${g.away} at ${g.home}${g.status === 'final' ? ' (final)' : g.status === 'started' ? ' (started)' : ''}`;
  const WEEK = ['tw-status', 'tw-game', 'tw-facts', 'tw-scores', 'tw-cover', 'tw-margin', 'tw-team', 'tw-pmf', 'tw-plh', 'tw-pl'];
  const PICKS = ['pk-game', 'pk-team', 'pk-book', 'pk-facts', 'pk-table'];
  const redraw = (names) => names.forEach((n) => dash.draw(n));
  const curGame = () => (B.board ? B.board.games.find((g) => g.game_id === B.game) : null);
  const val = (id) => { const e = document.getElementById(id); return e ? e.value : 'all'; };

  // ---------- the board, rebuilt from the dataset rows (one per game, plus the live record)
  const byKick = (a, b) => (a.kickoff_et < b.kickoff_et ? -1 : a.kickoff_et > b.kickoff_et ? 1 : a.game_id < b.game_id ? -1 : 1);
  let memoRows = null, memoBoard = null;
  function currentBoard() {
    const d = dash.data('myboard');
    if (d.status !== 'ok' || !Array.isArray(d.data) || !d.data.length) return null;
    if (d.data !== memoRows) {
      memoRows = d.data;
      const games = d.data.filter((r) => r.game).map((r) => r.game).sort(byKick);
      const recRow = d.data.find((r) => r.id === 'record' && r.record);
      const metaRow = d.data.find((r) => r.game) || d.data[0];
      memoBoard = games.length ? { ...metaRow.board, kind: 'week_board', games, record: recRow ? recRow.record : null } : null;
    }
    const b = memoBoard;
    if (b && !b.games.some((g) => g.game_id === B.game)) B.game = (b.games.find((g) => g.status !== 'final') || b.games[0] || {}).game_id;
    return b;
  }
  Object.defineProperty(B, 'board', { get: currentBoard, configurable: true });
  document.querySelectorAll('#tw-pmode').forEach((s) => { s.value = B.pmode; s.addEventListener('change', () => { B.pmode = s.value; redraw(['tw-pl']); }); });
  ['pk-best', 'pk-units', 'pk-pos', 'pk-side', 'pk-rule', 'pk-ev', 'pk-status', 'pk-sort'].forEach((id) => document.querySelectorAll(`#${id}`).forEach((s) => s.addEventListener('change', () => redraw(['pk-facts', 'pk-table']))));
  document.querySelectorAll('#pk-search').forEach((s) => s.addEventListener('input', () => redraw(['pk-facts', 'pk-table'])));

  // ---------- chart helper
  function bars(holder, start, pmf, o) {
    holder.replaceChildren();
    const pts = pmf.map((p, i) => ({ k: start + i, p: +p }));
    const act = o.actual == null ? null : +o.actual;
    const lines = (o.lines || []).map(Number);
    const lo = Math.min(start, act ?? start, ...lines.map((l) => Math.floor(l)));
    const hi = Math.max(start + pmf.length, act == null ? 0 : act + 1, ...lines.map((l) => Math.ceil(l) + 1));
    const { svg, w, h } = S.svg(holder, o.h || 100);
    const m = { t: 6, r: 4, b: 18, l: 4 };
    svg.attr('aria-label', o.label || 'Forecast distribution');
    const x = d3.scaleBand(d3.range(lo, hi), [m.l, w - m.r]).padding(0.12);
    const y = d3.scaleLinear([0, d3.max(pts, (q) => q.p) || 1], [h - m.b, m.t]);
    const tip = S.tip(holder);
    svg.append('g').selectAll('rect').data(pts).join('rect')
      .attr('x', (q) => x(q.k)).attr('width', x.bandwidth()).attr('y', (q) => y(q.p)).attr('height', (q) => y(0) - y(q.p))
      .style('fill', (q) => (q.k === act ? 'var(--color-fg)' : o.color || dash.colors[0])).style('opacity', (q) => (q.k === act ? 1 : 0.6))
      .on('mousemove', (ev, q) => tip.show(ev, [`${q.k} ${o.unit || ''}`, `${pct1(q.p)} chance`])).on('mouseleave', () => tip.hide());
    if (act != null && !pts.some((q) => q.k === act)) svg.append('rect').attr('x', x(act)).attr('width', x.bandwidth()).attr('y', h - m.b - 3).attr('height', 3).style('fill', 'var(--color-fg)');
    lines.forEach((L) => {
      const kf = Math.floor(L), xl = Number.isInteger(L) ? x(L) + x.bandwidth() / 2 : x(kf) + x.step() - (x.step() - x.bandwidth()) / 2;
      if (Number.isFinite(xl)) svg.append('line').attr('x1', xl).attr('x2', xl).attr('y1', m.t).attr('y2', h - m.b).style('stroke', 'var(--color-fg)').style('stroke-width', 1.5).attr('stroke-dasharray', '3 3');
    });
    const span = hi - lo, step = span > 50 ? 10 : span > 20 ? 5 : 2;
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(x.domain().filter((k) => k % step === 0)).tickSize(2));
  }
  const empty = (e) => { e.replaceChildren(); e.textContent = '—'; };

  // ---------- THIS WEEK drawings
  dash.draw('tw-status', (p) => {
    const b = B.board, st = dash.data('myboard').status;
    if (!b) { p.textContent = st === 'loading' ? 'Loading this week’s board…' : st === 'error' ? 'The board could not load. The first scheduled run may not have finished yet.' : 'No board yet.'; return; }
    const P = allProps();
    p.textContent = `Board made ${b.made_at_et} ET for ${b.season} week ${b.week}: ${b.games.length} games, ${P.length} props with odds, ${P.filter((x) => x.units > 0).length} best bets.`;
    const u = document.getElementById('updated'); if (u) u.textContent = `Last run ${b.made_at_et} ET (${b.season} week ${b.week}). Updated automatically after every scheduled run.`;
  });
  dash.draw('tw-game', (sel) => {
    const b = B.board; sel.replaceChildren();
    if (!b) return;
    sel.replaceChildren(...b.games.map((g) => new Option(gameLabel(g), g.game_id)));
    sel.value = B.game;
    sel.onchange = () => { B.game = sel.value; redraw(WEEK.filter((n) => n !== 'tw-game' && n !== 'tw-status')); };
  });
  dash.draw('tw-facts', (F) => {
    F.replaceChildren();
    const g = curGame(); if (!g) return;
    const fact = (label, value, sub) => { const c = el('div', 'card fact'); c.append(el('span', 'muted', label), el('span', 'big', value)); if (sub) c.append(el('span', 'muted', sub)); F.append(c); };
    const sp = g.spread_home;
    fact(g.status === 'final' ? 'Final score' : 'Kickoff', g.status === 'final' ? `${g.away} ${g.away_score} – ${g.home_score} ${g.home}` : (g.kickoff_et || '').slice(5, 16), g.status === 'started' ? 'in progress or awaiting results' : '');
    if (g.p_home_win != null) fact("Model's win chance", `${g.home} ${pct(g.p_home_win)}`, `${g.away} ${pct(1 - g.p_home_win)}`);
    if (g.sim_home_pts != null) fact('Average simulated score', `${g.away} ${f1(g.sim_away_pts)} – ${f1(g.sim_home_pts)} ${g.home}`);
    if (sp != null) fact('Market', `${sp >= 0 ? g.home : g.away} by ${f1(Math.abs(sp))}`, g.total != null ? `total ${f1(g.total)}` : '');
    const o = g.mk || {};
    if (o.o_margin != null) fact("Model's own line", `${o.o_margin >= 0 ? g.home : g.away} by ${f1(Math.abs(o.o_margin))}`,
      `total ${f1(o.o_total)}${o.o_home_cover != null ? ` · ${g.home} covers ${pct(o.o_home_cover)}` : ''}${o.o_over != null ? ` · over ${pct(o.o_over)}` : ''} (vs the market's line)`);
  });
  dash.draw('tw-scores', (box) => {
    box.replaceChildren();
    const g = curGame(); if (!g) { empty(box); return; }
    if (!g.sim_home) { box.textContent = 'No simulation stored for this game.'; return; }
    const pts = g.sim_home.map((h, i) => ({ h: +h, a: +g.sim_away[i] }));
    const fin = g.status === 'final';
    const { svg, w, h } = S.svg(box, 300); const m = { t: 10, r: 14, b: 38, l: 44 };
    const mx = Math.max(10, d3.max(pts, (p) => Math.max(p.h, p.a)), fin ? Math.max(+g.home_score, +g.away_score) : 0) + 3;
    const x = d3.scaleLinear([0, mx], [m.l, w - m.r]), y = d3.scaleLinear([0, mx], [h - m.b, m.t]);
    svg.attr('aria-label', `Simulated final scores, ${g.away} at ${g.home}`);
    svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6).tickSize(-(w - m.l - m.r)).tickFormat(''));
    svg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(mx)).attr('y2', y(mx)).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(w / 70))));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(6));
    svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text(`${g.away} points`);
    svg.append('text').attr('transform', `translate(12,${(m.t + h - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text(`${g.home} points`);
    const jit = (i, k) => (((i * 9301 + k * 49297) % 233280) / 233280 - 0.5) * 0.7;
    const tip = S.tip(box);
    svg.append('g').selectAll('circle').data(pts).join('circle').attr('cx', (p, i) => x(p.a + jit(i, 1))).attr('cy', (p, i) => y(p.h + jit(i, 2))).attr('r', 3.2)
      .style('fill', (p) => (p.h > p.a ? dash.colors[0] : p.h < p.a ? dash.colors[1] : 'var(--cds-chart-muted)')).style('opacity', 0.55)
      .on('mousemove', (ev, p) => tip.show(ev, [`Simulated: ${g.away} ${p.a} – ${p.h} ${g.home}`])).on('mouseleave', () => tip.hide());
    if (fin) {
      svg.append('circle').attr('cx', x(+g.away_score)).attr('cy', y(+g.home_score)).attr('r', 8).style('fill', 'none').style('stroke', 'var(--color-fg)').style('stroke-width', 2.5);
      svg.append('circle').attr('cx', x(+g.away_score)).attr('cy', y(+g.home_score)).attr('r', 3).style('fill', 'var(--color-fg)');
    }
  });
  dash.draw('tw-cover', (cov) => {
    cov.replaceChildren();
    const g = curGame(); if (!g) { cov.textContent = '—'; return; }
    const sp = g.spread_home;
    if (sp == null || g.p_home_cover == null) { cov.textContent = 'No spread for this game.'; return; }
    const hl = sp > 0 ? `-${f1(sp)}` : `+${f1(-sp)}`, al = sp > 0 ? `+${f1(sp)}` : `-${f1(-sp)}`;
    cov.append(el('b', null, 'Chance to cover (model, 500 simulations): '), `${g.home} ${hl} ${pct(g.p_home_cover)} · ${g.away} ${al} ${pct(g.p_away_cover)}`);
    if (g.p_cover_push > 0) cov.append(` · push ${pct(g.p_cover_push)}`);
    if (g.status === 'final') { const mm = +g.home_score - +g.away_score; cov.append(mm > sp ? ` · ${g.home} covered` : mm < sp ? ` · ${g.away} covered` : ' · push'); }
  });
  dash.draw('tw-margin', (box) => {
    box.replaceChildren();
    const g = curGame(); if (!g || !g.sim_home) { empty(box); return; }
    const sp = g.spread_home;
    const mg = g.sim_home.map((h, i) => +h - +g.sim_away[i]);
    const act = g.status === 'final' ? +g.home_score - +g.away_score : null;
    const vals = [...mg, ...(sp != null ? [sp] : []), ...(act != null ? [act] : [])];
    const lo = Math.floor(d3.min(vals) - 2), hi = Math.ceil(d3.max(vals) + 2);
    const bins = d3.bin().domain([lo - 0.5, hi + 0.5]).thresholds(d3.range(lo - 0.5, hi + 1, 1))(mg);   // one bar per exact margin
    const { svg, w, h } = S.svg(box, 280); const m = { t: 22, r: 14, b: 38, l: 40 };
    svg.attr('aria-label', `Simulated margins, ${g.away} at ${g.home}`);
    const x = d3.scaleLinear([bins[0].x0, bins[bins.length - 1].x1], [m.l, w - m.r]);
    const y = d3.scaleLinear([0, d3.max(bins, (q) => q.length / mg.length)], [h - m.b, m.t]).nice();
    const tip = S.tip(box);
    svg.append('g').selectAll('rect').data(bins).join('rect').attr('x', (q) => x(q.x0) + 0.5).attr('width', (q) => Math.max(0.5, x(q.x1) - x(q.x0) - 1))
      .attr('y', (q) => y(q.length / mg.length)).attr('height', (q) => y(0) - y(q.length / mg.length))
      .style('fill', (q) => { const k = Math.round((q.x0 + q.x1) / 2); return k > 0 ? dash.colors[0] : k < 0 ? dash.colors[1] : 'var(--cds-chart-muted)'; }).style('opacity', 0.75)
      .on('mousemove', (ev, q) => { const k = Math.round((q.x0 + q.x1) / 2); tip.show(ev, [`${g.home} margin ${k > 0 ? '+' : ''}${k}`, `${d3.format('.1%')(q.length / mg.length)} of simulations`]); }).on('mouseleave', () => tip.hide());
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(w / 70))));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickFormat(d3.format('.0%')));
    svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text(`${g.home} margin (negative = ${g.away} ahead)`);
    const vline = (v, dsh, label, anchor) => {
      svg.append('line').attr('x1', x(v)).attr('x2', x(v)).attr('y1', m.t - 4).attr('y2', h - m.b).style('stroke', 'var(--color-fg)').style('stroke-width', 2).attr('stroke-dasharray', dsh);
      svg.append('text').attr('x', x(v) + (anchor === 'start' ? 4 : -4)).attr('y', m.t - 8).attr('text-anchor', anchor).style('fill', 'var(--color-fg)').text(label);
    };
    if (sp != null) vline(sp, '5 4', `Market ${d3.format('+.1f')(sp)}`, act != null && act < sp ? 'start' : 'end');
    if (act != null) vline(act, null, `Actual ${d3.format('+d')(act)}`, act < sp ? 'end' : 'start');
  });
  dash.draw('tw-team', (hd) => {
    const g = curGame(); if (!g) { hd.textContent = '—'; return; }
    const side = hd.dataset.side, t = g.teams[side] || {};
    hd.textContent = `${t.team || ''} (${side}) · QB ${t.qb || '?'}${t.qb_actual ? ` (projected; ${t.qb_actual} started)` : ''}`;
  });
  dash.draw('tw-pmf', (box) => {
    box.replaceChildren();
    const g = curGame(); if (!g) return;
    const t = g.teams[box.dataset.side] || {};
    [['plays', 'Plays'], ['dropbacks', 'Dropbacks'], ['targets', 'Targets']].forEach(([k, name]) => {
      const c = el('div', 'chart small');
      const cap = el('div', 'note'); cap.append(el('b', null, name), `: forecast average ${t[`${k}_mean`] != null ? f1(t[`${k}_mean`]) : '—'}${t[`${k}_actual`] != null ? `, actual ${t[`${k}_actual`]}` : ''}`);
      const holder = el('div'); c.append(cap, holder); box.append(c);
      if (t[`${k}_pmf`]) bars(holder, t[`${k}_start`], t[`${k}_pmf`], { actual: t[`${k}_actual`], h: 140, unit: name.toLowerCase(), label: `${t.team} ${name.toLowerCase()} forecast` });
    });
  });
  dash.draw('tw-plh', (hd) => { const g = curGame(); const side = hd.dataset.side; hd.textContent = g ? `${(g.teams[side] || {}).team || ''} (${side})` : '—'; });
  function pickBadge(pk) {
    if (!pk || !pk.units) return null;
    const s = el('div', 'pmeta');
    const b = el('b', null, `Best bet: ${pk.pick === 'over' ? 'Over' : 'Under'} ${f1(pk.line)}, ${pk.units}u at ${amer(pk.price)} ${pk.book || ''}${pk.ev_only ? ' (EV only)' : ''}${pk.provisional ? (pk.late_odds ? ' (provisional: priced at newer odds on request)' : ' (provisional: not game-day morning odds yet)') : ''}`);
    b.style.color = dash.colors[0]; s.append(b);
    if (pk.result) s.append(` · ${pk.result}${pk.profit != null ? ` (${d3.format('+.2f')(pk.profit)}u)` : ''}`);
    return s;
  }
  dash.draw('tw-pl', (box) => {
    box.replaceChildren();
    const g = curGame(); if (!g) return;
    const t = g.teams[box.dataset.side] || {};
    const rows = (t.players || []).slice().sort((a, b) => (B.pmode === 'rec' ? (b.rec_mean || 0) - (a.rec_mean || 0) : b.tgt_mean - a.tgt_mean));
    if (!rows.length) { box.textContent = 'No player forecasts on the board for this team.'; return; }
    rows.forEach((p) => {
      const card = el('div', 'pcard'), pk = p.prop;
      const nm = el('div', 'pname', `${p.player} `); const ps = el('span', 'muted', p.position + (p.status ? ` · ${p.status}` : '')); if (p.status) ps.classList.add('warn'); nm.append(ps); card.append(nm);
      const meta = el('div', 'pmeta');
      if (B.pmode === 'rec') meta.append('Receptions if he plays ', el('b', null, p.rec_mean != null ? f1(p.rec_mean) : '—'), ` · catches ${p.catch_prob != null ? pct(p.catch_prob) : '—'} · plays ${pct(p.p_plays)}`);
      else meta.append('Targets if he plays ', el('b', null, f1(p.tgt_mean)), ` · plays ${pct(p.p_plays)}`);
      if (pk) { meta.append(el('br')); meta.append(`Line ${f1(pk.line)}: over ${pct(pk.model_over)} model, ${pct(pk.mkt_over)} market, ${pct(pk.blend_over)} blended`); }
      if (p.rec_actual != null) { meta.append(el('br')); meta.append('Actual ', el('b', null, String(B.pmode === 'rec' ? p.rec_actual : p.tgt_actual)), B.pmode === 'rec' ? ' receptions' : ' targets'); }
      else if (p.did_not_play) { meta.append(el('br')); meta.append('Did not play (bet void)'); }
      card.append(meta);
      const badge = pickBadge(pk); if (badge) card.append(badge);
      const holder = el('div', 'chart'); holder.style.minHeight = '110px'; card.append(holder); box.append(card);
      if (B.pmode === 'rec' && p.rec_pmf) bars(holder, p.rec_start, p.rec_pmf, { actual: p.rec_actual, lines: pk ? [pk.line] : [], color: dash.colors[1], unit: 'receptions', label: `${p.player} receptions forecast` });
      else if (B.pmode !== 'rec') bars(holder, p.tgt_start, p.tgt_pmf, { actual: p.tgt_actual, unit: 'targets', label: `${p.player} targets forecast` });
    });
  });

  // ---------- PICKS drawings
  function allProps() {
    const b = B.board; if (!b) return [];
    const out = [];
    b.games.forEach((g) => ['away', 'home'].forEach((side) => {
      const t = g.teams[side] || {};
      (t.players || []).forEach((p) => {
        if (!p.prop) return;
        const k = p.prop;
        const lean = k.model_over >= k.mkt_over ? 'over' : 'under';
        const side_ = k.units ? k.pick : lean;
        out.push({ g, t, p, k, side: side_, price: side_ === 'over' ? k.best_over : k.best_under, book: side_ === 'over' ? k.best_over_book : k.best_under_book,
          ev: side_ === 'over' ? k.ev_over : k.ev_under, units: k.units || 0, edge: k.model_over - k.mkt_over, diff: (p.rec_mean ?? 0) - k.line });
      });
    }));
    return out;
  }
  const fillSel = (sel, opts, on) => { const v = sel.value; sel.replaceChildren(...opts.map(([a, b]) => new Option(b, a))); sel.value = opts.some(([a]) => a === v) ? v : opts[0][0]; sel.onchange = on; };
  const refreshPicks = () => redraw(['pk-facts', 'pk-table']);
  dash.draw('pk-game', (sel) => { const b = B.board; fillSel(sel, [['all', 'All games'], ...(b ? b.games.map((g) => [g.game_id, gameLabel(g)]) : [])], refreshPicks); });
  dash.draw('pk-team', (sel) => { const b = B.board; const teams = b ? [...new Set(b.games.flatMap((g) => [g.away, g.home]))].sort() : []; fillSel(sel, [['all', 'All teams'], ...teams.map((t) => [t, t])], refreshPicks); });
  dash.draw('pk-book', (sel) => { const books = [...new Set(allProps().map((x) => x.book).filter(Boolean))].sort(); fillSel(sel, [['all', 'Any book'], ...books.map((x) => [x, x])], refreshPicks); });
  function filtered() {
    const v = val, q = (document.getElementById('pk-search') || { value: '' }).value.trim().toLowerCase();
    const P = allProps().filter((x) => {
      if (v('pk-best') === 'yes' && !x.units) return false;
      if (v('pk-best') === 'no' && x.units) return false;
      if (v('pk-units') !== 'all' && x.units !== +v('pk-units')) return false;
      if (v('pk-game') !== 'all' && v('pk-game') && x.g.game_id !== v('pk-game')) return false;
      if (v('pk-team') !== 'all' && v('pk-team') && x.t.team !== v('pk-team')) return false;
      if (v('pk-pos') !== 'all' && x.p.position !== v('pk-pos')) return false;
      if (v('pk-side') !== 'all' && x.side !== v('pk-side')) return false;
      const r = v('pk-rule');
      if (r === 'r1' && !x.k.rule1) return false;
      if (r === 'r2' && !x.k.rule2) return false;
      if (r === 'both' && !(x.k.rule1 && x.k.rule2)) return false;
      if (r === 'none' && (x.k.rule1 || x.k.rule2)) return false;
      if (r === 'evonly' && !x.k.ev_only) return false;
      if (v('pk-ev') !== 'all' && !(x.ev != null && x.ev >= +v('pk-ev'))) return false;
      if (v('pk-status') !== 'all' && x.g.status !== v('pk-status')) return false;
      if (v('pk-book') !== 'all' && v('pk-book') && x.book !== v('pk-book')) return false;
      if (q && !x.p.player.toLowerCase().includes(q)) return false;
      return true;
    });
    const s = v('pk-sort');
    const key = { ev: (x) => x.ev ?? -9, units: (x) => x.units * 10 + (x.ev ?? 0), diff: (x) => Math.abs(x.diff), edge: (x) => Math.abs(x.edge), kick: (x) => -Date.parse((x.g.kickoff_et || '').replace(' ', 'T')) }[s];
    if (s === 'player' || !key) P.sort((a, b) => a.p.player.localeCompare(b.p.player)); else P.sort((a, b) => key(b) - key(a));
    return P;
  }
  dash.draw('pk-facts', (F) => {
    F.replaceChildren();
    if (!B.board) return;
    const P = filtered(), bets = P.filter((x) => x.units), settled = bets.filter((x) => x.k.result && x.k.result !== 'void');
    const tile = (lab, v, sub) => { const c = el('div', 'card fact'); c.append(el('span', 'muted', lab), el('span', 'big', v)); if (sub) c.append(el('span', 'muted', sub)); F.append(c); };
    tile('Props shown', String(P.length), `${P.filter((x) => x.side === 'under').length} unders · ${P.filter((x) => x.side === 'over').length} overs`);
    tile('Best bets', String(bets.length), `${d3.sum(bets, (x) => x.units)} units · ${bets.filter((x) => x.units === 2).length} at 2u`);
    if (settled.length) {
      const w = settled.filter((x) => x.k.result === 'won').length, l = settled.filter((x) => x.k.result === 'lost').length;
      const pr = d3.sum(settled, (x) => x.k.profit), u = d3.sum(settled, (x) => x.units);
      tile('Best bets settled', `${w}-${l}`, `${d3.format('+.1f')(pr)} units · ROI ${d3.format('+.1%')(pr / u)}`);
    }
  });
  dash.draw('pk-table', (T) => {
    T.replaceChildren();
    if (!B.board) { T.textContent = dash.data('myboard').status === 'loading' ? 'Loading…' : 'No board yet.'; return; }
    const P = filtered();
    if (!P.length) { T.textContent = 'No props match these filters.'; return; }
    const cols = ['Kickoff', 'Player', 'Line', 'Sim', 'Sim − line', 'Model %', 'Market %', 'Blend %', 'Pick', 'Odds @ book', 'EV', 'Best bet', 'Rules', 'Actual', 'Result'];
    const right = new Set(['Line', 'Sim', 'Sim − line', 'Model %', 'Market %', 'Blend %', 'EV', 'Actual']);
    if (P.length > 500) T.append(el('p', 'note', `Showing 500 of ${P.length}; narrow the filters.`));
    const wrap = el('div'); wrap.style.overflowX = 'auto';
    const tb = el('table', 'dash-table'), th = el('thead'), hr = el('tr');
    cols.forEach((c) => { const h = el('th', null, c); if (right.has(c)) h.style.textAlign = 'right'; hr.append(h); });
    th.append(hr); tb.append(th);
    const body = el('tbody');
    P.slice(0, 500).forEach((x) => {
      const tr = el('tr'); tr.style.cursor = 'pointer'; tr.title = 'Open this game on the This week tab';
      tr.onclick = () => { B.game = x.g.game_id; S.showView('week'); redraw(WEEK); };
      const td = (c, r) => { const d = el('td'); if (r) d.style.textAlign = 'right'; if (c instanceof Node) d.append(c); else d.textContent = c; tr.append(d); return d; };
      td(`${(x.g.kickoff_et || '').slice(5, 16)}${x.g.status === 'final' ? ' F' : x.g.status === 'started' ? ' *' : ''}`);
      const who = el('span', null, `${x.p.player} `); const mm = el('span', 'muted', `${x.p.position} ${x.t.team}${x.p.status ? ' · ' + x.p.status : ''}`); if (x.p.status) mm.classList.add('warn'); who.append(mm); td(who);
      td(f1(x.k.line), true); td(x.p.rec_mean != null ? f1(x.p.rec_mean) : '—', true); td(d3.format('+.1f')(x.diff), true);
      td(pct(x.k.model_over), true); td(pct(x.k.mkt_over), true); td(pct(x.k.blend_over), true);
      td(`${x.side === 'over' ? 'Over' : 'Under'} ${f1(x.k.line)}`); td(`${amer(x.price)} ${x.book || ''}`);
      td(evf(x.ev), true);
      const bb = td(x.units ? `${x.units}u${x.k.provisional ? ' (provisional)' : ''}` : ''); if (x.units) { bb.style.fontWeight = '600'; bb.style.color = dash.colors[0]; }
      if (x.k.provisional) bb.title = x.k.late_odds ? 'Priced at newer odds on request (--latest-odds), not the game-day morning odds the backtest measured.' : 'Priced before this game-day morning (10 AM ET): not the odds the backtest measured. The game-day morning run makes the official pick.';
      td([x.k.rule1 ? 'mean' : '', x.k.rule2 ? 'model%' : '', x.k.ev_only ? 'EV only' : ''].filter(Boolean).join(' + '));
      td(x.p.rec_actual != null ? String(x.p.rec_actual) : (x.p.did_not_play ? 'DNP' : ''), true);
      td(x.k.result ? `${x.k.result}${x.k.profit ? ` ${d3.format('+.2f')(x.k.profit)}u` : ''}` : (x.p.rec_actual != null ? (x.p.rec_actual > x.k.line ? 'went over' : 'went under') : ''));
      body.append(tr);
    });
    tb.append(body); wrap.append(tb); T.append(wrap);
    T.append(el('p', 'note', 'F = final, * = started. Click a row to open its game. EV uses the blended probability at the price shown.'));
  });

  S.weekRedraw = () => redraw(WEEK);
  S.picksRedraw = () => redraw(PICKS);
})();
