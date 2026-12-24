// SPREADS & TOTALS: the model's history on game markets, and this week's games that match the filters
(function () {
  const S = window.EX;
  const M = S.M = { market: 'spread', side: 'model', min: '0.50', max: 'all', edge: 'all', ldiff: 'all', from: null, to: null, part: 'all', spread: 'all', total: 'all', div: 'all', game: 'all', view: 'own', wx: 'all', rest: 'all', qb: 'all', team: 'all', price: 'close', sort: 'date' };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const pct = d3.format('.1%'), pct0 = d3.format('.0%'), sg = d3.format('+.1f'), f1 = d3.format('.1f');
  const num = (v) => (v === null || v === undefined || v === '' ? null : +v);
  const yes = (v) => v === true || v === 'true';
  const FLAT = 1 + 100 / 110;
  const amer = (d) => (d == null ? '—' : d >= 2 ? `+${Math.round((d - 1) * 100)}` : `${Math.round(-100 / (d - 1))}`);
  // a home-perspective margin as "TEAM by X"; a probability gap as "+5.2%"
  const byTeam = (r, m) => (m == null || m === '' ? '—' : +m === 0 ? 'even' : `${+m > 0 ? r.home : r.away} by ${f1(Math.abs(+m))}`);
  const pctPts = (e) => (e === null ? '—' : `${e >= 0 ? '+' : ''}${d3.format('.1f')(e * 100)}%`);
  const gapPts = (g) => (g === null ? '—' : `${g >= 0 ? '+' : ''}${f1(g)}`);
  const rows = () => { const g = dash.data('markets'); return g.status === 'ok' ? g.data : null; };
  const SIDES = {
    spread: [['model', "The model's side"], ['fav', 'Favorite'], ['dog', 'Underdog'], ['home', 'Home'], ['away', 'Away'], ['hfav', 'Home favorite'], ['hdog', 'Home underdog'], ['afav', 'Away favorite'], ['adog', 'Away underdog']],
    total: [['model', "The model's side"], ['over', 'Over'], ['under', 'Under']],
    ml: [['model', "The model's side"], ['fav', 'Favorite'], ['dog', 'Underdog'], ['home', 'Home'], ['away', 'Away']],
  };

  // one row per game -> the bet on the chosen side (or null)
  function bet(r) {
    const sp = num(r.spread), T = num(r.total), hs = num(r.hs), as = num(r.as), mg = hs - as;
    let pH, kH, dH, dA, resH;           // home-ish side: home (spread, ml) or over (total)
    const own = M.view !== 'shape';       // own = Phase 9's own lines; shape = simulations scaled to the market's line
    if (M.market === 'spread') { pH = num(own ? r.o_home_cover : r.m_home_cover); kH = num(r.k_home_cover); dH = num(r.d_home); dA = num(r.d_away); resH = mg > sp ? 1 : mg < sp ? -1 : 0; }
    else if (M.market === 'total') { pH = num(own ? r.o_over : r.m_over); kH = num(r.k_over); dH = num(r.d_over); dA = num(r.d_under); resH = hs + as > T ? 1 : hs + as < T ? -1 : 0; }
    else { pH = num(own ? r.o_home_win : r.m_home_win); kH = num(r.k_home_win); dH = num(r.d_hml); dA = num(r.d_aml); resH = mg > 0 ? 1 : mg < 0 ? -1 : 0; }
    if (pH === null) return null;
    let fav = null;                       // which side is the favorite: 'H' or 'A'
    if (M.market === 'spread') fav = sp > 0 ? 'H' : sp < 0 ? 'A' : null;
    if (M.market === 'ml') fav = kH === null ? (sp > 0 ? 'H' : sp < 0 ? 'A' : null) : (kH > 0.5 ? 'H' : kH < 0.5 ? 'A' : null);
    let s = null;                         // 'H' or 'A' (over / under for totals)
    switch (M.side) {
      case 'model': s = pH > 0.5 ? 'H' : pH < 0.5 ? 'A' : null; break;
      case 'home': case 'over': s = 'H'; break;
      case 'away': case 'under': s = 'A'; break;
      case 'fav': s = fav; break;
      case 'dog': s = fav === 'H' ? 'A' : fav === 'A' ? 'H' : null; break;
      case 'hfav': s = fav === 'H' ? 'H' : null; break;
      case 'hdog': s = fav === 'A' ? 'H' : null; break;
      case 'afav': s = fav === 'A' ? 'A' : null; break;
      case 'adog': s = fav === 'H' ? 'A' : null; break;
      default: s = null;
    }
    if (!s) return null;
    const H = s === 'H';
    const pm = H ? pH : 1 - pH, pk = kH === null ? null : H ? kH : 1 - kH;
    const dClose = H ? dH : dA, dec = (M.price === 'flat' && M.market !== 'ml') || !dClose ? FLAT : dClose;
    const res = H ? resH : -resH;
    const units = res > 0 ? dec - 1 : res < 0 ? -1 : 0, flat = M.market === 'ml' ? units : res > 0 ? FLAT - 1 : res < 0 ? -1 : 0;
    const team = M.market === 'total' ? null : (H ? r.home : r.away);
    const label = M.market === 'spread' ? `${team} ${H ? (sp > 0 ? '-' : '+') + f1(Math.abs(sp)) : (sp > 0 ? '+' : '-') + f1(Math.abs(sp))}`.replace('+0.0', 'PK').replace('-0.0', 'PK')
      : M.market === 'total' ? `${H ? 'Over' : 'Under'} ${f1(T)}` : `${team} ML`;
    // line gap: the model's line minus the market's, in points, in the direction of the bet
    // (own lines view: Phase 9's own spread / total; market-shaped view: the simulations' averages)
    const aM = num(own ? r.o_margin : r.sim_margin), aT = num(own ? r.o_total : r.sim_total);
    const ld = M.market === 'total' ? (aT === null || T === null ? null : H ? aT - T : T - aT)
      : (aM === null || sp === null ? null : H ? aM - sp : sp - aM);
    return { r, s, pm, pk, edge: pk === null ? null : pm - pk, ld, dec, res, units, flat, team, label };
  }
  function keep(r, anySeason) {
    const s = +r.season, w = +r.week, sp = Math.abs(num(r.spread)), T = num(r.total), post = r.type !== 'REG';
    if (!anySeason && M.from && M.to) { const lo = Math.min(+M.from, +M.to), hi = Math.max(+M.from, +M.to); if (s < lo || s > hi) return false; }
    const P = M.part;
    if (P === 'reg' && post) return false; if (P === 'post' && !post) return false;
    if (P === 'w1' && (post || w > 4)) return false; if (P === 'w5' && (post || w < 5 || w > 9)) return false;
    if (P === 'w10' && (post || w < 10 || w > 14)) return false; if (P === 'w15' && (post || w < 15)) return false;
    const SP = M.spread;
    if (SP === 'k3' && sp !== 3) return false; if (SP === 'k7' && sp !== 7) return false;
    if (SP === 'half' && sp % 1 === 0) return false; if (SP === 'whole' && sp % 1 !== 0) return false;
    if (SP.includes('-')) { const [a, b] = SP.split('-').map(Number); if (sp < a || sp > b) return false; }
    if (M.total !== 'all') { const [a, b] = M.total.split('-').map(Number); if (T < a || T > b) return false; }
    const G = M.game;
    if (M.div === 'div' && !yes(r.div)) return false; if (M.div === 'nodiv' && yes(r.div)) return false;
    if (G === 'prime' && !yes(r.prime)) return false; if (G === 'noprime' && yes(r.prime)) return false;
    if (G === 'neutral' && !yes(r.neutral)) return false;
    const wind = yes(r.indoor) ? 0 : num(r.wind) ?? 0, temp = num(r.temp);
    if (M.wx === 'indoor' && !yes(r.indoor)) return false; if (M.wx === 'outdoor' && yes(r.indoor)) return false;
    if (M.wx === 'wind10' && wind < 10) return false; if (M.wx === 'wind15' && wind < 15) return false;
    if (M.wx === 'cold' && (yes(r.indoor) || temp === null || temp >= 35)) return false;
    const rh = num(r.rest_h), ra = num(r.rest_a);
    if (M.rest === 'hmore' && !(rh > ra)) return false; if (M.rest === 'amore' && !(ra > rh)) return false; if (M.rest === 'same' && rh !== ra) return false;
    if (M.qb === 'ok' && yes(r.qb_wrong)) return false; if (M.qb === 'wrong' && !yes(r.qb_wrong)) return false;
    return true;
  }
  function bets() {
    const R = rows(); if (!R) return [];
    return R.filter(keep).map(bet).filter((b) => b
      && (M.min === 'all' || b.pm >= +M.min - 1e-9) && (M.max === 'all' || b.pm <= +M.max + 1e-9)
      && (M.edge === 'all' || (b.edge !== null && b.edge >= +M.edge - 1e-9))
      && (M.ldiff === 'all' || (b.ld !== null && b.ld >= +M.ldiff - 1e-9))
      && (M.team === 'all' || b.team === M.team));
  }
  const rec = (B) => { const w = B.filter((b) => b.res > 0).length, l = B.filter((b) => b.res < 0).length; return { w, l, p: B.length - w - l, u: d3.sum(B, (b) => b.units), f: d3.sum(B, (b) => b.flat) }; };

  // fixed controls: listen only
  const OUT = ['mk-side', 'mk-min', 'mk-max', 'mk-from', 'mk-to', 'mk-team', 'mk-facts', 'mk-week', 'mk-cal', 'mk-cum', 'mk-season', 'mk-table'];
  const redraw = () => OUT.forEach((n) => dash.draw(n));
  ['view', 'market', 'edge', 'ldiff', 'part', 'spread', 'total', 'div', 'game', 'wx', 'rest', 'qb', 'price', 'sort'].forEach((k) => document.querySelectorAll(`#mk-${k}`).forEach((s) => {
    s.value = M[k];
    s.addEventListener('change', () => { M[k] = s.value; if (k === 'market') syncDisabled(); redraw(); });
  }));
  function syncDisabled() {
    document.querySelectorAll('#mk-team').forEach((s) => { s.disabled = M.market === 'total'; });
    document.querySelectorAll('#mk-price').forEach((s) => { s.disabled = M.market === 'ml'; });
  }
  syncDisabled();
  // controls whose choices depend on data or on the market: drawings
  const fill = (s, opts, key) => { s.replaceChildren(...opts.map(([v, t]) => new Option(t, v))); if (!opts.some(([v]) => v === String(M[key]))) M[key] = opts[0][0]; s.value = String(M[key]); s.onchange = () => { M[key] = s.value; redraw(); }; };
  const PCTS = [['all', 'Any'], ...d3.range(50, 71).map((v) => [(v / 100).toFixed(2), `${v}%`]), ['0.75', '75%'], ['0.80', '80%']];
  dash.draw('mk-side', (s) => fill(s, SIDES[M.market], 'side'));
  dash.draw('mk-min', (s) => fill(s, PCTS, 'min'));
  dash.draw('mk-max', (s) => fill(s, PCTS, 'max'));
  const seasons = () => { const R = rows(); return R ? [...new Set(R.map((r) => +r.season))].sort((a, b) => a - b) : []; };
  dash.draw('mk-from', (s) => { const ss = seasons(); if (!ss.length) { s.replaceChildren(); return; } if (!M.from) M.from = String(ss[0]); fill(s, ss.map((x) => [String(x), String(x)]), 'from'); });
  dash.draw('mk-to', (s) => { const ss = seasons(); if (!ss.length) { s.replaceChildren(); return; } if (!M.to) M.to = String(ss[ss.length - 1]); fill(s, ss.map((x) => [String(x), String(x)]), 'to'); });
  dash.draw('mk-team', (s) => { const R = rows(); const teams = R ? [...new Set(R.flatMap((r) => [r.home, r.away]))].sort() : []; fill(s, [['all', 'Any team'], ...teams.map((t) => [t, t])], 'team'); });

  // the filtered bets, worked out once per state
  let memo = { key: null, B: null };
  function current() {
    const R = rows(); if (!R) return null;
    const key = JSON.stringify(M) + R.length;
    if (memo.key !== key) memo = { key, B: bets().sort((a, b) => (a.r.date < b.r.date ? -1 : a.r.date > b.r.date ? 1 : 0)) };
    return memo.B;
  }
  const notReady = (box) => { const st = dash.data('markets').status; box.replaceChildren(); box.textContent = st === 'loading' ? 'Loading…' : st === 'ok' ? '—' : 'The games data could not load.'; };

  dash.draw('mk-facts', (F) => {
    const B = current(); F.replaceChildren();
    if (!B) { notReady(F); return; }
    const t = rec(B), n = t.w + t.l;
    const tile = (lab, val, sub) => { const c = el('div', 'card fact'); c.append(el('span', 'muted', lab), el('span', 'big', val)); if (sub) c.append(el('span', 'muted', sub)); F.append(c); };
    const be = B.length ? d3.mean(B, (b) => 1 / b.dec) : null;
    tile('Bets', d3.format(',')(B.length), `${t.w}-${t.l}${t.p ? `-${t.p}` : ''} (won-lost${t.p ? '-push' : ''})`);
    tile('Win rate', n ? pct(t.w / n) : '—', be ? `break-even ${pct(be)} · model said ${pct(d3.mean(B, (b) => b.pm))}` : '');
    tile('Profit', B.length ? `${sg(t.u)} u` : '—', M.price === 'close' && M.market !== 'ml' ? `at flat −110: ${sg(t.f)} u` : '1 unit per bet');
    const se = n ? Math.sqrt((t.w / n) * (1 - t.w / n) / n) : 0;
    tile('Return (ROI)', B.length ? d3.format('+.1%')(t.u / B.length) : '—', n ? `win rate 95% range ${pct(Math.max(0, t.w / n - 1.96 * se))}–${pct(Math.min(1, t.w / n + 1.96 * se))}` : '');
  });
  // ---------- this week's games that match the same filters (every filter except the seasons)
  const passes = (b) => b
    && (M.min === 'all' || b.pm >= +M.min - 1e-9) && (M.max === 'all' || b.pm <= +M.max + 1e-9)
    && (M.edge === 'all' || (b.edge !== null && b.edge >= +M.edge - 1e-9))
    && (M.ldiff === 'all' || (b.ld !== null && b.ld >= +M.ldiff - 1e-9))
    && (M.team === 'all' || b.team === M.team);
  function weekRows() {
    const bd = S.B ? S.B.board : null;
    if (!bd || !Array.isArray(bd.games)) return null;
    return bd.games.filter((g) => g.mk).map((g) => ({
      ...g.mk, game_id: g.game_id, season: bd.season, week: bd.week, date: g.kickoff_et, status: g.status,
      home: g.home, away: g.away, hs: g.status === 'final' ? g.home_score : null, as: g.status === 'final' ? g.away_score : null,
      spread: g.spread_home, total: g.total }));
  }
  dash.draw('mk-week', (box) => {
    box.replaceChildren();
    const W = weekRows(), st = dash.data('myboard').status;
    if (!W) { box.textContent = st === 'loading' ? 'Loading this week’s board…' : 'No board with game lines yet.'; return; }
    if (!W.length) { box.textContent = 'This board has no game lines.'; return; }
    const B = W.filter((r) => keep(r, true)).map(bet).filter(passes)
      .sort((a, b) => (a.r.date < b.r.date ? -1 : a.r.date > b.r.date ? 1 : 0));
    const H = current();
    const head = el('p', 'note');
    head.append(el('b', null, `${B.length} of ${W.length} games`), ` this week (${W[0].season} week ${W[0].week}) match.`);
    if (H && H.length) { const t = rec(H); head.append(` In the seasons you chose, these filters went ${t.w}-${t.l}${t.p ? `-${t.p}` : ''}, ${sg(t.u)} units (${d3.format('+.1%')(t.u / H.length)} ROI).`); }
    box.append(head);
    if (!B.length) return;
    const wrap = el('div'); wrap.style.overflowX = 'auto';
    const t = el('table', 'dash-table'), hr = el('tr');
    const cols = ['Kickoff', 'Game', 'Bet', 'Odds', 'Model %', 'Market %', 'Chance gap', 'Model line', 'Line gap', 'Status'];
    const right = new Set(['Odds', 'Model %', 'Market %', 'Chance gap', 'Model line', 'Line gap']);
    cols.forEach((c) => { const th = el('th', null, c); if (right.has(c)) th.style.textAlign = 'right'; hr.append(th); });
    const th = el('thead'); th.append(hr); t.append(th);
    const tb = el('tbody');
    B.forEach((b) => {
      const r = b.r, tr = el('tr');
      const td = (c, rt) => { const d = el('td'); if (c instanceof Node) d.append(c); else d.textContent = c; if (rt) d.style.textAlign = 'right'; tr.append(d); return d; };
      td((r.date || '').slice(5, 16));
      const gm = el('span', null, `${r.away} at ${r.home} `);
      const tags = [yes(r.div) ? 'division' : '', yes(r.prime) ? 'prime time' : '', yes(r.indoor) ? 'indoors' : ''].filter(Boolean).join(' · ');
      if (tags) gm.append(el('span', 'muted', tags));
      td(gm);
      const bt = td(b.label); bt.style.fontWeight = '600';
      td(amer(b.dec), true); td(pct(b.pm), true); td(b.pk === null ? '—' : pct(b.pk), true); td(pctPts(b.edge), true);
      const avgT = M.view !== 'shape' ? r.o_total : r.sim_total, avgM = M.view !== 'shape' ? r.o_margin : r.sim_margin;
      td(M.market === 'total' ? (avgT == null ? '—' : `total ${f1(+avgT)}`) : byTeam(r, avgM), true);
      td(gapPts(b.ld), true);
      if (r.status === 'final') { const s = td(`Final ${r.away} ${r.as}–${r.hs} ${r.home}: ${b.res > 0 ? 'won' : b.res < 0 ? 'lost' : 'push'}`); s.style.color = b.res > 0 ? dash.colors[0] : b.res < 0 ? dash.colors[1] : ''; }
      else td(r.status === 'started' ? 'Started' : 'Not started');
      tb.append(tr);
    });
    t.append(tb); wrap.append(t); box.append(wrap);
  });

  const chart = (name, fn) => dash.draw(name, (box) => { const B = current(); box.replaceChildren(); if (!B) { notReady(box); return; } if (!B.length) { box.textContent = 'No games match these filters.'; return; } fn(box, B); });
  chart('mk-cal', (box, B) => drawCal(box, B, d3.mean(B, (b) => 1 / b.dec)));
  chart('mk-cum', (box, B) => drawCum(box, B));
  chart('mk-season', (box, B) => drawSeasons(box, B));
  chart('mk-table', (box, B) => drawTable(box, B));

  function drawCal(box, B, be) {
    const lo = Math.floor(d3.min(B, (b) => b.pm) * 100), hi = Math.ceil(d3.max(B, (b) => b.pm) * 100 + 1e-9);
    const step = hi - lo > 30 ? 5 : hi - lo > 12 ? 2 : 1;
    const groups = d3.groups(B.filter((b) => b.res !== 0), (b) => Math.floor(b.pm * 100 / step) * step).sort((a, b) => a[0] - b[0])
      .map(([k, v]) => { const w = v.filter((b) => b.res > 0).length, p = w / v.length, se = Math.sqrt(p * (1 - p) / v.length);
        return { k, n: v.length, pred: d3.mean(v, (b) => b.pm), act: p, lo: Math.max(0, p - 1.96 * se), hi: Math.min(1, p + 1.96 * se), u: d3.sum(v, (b) => b.units) }; });
    if (!groups.length) { box.textContent = 'Every bet here pushed.'; return; }
    const { svg, w, h } = S.svg(box, 280); const m = { t: 12, r: 14, b: 40, l: 46 };
    svg.attr('aria-label', 'Model probability against actual win rate');
    const xmin = Math.min(...groups.map((g) => g.pred)) - 0.02, xmax = Math.max(...groups.map((g) => g.pred)) + 0.02;
    const ymin = Math.max(0, Math.min(xmin, ...groups.map((g) => g.lo)) - 0.02), ymax = Math.min(1, Math.max(xmax, ...groups.map((g) => g.hi)) + 0.02);
    const x = d3.scaleLinear([xmin, xmax], [m.l, w - m.r]), y = d3.scaleLinear([ymin, ymax], [h - m.b, m.t]);
    svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w - m.l - m.r)).tickFormat(''));
    const d0 = Math.max(xmin, ymin), d1 = Math.min(xmax, ymax);
    svg.append('line').attr('x1', x(d0)).attr('y1', y(d0)).attr('x2', x(d1)).attr('y2', y(d1)).style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
    if (be && be > ymin && be < ymax) {
      svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(be)).attr('y2', y(be)).style('stroke', dash.colors[1]).attr('stroke-dasharray', '6 4').style('stroke-width', 1.5);
      svg.append('text').attr('x', w - m.r - 2).attr('y', y(be) - 4).attr('text-anchor', 'end').text(`break-even ${pct(be)}`);
    }
    const r = d3.scaleSqrt([0, d3.max(groups, (g) => g.n)], [3, 12]);
    const tip = S.tip(box);
    const gg = svg.append('g').selectAll('g').data(groups).join('g');
    gg.append('line').attr('x1', (g) => x(g.pred)).attr('x2', (g) => x(g.pred)).attr('y1', (g) => y(g.lo)).attr('y2', (g) => y(g.hi)).style('stroke', dash.colors[0]).style('opacity', 0.5).style('stroke-width', 2);
    gg.append('circle').attr('cx', (g) => x(g.pred)).attr('cy', (g) => y(g.act)).attr('r', (g) => r(g.n)).style('fill', dash.colors[0]).style('opacity', 0.8)
      .on('mousemove', (ev, g) => tip.show(ev, [`Model ${g.k}–${g.k + step}% (avg ${pct(g.pred)})`, `Won ${pct(g.act)} of ${g.n} (95%: ${pct0(g.lo)}–${pct0(g.hi)})`, `${sg(g.u)} units`])).on('mouseleave', () => tip.hide());
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(5).tickFormat(pct0));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(pct0));
    svg.append('text').attr('x', (m.l + w - m.r) / 2).attr('y', h - 4).attr('text-anchor', 'middle').text('Model said (pushes left out)');
    svg.append('text').attr('transform', `translate(12,${(m.t + h - m.b) / 2}) rotate(-90)`).attr('text-anchor', 'middle').text('Actually won');
  }

  function drawCum(box, B) {
    let c = 0, f = 0; const pts = B.map((b, i) => ({ i, c: (c += b.units), f: (f += b.flat), b }));
    const { svg, w, h } = S.svg(box, 280); const m = { t: 12, r: 14, b: 34, l: 46 };
    svg.attr('aria-label', 'Running profit in units');
    const x = d3.scaleLinear([0, Math.max(1, pts.length - 1)], [m.l, w - m.r]);
    const y = d3.scaleLinear([Math.min(0, d3.min(pts, (p) => Math.min(p.c, p.f))), Math.max(0, d3.max(pts, (p) => Math.max(p.c, p.f)))], [h - m.b, m.t]).nice();
    svg.append('g').attr('class', 'grid').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(w - m.l - m.r)).tickFormat(''));
    svg.append('line').attr('x1', m.l).attr('x2', w - m.r).attr('y1', y(0)).attr('y2', y(0)).style('stroke', 'var(--cds-chart-axis)');
    const firsts = d3.groups(pts, (p) => +p.b.r.season).map(([s, v]) => ({ s, i: v[0].i }));
    firsts.forEach((q, j) => { if (j) svg.append('line').attr('x1', x(q.i)).attr('x2', x(q.i)).attr('y1', m.t).attr('y2', h - m.b).style('stroke', 'var(--cds-chart-grid)'); });
    if (M.price === 'close' && M.market !== 'ml') svg.append('path').datum(pts).attr('fill', 'none').style('stroke', 'var(--cds-chart-muted)').style('stroke-width', 1.5).attr('d', d3.line().x((p) => x(p.i)).y((p) => y(p.f)));
    svg.append('path').datum(pts).attr('fill', 'none').style('stroke', dash.colors[0]).style('stroke-width', 2).attr('d', d3.line().x((p) => x(p.i)).y((p) => y(p.c)));
    const ev = Math.max(1, Math.ceil(firsts.length / Math.max(3, Math.floor(w / 60))));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(0,${h - m.b})`).call(d3.axisBottom(x).tickValues(firsts.filter((_, j) => j % ev === 0).map((q) => q.i)).tickFormat((i) => String(firsts.find((q) => q.i === i).s)).tickSize(2));
    svg.append('g').attr('class', 'axis').attr('transform', `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));
    const tip = S.tip(box);
    svg.append('rect').attr('x', m.l).attr('y', m.t).attr('width', w - m.l - m.r).attr('height', h - m.t - m.b).style('fill', 'transparent')
      .on('mousemove', (e) => { const i = Math.max(0, Math.min(pts.length - 1, Math.round(x.invert(d3.pointer(e)[0])))); const p = pts[i];
        tip.show(e, [`Bet ${i + 1}: ${p.b.r.date} ${p.b.r.away} at ${p.b.r.home}`, `${p.b.label}: ${p.b.res > 0 ? 'won' : p.b.res < 0 ? 'lost' : 'push'}`, `Running total ${sg(p.c)} u`]); })
      .on('mouseleave', () => tip.hide());
  }

  function drawSeasons(box, B) {
    const by = d3.groups(B, (b) => +b.r.season).sort((a, b) => a[0] - b[0]);
    const all = [...by, ['All', B]];
    const wrap = el('div'); wrap.style.overflowX = 'auto';
    const t = el('table', 'dash-table'), hr = el('tr');
    ['Season', 'Bets', 'Won-lost-push', 'Win rate', 'Model said', 'Market said', 'Profit', 'ROI', 'At −110'].forEach((c, i) => { const th = el('th', null, c); if (i) th.style.textAlign = 'right'; hr.append(th); });
    const th = el('thead'); th.append(hr); t.append(th);
    const tb = el('tbody');
    all.forEach(([s, v]) => {
      const q = rec(v), n = q.w + q.l, tr = el('tr');
      const mk = v.filter((b) => b.pk !== null);
      const cells = [`${s}${s !== 'All' && +s >= 2018 && +s <= 2021 ? ' (tuning)' : ''}`, d3.format(',')(v.length), `${q.w}-${q.l}-${q.p}`, n ? pct(q.w / n) : '—', pct(d3.mean(v, (b) => b.pm)), mk.length ? pct(d3.mean(mk, (b) => b.pk)) : '—', sg(q.u), d3.format('+.1%')(q.u / v.length), sg(q.f)];
      cells.forEach((c, i) => { const td = el('td', null, c); if (i) td.style.textAlign = 'right'; if (i === 6) td.style.color = q.u >= 0 ? dash.colors[0] : dash.colors[1]; tr.append(td); });
      if (s === 'All') tr.style.fontWeight = '600';
      tb.append(tr);
    });
    t.append(tb); wrap.append(t); box.append(wrap);
    box.append(el('p', 'note', 'Market said = the closing price with the margin removed, for the same side. 2018–2021 were used to tune the simulator.'));
  }

  function drawTable(box, B) {
    const key = { date: (b) => b.r.date, pm: (b) => b.pm, edge: (b) => b.edge ?? -9, ldiff: (b) => b.ld ?? -99, profit: (b) => b.units }[M.sort];
    const L = B.slice().sort((a, b) => { const ka = key(a), kb = key(b); return ka < kb ? 1 : ka > kb ? -1 : 0; });
    const shown = L.slice(0, 300);
    box.append(el('p', 'note', L.length > 300 ? `Showing 300 of ${d3.format(',')(L.length)} bets in this order. Totals above count all of them.` : `${L.length} bets.`));
    const wrap = el('div'); wrap.style.overflowX = 'auto';
    const t = el('table', 'dash-table'), hr = el('tr');
    const cols = ['Date', 'Game', 'Bet', 'Odds', 'Model %', 'Market %', 'Chance gap', 'Model line', 'Line gap', 'Final', 'Result', 'Units'];
    const right = new Set(['Odds', 'Model %', 'Market %', 'Chance gap', 'Model line', 'Line gap', 'Units']);
    cols.forEach((c) => { const th = el('th', null, c); if (right.has(c)) th.style.textAlign = 'right'; hr.append(th); });
    const th = el('thead'); th.append(hr); t.append(th);
    const tb = el('tbody');
    shown.forEach((b) => {
      const r = b.r, tr = el('tr');
      const td = (c, rt) => { const d = el('td'); if (c instanceof Node) d.append(c); else d.textContent = c; if (rt) d.style.textAlign = 'right'; tr.append(d); return d; };
      td(`${r.date}${r.type !== 'REG' ? ` ${r.type}` : ''}`);
      const gm = el('span', null, `${r.away} at ${r.home} `); gm.append(el('span', 'muted', `wk ${r.week}${yes(r.div) ? ' · division' : ''}${yes(r.qb_wrong) ? ' · QB not as projected' : ''}`)); td(gm);
      td(b.label); td(amer(b.dec), true); td(pct(b.pm), true); td(b.pk === null ? '—' : pct(b.pk), true); td(pctPts(b.edge), true);
      const avgT = M.view !== 'shape' ? r.o_total : r.sim_total, avgM = M.view !== 'shape' ? r.o_margin : r.sim_margin;
      td(M.market === 'total' ? (avgT == null ? '—' : `total ${f1(+avgT)}`) : byTeam(r, avgM), true);
      td(gapPts(b.ld), true);
      td(`${r.away} ${r.as} – ${r.hs} ${r.home}`);
      const res = td(b.res > 0 ? 'Won' : b.res < 0 ? 'Lost' : 'Push'); res.style.color = b.res > 0 ? dash.colors[0] : b.res < 0 ? dash.colors[1] : '';
      td(b.units === 0 ? '0' : d3.format('+.2f')(b.units), true);
      tb.append(tr);
    });
    t.append(tb); wrap.append(t); box.append(wrap);
  }

  S.mRedraw = redraw;
})();
