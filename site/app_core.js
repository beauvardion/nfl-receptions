(function () {
  const S = window.EX = window.EX || { season: null, game: null };
  const asArr = (v) => (typeof v === 'string' ? JSON.parse(v) : v || []);
  S.asArr = asArr;
  S.games = () => { const g = dash.data('games'); return g.status === 'ok' ? g.data : null; };
  S.current = () => {
    const rows = S.games(); if (!rows || !rows.length) return null;
    if (!S.season) S.season = d3.max(rows, (r) => +r.season);
    const inSeason = rows.filter((r) => +r.season === +S.season);
    let g = inSeason.find((r) => r.game_id === S.game);
    if (!g) { g = inSeason[inSeason.length - 1]; S.game = g ? g.game_id : null; }
    return g;
  };
  S.redrawAll = () => ['season', 'game', 'result', 'pwin', 'simavg', 'market', 'scores', 'margin', 'cover', 'teamname', 'pmf', 'pmode', 'players', 'pit', 'winprob'].forEach((n) => dash.draw(n));
  S.mark = (el, source, field, where, text) => {
    const s = document.createElement('span');
    s.textContent = text; el.appendChild(s); return s;
  };
  S.status = (el, ids) => {
    for (const id of ids) {
      const st = dash.data(id).status;
      if (st === 'loading') { el.classList.add('dash-skeleton'); el.replaceChildren(); return false; }
      if (st === 'error') { el.classList.remove('dash-skeleton'); el.textContent = 'This chart could not load its data.'; return false; }
      if (st !== 'ok') { el.classList.remove('dash-skeleton'); el.textContent = '—'; return false; }
    }
    el.classList.remove('dash-skeleton'); return true;
  };
  S.tip = (el) => {
    let t = el.querySelector(':scope > .tip');
    if (!t) { t = document.createElement('div'); t.className = 'tip'; t.hidden = true; el.appendChild(t); }
    return {
      show(ev, lines) {
        t.replaceChildren(...lines.map((l) => { const d = document.createElement('div'); d.textContent = l; return d; }));
        t.hidden = false;
        const r = el.getBoundingClientRect();
        let x = ev.clientX - r.left + 12, y = ev.clientY - r.top - 10;
        const w = t.offsetWidth;
        if (x + w > r.width) x = ev.clientX - r.left - w - 12;
        t.style.left = Math.max(0, x) + 'px'; t.style.top = Math.max(0, y) + 'px';
      },
      hide() { t.hidden = true; },
    };
  };
  S.svg = (el, h) => {
    const w = Math.max(240, el.clientWidth || 300);
    const svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('height', h).attr('role', 'img');
    return { svg, w, h };
  };
  S.ordinal = (p) => { const n = Math.round(p); const s = (n % 100 >= 11 && n % 100 <= 13) ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th'); return n + s; };
})();
