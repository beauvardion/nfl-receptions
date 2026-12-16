// page switching; each history page loads its data the first time it is opened
(function () {
  const S = window.EX;
  const views = ['week', 'picks', 'record', 'markets', 'games', 'results'];
  const NEEDS = { markets: ['markets'], games: ['games', 'team_games', 'players', 'calibration'], results: ['props'] };
  const show = (v) => {
    if (!views.includes(v)) v = 'week';
    S.view = v;
    if (NEEDS[v]) dash.need(NEEDS[v]);
    views.forEach((k) => { const e = document.getElementById(`view-${k}`); if (e) e.hidden = k !== v; });
    document.querySelectorAll('#tabs button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === v)));
    if (location.hash !== `#${v}`) history.replaceState(null, '', `#${v}`);
    if (v === 'results') S.rRedraw(); else if (v === 'week') S.weekRedraw(); else if (v === 'picks') S.picksRedraw();
    else if (v === 'markets') S.mRedraw(); else if (v === 'record') S.recRedraw(); else S.redrawAll();
  };
  S.showView = show;
  document.querySelectorAll('#tabs button').forEach((b) => { b.onclick = () => show(b.dataset.view); });
  window.addEventListener('hashchange', () => show(location.hash.slice(1)));
  window.addEventListener('DOMContentLoaded', () => show(location.hash.slice(1) || 'week'));
})();
