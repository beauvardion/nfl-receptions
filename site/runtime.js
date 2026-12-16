// A small stand-in for the Claude dashboard runtime the simulator was written for.
//   dash.draw(name, fn)  registers a drawing; every element with data-draw="name" is drawn by fn(element)
//   dash.draw(name)      draws it again
//   dash.data(id)        {status: 'loading' | 'ok' | 'error', data}
//   dash.colors          the two series colours
// Datasets are JSON files in data/ that the GitHub workflow writes after every run.
(function () {
  const fns = {};
  const store = {};
  const ready = () => document.readyState !== 'loading';
  function run(name) {
    const fn = fns[name];
    if (!fn || !ready()) return;
    document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => {
      try { fn(el); } catch (e) { console.error(`drawing ${name} failed`, e); }
    });
  }
  const dash = {
    colors: ['#2f6fdb', '#d9534f'],
    draw(name, fn) { if (fn) { fns[name] = fn; run(name); } else run(name); },
    data(id) { return store[id] || { status: 'loading', data: null }; },
    redrawAll() { Object.keys(fns).forEach(run); },
  };
  window.dash = dash;

  // ---------- datasets
  const rowsOf = (j) => (Array.isArray(j) ? j : j && Array.isArray(j.rows) ? j.rows : []);
  async function load(id, url, shape) {
    store[id] = { status: 'loading', data: null };
    try {
      const r = await fetch(url, { cache: 'no-cache' });
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      const j = await r.json();
      store[id] = { status: 'ok', data: shape ? shape(j) : rowsOf(j) };
    } catch (e) {
      console.error(e);
      store[id] = { status: 'error', data: null };
    }
    dash.redrawAll();
  }
  // the week board becomes the same rows the Claude version kept in its database: one per game, plus the live record
  const boardRows = (b) => {
    if (!b || !Array.isArray(b.games)) return [];
    const meta = { made_at_et: b.made_at_et, season: b.season, week: b.week, blend: b.blend || null, settings: b.settings || null };
    const rows = b.games.map((g) => ({ id: g.game_id, board: meta, game: g }));
    if (Array.isArray(b.record)) rows.push({ id: 'record', board: meta, record: b.record });
    return rows;
  };
  const FILES = {
    games: 'data/explorer_games.json', team_games: 'data/explorer_team_games.json', players: 'data/explorer_players.json',
    calibration: 'data/explorer_calibration.json', props: 'data/explorer_props.json', markets: 'data/explorer_markets.json',
  };
  // history files are large: each loads the first time a page that uses it is opened
  dash.need = (ids) => ids.forEach((id) => { if (!store[id] && FILES[id]) load(id, FILES[id]); });
  window.addEventListener('DOMContentLoaded', () => {
    dash.redrawAll();
    load('myboard', 'data/week_board.json', boardRows);
  });
})();
