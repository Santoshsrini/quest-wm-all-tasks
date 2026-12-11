// Project site: hero tiles, results chart + tables, rollout explorer. Data from data.json (scripts/build_site.py).
const COLORS = { imitation: 'var(--imitation)', cem: 'var(--cem)', ours: 'var(--ours)' };
const HEX = { imitation: '#f47230', cem: '#257de0', ours: '#00b894' };
const SHORT = { imitation: 'Imitation', cem: 'Planning (CEM)', ours: 'Both (ours)' };
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, html = '') => { const e = document.createElement(tag); Object.assign(e, attrs); if (html) e.innerHTML = html; return e; };

fetch('data.json').then((r) => r.json()).then((D) => {
  const M = D.methods, NAMES = Object.fromEntries(M.map((m, i) => [m, D.method_names[i]]));
  const SHORTTASK = { 'OGBench-Cube': 'Cube', 'DMC Reacher': 'Reacher' };

  // ---------- hero tiles ----------
  D.tasks.forEach((t) => $('#hero-tiles').append(el('div', { className: 'tile' },
    `<div class="big">${t.methods.ours.rate}<small>%</small></div><div class="name">${t.name}</div>`)));

  // ---------- legend ----------
  M.forEach((m) => $('#legend').append(el('span', {}, `<i style="--c:${COLORS[m]}"></i>${NAMES[m]}`)));

  // ---------- grouped bar chart (SVG) ----------
  const W = 880, H = 340, P = { l: 44, r: 10, t: 22, b: 40 };
  const iw = W - P.l - P.r, ih = H - P.t - P.b, gw = iw / D.tasks.length;
  const bw = Math.min(52, (gw - 48) / 3), gap = 2;
  const y = (v) => P.t + ih - (v / 100) * ih;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Grouped bar chart of success rate by task and method">`;
  for (const v of [0, 25, 50, 75, 100]) {
    s += `<line x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}" stroke="${v ? '#e3e3e8' : '#c7c7cc'}"/>`;
    s += `<text x="${P.l - 10}" y="${y(v) + 4}" text-anchor="end" font-size="12" fill="#6e6e73">${v}</text>`;
  }
  s += `<text x="12" y="${P.t + ih / 2}" font-size="12" fill="#6e6e73" transform="rotate(-90 12 ${P.t + ih / 2})" text-anchor="middle">Success rate (%)</text>`;
  D.tasks.forEach((t, ti) => {
    const cx = P.l + gw * ti + gw / 2, x0 = cx - (3 * bw + 2 * gap) / 2;
    M.forEach((m, mi) => {
      const v = t.methods[m].rate, x = x0 + mi * (bw + gap), top = y(v), h = y(0) - top, r = Math.min(4, h);
      const d = `M${x},${y(0)} V${top + r} Q${x},${top} ${x + r},${top} H${x + bw - r} Q${x + bw},${top} ${x + bw},${top + r} V${y(0)} Z`;
      const nt = t.methods[m].nontrivial ? ` · non-trivial ${t.methods[m].nontrivial}` : '';
      s += `<path class="bar" d="${d}" fill="${HEX[m]}" data-tip="${t.name} · ${NAMES[m]}: ${v}%${nt}"/>`;
      s += `<text x="${x + bw / 2}" y="${top - 6}" text-anchor="middle" font-size="12" font-weight="600" fill="#1d1d1f">${v}</text>`;
    });
    s += `<text x="${cx}" y="${H - 14}" text-anchor="middle" font-size="14" fill="#1d1d1f">${t.name}</text>`;
  });
  $('#chart').innerHTML = s + '</svg>';
  const tip = $('#tip'), card = $('.chart-card');
  $('#chart').addEventListener('mousemove', (e) => {
    const b = e.target.closest('.bar');
    if (!b) { tip.hidden = true; return; }
    const r = card.getBoundingClientRect();
    tip.textContent = b.dataset.tip; tip.hidden = false;
    tip.style.left = `${e.clientX - r.left}px`; tip.style.top = `${e.clientY - r.top - 8}px`;
  });
  $('#chart').addEventListener('mouseleave', () => { tip.hidden = true; });

  // ---------- tables ----------
  const head = `<tr><th>Method</th>${D.tasks.map((t) => `<th>${SHORTTASK[t.name] || t.name}</th>`).join('')}</tr>`;
  const row = (m, cell) => `<tr class="${m === 'ours' ? 'ours' : ''}"><td><span class="sw" style="--c:${COLORS[m]}"></span>${SHORT[m]}</td>${D.tasks.map((t) => `<td>${cell(t.methods[m])}</td>`).join('')}</tr>`;
  $('#t-success').innerHTML = head + M.map((m) => row(m, (x) => `${x.rate}${x.nontrivial ? `<span class="nt">${x.nontrivial}</span>` : ''}`)).join('');
  $('#t-plans').innerHTML = head + M.map((m) => row(m, (x) => x.plans.toLocaleString('en-US'))).join('');

  // ---------- rollout explorer ----------
  const state = { task: 0, ep: null, show: new Set(M), filter: 'all' };
  const FILTERS = {
    all: ['All episodes', () => true],
    wins: ['Ours succeeds, another fails', (t, i) => t.methods.ours.success[i] && !(t.methods.imitation.success[i] && t.methods.cem.success[i])],
    allok: ['All three succeed', (t, i) => M.every((m) => t.methods[m].success[i])],
    fail: ['Ours fails', (t, i) => !t.methods.ours.success[i]],
  };

  D.tasks.forEach((t, i) => {
    const b = el('button', { role: 'tab', textContent: SHORTTASK[t.name] || t.name });
    b.onclick = () => { state.task = i; state.ep = null; render(); };
    $('#task-tabs').append(b);
  });
  M.forEach((m) => {
    const b = el('button', { className: 'chip' }, `<span class="dot" style="--c:${COLORS[m]};width:9px;height:9px"></span>${SHORT[m]}`);
    b.onclick = () => { state.show.has(m) && state.show.size > 1 ? state.show.delete(m) : state.show.add(m); render(); };
    b.dataset.m = m; $('#method-chips').append(b);
  });
  Object.entries(FILTERS).forEach(([k, [label]]) => {
    const b = el('button', { className: 'chip', textContent: label });
    b.dataset.f = k; b.onclick = () => { state.filter = k; state.ep = null; render(); };
    $('#filters').append(b);
  });

  function firstMatch(t, f) {
    for (let i = 0; i < t.n; i++) if (FILTERS[f][1](t, i) && !(t.trivial && t.trivial[i])) return i;
    for (let i = 0; i < t.n; i++) if (FILTERS[f][1](t, i)) return i;
    return 0;
  }

  function render() {
    const t = D.tasks[state.task], pass = FILTERS[state.filter][1];
    if (state.ep === null) state.ep = firstMatch(t, state.filter === 'all' ? 'wins' : state.filter);
    [...$('#task-tabs').children].forEach((b, i) => b.setAttribute('aria-selected', i === state.task));
    [...$('#method-chips').children].forEach((b) => b.setAttribute('aria-pressed', state.show.has(b.dataset.m)));
    [...$('#filters').children].forEach((b) => b.setAttribute('aria-pressed', b.dataset.f === state.filter));

    const grid = $('#episodes'); grid.innerHTML = '';
    for (let i = 0; i < t.n; i++) {
      const dots = M.map((m) => `<i class="${t.methods[m].success[i] ? 'y' : ''}" style="--c:${COLORS[m]}"></i>`).join('');
      const b = el('button', { className: 'ep' + (pass(t, i) ? '' : ' dim'), title: `Episode ${i}` },
        `${i}${t.trivial && t.trivial[i] ? '<span class="t">T</span>' : ''}<div class="ds">${dots}</div>`);
      if (i === state.ep) b.setAttribute('aria-current', 'true');
      b.onclick = () => { state.ep = i; render(); $('#viewer').scrollIntoView({ behavior: 'smooth', block: 'nearest' }); };
      grid.append(b);
    }

    const v = $('#viewer'); v.innerHTML = '';
    const triv = t.trivial && t.trivial[state.ep] ? ' · trivial start (already within the success radius)' : '';
    v.append(el('p', { className: 'vtitle' }, `<strong>${t.name}</strong> · episode ${state.ep}${triv}`));
    M.filter((m) => state.show.has(m)).forEach((m) => {
      const ok = t.methods[m].success[state.ep];
      const c = el('div', { className: 'vcard' },
        `<div class="vhead"><span class="dot" style="--c:${COLORS[m]}"></span>${NAMES[m]}
           <span class="badge ${ok ? 'ok' : 'bad'}">${ok ? '✓ Success' : '✕ Failure'}</span></div>
         <video controls muted loop playsinline preload="metadata" src="videos/${t.slug}/${m}/${state.ep}.mp4"></video>`);
      v.append(c);
    });
    v.querySelectorAll('video').forEach((x) => x.play().catch(() => {}));
  }
  render();
});

// ---------- fade-in on scroll ----------
const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && e.target.classList.add('in')), { threshold: 0.12 });
document.querySelectorAll('section .wrap > *').forEach((n) => { n.classList.add('reveal'); io.observe(n); });
