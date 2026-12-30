const chat = document.getElementById('chat');
const input = document.getElementById('input');
const details = document.getElementById('conversation');
const chips = document.getElementById('chips');
const board = document.getElementById('board');
const routePanel = document.getElementById('route-panel');
const route = document.getElementById('route');
const starters = document.getElementById('starters');
const mapPanel = document.getElementById('map-panel');
const mapNote = document.getElementById('map-note');
const ledgerPanel = document.getElementById('ledger-panel');
const refine = document.getElementById('refine');
const history = [];
let lastPlan = null;   // echoed back so refinements keep the old constraints
let map = null;
let pinLayer = null;

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, c => (
    {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]
  ));
}
function money(value) {
  const n = Number(value);
  return Number.isFinite(n) ? '$' + n.toFixed(2).replace(/\.00$/, '') : '—';
}
// The itinerary stops are the budget tool's output and can lose coordinates
// on the way back through the model; the venue list keeps them (spec §10.2).
function venueFor(name, sections) {
  const target = String(name || '').trim().toLowerCase();
  if (!target || !Array.isArray(sections.venues)) return null;
  return sections.venues.find(v =>
    String(v?.name || '').trim().toLowerCase() === target) || null;
}
function add(role, text) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  // Only the assistant's reply is markdown. User input stays plain text, and
  // renderMarkdown escapes first so no model-supplied HTML can execute.
  if (role === 'assistant' && typeof renderMarkdown === 'function') {
    try {
      div.innerHTML = renderMarkdown(text);
      div.classList.add('rendered');
    } catch (err) {
      div.textContent = text;   // never drop the reply if rendering fails
    }
  } else {
    div.textContent = text;
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

// --- progress chips ---------------------------------------------------------
function setChip(step, message, status) {
  chips.querySelector('.placeholder')?.remove();
  let chip = chips.querySelector('[data-step="' + CSS.escape(step) + '"]');
  if (!chip) {
    chip = document.createElement('span');
    chip.dataset.step = step;
    chip.innerHTML = '<span class="dot"></span><span class="text"></span>';
    chips.appendChild(chip);
  }
  chip.className = 'chip ' + status;
  chip.querySelector('.text').textContent = message;
}
function resetChips() {
  chips.replaceChildren();
  const chip = document.createElement('span');
  chip.className = 'chip running placeholder';
  chip.innerHTML = '<span class="dot"></span><span class="text">Working…</span>';
  chips.appendChild(chip);
}

// --- structured panels ------------------------------------------------------
function renderRoute(sections) {
  const stops = Array.isArray(sections.itinerary) ? sections.itinerary : [];
  const change = sections.reconciliation || '';
  routePanel.hidden = stops.length === 0;
  if (!stops.length) return;
  route.innerHTML = stops.map(stop => {
    const changed = change && String(stop.name || '') &&
      change.toLowerCase().includes(String(stop.name).toLowerCase());
    const category = stop.category || venueFor(stop.name, sections)?.category || '';
    const travel = Number(stop.travel_minutes) > 0
      ? '<span class="mono">+' + Number(stop.travel_minutes) + ' min travel</span>' : '';
    return '<li class="stop' + (changed ? ' changed' : '') + '">' +
      '<span class="time mono">' + esc(stop.start) + '</span>' +
      '<span class="node" aria-hidden="true"></span>' +
      '<span class="stop-body"><span class="stop-name">' + esc(stop.name) + '</span>' +
      '<span class="stop-meta"><span>' + esc(category) + '</span>' +
      '<span class="mono">' + esc(stop.start) + '–' + esc(stop.end) + '</span>' + travel +
      '</span></span></li>';
  }).join('');
  const note = document.getElementById('change-note');
  note.hidden = !change;
  note.textContent = change ? 'What changed: ' + change : '';
}

function renderLedger(check, plan) {
  ledgerPanel.hidden = !check;
  if (!check) return;
  document.getElementById('total').textContent = money(check.total);
  const budget = check.budget ?? plan?.budget;
  const hasBudget = budget != null && Number.isFinite(Number(budget));
  document.getElementById('of').textContent = hasBudget
    ? 'of a ' + money(budget) + ' budget' : 'estimated total';
  const verdict = document.getElementById('verdict');
  const explicitDiff = check.over_under != null && Number.isFinite(Number(check.over_under));
  const total = Number(check.total);
  const derivedDiff = !explicitDiff && hasBudget && Number.isFinite(total)
    ? total - Number(budget) : null;
  const diff = explicitDiff ? Number(check.over_under) : derivedDiff;
  const over = diff != null ? diff > 0 : check.within_budget === false;
  verdict.className = 'verdict' + (over ? ' over' : '');
  if (diff != null) {
    verdict.textContent = diff > 0
      ? money(diff) + ' over budget' : money(-diff) + ' under budget';
  } else {
    verdict.textContent = over ? 'Over budget' : 'Within budget';
  }
  const items = Array.isArray(check.line_items) ? check.line_items : [];
  const list = document.getElementById('line-items');
  if (items.length) {
    list.innerHTML = items.map(item =>
      '<li><span>' + esc(item.name) +
      (item.estimated ? ' <span class="estimate">estimate</span>' : '') +
      '<span class="basis" title="' + esc(item.basis) + '">' + esc(item.basis) + '</span></span>' +
      '<span class="mono">' + money(item.cost) + '</span></li>'
    ).join('');
  } else {
    // The model-shaped payload can omit line_items; show its assumptions
    // instead of an empty ledger that implies a free day.
    const notes = Array.isArray(check.assumptions) ? check.assumptions : [];
    list.innerHTML = notes.map(note =>
      '<li><span class="basis">' + esc(note) + '</span></li>').join('');
  }
}

function renderMap(sections) {
  const stops = (Array.isArray(sections.itinerary) ? sections.itinerary : [])
    .map(stop => {
      const venue = venueFor(stop?.name, sections);
      return {
        stop,
        lat: stop?.latitude ?? venue?.latitude,
        lon: stop?.longitude ?? venue?.longitude
      };
    })
    .filter(x => x.stop && x.lat != null && x.lon != null &&
      Number.isFinite(Number(x.lat)) && Number.isFinite(Number(x.lon)));
  const change = (sections.reconciliation || '').toLowerCase();
  if (!stops.length) { mapPanel.hidden = true; return; }
  mapPanel.hidden = false;
  if (!window.L) {
    document.getElementById('map').hidden = true;
    mapNote.hidden = false;
    mapNote.textContent = 'Map unavailable — the route above still lists every stop.';
    return;
  }
  document.getElementById('map').hidden = false;
  mapNote.hidden = true;
  if (!map) {
    map = L.map('map', { scrollWheelZoom: false }).setView([39.74, -104.99], 11);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 18,
      attribution: '&copy; OpenStreetMap contributors'
    }).addTo(map);
  }
  if (pinLayer) map.removeLayer(pinLayer);
  pinLayer = L.layerGroup();
  const bounds = [];
  stops.forEach(({ stop, lat, lon }, index) => {
    const changed = change && String(stop.name || '') &&
      change.includes(String(stop.name).toLowerCase());
    const icon = L.divIcon({
      className: 'pin-wrap',
      html: '<span class="pin' + (changed ? ' changed' : '') + '">' + (index + 1) + '</span>',
      iconSize: [28, 28], iconAnchor: [14, 14]
    });
    const pin = L.marker([Number(lat), Number(lon)], {
      icon: icon, title: String(stop.name || 'Stop ' + (index + 1))
    }).bindPopup('<strong>' + esc(stop.name) + '</strong><br>' +
      '<span class="mono">' + esc(stop.start) + '–' + esc(stop.end) + '</span>');
    pin.addTo(pinLayer);
    bounds.push([Number(lat), Number(lon)]);
  });
  pinLayer.addTo(map);
  if (bounds.length === 1) map.setView(bounds[0], 13);
  else if (bounds.length > 1) map.fitBounds(bounds, { padding: [28, 28] });
  setTimeout(() => map.invalidateSize(), 0);
}

function renderRefine(sections) {
  const suggestions = [];
  const cuts = sections && Array.isArray(sections.budget_check?.suggested_cuts)
    ? sections.budget_check.suggested_cuts : [];
  const change = (sections?.reconciliation || '').toLowerCase();
  if (cuts.length) suggestions.push('Make it cheaper');
  if (/indoor|swap|relocat|replace/.test(change)) suggestions.push('Find an indoor option');
  if (suggestions.length < 2 && Array.isArray(sections?.itinerary) && sections.itinerary.length) {
    suggestions.push('Add another stop');
  }
  refine.replaceChildren();
  suggestions.forEach(text => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = text;
    button.addEventListener('click', () => { input.value = text; input.focus(); });
    refine.appendChild(button);
  });
}

function applyResult(data) {
  const sections = data && data.structured;
  add('assistant', data.reply || '');
  chips.querySelectorAll('.chip.running').forEach(chip => {
    chip.classList.remove('running');
    chip.classList.add('ok');
  });
  if (sections) {
    lastPlan = sections.plan || lastPlan;
    board.hidden = false;
    renderRoute(sections);
    renderLedger(sections.budget_check, sections.plan);
    renderMap(sections);
    renderRefine(sections);
    const hasPanels = !routePanel.hidden || !ledgerPanel.hidden || !mapPanel.hidden;
    board.hidden = !hasPanels;
    details.open = false;
  } else {
    board.hidden = true;
    refine.replaceChildren();
    details.open = true;
  }
  history.push({ role: 'assistant', content: data.reply || '' });
}

// --- wire protocol ----------------------------------------------------------
function readFrame(frame) {
  const event = {}, lines = frame.split('\n');
  for (const line of lines) {
    if (line.startsWith('event: ')) event.type = line.slice(7);
    else if (line.startsWith('data: ')) event.data = line.slice(6);
  }
  return event;
}

async function ask(message) {
  add('user', message);
  starters.hidden = true;   // the empty-state invitation has done its job
  history.push({ role: 'user', content: message });
  input.value = '';
  resetChips();
  const body = JSON.stringify({ message, history, plan: lastPlan });
  try {
    const res = await fetch('/chat/stream', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body
    });
    if (!res.ok || !res.body) throw new Error('stream unavailable');
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '', result = null;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let split;
      while ((split = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, split);
        buffer = buffer.slice(split + 2);
        const event = readFrame(frame);
        if (!event.type || !event.data) continue;
        const data = JSON.parse(event.data);
        if (event.type === 'progress') {
          setChip(data.step || 'step', data.message || data.step || 'Working…',
            data.status === 'ok' ? 'ok' : 'running');
        } else if (event.type === 'error') {
          setChip(data.step || 'error', data.message || 'Something failed.', 'error');
        } else if (event.type === 'result') {
          result = data;
        }
      }
    }
    if (!result) throw new Error('stream ended without a result');
    applyResult(result);
  } catch (err) {
    // One-shot fallback: a broken stream must not break the demo.
    try {
      const res = await fetch('/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body
      });
      if (!res.ok) throw new Error('request failed');
      applyResult(await res.json());
    } catch (fallbackError) {
      chips.replaceChildren();
      add('assistant', 'Request failed: ' + err);
    }
  }
}

starters.addEventListener('click', e => {
  const button = e.target.closest('button[data-prompt]');
  if (!button) return;
  input.value = button.dataset.prompt;
  input.focus();
});

document.getElementById('composer').addEventListener('submit', e => {
  e.preventDefault();
  const message = input.value.trim();
  if (message) ask(message);
});
