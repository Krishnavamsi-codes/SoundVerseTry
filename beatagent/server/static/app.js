import { Waveform } from './waveform.js';
const $ = s => document.querySelector(s);
let sid = localStorage.getItem('beatagent_sid'), S = null, peaks = null;
const audio = $('#audio'), wave = new Waveform($('#wave'), $('#wavewrap'), t => { audio.currentTime = t; });

const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
const md = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\*(.+?)\*/g, '<i>$1</i>')
  .replace(/^- (.*)$/gm, '• $1').replace(/\n/g, '<br>');
const fmt = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(3).padStart(6, '0')}`;
const api = async (path, opt) => { const r = await fetch('/api' + path, opt); if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch { } throw new Error(m); } return r.json(); };
function toast(msg, kind) { const d = document.createElement('div'); d.className = 'toast' + (kind ? ' ' + kind : ''); d.textContent = msg; d.onclick = () => d.remove(); $('#toasts').append(d); setTimeout(() => d.remove(), kind === 'ok' ? 3000 : 6000); }

async function ensureSession() {
  try { if (sid) { S = await api(`/sessions/${sid}`); return; } } catch { }
  const r = await api('/sessions', { method: 'POST' }); sid = r.session_id; localStorage.setItem('beatagent_sid', sid); S = r;
}
function bubble(kind, text, tag) {
  const d = document.createElement('div'); d.className = 'msg ' + kind;
  d.innerHTML = (tag ? `<span class="tag">${tag}</span>` : '') + md(text);
  $('#chat').append(d); $('#chat').scrollTop = 1e9;
}
async function refreshState(extra) { S = extra || await api(`/sessions/${sid}`); renderLibrary(); await loadPeaks(); renderHistory(); renderSelects(); }
function renderLibrary() {
  $('#provider').textContent = S.provider === 'rule-based-standin' ? 'LLM: offline stand-in (no API key)' : 'LLM: ' + S.provider;
  const el = $('#library'); el.innerHTML = '';
  (S.library || []).forEach(t => { const c = document.createElement('div'); c.className = 'chip' + (t.active ? ' active' : '');
    c.innerHTML = `<b>${esc(t.id)}</b><small>${t.tempo_bpm} BPM · ${t.bars} bars${t.edited ? ' · edited' : ''}${t.origin === 'SYNTHETIC' ? ' · synthetic' : ''}</small>`;
    c.onclick = async () => { await refreshState(await api(`/sessions/${sid}/active/${t.id}`, { method: 'POST' })); }; el.append(c); });
  $('#undo').disabled = !S.can_undo; $('#redo').disabled = !S.can_redo;
  const g = S.grid; $('#gridinfo').textContent = g ? `${S.active}: ${g.tempo_type} ${g.tempo_bpm} BPM · ${g.time_signature} · ${g.n_beats} beats · ${g.n_bars} bars · ${g.duration_s}s · confidence ${g.confidence}${g.warnings ? ' · ⚠ ' + g.warnings.join(' ') : ''}` : 'Load a track to begin.';
}
function renderHistory() {
  const ol = $('#history'); ol.innerHTML = '';
  (S.history || []).forEach(h => { if (!h.state_changed && h.kind === 'chat') return; const li = document.createElement('li');
    li.innerHTML = `<span class="kind">${h.kind}${h.state_changed ? ' · v' + h.version : ''}</span> ${esc(h.user)}`; ol.append(li); });
}
function renderSelects() {
  const opts = (S.library || []).map(t => `<option>${esc(t.id)}</option>`).join('');
  ['#sync-a', '#sync-b', '#rec-track'].forEach(s => { const v = $(s).value; $(s).innerHTML = opts; if (v) $(s).value = v; });
  if (S.library && S.library.length > 1 && $('#sync-b').value === $('#sync-a').value) $('#sync-b').selectedIndex = 1;
}
let clickMode = false;
async function loadPeaks(highlight) {
  $('#emptystate').hidden = !!S.active; $('#wavewrap').hidden = !S.active;
  if (!S.active) { wave.set(null); return; }
  peaks = await api(`/sessions/${sid}/tracks/${S.active}/peaks?px=${Math.min(4000, Math.floor($('#wavewrap').clientWidth * 2) || 2000)}`);
  wave.highlight = highlight || null; wave.set(peaks);
  const t = audio.currentTime || 0;
  audio.src = `/api/sessions/${sid}/tracks/${S.active}/${$('#withclicks').checked ? 'click' : 'audio'}?v=${peaks.version}`;
  audio.addEventListener('loadedmetadata', () => { audio.currentTime = Math.min(t, audio.duration || 0); }, { once: true });
  $('#download').href = `/api/sessions/${sid}/tracks/${S.active}/download`;
}
audio.addEventListener('timeupdate', () => { wave.setPlayhead(audio.currentTime); $('#time').textContent = fmt(audio.currentTime); });
audio.addEventListener('play', () => $('#play').textContent = '❚❚ Pause'); audio.addEventListener('pause', () => $('#play').textContent = '▶ Play');
$('#play').onclick = () => audio.paused ? audio.play() : audio.pause();
$('#withclicks').onchange = () => { const t = audio.currentTime, was = !audio.paused; audio.src = `/api/sessions/${sid}/tracks/${S.active}/${$('#withclicks').checked ? 'click' : 'audio'}?v=${peaks.version}`;
  audio.addEventListener('loadedmetadata', () => { audio.currentTime = t; if (was) audio.play(); }, { once: true }); };
$('#zoomin').onclick = () => wave.zoom(1.6); $('#zoomout').onclick = () => wave.zoom(1 / 1.6);

async function sendInner(text) {
  if (!text.trim()) return;
  if (!S.active) { toast('Load a track first (test-pack clip or upload).'); return; }
  bubble('user', text); $('#chatinput').value = '';
  let out;
  try { out = await api(`/sessions/${sid}/chat`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) }); }
  catch (e) { bubble('error', e.message, 'error'); toast(e.message); return; }
  const tags = { edit: 'applied', clarify: 'question — nothing changed', error: 'not applied — nothing changed', undo: 'undone', redo: 'redone', sync: 'sync', analyze: 'analysis', chat: '' };
  bubble(out.kind, out.reply, tags[out.kind] ?? out.kind);
  if (out.kind === 'error') toast(out.reply.split('\n')[0]);
  S = out.state; renderLibrary(); await loadPeaks(out.highlight && ['edit', 'undo', 'redo'].includes(out.kind) ? out.highlight : null); renderHistory(); renderSelects();
  if (out.kind === 'sync') showSync(out);
  if (out.recreate) await showRecreate(out);
}
let sending = false;
function thinking() {
  const d = document.createElement('div'); d.className = 'msg thinking';
  d.innerHTML = '<span class="dots"><i></i><i></i><i></i></span><span class="why">Reading your request…</span>';
  $('#chat').append(d); $('#chat').scrollTop = 1e9;
  const t = setTimeout(() => { const w = d.querySelector('.why'); if (w) w.textContent = 'Still working… the free language model can take a few seconds.'; }, 4000);
  d.stop = () => { clearTimeout(t); d.remove(); }; return d;
}
function setBusy(b) {
  document.body.classList.toggle('busy', b);
  ['#chatinput', '#chatform button'].forEach(q => { $(q).disabled = b; });
  if (b) { $('#undo').disabled = true; $('#redo').disabled = true; }
  else { if (S) { $('#undo').disabled = !S.can_undo; $('#redo').disabled = !S.can_redo; } $('#chatinput').focus(); }
}
async function send(text) {
  if (sending || !text.trim()) return;
  sending = true; setBusy(true); const th = thinking();
  try { await sendInner(text); } finally { th.stop(); sending = false; setBusy(false); }
}
$('#chatform').onsubmit = e => { e.preventDefault(); send($('#chatinput').value); };
document.querySelectorAll('.ex').forEach(a => a.onclick = e => { e.preventDefault(); send(a.textContent); });
$('#undo').onclick = () => send('undo'); $('#redo').onclick = () => send('redo');

document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => showTab(b.dataset.tab));
function showTab(t) { document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('active', x.dataset.tab === t));
  document.querySelectorAll('.tab').forEach(x => x.hidden = x.id !== 'tab-' + t); if (t === 'edit') wave.draw(); }

// progress via SSE
function track(job) { return new Promise((res, rej) => { $('#progress').hidden = false; $('#bar').style.width = '4%'; $('#stage').textContent = 'Analysing the audio: tempo, beats, bars (a long clip takes about 45 s)…'; const es = new EventSource(`/api/jobs/${job}/events`);
  es.onmessage = m => { const j = JSON.parse(m.data); $('#bar').style.width = Math.max(4, j.progress * 100) + '%'; $('#stage').textContent = `${j.stage || 'Working'} · ${Math.round(j.progress * 100)}%`;
    if (j.done) { es.close(); setTimeout(() => $('#progress').hidden = true, 600); j.error ? rej(new Error(j.error)) : res(); } };
  es.onerror = () => { es.close(); $('#progress').hidden = true; rej(new Error('Lost the progress stream.')); }; }); }
async function addTrack(promise) {
  const lock = b => { $('#testpack').disabled = b; $('#upload').disabled = b; document.body.classList.toggle('loading', b); };
  lock(true);
  try { const r = await promise; await track(r.job_id); await refreshState(); bubble('chat', `Loaded **${r.track_id || ''}**.`); toast(`Loaded ${r.track_id || 'track'}`, 'ok'); showTab('edit'); }
  catch (e) { toast('Could not load: ' + e.message); bubble('error', 'Could not load the track: ' + e.message, 'error'); }
  finally { lock(false); }
}
$('#upload').onchange = e => { const f = e.target.files[0]; if (!f) return; const fd = new FormData(); fd.append('file', f); addTrack(api(`/sessions/${sid}/tracks`, { method: 'POST', body: fd })); };
$('#testpack').onchange = e => { const id = e.target.value; e.target.value = ''; if (id) addTrack(api(`/sessions/${sid}/tracks/testpack/${id}`, { method: 'POST' }).then(r => ({ ...r, track_id: id }))); };

function showSync(out) {
  const s = out.sync; if (!s) return; const f = out.files || {};
  $('#sync-out').innerHTML = `<table><tr><th>Tempo A</th><td>${s.tempo_a.toFixed(3)} BPM</td><th>Tempo B</th><td>${s.tempo_b.toFixed(3)} BPM</td></tr>
  <tr><th>playback rate (A/B)</th><td>${s.playback_rate.toFixed(4)}</td><th>stretch ratio (out/in)</th><td>${s.stretch_ratio.toFixed(4)}</td></tr>
  <tr><th>A start</th><td>bar ${s.a_start_bar} = ${s.a_start_s.toFixed(3)} s</td><th>B start</th><td>bar ${s.b_start_bar} = ${s.b_start_s.toFixed(3)} s</td></tr>
  <tr><th>offset</th><td>${s.offset_s.toFixed(3)} s</td><th>method</th><td>${esc(s.method)}</td></tr></table>
  ${(s.warnings || []).map(w => `<p class="muted">⚠ ${esc(w)}</p>`).join('')}
  ${['sync_mix', 'sync_split', 'sync_A', 'sync_B_stretched'].map(k => f[k] ? `<h3>${k}</h3><audio controls src="${f[k]}"></audio>` : '').join('')}
  <p class="muted small">sync_split: A left, B right — the fastest way to hear alignment.</p>`;
  showTab('sync');
}
$('#sync-go').onclick = async () => {
  const btn = $('#sync-go'); if (btn.disabled) return; btn.disabled = true; const label = btn.textContent; btn.textContent = 'Rendering… (about 10 s)'; $('#sync-out').innerHTML = '<p class="muted">Rendering the 60 s overlap, please wait…</p>';
  try { const out = await api(`/sessions/${sid}/sync`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ a: $('#sync-a').value, b: $('#sync-b').value, a_start_bar: +$('#sync-abar').value, b_start_bar: +$('#sync-bbar').value }) });
    if (out.kind === 'error') { toast(out.reply); bubble('error', out.reply, 'not applied'); return; } bubble('sync', out.reply, 'sync'); showSync(out); } catch (e) { toast(e.message); } finally { btn.disabled = false; btn.textContent = label; } };

async function showRecreate(out) {
  if (out.kind === 'error') return;
  const fr = $('#rec-frame'); fr.srcdoc = await (await fetch(`/api/sessions/${sid}/recreate/page?t=${Date.now()}`)).text();  // srcdoc: the sandboxed frame keeps its CSP and renders reliably
  if (out.recreate && out.recreate.track_id) $('#rec-orig').src = `/api/sessions/${sid}/tracks/${out.recreate.track_id}/audio`;
  $('#rec-dl').hidden = false; $('#rec-dl').href = `/api/sessions/${sid}/recreate/page`; $('#rec-dl').download = 'recreation.html';
  $('#rec-score').hidden = false; $('#rec-score').href = `/api/sessions/${sid}/recreate/score`; showTab('recreate');
}
$('#rec-go').onclick = async () => {
  const b = $('#rec-go'); if (b.disabled) return; const label = b.textContent;
  b.disabled = true; b.textContent = 'Recreating… (transcribing and building the page, up to a minute)';
  try { await send(`Recreate ${$('#rec-track').value} as a web page`); } finally { b.disabled = false; b.textContent = label; }
};

(async () => {
  await ensureSession();
  const tp = await api('/testpack'); tp.clips.forEach(c => { const o = document.createElement('option'); o.value = c.id; o.textContent = `${c.id} (${c.origin.toLowerCase()})`; $('#testpack').append(o); });
  await refreshState(S);
  bubble('chat', 'Load a clip (top right), then talk to me: **“Cut beat 16–32 and repeat it twice.”** Numbers in my replies come from code, not from the language model.');
})();
