// Waveform + beat grid, DAW style.
// - the static layer (peaks, grid, bar numbers, tempo changes, edited range) is drawn on a canvas only when the
//   data, zoom or size changes;
// - the playhead is a separate DOM element moved every animation frame (smooth 60 fps, no canvas redraw);
// - click or drag anywhere to scrub; hovering shows a cursor with bar.beat and time; Ctrl+wheel zooms around the cursor;
// - while playing the view can follow the playhead.
export class Waveform {
  constructor(canvas, wrap, onSeek) {
    this.c = canvas; this.wrap = wrap; this.ctx = canvas.getContext('2d');
    this.data = null; this.pps = null; this.fit = true; this.playhead = 0; this.highlight = null; this.onSeek = onSeek;
    this.follow = true; this.audio = null; this.onTick = null; this.raf = 0; this.dragging = false; this.pos = [];
    this.ph = el('div', 'playhead'); this.hover = el('div', 'hoverline'); this.tip = el('div', 'hovertip');
    wrap.append(this.ph, this.hover, this.tip);
    wrap.addEventListener('pointerdown', e => {
      if (!this.data || e.button !== 0 || e.target.closest('.hovertip')) return;
      // ignore clicks on the native scrollbar
      const r = wrap.getBoundingClientRect(); if (e.clientY > r.top + wrap.clientHeight) return;
      this.dragging = true; wrap.setPointerCapture(e.pointerId); this._seekFrom(e);
    });
    wrap.addEventListener('pointermove', e => { if (!this.data) return; if (this.dragging) this._seekFrom(e); this._hover(e); });
    const stop = e => { this.dragging = false; try { wrap.releasePointerCapture(e.pointerId); } catch { } };
    wrap.addEventListener('pointerup', stop); wrap.addEventListener('pointercancel', stop);
    wrap.addEventListener('pointerleave', () => { this.hover.style.display = 'none'; this.tip.style.display = 'none'; });
    wrap.addEventListener('wheel', e => {
      if (!this.data) return;
      if (e.ctrlKey || e.metaKey) { e.preventDefault(); this.zoom(e.deltaY < 0 ? 1.25 : 0.8, e.clientX); }
      else if (Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.shiftKey) this.pause = true;  // manual horizontal scroll: stop auto-follow briefly
    }, { passive: false });
    new ResizeObserver(() => this.draw()).observe(wrap);
    matchMedia('(prefers-color-scheme: dark)').addEventListener?.('change', () => this.draw());
  }
  attachAudio(audio) {
    this.audio = audio;
    const loop = () => { this.raf = 0; this._tick(); if (!audio.paused && !audio.ended) this.raf = requestAnimationFrame(loop); };
    const kick = () => { if (!this.raf) this.raf = requestAnimationFrame(loop); };
    audio.addEventListener('play', () => { this.pause = false; kick(); });
    ['seeked', 'timeupdate', 'loadedmetadata', 'pause', 'ended'].forEach(ev => audio.addEventListener(ev, () => { if (audio.paused) this._tick(); }));
  }
  _tick() { this.setPlayhead(this.audio ? this.audio.currentTime : this.playhead); }
  set(data) {
    this.data = data; this.pos = [];
    if (data) { let last = -1; data.beats.forEach((b, i) => { if (b.d) last = i; this.pos.push(last < 0 ? 0 : i - last + 1); }); }
    this.draw();
  }
  setHighlight(h) { this.highlight = h && h.beat_start != null ? h : null; }
  _pps() { return this.fit ? this.wrap.clientWidth / this.data.duration_s : this.pps; }
  zoom(f, clientX) {
    if (!this.data) return;
    const w = this.wrap, rect = w.getBoundingClientRect();
    const anchorX = clientX != null ? clientX - rect.left : w.clientWidth / 2;       // viewport x kept fixed
    const tAnchor = (w.scrollLeft + anchorX) / this._pps();
    const fitPps = w.clientWidth / this.data.duration_s;
    const next = Math.min(2000, this._pps() * f);
    if (next <= fitPps * 1.001) { this.fit = true; this.pps = null; } else { this.fit = false; this.pps = next; }
    this.draw();
    w.scrollLeft = this.fit ? 0 : Math.max(0, tAnchor * this._pps() - anchorX);
    this._tick();
  }
  _timeAt(e) { const r = this.c.getBoundingClientRect(); return Math.min(this.data.duration_s, Math.max(0, (e.clientX - r.left) / r.width * this.data.duration_s)); }
  _seekFrom(e) { this.pause = true; const t = this._timeAt(e); this.onSeek(t); this.setPlayhead(t); }
  _hover(e) {
    const t = this._timeAt(e), x = t * this._pps();
    this.hover.style.display = 'block'; this.hover.style.transform = `translateX(${x}px)`;
    const p = this.posAt(t);
    this.tip.textContent = `${p.bar ? `bar ${p.bar} · beat ${p.pos}` : 'before the grid'}  ·  ${fmt(t)}`;
    this.tip.style.display = 'block';
    const left = Math.min(Math.max(x + 8, this.wrap.scrollLeft + 4), this.wrap.scrollLeft + this.wrap.clientWidth - this.tip.offsetWidth - 4);
    this.tip.style.transform = `translateX(${left}px)`;
  }
  posAt(t) {
    const b = this.data && this.data.beats; if (!b || !b.length || t < b[0].t - 1e-6) return { bar: 0, pos: 0, i: -1 };
    let lo = 0, hi = b.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (b[m].t <= t) lo = m; else hi = m - 1; }
    return { bar: b[lo].bar, pos: this.pos[lo] || 1, i: lo };
  }
  setPlayhead(t) {
    this.playhead = t; if (!this.data) return;
    const pps = this._pps(), x = t * pps, w = this.wrap;
    this.ph.style.transform = `translateX(${x}px)`;
    if (!this.fit && this.follow && !this.pause && this.audio && !this.audio.paused) {
      const want = x - w.clientWidth * 0.35;                       // playhead sits ~1/3 in, like a DAW "follow"
      if (x < w.scrollLeft || x > w.scrollLeft + w.clientWidth * 0.7) w.scrollLeft = Math.max(0, want);
      else w.scrollLeft += (Math.max(0, want) - w.scrollLeft) * 0.15;
    }
    if (this.onTick) this.onTick(t, this.posAt(t));
  }
  draw() {
    const d = this.data; if (!d) return;
    const dpr = window.devicePixelRatio || 1, H = 190;
    const pps = this._pps();
    const W = Math.max(this.wrap.clientWidth, Math.ceil(d.duration_s * pps));
    this.c.style.width = W + 'px'; this.c.style.height = H + 'px';
    this.c.width = W * dpr; this.c.height = H * dpr;
    const g = this.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const css = getComputedStyle(document.body), fg = css.color, acc = css.getPropertyValue('--acc').trim() || '#4f6df5';
    const x = t => t * pps;
    // tempo segments shading (alternate)
    if (d.segments && d.segments.length > 1) d.segments.forEach((s, i) => { g.fillStyle = i % 2 ? 'rgba(84,162,75,.10)' : 'rgba(76,120,168,.08)'; g.fillRect(x(s.s), 0, x(s.e) - x(s.s), H); });
    // bar banding (alternate bars, like a DAW grid)
    if (pps > 6) { const downs = d.beats.filter(b => b.d); g.fillStyle = 'rgba(128,134,160,.07)';
      downs.forEach((b, i) => { if (i % 2) { const end = i + 1 < downs.length ? downs[i + 1].t : d.duration_s; g.fillRect(x(b.t), 18, x(end) - x(b.t), H - 18); } }); }
    // highlight
    if (this.highlight && d.beats.length) {
      const lo = Math.min(this.highlight.beat_start, d.beats.length - 1), hi = Math.min(this.highlight.beat_end, d.beats.length - 1);
      const hs = this.highlight.t_start ?? d.beats[lo].t, he = this.highlight.t_end ?? d.beats[hi].t;  // seconds when known (covers a fade to the file end)
      g.fillStyle = 'rgba(245,133,24,.28)'; g.fillRect(x(hs), 0, x(he) - x(hs), H);
    }
    // peaks
    const n = d.min.length, mid = H / 2 + 6, amp = (H - 34) / 2;
    g.fillStyle = '#4c78a8';
    for (let px = 0; px < W; px++) {
      const k = Math.min(n - 1, Math.floor(px / W * n));
      const lo = d.min[k], hi = d.max[k];
      g.fillRect(px, mid - hi * amp, 1, Math.max(1, (hi - lo) * amp));
    }
    // extrapolated beats (dotted, guessed)
    g.strokeStyle = '#999'; g.setLineDash([2, 4]); g.lineWidth = 1;
    (d.extrapolated || []).forEach(t => { g.beginPath(); g.moveTo(x(t), 14); g.lineTo(x(t), H); g.stroke(); });
    g.setLineDash([]);
    // beats
    d.beats.forEach(b => {
      g.strokeStyle = b.d ? '#e45756' : 'rgba(150,155,170,.7)'; g.lineWidth = b.d ? 1.4 : 0.6;
      if (!b.d && pps < 4) return;
      g.beginPath(); g.moveTo(x(b.t), b.d ? 12 : 18); g.lineTo(x(b.t), H); g.stroke();
    });
    // bar numbers (every 4th, or every bar when zoomed in)
    g.fillStyle = fg; g.font = '10px system-ui'; g.lineWidth = 1;
    const every = pps > 60 ? 1 : pps > 25 ? 2 : pps > 10 ? 4 : pps > 5 ? 8 : 16;
    d.beats.forEach(b => { if (b.d && b.bar >= 1 && (b.bar - 1) % every === 0) g.fillText(String(b.bar), x(b.t) + 3, 10); });
    // tempo-change markers
    (d.tempo_changes || []).forEach(c => { g.strokeStyle = '#54a24b'; g.lineWidth = 2.5; g.beginPath(); g.moveTo(x(c.t), 0); g.lineTo(x(c.t), H); g.stroke();
      g.fillStyle = '#54a24b'; g.fillText(`${c.from.toFixed(1)}→${c.to.toFixed(1)} BPM`, x(c.t) + 4, H - 4); });
    this.ph.style.setProperty('--acc-ph', acc);
    this.setPlayhead(this.playhead);
  }
}
function el(tag, cls) { const d = document.createElement(tag); d.className = cls; return d; }
const fmt = t => `${Math.floor(t / 60)}:${(t % 60).toFixed(3).padStart(6, '0')}`;
