// Waveform canvas: peaks + beat grid + bar numbers + tempo segments + highlight + playhead.
export class Waveform {
  constructor(canvas, wrap, onSeek) {
    this.c = canvas; this.wrap = wrap; this.ctx = canvas.getContext('2d');
    this.data = null; this.pps = null; this.fit = true; this.playhead = 0; this.highlight = null; this.onSeek = onSeek;
    canvas.addEventListener('click', e => {
      if (!this.data) return;
      const r = canvas.getBoundingClientRect();
      this.onSeek(((e.clientX - r.left) / r.width) * this.data.duration_s);
    });
    new ResizeObserver(() => this.draw()).observe(wrap);
  }
  set(data) { this.data = data; this.draw(); }
  setHighlight(h, data) { this.highlight = h && h.beat_start != null ? h : null; }
  zoom(f) { if (!this.data) return; const base = this.pps || this.wrap.clientWidth / this.data.duration_s; this.pps = Math.max(2, base * f); this.fit = false; this.draw(); }
  setPlayhead(t) { this.playhead = t; this.draw(true); if (!this.fit) { const x = t * this.pps; const w = this.wrap; if (x < w.scrollLeft || x > w.scrollLeft + w.clientWidth - 40) w.scrollLeft = Math.max(0, x - 60); } }
  draw() {
    const d = this.data; if (!d) return;
    const dpr = window.devicePixelRatio || 1, H = 190;
    const pps = this.fit ? this.wrap.clientWidth / d.duration_s : this.pps;
    const W = Math.max(this.wrap.clientWidth, Math.ceil(d.duration_s * pps));
    this.c.style.width = W + 'px'; this.c.style.height = H + 'px';
    this.c.width = W * dpr; this.c.height = H * dpr;
    const g = this.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const css = getComputedStyle(document.body);
    const x = t => t * pps;
    // tempo segments shading (alternate)
    if (d.segments && d.segments.length > 1) d.segments.forEach((s, i) => { g.fillStyle = i % 2 ? 'rgba(84,162,75,.10)' : 'rgba(76,120,168,.08)'; g.fillRect(x(s.s), 0, x(s.e) - x(s.s), H); });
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
    g.strokeStyle = '#999'; g.setLineDash([2, 4]);
    (d.extrapolated || []).forEach(t => { g.beginPath(); g.moveTo(x(t), 14); g.lineTo(x(t), H); g.stroke(); });
    g.setLineDash([]);
    // beats
    d.beats.forEach(b => {
      g.strokeStyle = b.d ? '#e45756' : 'rgba(150,155,170,.7)'; g.lineWidth = b.d ? 1.4 : 0.6;
      if (!b.d && pps < 4) return;
      g.beginPath(); g.moveTo(x(b.t), b.d ? 12 : 18); g.lineTo(x(b.t), H); g.stroke();
    });
    // bar numbers (every 4th, or every bar when zoomed in)
    g.fillStyle = css.color; g.font = '10px system-ui'; g.lineWidth = 1;
    const every = pps > 60 ? 1 : pps > 25 ? 2 : pps > 10 ? 4 : pps > 5 ? 8 : 16;
    d.beats.forEach(b => { if (b.d && b.bar >= 1 && (b.bar - 1) % every === 0) g.fillText(String(b.bar), x(b.t) + 3, 10); });
    // tempo-change markers
    (d.tempo_changes || []).forEach(c => { g.strokeStyle = '#54a24b'; g.lineWidth = 2.5; g.beginPath(); g.moveTo(x(c.t), 0); g.lineTo(x(c.t), H); g.stroke();
      g.fillStyle = '#54a24b'; g.fillText(`${c.from.toFixed(1)}→${c.to.toFixed(1)} BPM`, x(c.t) + 4, H - 4); });
    // playhead
    g.strokeStyle = css.getPropertyValue('--acc') || '#2f6fed'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(x(this.playhead), 0); g.lineTo(x(this.playhead), H); g.stroke();
  }
}
