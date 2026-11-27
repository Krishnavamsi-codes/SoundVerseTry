/* Beat Agent synth engine: score (beats) -> Web Audio synthesis (oscillators, filters, seeded noise only).
 * The same buildVoice() code runs on AudioContext (live) and OfflineAudioContext (renders). */
(function () {
  'use strict';
  function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  var db2g = function (db) { return Math.pow(10, db / 20); };
  var mtof = function (p) { return 440 * Math.pow(2, (p - 69) / 12); };
  var clamp = function (x, a, b) { return Math.min(b, Math.max(a, x)); };
  var EPS = 0.0008;
  var QUANTUM = 128;  // Web Audio render quantum (frames)
  // Oscillators/automation render differently depending on where a note starts inside a 128-frame render block,
  // so a loop whose length is not a whole number of blocks does not repeat identically (measured: a lone kick
  // loop-2 vs loop-3 +0.7 dB, vs -34 dB once the loop is block-aligned). Snap the loop length to whole blocks:
  // seconds-per-beat changes by < 0.02 % (< 65 frames per loop).
  function effSpb(score, bpm, sr) {
    var n = Math.max(QUANTUM, Math.round(score.loop_beats * 60 / bpm * sr / QUANTUM) * QUANTUM);
    return n / sr / score.loop_beats;
  }

  function makeNoise(ctx, seed) {
    var n = Math.floor(ctx.sampleRate * 2), buf = ctx.createBuffer(1, n, ctx.sampleRate), d = buf.getChannelData(0), r = mulberry32(seed);
    for (var i = 0; i < n; i++) d[i] = r() * 2 - 1;
    return buf;
  }
  function env(g, t, peak, decay, hold) {  // percussive: instant attack, exponential decay
    g.gain.setValueAtTime(peak, t);
    g.gain.exponentialRampToValueAtTime(Math.max(EPS, peak * 0.001), t + decay);
  }
  function noiseSrc(ctx, noise, when, idx, dur) {
    var s = ctx.createBufferSource(); s.buffer = noise;
    var off = mulberry32(idx * 7919 + 13)() * 0.9;
    s.start(when, off); s.stop(when + dur);
    return s;
  }
  var DRUM = {
    kick: function (ctx, out, t, vel, p) {
      var o = ctx.createOscillator(), g = ctx.createGain(); o.type = 'sine';
      o.frequency.setValueAtTime(p.start_hz, t); o.frequency.exponentialRampToValueAtTime(Math.max(20, p.base_hz), t + p.pitch_decay_s);
      env(g, t, vel * 1.0, p.amp_decay_s); o.connect(g); g.connect(out); o.start(t); o.stop(t + p.amp_decay_s + 0.05);
    },
    snare: function (ctx, out, t, vel, p, ctxd, idx) {
      var n = noiseSrc(ctx, ctxd.noise, t, idx, p.decay_s + 0.05), bp = ctx.createBiquadFilter(), g = ctx.createGain();
      bp.type = 'bandpass'; bp.frequency.value = p.noise_bp_hz; bp.Q.value = 0.7; env(g, t, vel * 0.9, p.decay_s);
      n.connect(bp); bp.connect(g); g.connect(out);
      var o = ctx.createOscillator(), g2 = ctx.createGain(); o.type = 'triangle';
      o.frequency.setValueAtTime(p.tone_hz * 1.3, t); o.frequency.exponentialRampToValueAtTime(p.tone_hz, t + 0.04);
      env(g2, t, vel * 0.6, p.decay_s * 0.7); o.connect(g2); g2.connect(out); o.start(t); o.stop(t + p.decay_s + 0.05);
    },
    hat: function (ctx, out, t, vel, p, ctxd, idx) {
      var n = noiseSrc(ctx, ctxd.noise, t, idx, p.decay_s + 0.05), hp = ctx.createBiquadFilter(), g = ctx.createGain();
      hp.type = 'highpass'; hp.frequency.value = p.hp_hz; env(g, t, vel * 0.5, p.decay_s);
      n.connect(hp); hp.connect(g); g.connect(out);
    }
  };
  function adsrGain(g, t, dur, peak, a, d, s, r) {
    var tEnd = t + Math.max(dur, a + 0.002);
    g.gain.setValueAtTime(EPS, t); g.gain.linearRampToValueAtTime(peak, t + a);
    g.gain.setTargetAtTime(Math.max(EPS, peak * s), t + a, Math.max(0.005, d / 3));
    g.gain.cancelScheduledValues(tEnd); g.gain.setValueAtTime(g.gain.value > 0 ? Math.max(EPS, peak * s) : EPS, tEnd);
    g.gain.setTargetAtTime(0.0001, tEnd, Math.max(0.004, r / 3));
    return tEnd + r * 2 + 0.02;
  }
  function pitchedVoice(ctx, out, t, dur, pitch, vel, syn, ctxd) {
    var f = mtof(pitch), o = ctx.createOscillator(), g = ctx.createGain(), peak = Math.pow(vel / 127, 1.4) * 0.5;
    var r = syn.release_s == null ? 0.08 : syn.release_s, end;
    if (syn.type === 'wavetable') {
      var h = syn.harmonics, re = new Float32Array(h.length + 1), im = new Float32Array(h.length + 1);
      for (var i = 0; i < h.length; i++) im[i + 1] = h[i];
      o.setPeriodicWave(ctx.createPeriodicWave(re, im)); o.frequency.value = f;
      end = adsrGain(g, t, dur, peak, syn.attack_s == null ? 0.005 : syn.attack_s, syn.decay_s || 0.4, syn.sustain == null ? 0.3 : syn.sustain, r);
      o.connect(g);
    } else {
      o.type = syn.osc || 'sawtooth'; o.frequency.value = f;
      var lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.Q.value = syn.resonance || 1;
      var base = clamp(syn.cutoff_hz || 800, 80, 12000), amt = syn.env_amount_hz || 0, dd = syn.decay_s || 0.2;
      lp.frequency.setValueAtTime(clamp(base + amt, 80, 16000), t); lp.frequency.exponentialRampToValueAtTime(base, t + Math.max(0.02, dd));
      end = adsrGain(g, t, dur, peak, syn.attack_s == null ? 0.005 : syn.attack_s, dd, syn.sustain == null ? 0.6 : syn.sustain, r);
      o.connect(lp); lp.connect(g);
    }
    g.connect(out); o.start(t); o.stop(end); return o;
  }
  function buildVoice(ctx, ctxd, track, note, when, idx, dur) {
    var out = ctxd.trackGain[track.id], vel = note.velocity / 127;
    if (track.kind === 'drums') {
      var ins = track.instruments[note.instrument]; if (!ins) return;
      DRUM[ins.synth](ctx, out, when, Math.pow(vel, 1.3), ins.params, ctxd, idx);
    } else pitchedVoice(ctx, out, when, dur, note.pitch, note.velocity, track.synth, ctxd);
  }
  function setupGraph(ctx, score) {
    var master = ctx.createGain(), comp = ctx.createDynamicsCompressor(), d = { noise: makeNoise(ctx, 0x5eed), trackGain: {}, master: master };
    master.gain.value = db2g(score.master && score.master.gain_db != null ? score.master.gain_db : -3);
    comp.threshold.value = -10; comp.knee.value = 10; comp.ratio.value = 4; comp.attack.value = 0.003; comp.release.value = 0.15;
    var post = ctx.createGain(); post.gain.value = 0.7;  // headroom after the compressor's automatic make-up gain: never clip
    master.connect(comp); comp.connect(post); post.connect(ctx.destination);
    score.tracks.forEach(function (t) { var g = ctx.createGain(); g.gain.value = t.mute ? 0 : db2g(t.gain_db || 0); g.connect(master); d.trackGain[t.id] = g; });
    return d;
  }
  function events(score) {
    var ev = [];
    score.tracks.forEach(function (t, ti) { t.notes.forEach(function (n, ni) { ev.push({ b: n.start_beat, ti: ti, n: n, ni: ni }); }); });
    ev.sort(function (a, b) { return a.b - b.b || a.ti - b.ti; });
    return ev;
  }
  function scheduleLoop(ctx, ctxd, score, ev, loopStart, spb, loopIdx) {
    var loopDur = score.loop_beats * spb;
    ev.forEach(function (e, k) {
      var tb = e.b * spb; if (tb >= loopDur - 1e-6) return;
      var track = score.tracks[e.ti], dur = Math.max(0.03, Math.min(e.n.duration_beats * spb, loopDur - tb));
      // snap to a whole sample: a fractional start makes buffer sources (noise) interpolate differently in every
      // loop when the loop length is not a whole number of samples, so loops would not repeat identically
      var when = Math.round((loopStart + tb) * ctx.sampleRate) / ctx.sampleRate;
      buildVoice(ctx, ctxd, track, e.n, when, k, dur);
    });
  }
  function wav16(buf) {
    var ch = buf.numberOfChannels, n = buf.length, sr = buf.sampleRate, out = new DataView(new ArrayBuffer(44 + n * ch * 2));
    function s(o, str) { for (var i = 0; i < str.length; i++) out.setUint8(o + i, str.charCodeAt(i)); }
    s(0, 'RIFF'); out.setUint32(4, 36 + n * ch * 2, true); s(8, 'WAVEfmt '); out.setUint32(16, 16, true); out.setUint16(20, 1, true);
    out.setUint16(22, ch, true); out.setUint32(24, sr, true); out.setUint32(28, sr * ch * 2, true); out.setUint16(32, ch * 2, true); out.setUint16(34, 16, true);
    s(36, 'data'); out.setUint32(40, n * ch * 2, true);
    var data = []; for (var c = 0; c < ch; c++) data.push(buf.getChannelData(c));
    for (var i = 0, o = 44; i < n; i++) for (c = 0; c < ch; c++, o += 2) out.setInt16(o, Math.round(clamp(data[c][i], -1, 1) * 32767), true);
    return new Uint8Array(out.buffer);
  }
  function b64(u8) { var s = '', ch = 0x8000; for (var i = 0; i < u8.length; i += ch) s += String.fromCharCode.apply(null, u8.subarray(i, i + ch)); return btoa(s); }

  var BA = window.BeatAgent = { score: null, bpm: null };
  BA.init = function (score) { BA.score = score; BA.bpm = score.tempo_bpm; };
  BA.renderOffline = function (opt) {
    opt = opt || {}; var loops = opt.loops || 1, sr = opt.sampleRate || 44100, score = BA.score, spb = effSpb(score, opt.bpm || BA.bpm, sr);
    var frames = Math.round(loops * score.loop_beats * spb * sr + (opt.tail || 0) * sr), ctx = new OfflineAudioContext(2, frames, sr);
    var d = setupGraph(ctx, score); if (opt.only) { score.tracks.forEach(function (t) { d.trackGain[t.id].gain.value = (t.id === opt.only) ? db2g(t.gain_db || 0) : 0; }); }
    var ev = events(score); for (var k = 0; k < loops; k++) scheduleLoop(ctx, d, score, ev, k * score.loop_beats * spb, spb, k);
    return ctx.startRendering().then(function (buf) { return { wavBase64: b64(wav16(buf)), frames: frames, sampleRate: sr }; });
  };
  // ---- live player
  var live = null;
  BA.play = function () {
    if (live) return; var Ctx = window.AudioContext || window.webkitAudioContext, ctx = new Ctx(); if (ctx.state === 'suspended') ctx.resume();
    var score = BA.score, d = setupGraph(ctx, score), ev = events(score), st = { ctx: ctx, d: d, k: 0, start: ctx.currentTime + 0.08, scheduled: -1 };
    // schedule one loop ahead so loops are seamless; tick keeps topping up
    st.timer = setInterval(function () {
      var spb = effSpb(score, BA.bpm, ctx.sampleRate), loopDur = score.loop_beats * spb;
      if (st.scheduled < 0 || ctx.currentTime + 0.12 >= st.start + st.k * loopDur) { st.scheduled = st.k; scheduleLoop(ctx, d, score, ev, st.start + st.k * loopDur, spb, st.k); st.k++; }
      var el = document.getElementById('loopctr'); if (el) el.textContent = 'loop ' + Math.max(1, Math.floor((ctx.currentTime - st.start) / loopDur) + 1);
    }, 25);
    live = st; BA._live = st; BA.syncMixer();
  };
  BA.stop = function () {
    if (!live) return; var st = live; live = null; clearInterval(st.timer);
    st.d.master.gain.cancelScheduledValues(st.ctx.currentTime); st.d.master.gain.setTargetAtTime(0, st.ctx.currentTime, 0.006);
    setTimeout(function () { st.ctx.close(); }, 120);
  };
  BA.playing = function () { return !!live; };
  BA.syncMixer = function () {
    if (!live) return; var solo = BA.score.tracks.filter(function (t) { return t.solo; }).length > 0;
    BA.score.tracks.forEach(function (t) { var on = solo ? !!t.solo : !t.mute; live.d.trackGain[t.id].gain.setTargetAtTime(on ? db2g(t.gain_db || 0) : 0, live.ctx.currentTime, 0.01); });
  };
  BA.version = '1.0';
})();
