const state = {
  modelType: "CNN",
  vectorType: "ALL",
  models: [],
  samples: [],
  phrases: [],
  phraseIdx: 0,
  isRecording: false,
  isRevving: false,
  isPlayingAudio: false,
  loadedAudioUrl: null,
  audioCtx: null,
  analyser: null,
  dataArray: null,
  playerCtx: null,
  playerAnalyser: null,
  mediaStream: null,
  processor: null,
  recordedBuffers: [],
  recordSampleRate: 44100,
  bass: 0,
  mid: 0,
  pulse: 0,
  prevEnergy: 0,
  prevWaveEnergy: 0,
  waveCooldown: 0,
  flameIntensity: 0,
  flames: [],
  sparks: [],
  ripples: [],
  soundParticles: [],
};

const SPEAKER_SOURCES = [
  { x: 0.411, y: 0.579, r0: 0.028, rMax: 0.145, band: "bass" },
  { x: 0.5025, y: 0.580, r0: 0.035, rMax: 0.195, band: "bass" },
  { x: 0.594, y: 0.579, r0: 0.028, rMax: 0.145, band: "bass" },
  { x: 0.213, y: 0.651, r0: 0.022, rMax: 0.115, band: "mid" },
  { x: 0.787, y: 0.651, r0: 0.022, rMax: 0.115, band: "mid" },
];

const PLAY_SVG = `<svg viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><polygon points="6,4 20,12 6,20"></polygon></svg>`;
const PAUSE_SVG = `<svg viewBox="0 0 24 24" width="13" height="13" fill="currentColor" aria-hidden="true"><rect x="6" y="4" width="4.5" height="16" rx="1"></rect><rect x="13.5" y="4" width="4.5" height="16" rx="1"></rect></svg>`;

const EXHAUST_PIPES = [
  { x: 0.4070, y: 0.8115, dirX: -0.22, bank: 0 },
  { x: 0.4355, y: 0.8115, dirX: -0.08, bank: 0 },
  { x: 0.5765, y: 0.8115, dirX: 0.08, bank: 1 },
  { x: 0.6035, y: 0.8115, dirX: 0.22, bank: 1 },
];

const EMO_UI = {
  Neutral: { code: "NEU", neonName: "Neón Cian Hielo" },
  Felicidad: { code: "FEL", neonName: "Neón Verde Esmeralda" },
  Tristeza: { code: "TRI", neonName: "Neón Azul Profundo" },
  Enojo: { code: "ENO", neonName: "Neón Rojo Carmesí" },
};

const MIC_SVG = `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"></rect><path d="M5 10a7 7 0 0 0 14 0"></path><line x1="12" y1="19" x2="12" y2="22"></line></svg>`;
const STOP_SVG = `<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"></rect></svg>`;

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

function toast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove("show"), 2800);
}

function syncFlameCanvasSize(fCanvas) {
  const rect = fCanvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (fCanvas.width !== w || fCanvas.height !== h) {
    fCanvas.width = w;
    fCanvas.height = h;
  }
}

function spawnBackfireBurst(W, H, power, bankMask = -1) {
  const baseRadius = W * 0.0105;
  EXHAUST_PIPES.forEach((pipe, idx) => {
    if (bankMask !== -1 && pipe.bank !== bankMask) return;
    const px = pipe.x * W;
    const py = pipe.y * H;

    const count = Math.ceil(3 + power * 5);
    for (let i = 0; i < count; i++) {
      const spread = (Math.random() - 0.5) * 0.9;
      const speed = (0.7 + Math.random() * 1.4) * (W * 0.0028) * (0.65 + power);
      state.flames.push({
        x: px + (Math.random() - 0.5) * baseRadius * 0.45,
        y: py + (Math.random() - 0.5) * baseRadius * 0.35,
        vx: (pipe.dirX + spread * 0.55) * speed,
        vy: (0.65 + Math.random() * 0.65) * speed,
        size: baseRadius * (0.72 + Math.random() * 0.78) * (0.8 + power * 0.45),
        growth: baseRadius * (0.045 + Math.random() * 0.05),
        life: 1.0,
        decay: 0.055 + Math.random() * 0.045,
        turbulence: (Math.random() - 0.5) * 1.8,
        hotBlue: i === 0 && power > 0.45,
        pipeIdx: idx,
      });
    }

    if (power > 0.52) {
      const sparkCount = Math.floor((power - 0.45) * 9);
      for (let s = 0; s < sparkCount; s++) {
        const ang = Math.PI * 0.5 + pipe.dirX * 0.6 + (Math.random() - 0.5) * 1.15;
        const spd = (W * 0.0045) * (0.7 + Math.random() * 1.35) * power;
        state.sparks.push({
          x: px,
          y: py,
          px,
          py,
          vx: Math.cos(ang) * spd,
          vy: Math.sin(ang) * spd * 0.75,
          gravity: H * 0.00028,
          floorY: H * (0.895 + Math.random() * 0.04),
          life: 1.0,
          decay: 0.032 + Math.random() * 0.035,
        });
      }
    }
  });
}

function updateAndDrawFlames(fCanvas, fCtx, lowEnergy, crackleEnergy) {
  syncFlameCanvasSize(fCanvas);
  const W = fCanvas.width;
  const H = fCanvas.height;
  fCtx.clearRect(0, 0, W, H);

  if (state.isRevving) {
    const delta = Math.max(0, lowEnergy - state.prevEnergy);

    const burstSignal = delta * 3.1 + crackleEnergy * 1.15 + Math.max(0, lowEnergy - 0.42) * 0.85;

    if (burstSignal > 0.24) {
      const power = Math.min(1.15, burstSignal);

      const mask = power > 0.62 ? -1 : (Math.random() > 0.5 ? 0 : 1);
      spawnBackfireBurst(W, H, power, mask);
      state.flameIntensity = Math.max(state.flameIntensity, Math.min(1, power));
    }
  }
  state.prevEnergy = lowEnergy;
  state.flameIntensity *= 0.86;

  if (!state.flames.length && !state.sparks.length && state.flameIntensity < 0.02) {
    return;
  }

  fCtx.save();
  fCtx.globalCompositeOperation = "lighter";

  if (state.flameIntensity > 0.04) {
    const flashAlpha = state.flameIntensity * 0.42;
    [0.421, 0.590].forEach((cx) => {
      const gx = cx * W;
      const gy = 0.885 * H;
      const rx = W * 0.11;
      fCtx.save();
      fCtx.translate(gx, gy);
      fCtx.scale(1, 0.34);
      const gFloor = fCtx.createRadialGradient(0, 0, 0, 0, 0, rx);
      gFloor.addColorStop(0, `rgba(255, 155, 50, ${flashAlpha.toFixed(3)})`);
      gFloor.addColorStop(0.45, `rgba(255, 80, 15, ${(flashAlpha * 0.5).toFixed(3)})`);
      gFloor.addColorStop(1, "rgba(255, 40, 0, 0)");
      fCtx.fillStyle = gFloor;
      fCtx.beginPath();
      fCtx.arc(0, 0, rx, 0, Math.PI * 2);
      fCtx.fill();
      fCtx.restore();
    });

    const nozzleR = W * 0.0125;
    EXHAUST_PIPES.forEach((p) => {
      const nx = p.x * W;
      const ny = p.y * H;
      const ng = fCtx.createRadialGradient(nx, ny, 0, nx, ny, nozzleR);
      ng.addColorStop(0, `rgba(220, 242, 255, ${(state.flameIntensity * 0.85).toFixed(3)})`);
      ng.addColorStop(0.32, `rgba(96, 165, 250, ${(state.flameIntensity * 0.65).toFixed(3)})`);
      ng.addColorStop(0.68, `rgba(251, 146, 60, ${(state.flameIntensity * 0.4).toFixed(3)})`);
      ng.addColorStop(1, "rgba(239, 68, 68, 0)");
      fCtx.fillStyle = ng;
      fCtx.beginPath();
      fCtx.arc(nx, ny, nozzleR, 0, Math.PI * 2);
      fCtx.fill();
    });
  }

  for (let i = state.flames.length - 1; i >= 0; i--) {
    const f = state.flames[i];
    f.x += f.vx + Math.sin(f.life * 14 + f.turbulence) * (W * 0.0007);
    f.y += f.vy;
    f.vx *= 0.94;
    f.vy *= 0.93;
    f.size += f.growth;
    f.life -= f.decay;

    if (f.life <= 0) {
      state.flames.splice(i, 1);
      continue;
    }

    const alpha = Math.pow(f.life, 1.35);
    const r = f.size;
    const grad = fCtx.createRadialGradient(f.x, f.y - r * 0.12, r * 0.04, f.x, f.y, r);

    if (f.hotBlue && f.life > 0.55) {

      grad.addColorStop(0, `rgba(255, 255, 255, ${(alpha * 0.95).toFixed(3)})`);
      grad.addColorStop(0.26, `rgba(96, 185, 255, ${(alpha * 0.82).toFixed(3)})`);
      grad.addColorStop(0.6, `rgba(255, 145, 35, ${(alpha * 0.45).toFixed(3)})`);
      grad.addColorStop(1, "rgba(220, 38, 38, 0)");
    } else {

      grad.addColorStop(0, `rgba(255, 252, 220, ${(alpha * 0.92).toFixed(3)})`);
      grad.addColorStop(0.24, `rgba(253, 210, 65, ${(alpha * 0.80).toFixed(3)})`);
      grad.addColorStop(0.55, `rgba(249, 115, 22, ${(alpha * 0.55).toFixed(3)})`);
      grad.addColorStop(0.82, `rgba(220, 38, 38, ${(alpha * 0.24).toFixed(3)})`);
      grad.addColorStop(1, "rgba(127, 29, 29, 0)");
    }

    fCtx.save();
    fCtx.translate(f.x, f.y);

    const angle = Math.atan2(f.vy, f.vx) - Math.PI * 0.5;
    fCtx.rotate(angle * 0.35);
    fCtx.scale(0.86, 1.28);
    fCtx.fillStyle = grad;
    fCtx.beginPath();
    fCtx.arc(0, 0, r, 0, Math.PI * 2);
    fCtx.fill();
    fCtx.restore();
  }

  fCtx.lineCap = "round";
  for (let i = state.sparks.length - 1; i >= 0; i--) {
    const s = state.sparks[i];
    s.px = s.x;
    s.py = s.y;
    s.x += s.vx;
    s.y += s.vy;
    s.vy += s.gravity;
    if (s.y >= s.floorY && s.vy > 0) {
      s.y = s.floorY;
      s.vy *= -0.42;
      s.vx *= 0.78;
    }
    s.life -= s.decay;
    if (s.life <= 0) {
      state.sparks.splice(i, 1);
      continue;
    }
    fCtx.strokeStyle = `rgba(255, ${Math.round(170 + s.life * 80)}, ${Math.round(60 + s.life * 140)}, ${s.life.toFixed(3)})`;
    fCtx.lineWidth = Math.max(1, W * 0.0014 * s.life);
    fCtx.beginPath();
    fCtx.moveTo(s.px, s.py);
    fCtx.lineTo(s.x, s.y);
    fCtx.stroke();
  }

  fCtx.restore();
}

function spawnSoundwaveRipples(W, H, bass, mid) {
  SPEAKER_SOURCES.forEach((spk, idx) => {
    const level = spk.band === "bass" ? bass : mid;
    if (level < 0.06) return;
    const isCenter = idx === 1;
    state.ripples.push({
      x: spk.x * W,
      y: spk.y * H,
      r: spk.r0 * W,
      maxR: spk.rMax * W * (0.78 + level * 0.55),
      speed: W * (isCenter ? 0.0044 : 0.0036) * (0.85 + level * 0.7),
      life: 1.0,
      decay: isCenter ? 0.018 : 0.022,
      lineWidth: (isCenter ? 3.0 : 2.1) * (0.8 + level * 0.9),
      bright: isCenter || level > 0.35,
    });

    if (idx < 3) {
      const pCount = Math.max(1, Math.round(level * 4));
      for (let i = 0; i < pCount; i++) {
        const angle = -Math.PI * 0.5 + (Math.random() - 0.5) * 2.4;
        const speed = W * (0.0012 + Math.random() * 0.0022) * (0.65 + level);
        state.soundParticles.push({
          x: spk.x * W + (Math.random() - 0.5) * spk.r0 * W * 1.1,
          y: spk.y * H + (Math.random() - 0.5) * spk.r0 * W * 1.1,
          vx: Math.cos(angle) * speed,
          vy: Math.sin(angle) * speed - W * 0.0004,
          size: W * (0.0016 + Math.random() * 0.0022) * (0.8 + level * 0.6),
          life: 1.0,
          decay: 0.02 + Math.random() * 0.022,
        });
      }
    }
  });
}

function updateAndDrawSoundwaves(sCanvas, sCtx, bass, mid) {
  if (!sCanvas || !sCtx) return;
  syncFlameCanvasSize(sCanvas);
  const W = sCanvas.width;
  const H = sCanvas.height;
  sCtx.clearRect(0, 0, W, H);

  if (state.waveCooldown > 0) state.waveCooldown -= 1;

  if (state.isPlayingAudio) {
    const energy = bass * 0.65 + mid * 0.35;
    const delta = Math.max(0, energy - state.prevWaveEnergy);
    const shouldBurst = (delta > 0.035 && state.waveCooldown <= 0) || (energy > 0.07 && state.waveCooldown <= 0);
    if (shouldBurst) {
      spawnSoundwaveRipples(W, H, Math.max(bass, 0.14), Math.max(mid, 0.12));
      state.waveCooldown = delta > 0.08 ? 6 : 13;
    }
    state.prevWaveEnergy = energy;
  } else {
    state.prevWaveEnergy = 0;
  }

  if (!state.ripples.length && !state.soundParticles.length) return;

  const rgb = getComputedStyle(document.body).getPropertyValue("--neon-rgb").trim() || "168, 85, 247";

  sCtx.save();
  sCtx.globalCompositeOperation = "lighter";

  for (let i = state.ripples.length - 1; i >= 0; i--) {
    const rp = state.ripples[i];
    rp.r += rp.speed;
    rp.life -= rp.decay;
    if (rp.life <= 0 || rp.r >= rp.maxR) {
      state.ripples.splice(i, 1);
      continue;
    }
    const alpha = Math.pow(rp.life, 1.45) * (rp.bright ? 0.78 : 0.52);
    sCtx.beginPath();
    sCtx.arc(rp.x, rp.y, rp.r, 0, Math.PI * 2);
    sCtx.strokeStyle = `rgba(${rgb}, ${alpha.toFixed(3)})`;
    sCtx.lineWidth = Math.max(1, rp.lineWidth * rp.life);
    sCtx.shadowColor = `rgba(${rgb}, ${Math.min(1, alpha * 1.2).toFixed(3)})`;
    sCtx.shadowBlur = 14;
    sCtx.stroke();

    if (rp.bright && rp.life > 0.45) {
      sCtx.beginPath();
      sCtx.arc(rp.x, rp.y, rp.r * 0.97, 0, Math.PI * 2);
      sCtx.strokeStyle = `rgba(255, 255, 255, ${(alpha * 0.42).toFixed(3)})`;
      sCtx.lineWidth = Math.max(0.8, rp.lineWidth * 0.4 * rp.life);
      sCtx.stroke();
    }
  }

  sCtx.shadowBlur = 10;
  for (let i = state.soundParticles.length - 1; i >= 0; i--) {
    const pt = state.soundParticles[i];
    pt.x += pt.vx;
    pt.y += pt.vy;
    pt.vx *= 0.97;
    pt.vy *= 0.97;
    pt.life -= pt.decay;
    if (pt.life <= 0) {
      state.soundParticles.splice(i, 1);
      continue;
    }
    const a = Math.pow(pt.life, 1.3) * 0.85;
    sCtx.fillStyle = `rgba(${rgb}, ${a.toFixed(3)})`;
    sCtx.beginPath();
    sCtx.arc(pt.x, pt.y, pt.size * pt.life, 0, Math.PI * 2);
    sCtx.fill();
  }

  sCtx.restore();
}

function formatAudioTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function updateAudioPlayerUI() {
  const player = $("#audioPlayer");
  const btn = $("#btnTogglePlay");
  const fill = $("#audioProgressFill");
  const timeEl = $("#audioTimeLabel");
  if (!player) return;

  const playing = !player.paused && !player.ended && !!player.src;
  state.isPlayingAudio = playing;
  document.body.classList.toggle("audio-playing", playing);
  if (btn) btn.innerHTML = playing ? PAUSE_SVG : PLAY_SVG;

  if (fill && Number.isFinite(player.duration) && player.duration > 0) {
    const pct = Math.min(100, Math.max(0, (player.currentTime / player.duration) * 100));
    fill.style.width = `${pct.toFixed(1)}%`;
  }
  if (timeEl) {
    timeEl.textContent = formatAudioTime(player.currentTime);
  }
}

function ensureAudioPlayerGraph() {
  const player = $("#audioPlayer");
  if (!player || state.playerConnected) return;

  player.addEventListener("play", () => {
    if (state.playerCtx && state.playerCtx.state === "suspended") {
      state.playerCtx.resume().catch(() => {});
    }
    if (state.playerAnalyser) {
      state.analyser = state.playerAnalyser;
      state.dataArray = new Uint8Array(state.playerAnalyser.frequencyBinCount);
    }
    state.pulse = Math.max(state.pulse, 0.78);
    updateAudioPlayerUI();
  });

  player.addEventListener("timeupdate", updateAudioPlayerUI);

  const onStop = () => {
    if (!state.isRecording && !state.isRevving) state.analyser = null;
    updateAudioPlayerUI();
  };
  player.addEventListener("pause", onStop);
  player.addEventListener("ended", () => {
    const fill = $("#audioProgressFill");
    if (fill) fill.style.width = "100%";
    onStop();
  });

  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const pCtx = new Ctx();
    const pSrc = pCtx.createMediaElementSource(player);
    const pAn = pCtx.createAnalyser();
    pAn.fftSize = 128;
    pAn.smoothingTimeConstant = 0.78;
    pSrc.connect(pAn);
    pAn.connect(pCtx.destination);
    state.playerCtx = pCtx;
    state.playerAnalyser = pAn;
  } catch (err) {
    console.warn("AudioContext fallback:", err);
  }

  state.playerConnected = true;
}

function playLoadedAudio(blob, autoPlay = true) {
  const player = $("#audioPlayer");
  if (!player || !blob) return;

  if (state.isRevving) stopRevSound();
  ensureAudioPlayerGraph();

  if (state.loadedAudioUrl) {
    URL.revokeObjectURL(state.loadedAudioUrl);
    state.loadedAudioUrl = null;
  }

  const url = URL.createObjectURL(blob);
  state.loadedAudioUrl = url;
  player.src = url;
  player.currentTime = 0;

  const bar = $("#audioPlayerBar");
  if (bar) bar.hidden = false;
  const fill = $("#audioProgressFill");
  if (fill) fill.style.width = "0%";

  if (autoPlay) {
    state.pulse = 0.85;
    player.play().catch(() => {
      updateAudioPlayerUI();
      toast("Toca ▶ en el panel para reproducir el audio en el BMW");
    });
  } else {
    updateAudioPlayerUI();
  }
}

function startRenderLoop() {
  const canvas = $("#waveCanvas");
  const ctx = canvas.getContext("2d");
  const fCanvas = $("#flameCanvas");
  const fCtx = fCanvas.getContext("2d");
  const sCanvas = $("#soundwaveCanvas");
  const sCtx = sCanvas ? sCanvas.getContext("2d") : null;
  const bars = 18;
  let t = 0;

  function tick() {
    t += 0.065;
    let energy = 0;
    let crackle = 0;
    const vals = new Array(bars).fill(0);

    if (state.analyser && state.dataArray) {
      state.analyser.getByteFrequencyData(state.dataArray);
      const step = Math.max(1, Math.floor(state.dataArray.length / bars));
      let lowSum = 0;
      let highSum = 0;
      for (let i = 0; i < bars; i++) {
        const v = state.dataArray[i * step] / 255;
        vals[i] = v;
        if (i < 6) lowSum += v;
        if (i >= 6 && i < 15) highSum += v;
      }
      energy = lowSum / 6;
      crackle = highSum / 9;
    } else {
      for (let i = 0; i < bars; i++) {
        const idleWave = 0.16 + 0.1 * Math.sin(t + i * 0.5);
        vals[i] = Math.min(1, idleWave + state.pulse * (0.5 + 0.5 * Math.cos(i * 0.55)));
      }
      energy = state.pulse;
      crackle = state.pulse * 0.6;
    }

    state.pulse *= 0.92;
    state.bass = state.bass * 0.74 + energy * 0.26;
    state.mid = state.mid * 0.76 + crackle * 0.24;
    document.documentElement.style.setProperty("--bass", state.bass.toFixed(3));
    document.documentElement.style.setProperty("--mid", state.mid.toFixed(3));

    updateAndDrawSoundwaves(sCanvas, sCtx, state.bass, state.mid);
    updateAndDrawFlames(fCanvas, fCtx, energy, crackle);

    const scene = $("#bmwScene");
    if (state.isRevving && state.bass > 0.34) {
      const amp = (state.bass - 0.3) * 4.5;
      const dx = (Math.random() - 0.5) * amp;
      const dy = (Math.random() - 0.5) * amp;
      scene.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0)`;
    } else if (state.isPlayingAudio && state.bass > 0.28) {
      const amp = Math.min(2.6, (state.bass - 0.24) * 3.0);
      const dx = (Math.random() - 0.5) * amp;
      const dy = (Math.random() - 0.5) * amp * 0.7;
      scene.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0)`;
    } else if (scene.style.transform) {
      scene.style.transform = "";
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const hex = getComputedStyle(document.body).getPropertyValue("--neon-hex").trim() || "#a855f7";
    const core = getComputedStyle(document.body).getPropertyValue("--neon-core").trim() || "#ffffff";
    const w = canvas.width / bars;

    for (let i = 0; i < bars; i++) {
      const h = Math.max(3, vals[i] * (canvas.height - 6));
      const x = i * w + 2;
      const y = canvas.height - h;
      ctx.fillStyle = hex;
      ctx.globalAlpha = state.isPlayingAudio ? 0.94 : 0.85;
      ctx.fillRect(x, y, Math.max(2, w - 4), h);
      if (state.isPlayingAudio && vals[i] > 0.15) {
        ctx.fillStyle = core;
        ctx.globalAlpha = 0.95;
        ctx.fillRect(x, Math.max(0, y - 2), Math.max(2, w - 4), 2);
      }
    }

    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

async function initData() {
  try {
    const [mRes, rRes, cRes] = await Promise.all([
      fetch("/api/models").then((r) => r.json()),
      fetch("/api/ravdess/samples").then((r) => r.json()),
      fetch("/api/corpus/assets").then((r) => r.json()),
    ]);

    state.models = mRes.models || [];
    state.samples = rRes.samples || [];

    const hasSamples = rRes.enabled !== false && state.samples.length > 0;
    const btnRandom = $("#btnRandomRavdess");
    const btnOpenCorpus = $("#btnOpenCorpus");
    const tabSamplesBtn = document.querySelector('.mtab[data-tab="tabSamples"]');
    const tabPlotsBtn = document.querySelector('.mtab[data-tab="tabPlots"]');
    const tabSamplesView = $("#tabSamples");
    const tabPlotsView = $("#tabPlots");

    if (!hasSamples) {
      if (btnRandom) btnRandom.hidden = true;
      if (btnOpenCorpus) btnOpenCorpus.textContent = "Gráficas";
      if (tabSamplesBtn) tabSamplesBtn.hidden = true;
      if (tabSamplesView) tabSamplesView.classList.remove("active");
      if (tabPlotsBtn) tabPlotsBtn.classList.add("active");
      if (tabPlotsView) tabPlotsView.classList.add("active");
    }

    renderModelsModal();
    if (hasSamples) renderSamples("ALL");
    renderPlots(cRes.assets || []);
  } catch (e) {
    console.error(e);
  }
}

function setEmotionNeon(emotion) {
  document.body.dataset.emotion = emotion;
  state.pulse = emotion === "Enojo" ? 1.0 : 0.75;
}

function renderPrediction(data) {
  const p = data.primary;
  const emo = p.predicted_emotion;
  const info = EMO_UI[emo] || { code: "VOZ", neonName: "Neón Activo" };
  const confPct = Math.round(p.confidence * 100);

  setEmotionNeon(emo);

  $("#monEmotion").textContent = emo.toUpperCase();
  $("#monConf").textContent = `${confPct}%`;

  $("#emoTitle").textContent = emo;
  $("#emoBigPct").textContent = `${confPct}%`;
  $("#hudModelBadge").textContent = `${p.model_type} · ${p.vector_type}`;

  if (data.real_emotion) {
    const hit = data.real_emotion === emo ? "Coincide con RAVDESS" : `Real en RAVDESS: ${data.real_emotion}`;
    $("#emoSubtitle").textContent = `${info.neonName} · ${hit}`;
  } else {
    $("#emoSubtitle").textContent = `${info.neonName} · ${data.source} (${data.audio.duration_sec}s)`;
  }

  $$("#probPills .prob-row").forEach((el) => {
    const cls = el.dataset.emo;
    const val = Math.round((p.probabilities[cls] || 0) * 100);
    el.querySelector(".ppct").textContent = `${val}%`;
    const fill = el.querySelector(".pfill");
    if (fill) fill.style.width = `${val}%`;
    el.classList.toggle("winner", cls === emo);
  });

  $("#ensVecLabel").textContent = state.vectorType;
  if (data.ensemble?.models) {
    $("#ensembleContent").innerHTML = data.ensemble.models
      .map(
        (m) => `
        <div class="ens-row">
          <b>${m.model_type}</b>
          <span>${m.predicted_emotion}</span>
          <span>${Math.round(m.confidence * 100)}%</span>
        </div>`
      )
      .join("");
  }

  if (data.features) {
    $("#valF0").textContent = `${data.features.f0_promedio} Hz`;
    $("#valRms").textContent = data.features.rms_promedio;
    $("#valHnr").textContent = `${data.features.hnr} dB`;
    $("#valJitter").textContent = data.features.jitter;
  }
}

function encodeWav(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF");
  v.setUint32(4, 36 + samples.length * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true);
  v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  str(36, "data");
  v.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([v], { type: "audio/wav" });
}

async function toggleMic() {
  const btn = $("#btnRecordHotspot");
  if (!state.isRecording) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const src = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      const proc = ctx.createScriptProcessor(4096, 1, 1);

      state.recordedBuffers = [];
      state.recordSampleRate = ctx.sampleRate;
      proc.onaudioprocess = (e) => {
        if (state.isRecording) {
          state.recordedBuffers.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        }
      };

      src.connect(analyser);
      analyser.connect(proc);
      proc.connect(ctx.destination);

      state.audioCtx = ctx;
      state.analyser = analyser;
      state.dataArray = new Uint8Array(analyser.frequencyBinCount);
      state.mediaStream = stream;
      state.processor = proc;
      state.isRecording = true;

      btn.classList.add("recording");
      $("#micBadge").innerHTML = STOP_SVG;
      $("#recordTip").textContent = "Detener y analizar";
      $("#monEmotion").textContent = "GRABANDO";
      toast("Grabando... toca de nuevo el subwoofer para clasificar");
    } catch {
      toast("Permite el acceso al micrófono en tu navegador.");
    }
  } else {
    state.isRecording = false;
    btn.classList.remove("recording");
    $("#micBadge").innerHTML = MIC_SVG;
    $("#recordTip").textContent = "Grabar voz";

    if (state.processor) state.processor.disconnect();
    if (state.mediaStream) state.mediaStream.getTracks().forEach((t) => t.stop());
    if (state.audioCtx) state.audioCtx.close();
    state.analyser = null;
    state.dataArray = null;

    const len = state.recordedBuffers.reduce((a, b) => a + b.length, 0);
    if (len < 4000) {
      toast("Grabación demasiado corta.");
      return;
    }
    const merged = new Float32Array(len);
    let off = 0;
    for (const c of state.recordedBuffers) {
      merged.set(c, off);
      off += c.length;
    }
    const wavBlob = encodeWav(merged, state.recordSampleRate);
    playLoadedAudio(wavBlob, false);
    await classifyFile(wavBlob, "voz_en_vivo.wav", false);
  }
}

async function classifyFile(blob, name, autoPlay = true) {
  if (autoPlay) {
    playLoadedAudio(blob, true);
  }
  $("#monEmotion").textContent = "ANALIZANDO";
  $("#emoTitle").textContent = "Analizando...";
  const fd = new FormData();
  fd.append("file", blob, name);
  fd.append("model_type", state.modelType);
  fd.append("vector_type", state.vectorType);
  fd.append("compare_all", "true");

  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    if (!r.ok) throw new Error("No se pudo analizar el audio");
    renderPrediction(await r.json());
  } catch (e) {
    toast(e.message);
  }
}

async function playAndClassifyRavdess(sampleId) {
  $("#corpusModal").hidden = true;
  $("#monEmotion").textContent = "RAVDESS...";
  $("#emoTitle").textContent = "Analizando...";

  if (state.isRevving) stopRevSound();
  ensureAudioPlayerGraph();
  const player = $("#audioPlayer");
  player.src = `/api/ravdess/audio/${sampleId}`;
  const bar = $("#audioPlayerBar");
  if (bar) bar.hidden = false;
  player.play().catch(() => {});
  state.pulse = 0.85;

  const fd = new FormData();
  fd.append("sample_id", sampleId);
  fd.append("model_type", state.modelType);
  fd.append("vector_type", state.vectorType);
  fd.append("compare_all", "true");

  try {
    const r = await fetch("/api/predict-ravdess", { method: "POST", body: fd });
    if (!r.ok) throw new Error("Error clasificando muestra RAVDESS");
    renderPrediction(await r.json());
  } catch (e) {
    toast(e.message);
  }
}

function renderModelsModal() {
  const tbody = $("#modelsTable tbody");
  const sorted = [...state.models].sort(
    (a, b) => (b.metrics?.test_accuracy || 0) - (a.metrics?.test_accuracy || 0)
  );

  tbody.innerHTML = sorted
    .map((m, i) => {
      const acc = m.metrics?.test_accuracy != null ? `${(m.metrics.test_accuracy * 100).toFixed(2)}%` : "--";
      const f1 = m.metrics?.macro_f1 != null ? `${(m.metrics.macro_f1 * 100).toFixed(2)}%` : "--";
      return `
        <tr data-i="${i}" class="${i === 0 ? "selected" : ""}">
          <td><strong>${m.model_type}</strong></td>
          <td>${m.vector_type}</td>
          <td>${acc}</td>
          <td>${f1}</td>
        </tr>`;
    })
    .join("");

  const showRow = (m) => {
    const acc = m.metrics?.test_accuracy != null ? `${(m.metrics.test_accuracy * 100).toFixed(2)}%` : "--";
    $("#cmTitle").textContent = `${m.id} · Exactitud ${acc}`;
    $("#cmImage").src = `${m.confusion_matrix_url}?t=${Date.now()}`;
  };

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      tbody.querySelectorAll("tr").forEach((r) => r.classList.remove("selected"));
      tr.classList.add("selected");
      showRow(sorted[Number(tr.dataset.i)]);
    });
  });
  if (sorted[0]) showRow(sorted[0]);
}

function renderSamples(filter) {
  const list = filter === "ALL" ? state.samples : state.samples.filter((s) => s.emotion === filter);
  const grid = $("#samplesGrid");
  grid.innerHTML = list
    .map(
      (s) => `
      <div class="scard">
        <strong>${s.emotion}</strong>
        <small>${s.actor} · Intensidad ${s.intensity}</small>
        <button data-sid="${s.id}">Escuchar en el BMW</button>
      </div>`
    )
    .join("");

  grid.querySelectorAll("button[data-sid]").forEach((b) => {
    b.addEventListener("click", () => playAndClassifyRavdess(b.dataset.sid));
  });
}

function renderPlots(assets) {
  $("#plotsGrid").innerHTML = assets
    .map(
      (a) => `
      <div class="pcard">
        <p>${a.name.replace(".png", "").replaceAll("_", " ").toUpperCase()}</p>
        <img src="${a.url}" alt="${a.name}" loading="lazy" />
      </div>`
    )
    .join("");
}

function ensureRevAudioGraph(revAudio) {
  if (state.revGraphReady) return;
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const rCtx = new Ctx();
    const rSrc = rCtx.createMediaElementSource(revAudio);
    const rAn = rCtx.createAnalyser();
    rAn.fftSize = 128;
    rSrc.connect(rAn);
    rAn.connect(rCtx.destination);

    state.revCtx = rCtx;
    state.revAnalyser = rAn;
    state.revGraphReady = true;

    revAudio.addEventListener("timeupdate", () => {
      if (revAudio.currentTime >= 11.35 && !revAudio.paused) stopRevSound();
    });
    revAudio.addEventListener("ended", stopRevSound);
  } catch {}
}

function stopRevSound() {
  const revAudio = $("#revPlayer");
  revAudio.pause();
  state.isRevving = false;
  $("#easterStage")?.classList.remove("active");
  if (!state.isRecording) state.analyser = null;
}

function revCar(toggleIfPlaying = false) {
  const revAudio = $("#revPlayer");
  if (!revAudio) return;

  if (toggleIfPlaying && state.isRevving && !revAudio.paused) {
    stopRevSound();
    return;
  }

  if (state.isPlayingAudio) {
    $("#audioPlayer")?.pause();
  }

  ensureRevAudioGraph(revAudio);
  if (state.revCtx && state.revCtx.state === "suspended") state.revCtx.resume();
  if (state.revAnalyser && !state.isRecording) {
    state.analyser = state.revAnalyser;
    state.dataArray = new Uint8Array(state.revAnalyser.frequencyBinCount);
  }

  revAudio.currentTime = 2.0;
  state.isRevving = true;
  $("#easterStage")?.classList.add("active");

  const fCanvas = $("#flameCanvas");
  if (fCanvas) {
    syncFlameCanvasSize(fCanvas);
    spawnBackfireBurst(fCanvas.width, fCanvas.height, 0.85, -1);
    state.flameIntensity = 0.85;
  }

  revAudio.play().catch(() => {
    const scene = $("#bmwScene");
    scene.classList.remove("revving");
    void scene.offsetWidth;
    scene.classList.add("revving");
    state.pulse = 1.0;
    state.isRevving = false;
  });
}

function bindEvents() {
  $$("#modelSelector .seg").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#modelSelector .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.modelType = b.dataset.model;
      $("#hudModelBadge").textContent = `${state.modelType} · ${state.vectorType}`;
    });
  });

  $$("#vectorSelector .seg").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#vectorSelector .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.vectorType = b.dataset.vector;
      $("#ensVecLabel").textContent = state.vectorType;
      $("#hudModelBadge").textContent = `${state.modelType} · ${state.vectorType}`;
    });
  });

  $("#btnRecordHotspot").addEventListener("click", toggleMic);
  $("#btnUploadHotspot").addEventListener("click", () => $("#audioFileInput").click());
  $("#btnRandomRavdess").addEventListener("click", () => {
    if (!state.samples.length) return;
    const pick = state.samples[Math.floor(Math.random() * state.samples.length)];
    playAndClassifyRavdess(pick.id);
  });

  $("#btnDoorLeft").addEventListener("click", () => { $("#leftCard").hidden = !$("#leftCard").hidden; });
  $("#btnDoorRight").addEventListener("click", () => { $("#rightCard").hidden = !$("#rightCard").hidden; });

  $("#btnExhaust").addEventListener("click", () => {
    revCar(true);
  });

  $("#btnTogglePlay")?.addEventListener("click", () => {
    const player = $("#audioPlayer");
    if (!player || !player.src) return;
    if (player.paused || player.ended) {
      if (state.isRevving) stopRevSound();
      if (player.ended) player.currentTime = 0;
      player.play().catch(() => {});
    } else {
      player.pause();
    }
  });

  $("#audioProgressTrack")?.addEventListener("click", (e) => {
    const player = $("#audioPlayer");
    if (!player || !Number.isFinite(player.duration) || player.duration <= 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    player.currentTime = ratio * player.duration;
    updateAudioPlayerUI();
  });

  $$("[data-hide]").forEach((b) => {
    b.addEventListener("click", () => { $(`#${b.dataset.hide}`).hidden = true; });
  });

  $$("#probPills .prob-row").forEach((row) => {
    row.addEventListener("click", () => {
      const emo = row.dataset.emo;
      setEmotionNeon(emo);
      toast(`Vista previa: ${EMO_UI[emo].neonName} (${emo})`);
    });
  });

  $("#audioFileInput").addEventListener("change", (e) => {
    const f = e.target.files?.[0];
    if (f) classifyFile(f, f.name);
    e.target.value = "";
  });

  const dz = $("#dropZone");
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag-over"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag-over"); })
  );
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) classifyFile(f, f.name);
  });

  $("#btnOpenModels").addEventListener("click", () => { $("#modelsModal").hidden = false; });
  $("#btnOpenCorpus").addEventListener("click", () => { $("#corpusModal").hidden = false; });
  $$("[data-close]").forEach((b) => {
    b.addEventListener("click", () => { $(`#${b.dataset.close}`).hidden = true; });
  });
  $$(".modal").forEach((m) => {
    m.addEventListener("click", (e) => { if (e.target === m) m.hidden = true; });
  });

  $$(".mtab").forEach((b) => {
    b.addEventListener("click", () => {
      $$(".mtab").forEach((x) => x.classList.remove("active"));
      $$(".tab-view").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      $(`#${b.dataset.tab}`).classList.add("active");
    });
  });

  $$("#ravdessFilter .seg").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#ravdessFilter .seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      renderSamples(b.dataset.f);
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  startRenderLoop();
  initData();
});
