import { useState, useEffect, useRef, useCallback } from "react";

const COLORS = {
  bg: "#050c1a", panel: "#0a1628", border: "#0f2040", accent: "#00e5ff",
  focused: "#00ff9d", transit: "#ffcc00", drifted: "#ff3d5a",
  grid: "#0d1f35", text: "#c8ddf0", muted: "#3a5470",
};

const STATE_META = [
  { label: "FOCUSED", color: COLORS.focused, bg: "#00ff9d18" },
  { label: "TRANSITIONING", color: COLORS.transit, bg: "#ffcc0018" },
  { label: "DRIFTED", color: COLORS.drifted, bg: "#ff3d5a18" },
];

const ACTIVITY_META = {
  TYPING: { color: COLORS.accent, label: "TYPING" },
  READING: { color: COLORS.focused, label: "READING" },
  IDLE: { color: COLORS.transit, label: "IDLE" },
};

// ── Audio ─────────────────────────────────────────────────────────────────────
function playDriftAlert(volume = 0.6, muted = false) {
  if (muted || volume <= 0) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const g = ctx.createGain();
    g.connect(ctx.destination);
    const v = volume / 100;
    [[880, 0], [660, 0.3]].forEach(([freq, start]) => {
      const o = ctx.createOscillator();
      o.type = "sine"; o.frequency.value = freq;
      const og = ctx.createGain(); og.gain.value = v;
      o.connect(og); og.connect(g);
      o.start(ctx.currentTime + start);
      o.stop(ctx.currentTime + start + 0.2);
    });
    g.gain.setValueAtTime(v, ctx.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.55);
  } catch (e) { }
}

function playMicroSleepPing(volume = 0.6, muted = false) {
  if (muted || volume <= 0) return;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const o = ctx.createOscillator();
    const g = ctx.createGain();
    o.type = "sine"; o.frequency.value = 440;
    g.gain.value = (volume / 100) * 0.5;
    o.connect(g); g.connect(ctx.destination);
    o.start(); o.stop(ctx.currentTime + 0.12);
  } catch (e) { }
}

// ── Drift Detector ────────────────────────────────────────────────────────────
class DriftDetector {
  constructor(windowSize = 20, threshold = 0.15) {
    this.buf = []; this.windowSize = windowSize; this.threshold = threshold;
  }
  add(v) {
    this.buf.push(v);
    if (this.buf.length > this.windowSize * 2) this.buf.shift();
    if (this.buf.length < this.windowSize) return false;
    const half = Math.floor(this.buf.length / 2);
    const m1 = this.buf.slice(0, half).reduce((a, b) => a + b, 0) / half;
    const m2 = this.buf.slice(half).reduce((a, b) => a + b, 0) / (this.buf.length - half);
    return (m1 - m2) > this.threshold;
  }
}

// ── Focus computation ─────────────────────────────────────────────────────────
function computeFocusFromCamera({ ear, blinkPerMin, fixRate, pupil, blinkBaseline, activityMode, isCalibrating }) {
  const earThreshold = activityMode === "TYPING" ? 0.18 : 0.15;
  const earScore = Math.min(1, Math.max(0, (ear - earThreshold) / 0.20));

  let blinkScore;
  if (isCalibrating || blinkBaseline === null) {
    blinkScore = blinkPerMin < 5 ? 0.4 : blinkPerMin > 30 ? Math.max(0, 1 - (blinkPerMin - 20) / 20) : 1.0;
  } else {
    const tolerance = activityMode === "TYPING" ? 10 : 5;
    const dev = Math.abs(blinkPerMin - blinkBaseline);
    blinkScore = dev <= tolerance ? 1.0 : Math.max(0, 1 - (dev - tolerance) / 15);
  }

  const fixRequired = activityMode === "READING" ? 2.0 : 3.0;
  const fixScore = Math.min(1, Math.max(0, fixRate / fixRequired));
  const pupilScore = Math.min(1, Math.max(0, 1 - Math.abs(pupil - 0.70) / 0.35));

  const raw = earScore * 0.35 + blinkScore * 0.25 + fixScore * 0.25 + pupilScore * 0.15;
  const state = raw > 0.65 ? 0 : raw > 0.38 ? 1 : 2;
  return { focusScore: raw, state };
}

function deriveBands(focusScore) {
  const noise = s => (Math.random() - 0.5) * 2 * s;
  const f = focusScore;
  return {
    delta: 0.08 + (1 - f) * 0.10 + noise(0.02),
    theta: 0.18 + (1 - f) * 0.22 + noise(0.02),
    alpha: 0.20 + (1 - f) * 0.45 + noise(0.03),
    beta: 0.20 + f * 0.28 + noise(0.03),
    gamma: 0.03 + f * 0.05 + noise(0.01),
    hrRmssd: 30 + (1 - f) * 25 + noise(2),
    gsr: 1.8 + (1 - f) * 0.8 + noise(0.1),
  };
}

// ── Camera helpers ────────────────────────────────────────────────────────────
const dist2D = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const L_EYE = { h: [362, 263], v: [[385, 380], [387, 373]] };
const R_EYE = { h: [33, 133], v: [[160, 144], [158, 153]] };
function earOf(lm, eye) {
  const horiz = dist2D(lm[eye.h[0]], lm[eye.h[1]]);
  const vert = eye.v.reduce((s, [t, b]) => s + dist2D(lm[t], lm[b]), 0) / eye.v.length;
  return vert / (horiz || 0.001);
}
const EYE_LM_IDX = [33, 133, 362, 263, 160, 144, 158, 153, 385, 380, 387, 373, 386, 374, 159, 145];
const MOUTH_LM_IDX = [13, 14, 78, 308];

// ── Sparkline ─────────────────────────────────────────────────────────────────
function Sparkline({ data, color, min = 0, max = 1, height = 48, label, unit = "" }) {
  const W = 300, H = height;
  if (!data.length) return null;
  const pts = data.map((v, i) => {
    const x = (i / (data.length - 1 || 1)) * W;
    const y = H - ((Math.max(min, Math.min(max, v)) - min) / (max - min)) * H;
    return `${x},${y}`;
  }).join(" ");
  const last = data[data.length - 1];
  return (
    <div style={{ position: "relative" }}>
      <svg width="100%" height={H} viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ display: "block", overflow: "visible" }}>
        <defs>
          <linearGradient id={`g${label}`} x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.3" />
            <stop offset="100%" stopColor={color} stopOpacity="0" />
          </linearGradient>
        </defs>
        <polyline points={`0,${H} ${pts} ${W},${H}`} fill={`url(#g${label})`} stroke="none" />
        <polyline points={pts} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" />
        <circle cx={(data.length - 1) / (data.length - 1 || 1) * W}
          cy={H - ((Math.max(min, Math.min(max, last)) - min) / (max - min)) * H}
          r="3" fill={color} />
      </svg>
      <div style={{ position: "absolute", top: 2, right: 0, fontFamily: "'JetBrains Mono',monospace", fontSize: 11, color, letterSpacing: 1 }}>
        {typeof last === "number" ? last.toFixed(3) : ""}{unit}
      </div>
    </div>
  );
}

// ── Trend Indicator ───────────────────────────────────────────────────────────
function TrendIndicator({ history }) {
  if (history.length < 20) return <div style={{ fontSize: 8, color: COLORS.muted, marginTop: 6, letterSpacing: 2 }}>● CALIBRATING TREND</div>;
  const recent = history.slice(-10).reduce((a, v) => a + v, 0) / 10;
  const prev = history.slice(-20, -10).reduce((a, v) => a + v, 0) / 10;
  const delta = (recent - prev) / Math.max(prev, 0.01);
  if (delta > 0.05) return <div style={{ fontSize: 9, color: COLORS.focused, marginTop: 6, letterSpacing: 2, fontWeight: 700 }}>▲ IMPROVING</div>;
  if (delta < -0.05) return <div style={{ fontSize: 9, color: COLORS.drifted, marginTop: 6, letterSpacing: 2, fontWeight: 700 }}>▼ DECLINING</div>;
  return <div style={{ fontSize: 9, color: COLORS.transit, marginTop: 6, letterSpacing: 2, fontWeight: 700 }}>● STABLE</div>;
}

// ── Band Bar ──────────────────────────────────────────────────────────────────
function BandBar({ label, value, color, max = 0.8 }) {
  const pct = Math.min(100, (value / max) * 100);
  return (
    <div style={{ marginBottom: 6 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, color: COLORS.muted, letterSpacing: 1, fontFamily: "'JetBrains Mono',monospace", marginBottom: 3 }}>
        <span>{label}</span><span style={{ color }}>{value.toFixed(3)}</span>
      </div>
      <div style={{ height: 4, background: COLORS.border, borderRadius: 2, overflow: "hidden" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 2, transition: "width 0.3s ease", boxShadow: `0 0 6px ${color}` }} />
      </div>
    </div>
  );
}

// ── Drift Timeline ────────────────────────────────────────────────────────────
function DriftTimeline({ history }) {
  const W = 520, H = 56;
  if (!history.length) return null;
  const maxT = Math.max(80, history.length);
  return (
    <svg width="100%" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" style={{ display: "block" }}>
      {history.map((d, i) => {
        const x = (i / maxT) * W, w = Math.max(1, W / maxT);
        const col = STATE_META[d.state]?.color || COLORS.muted;
        return <rect key={i} x={x} y={0} width={w} height={H} fill={col} opacity={0.7} />;
      })}
      {history.length > 1 && (
        <polyline points={history.map((d, i) => `${(i / maxT) * W},${H - d.focusScore * H}`).join(" ")}
          fill="none" stroke="white" strokeWidth="1.2" opacity="0.6" strokeLinejoin="round" />
      )}
      {history.filter(d => d.drift).map((d, i) => (
        <line key={i} x1={(d.idx / maxT) * W} x2={(d.idx / maxT) * W}
          y1={0} y2={H} stroke={COLORS.drifted} strokeWidth="1.5" strokeDasharray="3,2" />
      ))}
    </svg>
  );
}

// ── Alert Banner ──────────────────────────────────────────────────────────────
function AlertBanner({ show, onDismiss, driftDuration }) {
  return (
    <div onClick={onDismiss} style={{
      position: "fixed", top: 20, left: "50%",
      transform: `translateX(-50%) translateY(${show ? 0 : -80}px)`,
      transition: "transform 0.4s cubic-bezier(0.34,1.56,0.64,1)",
      background: "linear-gradient(135deg,#ff3d5a22,#ff3d5a44)",
      border: `1px solid ${COLORS.drifted}`, borderRadius: 8,
      padding: "12px 24px", display: "flex", alignItems: "center", gap: 12,
      boxShadow: "0 0 30px #ff3d5a44", zIndex: 100, cursor: "pointer", backdropFilter: "blur(8px)"
    }}>
      <div style={{ width: 8, height: 8, borderRadius: "50%", background: COLORS.drifted, animation: "pulse 1s infinite" }} />
      <span style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: 12, color: COLORS.drifted, letterSpacing: 2, fontWeight: 700 }}>
        COGNITIVE DRIFT DETECTED{driftDuration > 0 ? ` — ${driftDuration}s` : ""}
      </span>
    </div>
  );
}

// ── Micro-sleep Banner ────────────────────────────────────────────────────────
function MicroSleepBanner({ show, onDismiss }) {
  return (
    <div onClick={onDismiss} style={{
      position: "fixed", top: 20, left: "50%",
      transform: `translateX(-50%) translateY(${show ? 72 : -80}px)`,
      transition: "transform 0.4s cubic-bezier(0.34,1.56,0.64,1)",
      background: "linear-gradient(135deg,#ff3d5a33,#ff000044)",
      border: "1px solid #ff0000", borderRadius: 8,
      padding: "10px 24px", display: "flex", alignItems: "center", gap: 12,
      boxShadow: "0 0 30px #ff000044", zIndex: 99, cursor: "pointer", backdropFilter: "blur(8px)"
    }}>
      <div style={{ width: 8, height: 8, borderRadius: "50%", background: "#ff0000", animation: "pulse 0.5s infinite" }} />
      <span style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: 11, color: "#ff6666", letterSpacing: 2, fontWeight: 700 }}>
        ⚠ MICRO-SLEEP DETECTED
      </span>
    </div>
  );
}

// ── Focus Gauge ───────────────────────────────────────────────────────────────
function FocusGauge({ value }) {
  const r = 38, cx = 50, cy = 50, circ = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(1, value));
  const color = pct > 0.65 ? COLORS.focused : pct > 0.38 ? COLORS.transit : COLORS.drifted;
  const dash = pct * circ;
  return (
    <svg width={100} height={100} viewBox="0 0 100 100">
      <circle cx={cx} cy={cy} r={r} fill="none" stroke={COLORS.border} strokeWidth={6} />
      <circle cx={cx} cy={cy} r={r} fill="none" stroke={color} strokeWidth={6}
        strokeDasharray={`${dash} ${circ - dash}`} strokeDashoffset={circ * 0.25}
        strokeLinecap="round"
        style={{ transition: "stroke-dasharray 0.5s ease,stroke 0.5s ease", filter: `drop-shadow(0 0 6px ${color})` }} />
      <text x={cx} y={cy + 5} textAnchor="middle"
        style={{ fontFamily: "'Orbitron',monospace", fontSize: 14, fontWeight: 700, fill: color }}>
        {Math.round(pct * 100)}
      </text>
      <text x={cx} y={cy + 18} textAnchor="middle"
        style={{ fontFamily: "'JetBrains Mono',monospace", fontSize: 6, fill: COLORS.muted, letterSpacing: 1 }}>
        FOCUS%
      </text>
    </svg>
  );
}

// ── Calibration Progress ──────────────────────────────────────────────────────
function CalibrationBadge({ elapsed }) {
  const pct = Math.min(100, (elapsed / 30) * 100);
  return (
    <div style={{ textAlign: "center" }}>
      <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 4 }}>CALIBRATING {elapsed}/30s</div>
      <div style={{ height: 4, background: COLORS.border, borderRadius: 2, overflow: "hidden", width: 120, margin: "0 auto" }}>
        <div style={{ width: `${pct}%`, height: "100%", background: COLORS.accent, transition: "width 1s linear" }} />
      </div>
    </div>
  );
}

// ── Main Dashboard ────────────────────────────────────────────────────────────
export default function CogDriftDashboard() {
  const [history, setHistory] = useState([]);
  const [current, setCurrent] = useState(null);
  const [alert, setAlert] = useState(false);
  const [microSleepAlert, setMicroSleepAlert] = useState(false);
  const [driftCount, setDriftCount] = useState(0);
  const [microSleepCount, setMicroSleepCount] = useState(0);
  const [yawnCount, setYawnCount] = useState(0);
  const [tick, setTick] = useState(0);
  const [logs, setLogs] = useState([]);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const [noFace, setNoFace] = useState(false);
  const [isTyping, setIsTyping] = useState(false);
  const [activityMode, setActivityMode] = useState("IDLE");
  const [calibElapsed, setCalibElapsed] = useState(0);
  const [isCalibrating, setIsCalibrating] = useState(true);
  const [volume, setVolume] = useState(60);
  const [isMuted, setIsMuted] = useState(false);
  const [soundPulse, setSoundPulse] = useState(false);
  const [driftDuration, setDriftDuration] = useState(0);
  const [lastDriftDuration, setLastDriftDuration] = useState(0);

  // Refs
  const detector = useRef(new DriftDetector());
  const logIdRef = useRef(0);
  const logRef = useRef(null);
  const alertTimer = useRef(null);
  const tickRef = useRef(0);
  const smoothedScoreRef = useRef(0.7);
  const lowFocusStreakRef = useRef(0);
  const keyTsRef = useRef([]);
  const isTypingRef = useRef(false);
  const blinkBaselineRef = useRef(null);
  const blinkBaselineSamplesRef = useRef([]);
  const calibStartRef = useRef(null);
  const eyesClosedSinceRef = useRef(null);
  const eyeReopenedRef = useRef(true);
  const microSleepPenaltyRef = useRef(null);
  const microSleepAlertTimerRef = useRef(null);
  const yawnSinceRef = useRef(null);
  const yawnActiveRef = useRef(false);
  const yawnPenaltyRef = useRef(null);
  const driftStartTimeRef = useRef(null);
  const driftDurationTimerRef = useRef(null);
  const driftEpisodesRef = useRef([]);
  const soundPulseTimerRef = useRef(null);

  // Camera refs
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const faceLandmarkerRef = useRef(null);
  const animFrameRef = useRef(null);
  const blinkStateRef = useRef(false);
  const blinkTsRef = useRef([]);
  const fixHistRef = useRef([]);
  const noFaceCountRef = useRef(0);

  const HIST_LEN = 80;

  // Typing detection
  useEffect(() => {
    const onKey = () => {
      const now = Date.now();
      keyTsRef.current.push(now);
      keyTsRef.current = keyTsRef.current.filter(t => now - t < 3000);
      const typing = keyTsRef.current.length > 0;
      if (typing !== isTypingRef.current) {
        isTypingRef.current = typing;
        setIsTyping(typing);
      }
    };
    window.addEventListener("keydown", onKey);
    const interval = setInterval(() => {
      const now = Date.now();
      keyTsRef.current = keyTsRef.current.filter(t => now - t < 3000);
      const typing = keyTsRef.current.length > 0;
      if (typing !== isTypingRef.current) {
        isTypingRef.current = typing;
        setIsTyping(typing);
      }
    }, 500);
    return () => { window.removeEventListener("keydown", onKey); clearInterval(interval); };
  }, []);

  const triggerSoundPulse = useCallback(() => {
    setSoundPulse(true);
    clearTimeout(soundPulseTimerRef.current);
    soundPulseTimerRef.current = setTimeout(() => setSoundPulse(false), 800);
  }, []);

  const processFrame = useCallback((ear, blinkPerMin, pupilNorm, fixRate, mar) => {
    const now = Date.now();

    // Calibration (30s)
    if (!calibStartRef.current) calibStartRef.current = now;
    const calibAge = Math.floor((now - calibStartRef.current) / 1000);
    const stillCalib = calibAge < 30;
    setCalibElapsed(Math.min(30, calibAge));
    if (stillCalib) {
      blinkBaselineSamplesRef.current.push(blinkPerMin);
      setIsCalibrating(true);
    } else if (isCalibrating) {
      const samples = blinkBaselineSamplesRef.current;
      blinkBaselineRef.current = samples.reduce((a, b) => a + b, 0) / (samples.length || 1);
      setIsCalibrating(false);
    }

    // Activity mode
    let mode = "IDLE";
    if (isTypingRef.current) mode = "TYPING";
    else if (fixRate > 1.5) mode = "READING";
    setActivityMode(mode);

    // Raw focus
    const { focusScore: raw } = computeFocusFromCamera({
      ear, blinkPerMin, fixRate, pupil: pupilNorm,
      blinkBaseline: blinkBaselineRef.current,
      activityMode: mode, isCalibrating: stillCalib,
    });

    // Typing boost
    let boosted = isTypingRef.current ? Math.min(1, raw + 0.15) : raw;

    // Micro-sleep penalty
    const hasMSPenalty = microSleepPenaltyRef.current && now < microSleepPenaltyRef.current;
    if (hasMSPenalty) boosted = Math.max(0, boosted - 0.20);

    // Yawn penalty
    const hasYawnPenalty = yawnPenaltyRef.current && now < yawnPenaltyRef.current;
    if (hasYawnPenalty) boosted = Math.max(0, boosted - 0.10);

    // EMA smoothing
    smoothedScoreRef.current = 0.85 * smoothedScoreRef.current + 0.15 * boosted;
    const smoothed = smoothedScoreRef.current;
    const state = smoothed > 0.65 ? 0 : smoothed > 0.38 ? 1 : 2;

    // Micro-sleep detection (EAR < 0.15 for > 500ms; requires eye-reopen before re-trigger)
    if (ear < 0.15) {
      eyeReopenedRef.current = false; // eyes still closed
      if (!eyesClosedSinceRef.current) eyesClosedSinceRef.current = now;
      else if (now - eyesClosedSinceRef.current > 500 && eyesClosedSinceRef.current < now) {
        // Micro-sleep!
        eyesClosedSinceRef.current = now + 999999; // prevent re-trigger until eyes reopen
        setMicroSleepCount(c => c + 1);
        setMicroSleepAlert(true);
        microSleepPenaltyRef.current = now + 8000;
        clearTimeout(microSleepAlertTimerRef.current);
        microSleepAlertTimerRef.current = setTimeout(() => setMicroSleepAlert(false), 2500);
        playMicroSleepPing(volume, isMuted);
        triggerSoundPulse();
      }
    } else if (ear >= 0.18) {
      // Eyes fully reopened — allow a new micro-sleep event next time
      eyesClosedSinceRef.current = null;
      eyeReopenedRef.current = true;
    }

    // Yawn detection (MAR > 0.5 for > 800ms, reset < 0.3)
    if (mar > 0.5 && !yawnActiveRef.current) {
      if (!yawnSinceRef.current) yawnSinceRef.current = now;
      else if (now - yawnSinceRef.current > 800) {
        yawnActiveRef.current = true;
        yawnSinceRef.current = null;
        setYawnCount(c => c + 1);
        yawnPenaltyRef.current = now + 15000;
      }
    } else if (mar < 0.3) {
      yawnActiveRef.current = false;
      if (mar < 0.3) yawnSinceRef.current = null;
    }

    // Sustained drift detection (12 frames ~ 5s)
    if (smoothed < 0.40) {
      lowFocusStreakRef.current++;
      if (lowFocusStreakRef.current === 12 && !isTypingRef.current) {
        setDriftCount(c => c + 1);
        setAlert(true);
        if (!driftStartTimeRef.current) {
          driftStartTimeRef.current = now;
          clearInterval(driftDurationTimerRef.current);
          driftDurationTimerRef.current = setInterval(() => {
            setDriftDuration(Math.floor((Date.now() - driftStartTimeRef.current) / 1000));
          }, 1000);
        }
        clearTimeout(alertTimer.current);
        alertTimer.current = setTimeout(() => setAlert(false), 5000);
        playDriftAlert(volume, isMuted);
        triggerSoundPulse();
      }
    } else {
      if (lowFocusStreakRef.current >= 12 && driftStartTimeRef.current) {
        // Drift ended — log episode
        const dur = Math.floor((now - driftStartTimeRef.current) / 1000);
        driftEpisodesRef.current.push({ start: driftStartTimeRef.current, duration: dur, minFocus: smoothed });
        setLastDriftDuration(dur);
        clearInterval(driftDurationTimerRef.current);
        setDriftDuration(0);
        driftStartTimeRef.current = null;
      }
      lowFocusStreakRef.current = 0;
    }

    const bands = deriveBands(smoothed);
    const idx = tickRef.current++;
    const entry = {
      ...bands, focusScore: smoothed, rawFocus: raw, state, drift: lowFocusStreakRef.current >= 12, idx,
      blink: blinkPerMin / 60, blinkPerMin, ear, pupil: pupilNorm, fixRate, mar, activityMode: mode
    };

    setHistory(prev => [...prev.slice(-(HIST_LEN - 1)), entry]);
    setCurrent(entry);
    setTick(idx);

    setLogs(prev => {
      const id = logIdRef.current++;
      const msg = lowFocusStreakRef.current >= 12 && !isTypingRef.current
        ? `⚠ DRIFT @ t=${idx}  focus=${smoothed.toFixed(3)}`
        : `t=${String(idx).padStart(3, "0")}  ${STATE_META[state].label.padEnd(13)}  fp=${smoothed.toFixed(3)}  EAR=${ear.toFixed(3)}  blink=${Math.round(blinkPerMin)}/m`;
      return [...prev.slice(-18), { id, msg }];
    });
  }, [volume, isMuted, isCalibrating, triggerSoundPulse]);

  const stopCamera = useCallback(() => {
    cancelAnimationFrame(animFrameRef.current);
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (faceLandmarkerRef.current) { faceLandmarkerRef.current.close(); faceLandmarkerRef.current = null; }
    if (videoRef.current) videoRef.current.srcObject = null;
    blinkTsRef.current = []; fixHistRef.current = [];
    calibStartRef.current = null; blinkBaselineSamplesRef.current = []; blinkBaselineRef.current = null;
    clearInterval(driftDurationTimerRef.current);
    setCameraActive(false); setCameraReady(false); setCameraError(null); setNoFace(false);
    setIsCalibrating(true); setCalibElapsed(0);
  }, []);

  const initCamera = async () => {
    setCameraActive(true); setCameraError(null); setCameraReady(false);
    try {
      const { FaceLandmarker, FilesetResolver } = await import(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.11/vision_bundle.mjs"
      );
      const fs = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.11/wasm"
      );
      faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(fs, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: false,
      });
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 320 }, height: { ideal: 240 }, facingMode: "user" },
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await new Promise(res => { videoRef.current.onloadedmetadata = res; });
      await videoRef.current.play();
      setCameraReady(true);

      const loop = () => {
        if (!videoRef.current || !faceLandmarkerRef.current) return;
        if (videoRef.current.readyState >= 2) {
          const r = faceLandmarkerRef.current.detectForVideo(videoRef.current, performance.now());
          if (r.faceLandmarks.length > 0) {
            noFaceCountRef.current = 0; setNoFace(false);
            const lm = r.faceLandmarks[0];
            const ear = (earOf(lm, L_EYE) + earOf(lm, R_EYE)) / 2;

            // Blink
            const now = Date.now();
            if (ear < 0.18 && !blinkStateRef.current) { blinkStateRef.current = true; blinkTsRef.current.push(now); }
            else if (ear >= 0.18) blinkStateRef.current = false;
            blinkTsRef.current = blinkTsRef.current.filter(t => now - t < 60000);
            const blinkPerMin = blinkTsRef.current.length;

            // Pupil
            const faceW = dist2D(lm[454], lm[234]) || 0.1;
            const eyeOpen = (dist2D(lm[386], lm[374]) + dist2D(lm[159], lm[145])) / 2 / faceW;
            const pupilNorm = Math.max(0.3, Math.min(1.0, (eyeOpen - 0.018) / 0.025 * 0.7 + 0.3));

            // Fixation
            fixHistRef.current.push({ x: lm[4].x, y: lm[4].y, t: now });
            fixHistRef.current = fixHistRef.current.filter(p => now - p.t < 1500);
            let totalMove = 0;
            const fh = fixHistRef.current;
            for (let i = 1; i < fh.length; i++) totalMove += dist2D(fh[i], fh[i - 1]);
            const fixRate = Math.max(0.2, 3.0 - totalMove * 60);

            // MAR (yawn)
            const mar = lm[13] && lm[14] && lm[78] && lm[308]
              ? dist2D(lm[13], lm[14]) / (dist2D(lm[78], lm[308]) || 0.001)
              : 0;

            // Draw canvas overlay
            const canvas = canvasRef.current;
            if (canvas && videoRef.current.videoWidth) {
              canvas.width = videoRef.current.videoWidth;
              canvas.height = videoRef.current.videoHeight;
              const ctx = canvas.getContext("2d");
              ctx.clearRect(0, 0, canvas.width, canvas.height);
              const sm = smoothedScoreRef.current;
              const dotColor = sm > 0.65 ? COLORS.focused : sm > 0.38 ? COLORS.transit : COLORS.drifted;
              EYE_LM_IDX.forEach(i => {
                const p = lm[i];
                ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 2.5, 0, Math.PI * 2);
                ctx.fillStyle = dotColor; ctx.fill();
              });
              // Mouth dots (purple)
              MOUTH_LM_IDX.forEach(i => {
                const p = lm[i];
                ctx.beginPath(); ctx.arc(p.x * canvas.width, p.y * canvas.height, 3, 0, Math.PI * 2);
                ctx.fillStyle = "#c084fc"; ctx.fill();
              });
              ctx.font = "bold 10px 'JetBrains Mono', monospace";
              ctx.fillStyle = dotColor;
              ctx.fillText(`EAR: ${ear.toFixed(3)}  FOCUS: ${(sm * 100).toFixed(0)}%  MAR: ${mar.toFixed(2)}`, 8, 14);
            }

            processFrame(ear, blinkPerMin, pupilNorm, fixRate, mar);
          } else {
            noFaceCountRef.current++;
            if (noFaceCountRef.current > 10) setNoFace(true);
          }
        }
        animFrameRef.current = requestAnimationFrame(loop);
      };
      animFrameRef.current = requestAnimationFrame(loop);
    } catch (err) {
      setCameraError(err.message || "Camera access denied");
      setCameraActive(false);
    }
  };

  useEffect(() => () => { clearInterval(alertTimer.current); clearInterval(driftDurationTimerRef.current); stopCamera(); }, [stopCamera]);
  useEffect(() => { if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight; }, [logs]);

  const fpH = history.map(d => d.focusScore);
  const alphaH = history.map(d => d.alpha);
  const thetaH = history.map(d => d.theta);
  const pupilH = history.map(d => d.pupil);
  const gsrH = history.map(d => d.gsr);
  const earH = history.map(d => d.ear);

  const sm = current ? STATE_META[current.state] : STATE_META[0];
  const am = ACTIVITY_META[activityMode];

  // Context-aware recommendations
  const getRecommendations = () => {
    if (!current) return { title: "", items: [], color: COLORS.muted };
    const key = `${activityMode}_${current.state}`;
    const recs = {
      TYPING_0: { title: "✓ Good typing rhythm.", color: COLORS.focused, items: ["Keep up the momentum.", "Take a short eye break every 20 min.", "Stay hydrated.", "Watch your posture."] },
      TYPING_1: { title: "~ Attention slipping while typing.", color: COLORS.transit, items: ["Pause, stretch fingers.", "Look away for 20s.", "Take 3 deep breaths.", "Reduce window clutter."] },
      TYPING_2: { title: "✗ Typing but not processing.", color: COLORS.drifted, items: ["Take a 2-min break now.", "Step away from keyboard.", "Drink water.", "Re-engage with an easier subtask."] },
      READING_0: { title: "✓ Strong reading focus.", color: COLORS.focused, items: ["Maintain current pace.", "Use a pointer to track lines.", "Minimize ambient noise.", "Break every 25 min."] },
      READING_1: { title: "~ Eyes wandering while reading.", color: COLORS.transit, items: ["Re-read last paragraph.", "Look away for 20s.", "Adjust font size or contrast.", "Try reading aloud."] },
      READING_2: { title: "✗ Eyes drifting — comprehension low.", color: COLORS.drifted, items: ["Look away for 20 seconds.", "Stand up and move.", "Splash cold water on face.", "Bookmark and rest."] },
      IDLE_0: { title: "✓ Alert and ready.", color: COLORS.focused, items: ["Good baseline focus.", "Stay hydrated.", "Set your next task goal.", "Minimize distractions."] },
      IDLE_1: { title: "~ Attention drifting at rest.", color: COLORS.transit, items: ["Set a micro-goal.", "Take 3 deep breaths.", "Stand up briefly.", "Turn off notifications."] },
      IDLE_2: { title: "✗ No task + attention lost.", color: COLORS.drifted, items: ["Stand up and move now.", "Do 5 jumping jacks.", "Drink water or snack.", "Start with a 2-min easy task."] },
    };
    return recs[key] || recs.IDLE_0;
  };
  const rec = getRecommendations();

  // Last 3 drift episodes
  const lastEpisodes = driftEpisodesRef.current.slice(-3);

  return (
    <div style={{
      minHeight: "100vh", width: "100%", background: COLORS.bg, color: COLORS.text,
      fontFamily: "'JetBrains Mono','Courier New',monospace",
      padding: "16px", boxSizing: "border-box",
      backgroundImage: `radial-gradient(ellipse at 20% 10%, #001a3320 0%, transparent 50%),
                       radial-gradient(ellipse at 80% 90%, #001a3320 0%, transparent 50%)`,
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Orbitron:wght@700;900&display=swap');
        @keyframes pulse  { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.5;transform:scale(1.4)} }
        @keyframes blink  { 0%,100%{opacity:1} 50%{opacity:0.3} }
        @keyframes spin   { to{transform:rotate(360deg)} }
        @keyframes soundpulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.3;transform:scale(1.6)} }
        ::-webkit-scrollbar{width:4px}
        ::-webkit-scrollbar-track{background:#0a1628}
        ::-webkit-scrollbar-thumb{background:#0f2040;border-radius:2px}
        *{margin:0;padding:0;box-sizing:border-box}
        html,body,#root{width:100%;min-height:100vh;background:#050c1a}
      `}</style>

      <AlertBanner show={alert} onDismiss={() => setAlert(false)} driftDuration={driftDuration} />
      <MicroSleepBanner show={microSleepAlert} onDismiss={() => setMicroSleepAlert(false)} />

      {/* Header */}
      <div style={{
        display: "flex", alignItems: "center", justifyContent: "space-between",
        marginBottom: 20, borderBottom: `1px solid ${COLORS.border}`, paddingBottom: 16, flexWrap: "wrap", gap: 12
      }}>
        <div>
          <div style={{
            fontFamily: "'Orbitron',monospace", fontSize: 18, fontWeight: 900,
            color: COLORS.accent, letterSpacing: 4, textShadow: `0 0 20px ${COLORS.accent}44`
          }}>
            COGDRIFT·NET
          </div>
          <div style={{ fontSize: 9, color: COLORS.muted, letterSpacing: 3, marginTop: 2 }}>
            CAMERA-DRIVEN COGNITIVE DRIFT DETECTION v3.0
          </div>
        </div>

        {/* State + Activity badges */}
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          {isCalibrating && cameraReady
            ? <CalibrationBadge elapsed={calibElapsed} />
            : (
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 6 }}>COGNITIVE STATE</div>
                <div style={{
                  padding: "8px 20px", borderRadius: 4,
                  border: `1px solid ${sm.color}`, background: sm.bg, color: sm.color,
                  fontSize: 11, fontWeight: 700, letterSpacing: 3, boxShadow: `0 0 16px ${sm.color}33`,
                  animation: current?.state === 2 ? "blink 1.5s infinite" : "none"
                }}>
                  {sm.label}
                </div>
              </div>
            )
          }
          <div style={{ textAlign: "center" }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 6 }}>ACTIVITY</div>
            <div style={{
              padding: "8px 14px", borderRadius: 4,
              border: `1px solid ${am.color}`, background: `${am.color}18`, color: am.color,
              fontSize: 11, fontWeight: 700, letterSpacing: 3, boxShadow: `0 0 12px ${am.color}33`
            }}>
              {am.label}
            </div>
          </div>
        </div>

        {/* Controls */}
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {/* Mute + Volume */}
          <button onClick={() => setIsMuted(m => !m)} style={{
            padding: "6px 10px", background: "transparent",
            border: `1px solid ${COLORS.border}`, color: COLORS.text, fontSize: 14,
            cursor: "pointer", borderRadius: 3
          }}>{isMuted ? "🔇" : "🔊"}</button>
          <input type="range" min="0" max="100" value={volume}
            onChange={e => setVolume(+e.target.value)}
            style={{ width: 80, accentColor: COLORS.accent, cursor: "pointer" }} />
          {cameraActive
            ? <button onClick={stopCamera} style={{
              padding: "8px 16px", background: "transparent",
              border: `1px solid ${COLORS.drifted}`, color: COLORS.drifted,
              fontFamily: "'JetBrains Mono',monospace", fontSize: 10, letterSpacing: 2, cursor: "pointer", borderRadius: 3
            }}>
              ■ STOP CAM
            </button>
            : <button onClick={initCamera} style={{
              padding: "8px 16px", background: "transparent",
              border: `1px solid ${COLORS.focused}`, color: COLORS.focused,
              fontFamily: "'JetBrains Mono',monospace", fontSize: 10, letterSpacing: 2, cursor: "pointer", borderRadius: 3
            }}>
              ▶ START CAMERA
            </button>
          }
        </div>
      </div>

      {/* Warningbars */}
      {noFace && cameraReady && (
        <div style={{
          background: "#ffcc0011", border: `1px solid ${COLORS.transit}`, borderRadius: 6,
          padding: "8px 16px", marginBottom: 14, fontSize: 9, color: COLORS.transit, letterSpacing: 2
        }}>
          ⚠ NO FACE DETECTED — Please look at the camera
        </div>
      )}
      {!cameraActive && (
        <div style={{
          background: "#ff3d5a0a", border: `1px solid ${COLORS.drifted}33`, borderRadius: 6,
          padding: "10px 16px", marginBottom: 14, fontSize: 9, color: COLORS.muted, letterSpacing: 2
        }}>
          📷 Camera is off — click <span style={{ color: COLORS.focused }}>▶ START CAMERA</span> to begin real cognitive tracking
        </div>
      )}

      {/* 10-Card Stats Row */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(10,1fr)", gap: 8, marginBottom: 16 }}>
        {[
          { label: "TIMESTEP", value: String(tick).padStart(3, "0"), unit: "", color: COLORS.accent },
          { label: "FOCUS SCORE", value: current ? (current.focusScore * 100).toFixed(1) : "--", unit: "%", color: COLORS.focused },
          { label: "DRIFT EVT", value: driftCount, unit: "", color: COLORS.drifted },
          { label: "EAR", value: current ? current.ear.toFixed(3) : "--", unit: "", color: COLORS.transit },
          { label: "BLINK/MIN", value: current ? Math.round(current.blinkPerMin) : "--", unit: "", color: COLORS.muted },
          { label: "YAWNS", value: yawnCount, unit: "", color: "#a78bfa" },
          { label: "MICROSLEEPS", value: microSleepCount, unit: "", color: "#ff6666" },
          { label: "ACTIVITY", value: activityMode, unit: "", color: am.color },
          { label: "DRIFT DUR", value: driftDuration > 0 ? `${driftDuration}s` : lastDriftDuration > 0 ? `~${lastDriftDuration}s` : "--", unit: "", color: COLORS.drifted },
          { label: "STABILITY", value: !cameraReady ? "OFF" : isCalibrating ? "CALIB" : history.length < 10 ? "INIT" : (history.slice(-10).reduce((a, d) => a + d.focusScore, 0) / 10 > 0.6 ? "STABLE" : "UNSTABLE"), unit: "", color: COLORS.accent },
        ].map(s => (
          <div key={s.label} style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 6, padding: "8px 10px" }}>
            <div style={{ fontSize: 6, color: COLORS.muted, letterSpacing: 2, marginBottom: 4 }}>{s.label}</div>
            <div style={{
              fontSize: s.label === "ACTIVITY" || s.label === "STABILITY" ? 10 : 18, fontWeight: 700, color: s.color,
              fontFamily: "'Orbitron',monospace", textShadow: `0 0 10px ${s.color}66`, letterSpacing: s.label === "ACTIVITY" ? 2 : 0
            }}>
              {s.value}<span style={{ fontSize: 8, marginLeft: 2 }}>{s.unit}</span>
            </div>
          </div>
        ))}
      </div>

      {/* Typing badge */}
      {isTyping && (
        <div style={{
          display: "inline-flex", alignItems: "center", gap: 6, background: "#00e5ff11",
          border: `1px solid ${COLORS.accent}`, borderRadius: 4, padding: "4px 12px", marginBottom: 12, fontSize: 9,
          color: COLORS.accent, letterSpacing: 2, boxShadow: `0 0 12px ${COLORS.accent}33`
        }}>
          <div style={{ width: 6, height: 6, borderRadius: "50%", background: COLORS.accent, animation: "pulse 1s infinite" }} />
          ⌨ TYPING
        </div>
      )}

      {/* MAIN LAYOUT: 3 cols — EEG | CAMERA (center) | SPARKLINES */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1.2fr 1fr", gap: 14, marginBottom: 14, alignItems: "start" }}>

        {/* Col 1 (LEFT): EEG Bands + Gauge + Live Scores */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>

          {/* EEG Bands + Gauge */}
          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 10 }}>
              EEG BANDS <span style={{ color: COLORS.accent, fontSize: 7 }}>(DERIVED)</span>
            </div>
            <BandBar label="DELTA (0.5–4 Hz)" value={current?.delta || 0.10} color="#4a9eff" max={0.5} />
            <BandBar label="THETA (4–8 Hz)" value={current?.theta || 0.20} color={COLORS.transit} max={0.8} />
            <BandBar label="ALPHA (8–13 Hz)" value={current?.alpha || 0.25} color={COLORS.drifted} max={0.8} />
            <BandBar label="BETA  (13–30 Hz)" value={current?.beta || 0.40} color={COLORS.focused} max={0.8} />
            <BandBar label="GAMMA (30–45 Hz)" value={current?.gamma || 0.05} color="#c084fc" max={0.3} />
            <div style={{ marginTop: 14, display: "flex", justifyContent: "center" }}>
              <FocusGauge value={current?.focusScore || 0} />
            </div>
            <div style={{ marginTop: 10, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
              {[
                { label: "HR RMSSD", value: current ? current.hrRmssd.toFixed(1) : "--", unit: "ms" },
                { label: "BETA POWER", value: current ? current.beta.toFixed(3) : "--", unit: "" },
              ].map(s => (
                <div key={s.label} style={{ background: COLORS.bg, borderRadius: 4, padding: "6px 8px", border: `1px solid ${COLORS.border}` }}>
                  <div style={{ fontSize: 7, color: COLORS.muted, letterSpacing: 1, marginBottom: 2 }}>{s.label}</div>
                  <div style={{ fontSize: 12, color: COLORS.accent, fontWeight: 600 }}>{s.value}<span style={{ fontSize: 7, marginLeft: 2, color: COLORS.muted }}>{s.unit}</span></div>
                </div>
              ))}
            </div>
          </div>

          {/* Beta Sparkline + Live Metric Scores */}
          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16, flex: 1 }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>BETA POWER TREND</div>
            <Sparkline data={history.map(d => d.beta)} color={COLORS.focused} min={0.1} max={0.8} height={48} label="beta" />

            <div style={{ marginTop: 14, fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 10 }}>LIVE METRIC SCORES</div>
            {current ? [
              { label: "EAR SCORE", value: Math.min(1, Math.max(0, (current.ear - 0.15) / 0.20)), color: COLORS.accent },
              { label: "BLINK SCORE", value: current.blinkPerMin < 5 ? 0.4 : current.blinkPerMin > 30 ? Math.max(0, 1 - (current.blinkPerMin - 20) / 20) : 1, color: COLORS.transit },
              { label: "FIX SCORE", value: Math.min(1, Math.max(0, current.fixRate / 3.0)), color: COLORS.focused },
              { label: "PUPIL SCORE", value: Math.min(1, Math.max(0, 1 - Math.abs(current.pupil - 0.70) / 0.35)), color: "#c084fc" },
              { label: "OVERALL", value: current.focusScore, color: current.state === 0 ? COLORS.focused : current.state === 1 ? COLORS.transit : COLORS.drifted },
            ].map(m => (
              <div key={m.label} style={{ marginBottom: 9 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 8, color: COLORS.muted, letterSpacing: 1, marginBottom: 3 }}>
                  <span>{m.label}</span>
                  <span style={{ color: m.color }}>{(m.value * 100).toFixed(0)}%</span>
                </div>
                <div style={{ height: 5, background: COLORS.border, borderRadius: 3, overflow: "hidden" }}>
                  <div style={{ width: `${m.value * 100}%`, height: "100%", background: m.color, borderRadius: 3, transition: "width 0.4s ease", boxShadow: `0 0 6px ${m.color}88` }} />
                </div>
              </div>
            )) : <div style={{ color: COLORS.muted, fontSize: 8, lineHeight: 2 }}>Start camera to see scores</div>}

            {/* Blink baseline */}
            <div style={{ marginTop: 10, padding: "6px 8px", borderRadius: 4, background: COLORS.bg, border: `1px solid ${COLORS.border}`, fontSize: 8, color: COLORS.muted }}>
              BLINK BASELINE: <span style={{ color: COLORS.accent }}>
                {blinkBaselineRef.current !== null ? `${Math.round(blinkBaselineRef.current)}/min` : isCalibrating && cameraReady ? `CALIBRATING ${calibElapsed}/30s` : "N/A"}
              </span>
            </div>
          </div>

        </div>


        {/* Col 2 (CENTER): LARGE Camera Panel — focal point */}
        <div style={{
          background: COLORS.panel,
          border: `2px solid ${sm.color}`,
          borderRadius: 10, padding: 16,
          boxShadow: `0 0 28px ${sm.color}44, 0 0 60px ${sm.color}18`,
          transition: "border-color 0.6s ease, box-shadow 0.6s ease",
          display: "flex", flexDirection: "column", gap: 12
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3 }}>📷 LIVE CAMERA</div>
            {cameraReady
              ? <div style={{ fontSize: 8, color: COLORS.focused, letterSpacing: 2, animation: "pulse 2s infinite" }}>● LIVE</div>
              : !cameraActive
                ? <button onClick={initCamera} style={{
                  padding: "4px 12px", background: "transparent",
                  border: `1px solid ${COLORS.focused}`, color: COLORS.focused,
                  fontFamily: "'JetBrains Mono',monospace", fontSize: 8, letterSpacing: 1, cursor: "pointer", borderRadius: 3
                }}>▶ START</button>
                : null
            }
          </div>
          {/* Video feed — tall & prominent */}
          <div style={{
            position: "relative", background: "#000", borderRadius: 8, overflow: "hidden",
            height: 380, display: "flex", alignItems: "center", justifyContent: "center",
            boxShadow: `inset 0 0 20px ${sm.color}22`
          }}>
            <video ref={videoRef} style={{ width: "100%", height: "100%", objectFit: "cover", display: "block", transform: "scaleX(-1)" }} muted playsInline />
            <canvas ref={canvasRef} style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%", transform: "scaleX(-1)", pointerEvents: "none" }} />
            {cameraActive && !cameraReady && !cameraError && (
              <div style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 8, background: "#000a" }}>
                <div style={{ width: 28, height: 28, border: `2px solid ${COLORS.accent}`, borderTopColor: "transparent", borderRadius: "50%", animation: "spin 0.8s linear infinite" }} />
                <span style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 2 }}>LOADING MODEL…</span>
              </div>
            )}
            {!cameraActive && (
              <div style={{ position: "absolute", display: "flex", flexDirection: "column", alignItems: "center", gap: 12 }}>
                <div style={{ fontSize: 48, opacity: 0.2 }}>📷</div>
                <div style={{ color: COLORS.muted, fontSize: 10, letterSpacing: 3 }}>CAMERA OFF</div>
                <button onClick={initCamera} style={{
                  padding: "10px 28px", background: "transparent",
                  border: `1px solid ${COLORS.focused}`, color: COLORS.focused,
                  fontFamily: "'JetBrains Mono',monospace", fontSize: 10, letterSpacing: 2, cursor: "pointer", borderRadius: 4, marginTop: 6
                }}>▶ START CAMERA</button>
              </div>
            )}
            {cameraError && (
              <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", color: COLORS.drifted, fontSize: 9, padding: 20, textAlign: "center", background: "#000a" }}>
                ⚠ {cameraError}
              </div>
            )}
            {/* State color overlay strip at bottom */}
            {cameraReady && (
              <div style={{ position: "absolute", bottom: 0, left: 0, right: 0, height: 3, background: sm.color, opacity: 0.8, transition: "background 0.5s" }} />
            )}
          </div>
          {/* 2×2 live metric grid */}
          {cameraReady && current && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 8 }}>
              {[
                { label: "EAR", value: current.ear.toFixed(3), color: current.ear < 0.20 ? COLORS.drifted : COLORS.accent },
                { label: "BLINK/MIN", value: Math.round(current.blinkPerMin), color: current.blinkPerMin > 25 ? COLORS.drifted : COLORS.focused },
                { label: "PUPIL", value: current.pupil.toFixed(3), color: COLORS.accent },
                { label: "MAR", value: current.mar?.toFixed(3) || "--", color: current.mar > 0.5 ? "#c084fc" : COLORS.muted },
              ].map(m => (
                <div key={m.label} style={{ background: COLORS.bg, borderRadius: 4, padding: "8px 10px", border: `1px solid ${COLORS.border}`, textAlign: "center" }}>
                  <div style={{ fontSize: 7, color: COLORS.muted, letterSpacing: 1, marginBottom: 4 }}>{m.label}</div>
                  <div style={{ fontSize: 15, color: m.color, fontWeight: 700 }}>{m.value}</div>
                </div>
              ))}
            </div>
          )}
          {/* State reason */}
          {cameraReady && current && (
            <div style={{ padding: "8px 12px", borderRadius: 4, background: sm.bg, border: `1px solid ${sm.color}33`, fontSize: 9, color: sm.color, letterSpacing: 1, lineHeight: 1.6 }}>
              {current.state === 0 && "✓ Eyes open · stable gaze · normal blink → FOCUSED"}
              {current.state === 1 && "~ Eye drooping or blink spike → TRANSITIONING"}
              {current.state === 2 && "✗ Low EAR · high blinks · poor fixation → DRIFTED"}
            </div>
          )}
          {cameraActive && (
            <button onClick={stopCamera} style={{ padding: "6px", background: "transparent", border: `1px solid ${COLORS.drifted}33`, color: COLORS.drifted, fontFamily: "'JetBrains Mono',monospace", fontSize: 8, letterSpacing: 2, cursor: "pointer", borderRadius: 3, width: "100%" }}>
              ■ STOP CAMERA
            </button>
          )}
        </div>

        {/* Col 3 (RIGHT): Sparklines + Pupil + GSR + Timeline + Log */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 10 }}>FOCUS SCORE — SMOOTHED (EMA)</div>
            <Sparkline data={fpH} color={COLORS.focused} min={0} max={1} height={55} label="fp" />
            <TrendIndicator history={fpH} />
            <div style={{ marginTop: 12, fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>EAR (EYE OPENNESS)</div>
            <Sparkline data={earH} color={COLORS.accent} min={0.1} max={0.45} height={38} label="ear" />
            <div style={{ marginTop: 12, fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>ALPHA POWER (DERIVED)</div>
            <Sparkline data={alphaH} color={COLORS.drifted} min={0.1} max={0.8} height={38} label="alpha" />
            <div style={{ marginTop: 12, fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>THETA POWER (DERIVED)</div>
            <Sparkline data={thetaH} color={COLORS.transit} min={0.1} max={0.7} height={34} label="theta" />
          </div>
          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>PUPIL DIAMETER</div>
            <Sparkline data={pupilH} color={COLORS.accent} min={0.3} max={1.0} height={38} label="pupil" />
            <div style={{ marginTop: 10, fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>GSR (DERIVED)</div>
            <Sparkline data={gsrH} color="#a78bfa" min={1.5} max={3.0} height={34} label="gsr" unit="µS" />
          </div>
          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
              <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3 }}>ATTENTION TIMELINE</div>
              <div style={{ display: "flex", gap: 8, fontSize: 7 }}>
                {STATE_META.map(s => (<span key={s.label} style={{ color: s.color }}>■ {s.label.slice(0, 3)}</span>))}
              </div>
            </div>
            <DriftTimeline history={history} />
            <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4, fontSize: 7, color: COLORS.muted }}>
              <span>START</span><span>NOW</span>
            </div>
          </div>
          <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
            <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 8 }}>SYSTEM LOG</div>
            <div ref={logRef} style={{ height: 100, overflowY: "auto", fontSize: 8, lineHeight: 1.8 }}>
              {logs.length === 0 && <div style={{ color: COLORS.muted }}>Start camera to begin...</div>}
              {logs.map(({ id, msg }) => (
                <div key={id} style={{ color: msg.startsWith("⚠") ? COLORS.drifted : COLORS.muted, fontWeight: msg.startsWith("⚠") ? 700 : 400 }}>{msg}</div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* BOTTOM ROW */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 14, marginBottom: 14 }}>

        {/* Session Analytics */}
        <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 14 }}>SESSION ANALYTICS</div>
          {[
            { label: "AVG FOCUS", value: history.length ? (history.reduce((a, d) => a + d.focusScore, 0) / history.length * 100).toFixed(1) + "%" : "--", color: COLORS.focused },
            { label: "TIME FOCUSED", value: history.length ? (history.filter(d => d.state === 0).length / history.length * 100).toFixed(0) + "%" : "--", color: COLORS.focused },
            { label: "TIME TRANSIT", value: history.length ? (history.filter(d => d.state === 1).length / history.length * 100).toFixed(0) + "%" : "--", color: COLORS.transit },
            { label: "TIME DRIFTED", value: history.length ? (history.filter(d => d.state === 2).length / history.length * 100).toFixed(0) + "%" : "--", color: COLORS.drifted },
            { label: "DRIFT EVENTS", value: driftCount, color: COLORS.drifted },
            { label: "YAWNS", value: yawnCount, color: "#a78bfa" },
            { label: "MICROSLEEPS", value: microSleepCount, color: "#ff6666" },
            { label: "SAMPLES", value: history.length, color: COLORS.muted },
          ].map(s => (
            <div key={s.label} style={{
              display: "flex", justifyContent: "space-between",
              alignItems: "center", padding: "5px 0", borderBottom: `1px solid ${COLORS.border}22`
            }}>
              <span style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 1 }}>{s.label}</span>
              <span style={{ fontSize: 13, color: s.color, fontWeight: 700, fontFamily: "'Orbitron',monospace" }}>{s.value}</span>
            </div>
          ))}
        </div>

        {/* Focus Heatmap */}
        <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 12 }}>FOCUS HEATMAP (LAST 60s)</div>
          <div style={{ display: "flex", alignItems: "flex-end", gap: 2, height: 80 }}>
            {Array.from({ length: 60 }, (_, i) => {
              const idx = history.length - 60 + i;
              const d = idx >= 0 ? history[idx] : null;
              const h = d ? Math.max(4, d.focusScore * 80) : 4;
              const col = d ? (d.state === 0 ? COLORS.focused : d.state === 1 ? COLORS.transit : COLORS.drifted) : COLORS.border;
              return <div key={i} style={{
                flex: 1, height: `${h}px`, background: col, borderRadius: "1px 1px 0 0",
                opacity: d ? 0.85 : 0.2, transition: "height 0.3s ease"
              }} />;
            })}
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 6, fontSize: 7, color: COLORS.muted }}>
            <span>60s ago</span><span>30s ago</span><span>NOW</span>
          </div>
          <div style={{ marginTop: 12, fontSize: 8, color: COLORS.muted, letterSpacing: 2, marginBottom: 6 }}>STATE DISTRIBUTION</div>
          {history.length > 0 && (() => {
            const f = history.filter(d => d.state === 0).length / history.length;
            const t = history.filter(d => d.state === 1).length / history.length;
            const dr = history.filter(d => d.state === 2).length / history.length;
            return (
              <div style={{ display: "flex", height: 10, borderRadius: 4, overflow: "hidden", gap: 1 }}>
                <div style={{ width: `${f * 100}%`, background: COLORS.focused, transition: "width 0.5s" }} />
                <div style={{ width: `${t * 100}%`, background: COLORS.transit, transition: "width 0.5s" }} />
                <div style={{ width: `${dr * 100}%`, background: COLORS.drifted, transition: "width 0.5s" }} />
              </div>
            );
          })()}
          <div style={{ display: "flex", gap: 12, marginTop: 8, fontSize: 7 }}>
            {[["FOC", COLORS.focused], ["TRA", COLORS.transit], ["DRI", COLORS.drifted]].map(([l, c]) => (
              <span key={l} style={{ color: c }}>■ {l}</span>
            ))}
          </div>
        </div>

        {/* Live Metric Scores */}
        <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 12 }}>LIVE METRIC SCORES</div>
          {current ? [
            { label: "EAR SCORE", value: Math.min(1, Math.max(0, (current.ear - 0.15) / 0.20)), color: COLORS.accent },
            { label: "BLINK SCORE", value: current.blinkPerMin < 5 ? 0.4 : current.blinkPerMin > 30 ? Math.max(0, 1 - (current.blinkPerMin - 20) / 20) : 1, color: COLORS.transit },
            { label: "FIX SCORE", value: Math.min(1, Math.max(0, current.fixRate / 3.0)), color: COLORS.focused },
            { label: "PUPIL SCORE", value: Math.min(1, Math.max(0, 1 - Math.abs(current.pupil - 0.70) / 0.35)), color: "#c084fc" },
            { label: "OVERALL", value: current.focusScore, color: current.state === 0 ? COLORS.focused : current.state === 1 ? COLORS.transit : COLORS.drifted },
          ].map(m => (
            <div key={m.label} style={{ marginBottom: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 8, color: COLORS.muted, letterSpacing: 1, marginBottom: 3 }}>
                <span>{m.label}</span>
                <span style={{ color: m.color }}>{(m.value * 100).toFixed(0)}%</span>
              </div>
              <div style={{ height: 6, background: COLORS.border, borderRadius: 3, overflow: "hidden" }}>
                <div style={{
                  width: `${m.value * 100}%`, height: "100%", background: m.color,
                  borderRadius: 3, transition: "width 0.4s ease", boxShadow: `0 0 6px ${m.color}88`
                }} />
              </div>
            </div>
          )) : <div style={{ color: COLORS.muted, fontSize: 8, lineHeight: 2 }}>Start camera to see scores</div>}
          {/* Blink baseline info */}
          {blinkBaselineRef.current !== null && (
            <div style={{ marginTop: 8, padding: "6px 8px", borderRadius: 4, background: COLORS.bg, border: `1px solid ${COLORS.border}`, fontSize: 8, color: COLORS.muted }}>
              BLINK BASELINE: <span style={{ color: COLORS.accent }}>{Math.round(blinkBaselineRef.current)}/min</span>
            </div>
          )}
        </div>

        {/* Context-aware Recommendations */}
        <div style={{ background: COLORS.panel, border: `1px solid ${COLORS.border}`, borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 8, color: COLORS.muted, letterSpacing: 3, marginBottom: 10 }}>RECOMMENDATIONS</div>
          {!current ? (
            <div style={{ color: COLORS.muted, fontSize: 8, lineHeight: 1.8 }}>Start camera to get real-time cognitive recommendations.</div>
          ) : (
            <div>
              <div style={{ color: rec.color, fontSize: 9, fontWeight: 700, marginBottom: 8, letterSpacing: 1 }}>{rec.title}</div>
              {rec.items.map((t, i) => (
                <div key={i} style={{ display: "flex", gap: 8, marginBottom: 6, fontSize: 8, color: COLORS.text, lineHeight: 1.5 }}>
                  <span style={{ color: rec.color, flexShrink: 0 }}>›</span><span>{t}</span>
                </div>
              ))}
            </div>
          )}
          {/* Drift episode history */}
          {lastEpisodes.length > 0 && (
            <div style={{ marginTop: 10, borderTop: `1px solid ${COLORS.border}`, paddingTop: 8 }}>
              <div style={{ fontSize: 7, color: COLORS.muted, letterSpacing: 2, marginBottom: 6 }}>RECENT DRIFT EPISODES</div>
              {lastEpisodes.map((ep, i) => (
                <div key={i} style={{ fontSize: 7, color: COLORS.drifted, marginBottom: 3, letterSpacing: 1 }}>
                  [{i + 1}] {new Date(ep.start).toLocaleTimeString()} — {ep.duration}s
                </div>
              ))}
            </div>
          )}
          <div style={{ marginTop: 10, padding: "8px", borderRadius: 4, background: COLORS.bg, border: `1px solid ${COLORS.border}`, fontSize: 8, color: COLORS.muted, lineHeight: 2 }}>
            <div>DRIFT FREQ: <span style={{ color: driftCount > 5 ? COLORS.drifted : COLORS.focused }}>{driftCount === 0 ? "NONE" : driftCount < 3 ? "LOW" : driftCount < 8 ? "MODERATE" : "HIGH"}</span></div>
            <div>MODE: <span style={{ color: am.color }}>{activityMode}</span></div>
          </div>
        </div>
      </div>

      {/* Footer */}
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 8, color: COLORS.muted, letterSpacing: 2 }}>
        <span>COGDRIFT-NET v3.0 · EAR+BLINK+FIXATION+PUPIL+YAWN+MICROSLEEP · EMA SMOOTHED</span>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {soundPulse && <span style={{ animation: "soundpulse 0.8s ease", color: COLORS.accent }}>🔊</span>}
          <span style={{ color: cameraReady ? COLORS.focused : COLORS.muted }}>{cameraReady ? "● CAMERA LIVE" : "○ CAMERA OFF"}</span>
        </div>
      </div>
    </div>
  );
}

