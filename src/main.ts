// ─────────────────────────────────────────────
//  LUMINIS — Main Entry Point
// ─────────────────────────────────────────────
//
//  Responsibilities:
//    1. Create & size the fullscreen canvas
//    2. Init WebGL2 context
//    3. Detect GPU tier → set particle count
//    4. Spawn hand tracking worker
//    5. Run requestAnimationFrame loop
//    6. Handle resize + adaptive particle count
//    7. Render debug overlay (optional)
//
// ─────────────────────────────────────────────

import type {
  AppState,
  AppStatus,
  GestureUniform,
  LuminisConfig,
  WorkerInMessage,
  WorkerOutMessage,
} from "./types";

import { DEFAULT_PARTICLE_CONFIG, GPU_TIER_PARTICLE_COUNT } from "./types";

import {
  createGLContext,
  resizeGLContext,
  detectGPUTier,
  FPSCounter,
} from "./gl/glUtils";

import { makeNullGestureUniform } from "./gl/gestureUniform";
import { createParticleSystem, adaptParticleCount } from "./gl/particleSystem";

// ─── Config ──────────────────────────────────

const DEBUG = import.meta.env.DEV; // show overlay in dev mode only

// ─── DOM ─────────────────────────────────────

const canvas = document.getElementById("luminis-canvas") as HTMLCanvasElement;
const overlay = document.getElementById("luminis-overlay") as HTMLDivElement;
const status = document.getElementById("luminis-status") as HTMLDivElement;

// ─── App State ───────────────────────────────

const state: AppState = {
  status: "idle",
  gl: null,
  particles: null,
  gesture: makeNullGestureUniform(),
  lastFrameTime: 0,
  fps: 0,
  error: null,
};

// ─── FPS counter ─────────────────────────────

const fpsCounter = new FPSCounter(60);

// ─── Worker ──────────────────────────────────

let worker: Worker | null = null;
let adaptTimer: ReturnType<typeof setInterval> | null = null;
let maxParticleCount = 0;

// ─── Boot ────────────────────────────────────

async function boot(): Promise<void> {
  setStatus("loading-mediapipe");

  // ── GL context ────────────────────────────
  let ctx;
  try {
    ctx = createGLContext(canvas);
  } catch (err) {
    setStatus("error", String(err));
    return;
  }
  state.gl = ctx;

  // ── GPU tier ─────────────────────────────
  const tier = detectGPUTier(ctx.gl);
  maxParticleCount = GPU_TIER_PARTICLE_COUNT[tier];

  const config: LuminisConfig = {
    particles: {
      ...DEFAULT_PARTICLE_CONFIG,
      count: maxParticleCount,
    },
    gpuTier: tier,
    targetFps: 60,
    debug: DEBUG,
  };

  // ── Particle system ───────────────────────
  state.particles = createParticleSystem(ctx, config.particles);

  // ── Worker ────────────────────────────────
  setStatus("requesting-camera");

  worker = new Worker(new URL("./workers/handtracking.ts", import.meta.url), {
    type: "module",
  });

  worker.onmessage = (e: MessageEvent<WorkerOutMessage>) => {
    const msg = e.data;
    switch (msg.type) {
      case "READY":
        setStatus("running");
        worker!.postMessage({ type: "START" } satisfies WorkerInMessage);
        startLoop();
        startAdaptTimer(config);
        break;

      case "FRAME":
        state.gesture = msg.gesture;
        break;

      case "NO_HANDS":
        // gesture processor already decays — nothing extra needed
        break;

      case "ERROR":
        setStatus("error", msg.message);
        break;
    }
  };

  worker.onerror = (e) => {
    setStatus("error", `Worker error: ${e.message}`);
  };

  worker.postMessage({
    type: "INIT",
    canvasWidth: ctx.width,
    canvasHeight: ctx.height,
  } satisfies WorkerInMessage);
}

// ─── RAF Loop ────────────────────────────────

let rafId: number | null = null;

function startLoop(): void {
  if (rafId !== null) return;
  rafId = requestAnimationFrame(loop);
}

function stopLoop(): void {
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function loop(now: DOMHighResTimeStamp): void {
  rafId = requestAnimationFrame(loop);

  const { gl, particles } = state;
  if (!gl || !particles) return;

  // Handle canvas resize
  if (resizeGLContext(gl)) {
    onResize(gl.width, gl.height);
  }

  // Clear
  gl.gl.clearColor(0, 0, 0, 1);
  gl.gl.clear(gl.gl.COLOR_BUFFER_BIT);

  // Update particles on GPU (transform feedback)
  particles.update(state.gesture);

  // Draw
  particles.draw();

  // FPS
  state.fps = fpsCounter.tick();

  if (DEBUG) updateDebugOverlay(particles.config.count);
}

// ─── Resize ──────────────────────────────────

function onResize(width: number, height: number): void {
  worker?.postMessage({
    type: "RESIZE",
    canvasWidth: width,
    canvasHeight: height,
  } satisfies WorkerInMessage);
}

const resizeObserver = new ResizeObserver(() => {
  if (state.gl) resizeGLContext(state.gl);
});
resizeObserver.observe(canvas);

// ─── Adaptive particle count ─────────────────

function startAdaptTimer(config: LuminisConfig): void {
  if (adaptTimer) clearInterval(adaptTimer);

  adaptTimer = setInterval(() => {
    const { particles, gl } = state;
    if (!particles || !gl || state.fps === 0) return;

    const newConfig = adaptParticleCount(
      particles.config,
      state.fps,
      maxParticleCount,
    );

    if (newConfig) {
      // Particle buffers are fixed-size — must recreate system
      particles.dispose();
      state.particles = createParticleSystem(gl, newConfig);
    }
  }, 2000); // check every 2 seconds
}

// ─── Status helpers ──────────────────────────

function setStatus(s: AppStatus, msg?: string): void {
  state.status = s;
  state.error = msg ?? null;

  const messages: Record<AppStatus, string> = {
    idle: "",
    "requesting-camera": "📷 Requesting camera access…",
    "camera-denied": "❌ Camera access denied. Please allow camera and reload.",
    "loading-mediapipe": "⏳ Loading hand tracking…",
    running: "",
    error: `❌ ${msg ?? "Unknown error"}`,
  };

  const text = messages[s];
  if (status) status.textContent = text;

  // Hide overlay once running
  if (s === "running" && overlay) {
    overlay.style.opacity = "0";
    setTimeout(() => {
      overlay.style.display = "none";
    }, 600);
  }
}

// ─── Debug overlay ───────────────────────────

const debugEl = DEBUG
  ? (() => {
      const el = document.createElement("div");
      el.id = "luminis-debug";
      el.style.cssText = `
        position: fixed;
        top: 12px; left: 12px;
        font: 11px/1.6 monospace;
        color: rgba(255,255,255,0.55);
        pointer-events: none;
        z-index: 100;
        white-space: pre;
      `;
      document.body.appendChild(el);
      return el;
    })()
  : null;

function updateDebugOverlay(particleCount: number): void {
  if (!debugEl) return;
  const { fps, gl } = state;
  const tier = gl ? detectGPUTier(gl.gl) : "?";
  debugEl.textContent = [
    `fps      ${fps}`,
    `particles ${(particleCount / 1_000).toFixed(0)}k`,
    `gpu tier  ${tier}`,
    `canvas   ${gl?.width ?? 0}×${gl?.height ?? 0}`,
  ].join("\n");
}

// ─── Visibility ──────────────────────────────
// Pause worker + loop when tab is hidden to save GPU/CPU

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopLoop();
    worker?.postMessage({ type: "STOP" } satisfies WorkerInMessage);
  } else if (state.status === "running") {
    worker?.postMessage({ type: "START" } satisfies WorkerInMessage);
    startLoop();
  }
});

// ─── Cleanup ─────────────────────────────────

window.addEventListener("beforeunload", () => {
  stopLoop();
  if (adaptTimer) clearInterval(adaptTimer);
  worker?.terminate();
  state.particles?.dispose();
  resizeObserver.disconnect();
});

// ─── Go ──────────────────────────────────────

boot().catch((err) => setStatus("error", String(err)));
