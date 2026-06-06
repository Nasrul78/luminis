// ─────────────────────────────────────────────
//  LUMINIS — Core Types
// ─────────────────────────────────────────────

// ─── WebGL ───────────────────────────────────

export interface GLContext {
  gl: WebGL2RenderingContext;
  canvas: HTMLCanvasElement;
  width: number;
  height: number;
  pixelRatio: number;
}

export interface GLProgram {
  program: WebGLProgram;
  uniforms: Record<string, WebGLUniformLocation | null>;
  attribs: Record<string, number>;
}

export interface PingPongBuffer {
  read: WebGLVertexArrayObject;
  write: WebGLVertexArrayObject;
  readBuf: WebGLBuffer; // positions + velocities interleaved
  writeBuf: WebGLBuffer;
  transformFeedback: WebGLTransformFeedback;
  swap: () => void;
}

// ─── Particles ───────────────────────────────

export interface ParticleConfig {
  count: number; // total particles, fixed at init
  speed: number; // base speed scalar
  decay: number; // velocity decay per frame (0–1)
  turbulence: number; // random noise strength
  pointSize: number; // base gl_PointSize
  colorA: Vec4; // color at low speed
  colorB: Vec4; // color at high speed
}

export interface ParticleSystem {
  config: ParticleConfig;
  pingPong: PingPongBuffer;
  updateProgram: GLProgram; // transform feedback program
  renderProgram: GLProgram; // draw program
  frameCount: number;
  update: (gesture: GestureUniform) => void;
  draw: () => void;
  dispose: () => void;
}

// ─── Gesture ─────────────────────────────────

/**
 * MediaPipe landmark index → world-space position
 * We only care about fingertips + palm center:
 *   0  = wrist
 *   4  = thumb tip
 *   8  = index tip
 *   12 = middle tip
 *   16 = ring tip
 *   20 = pinky tip
 */
export type LandmarkIndex = 0 | 4 | 8 | 12 | 16 | 20;

export interface Landmark {
  x: number; // normalized 0–1 (canvas space after mapping)
  y: number;
  z: number; // depth, negative = closer to camera
}

export type LandmarkMap = Record<LandmarkIndex, Landmark>;

export interface HandData {
  landmarks: LandmarkMap;
  handedness: "Left" | "Right";
  confidence: number; // 0–1
}

/**
 * Processed gesture data uploaded to GPU via UBO each frame.
 * Max 2 hands. Packed as flat Float32Array for bufferSubData.
 *
 * Layout per hand (10 floats):
 *   [0]  tipX        — index fingertip X (normalized 0–1)
 *   [1]  tipY        — index fingertip Y
 *   [2]  velX        — fingertip velocity X (pixels/frame)
 *   [3]  velY        — fingertip velocity Y
 *   [4]  spread      — avg distance between fingertips (0–1)
 *   [5]  palmX       — palm center X
 *   [6]  palmY       — palm center Y
 *   [7]  strength    — gesture intensity (0–1)
 *   [8]  handedness  — 0.0 = Left, 1.0 = Right
 *   [9]  active      — 1.0 if hand detected, 0.0 if not
 *
 * Total UBO size: 2 hands × 10 floats × 4 bytes = 80 bytes
 */
export interface GestureUniform {
  hands: [GestureHandData, GestureHandData];
  packed: Float32Array; // ready for gl.bufferSubData
}

export interface GestureHandData {
  tipX: number;
  tipY: number;
  velX: number;
  velY: number;
  spread: number;
  palmX: number;
  palmY: number;
  strength: number;
  handedness: 0 | 1;
  active: 0 | 1;
}

// ─── Worker Messages ─────────────────────────

export type WorkerInMessage =
  | { type: "INIT"; canvasWidth: number; canvasHeight: number }
  | { type: "START" }
  | { type: "STOP" }
  | { type: "RESIZE"; canvasWidth: number; canvasHeight: number };

export type WorkerOutMessage =
  | { type: "READY" }
  | { type: "FRAME"; gesture: GestureUniform }
  | { type: "ERROR"; message: string }
  | { type: "NO_HANDS" };

// ─── App State ───────────────────────────────

export type AppStatus =
  | "idle"
  | "requesting-camera"
  | "camera-denied"
  | "loading-mediapipe"
  | "running"
  | "error";

export interface AppState {
  status: AppStatus;
  gl: GLContext | null;
  particles: ParticleSystem | null;
  gesture: GestureUniform;
  lastFrameTime: number;
  fps: number;
  error: string | null;
}

// ─── Math Primitives ─────────────────────────

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];
export type Mat4 = Float32Array; // column-major 4×4

// ─── Config ──────────────────────────────────

export interface LuminisConfig {
  particles: ParticleConfig;
  /** GPU tier detected at runtime, affects default particle count */
  gpuTier: "low" | "mid" | "high";
  /** Target framerate — adaptive particle count scales to hit this */
  targetFps: number;
  /** Show FPS + particle count debug overlay */
  debug: boolean;
}

export const DEFAULT_PARTICLE_CONFIG: ParticleConfig = {
  count: 500_000,
  speed: 1.2,
  decay: 0.97,
  turbulence: 0.003,
  pointSize: 1.5,
  colorA: [0.1, 0.4, 1.0, 0.6],
  colorB: [1.0, 0.3, 0.8, 1.0],
};

export const GPU_TIER_PARTICLE_COUNT: Record<LuminisConfig["gpuTier"], number> =
  {
    low: 200_000,
    mid: 800_000,
    high: 3_000_000,
  };
