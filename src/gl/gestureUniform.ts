// ─────────────────────────────────────────────
//  LUMINIS — Gesture Uniform Processor
// ─────────────────────────────────────────────
//
//  Converts raw MediaPipe landmark arrays into
//  the packed GestureUniform that gets uploaded
//  to the GPU via UBO every frame.
//
//  UBO layout (80 bytes, 20 floats total):
//  Hand 0: floats  0– 9
//  Hand 1: floats 10–19
//
//  Per hand (10 floats):
//    [0] tipX       index fingertip X (0–1, canvas-space)
//    [1] tipY       index fingertip Y (0–1, canvas-space)
//    [2] velX       fingertip velocity X (pixels/frame, normalized)
//    [3] velY       fingertip velocity Y (pixels/frame, normalized)
//    [4] spread     avg fingertip spread (0–1)
//    [5] palmX      palm center X (0–1)
//    [6] palmY      palm center Y (0–1)
//    [7] strength   gesture intensity (0–1)
//    [8] handedness 0.0 = Left, 1.0 = Right
//    [9] active     1.0 = hand present, 0.0 = absent
//
// ─────────────────────────────────────────────

import type {
  GestureUniform,
  GestureHandData,
  HandData,
  Landmark,
  LandmarkIndex,
  LandmarkMap,
  Vec2,
} from "../types";

// ─── Constants ───────────────────────────────

/** MediaPipe landmark indices we actually use */
const WRIST = 0 as LandmarkIndex;
const THUMB_TIP = 4 as LandmarkIndex;
const INDEX_TIP = 8 as LandmarkIndex;
const MIDDLE_TIP = 12 as LandmarkIndex;
const RING_TIP = 16 as LandmarkIndex;
const PINKY_TIP = 20 as LandmarkIndex;

const FINGERTIPS: LandmarkIndex[] = [
  THUMB_TIP,
  INDEX_TIP,
  MIDDLE_TIP,
  RING_TIP,
  PINKY_TIP,
];

/** How fast velocity decays when no hand is detected (per frame) */
const VELOCITY_DECAY = 0.85;

/** Max pixels/frame for velocity normalization */
const MAX_VELOCITY_PX = 40;

/** Spread normalization reference (fraction of canvas diagonal) */
const MAX_SPREAD = 0.35;

/** Frames to keep a hand "alive" after MediaPipe loses it */
const HAND_LINGER_FRAMES = 8;

// ─── Internal State ──────────────────────────

interface HandState {
  data: GestureHandData;
  prevTip: Vec2;
  lingerFrames: number;
  initialized: boolean;
}

function makeEmptyHandData(handedness: 0 | 1 = 0): GestureHandData {
  return {
    tipX: 0.5,
    tipY: 0.5,
    velX: 0,
    velY: 0,
    spread: 0,
    palmX: 0.5,
    palmY: 0.5,
    strength: 0,
    handedness,
    active: 0,
  };
}

function makeHandState(handedness: 0 | 1 = 0): HandState {
  return {
    data: makeEmptyHandData(handedness),
    prevTip: [0.5, 0.5],
    lingerFrames: 0,
    initialized: false,
  };
}

// ─── GestureProcessor ────────────────────────

export class GestureProcessor {
  private states: [HandState, HandState] = [makeHandState(0), makeHandState(1)];

  /** Packed buffer reused every frame — no allocations in hot path */
  private packed = new Float32Array(20);

  private canvasWidth: number;
  private canvasHeight: number;

  constructor(canvasWidth: number, canvasHeight: number) {
    this.canvasWidth = canvasWidth;
    this.canvasHeight = canvasHeight;
  }

  resize(w: number, h: number): void {
    this.canvasWidth = w;
    this.canvasHeight = h;
  }

  // ─── Main update ───────────────────────────

  /**
   * Call once per MediaPipe frame with the detected hands array.
   * Returns a GestureUniform ready for UBO upload.
   *
   * @param hands  Up to 2 HandData objects from the worker.
   *               Pass empty array when no hands detected.
   */
  update(hands: HandData[]): GestureUniform {
    // Mark all slots as not updated this frame
    const updated = [false, false];

    for (const hand of hands) {
      // Slot 0 = Left, Slot 1 = Right
      const slot = hand.handedness === "Left" ? 0 : 1;
      this.updateSlot(slot, hand);
      updated[slot] = true;
    }

    // Decay / linger slots that weren't updated
    for (let i = 0; i < 2; i++) {
      if (!updated[i]) {
        this.decaySlot(i as 0 | 1);
      }
    }

    return this.buildUniform();
  }

  // ─── Slot update ───────────────────────────

  private updateSlot(slot: 0 | 1, hand: HandData): void {
    const state = this.states[slot];
    const lm = hand.landmarks;

    const indexTip = lm[INDEX_TIP];
    const palm = lm[WRIST];

    // Flip Y: MediaPipe Y=0 is top, canvas Y=0 is also top — keep as-is
    const tipX = clamp(indexTip.x, 0, 1);
    const tipY = clamp(indexTip.y, 0, 1);

    // Velocity in normalized canvas units/frame
    let velX = 0;
    let velY = 0;

    if (state.initialized) {
      const rawVelX = (tipX - state.prevTip[0]) * this.canvasWidth;
      const rawVelY = (tipY - state.prevTip[1]) * this.canvasHeight;
      velX = clamp(rawVelX / MAX_VELOCITY_PX, -1, 1);
      velY = clamp(rawVelY / MAX_VELOCITY_PX, -1, 1);
    }

    const spread = computeSpread(lm, this.canvasWidth, this.canvasHeight);
    const strength = computeStrength(velX, velY, spread);

    state.data = {
      tipX,
      tipY,
      velX,
      velY,
      spread,
      palmX: clamp(palm.x, 0, 1),
      palmY: clamp(palm.y, 0, 1),
      strength,
      handedness: slot as 0 | 1,
      active: 1,
    };

    state.prevTip = [tipX, tipY];
    state.lingerFrames = HAND_LINGER_FRAMES;
    state.initialized = true;
  }

  // ─── Slot decay ────────────────────────────

  private decaySlot(slot: 0 | 1): void {
    const state = this.states[slot];

    if (state.lingerFrames > 0) {
      // Still lingering — decay velocity and strength
      state.lingerFrames--;
      const d = state.data;
      d.velX *= VELOCITY_DECAY;
      d.velY *= VELOCITY_DECAY;
      d.strength *= VELOCITY_DECAY;
      // Keep active=1 during linger so particles keep reacting
    } else {
      // Fully gone — zero out
      const h = state.data.handedness;
      state.data = makeEmptyHandData(h);
      state.initialized = false;
    }
  }

  // ─── Pack into Float32Array ─────────────────

  private buildUniform(): GestureUniform {
    const p = this.packed;

    for (let i = 0; i < 2; i++) {
      const d = this.states[i].data;
      const off = i * 10;
      p[off + 0] = d.tipX;
      p[off + 1] = d.tipY;
      p[off + 2] = d.velX;
      p[off + 3] = d.velY;
      p[off + 4] = d.spread;
      p[off + 5] = d.palmX;
      p[off + 6] = d.palmY;
      p[off + 7] = d.strength;
      p[off + 8] = d.handedness;
      p[off + 9] = d.active;
    }

    return {
      hands: [{ ...this.states[0].data }, { ...this.states[1].data }],
      packed: p,
    };
  }

  // ─── Public accessors ──────────────────────

  get anyHandActive(): boolean {
    return this.states[0].data.active === 1 || this.states[1].data.active === 1;
  }

  get combinedStrength(): number {
    return Math.min(
      1,
      this.states[0].data.strength + this.states[1].data.strength,
    );
  }

  reset(): void {
    this.states[0] = makeHandState(0);
    this.states[1] = makeHandState(1);
    this.packed.fill(0);
  }
}

// ─── Math helpers ────────────────────────────

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Average distance between all fingertip pairs,
 * normalized to 0–1 via MAX_SPREAD.
 */
function computeSpread(lm: LandmarkMap, _w: number, _h: number): number {
  let totalDist = 0;
  let pairs = 0;

  for (let i = 0; i < FINGERTIPS.length; i++) {
    for (let j = i + 1; j < FINGERTIPS.length; j++) {
      const a = lm[FINGERTIPS[i]];
      const b = lm[FINGERTIPS[j]];
      totalDist += dist2D(a, b);
      pairs++;
    }
  }

  const avgDist = totalDist / pairs;
  return clamp(avgDist / MAX_SPREAD, 0, 1);
}

function dist2D(a: Landmark, b: Landmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

/**
 * Gesture strength = blend of velocity magnitude and spread.
 * Fast movement OR open hand = strong effect on particles.
 */
function computeStrength(velX: number, velY: number, spread: number): number {
  const velMag = Math.min(1, Math.sqrt(velX * velX + velY * velY));
  // 70% velocity, 30% spread
  return clamp(velMag * 0.7 + spread * 0.3, 0, 1);
}

// ─── Null uniform (no hands) ─────────────────

/** Pre-built zero uniform for frames before any hand is detected */
export function makeNullGestureUniform(): GestureUniform {
  return {
    hands: [makeEmptyHandData(0), makeEmptyHandData(1)],
    packed: new Float32Array(20),
  };
}

// ─── Landmark array → LandmarkMap ────────────

/**
 * MediaPipe returns landmarks as a flat array of {x,y,z} objects.
 * We only extract the indices we care about.
 */
export function landmarksToMap(
  raw: Array<{ x: number; y: number; z: number }>,
): LandmarkMap {
  const indices: LandmarkIndex[] = [
    WRIST,
    THUMB_TIP,
    INDEX_TIP,
    MIDDLE_TIP,
    RING_TIP,
    PINKY_TIP,
  ];

  const map = {} as LandmarkMap;
  for (const idx of indices) {
    const lm = raw[idx];
    map[idx] = { x: lm.x, y: lm.y, z: lm.z };
  }
  return map;
}
