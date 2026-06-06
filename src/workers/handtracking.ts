// ─────────────────────────────────────────────
//  LUMINIS — Hand Tracking Worker
// ─────────────────────────────────────────────
//
//  Runs entirely off the main thread.
//  Owns the MediaPipe Hands instance + camera
//  stream. Posts GestureUniform frames via
//  postMessage at MediaPipe's native cadence
//  (up to 60fps on desktop).
//
//  Message protocol:
//    IN  ← WorkerInMessage  (from main thread)
//    OUT → WorkerOutMessage (to main thread)
//
// ─────────────────────────────────────────────

import { Hands, type Results } from "@mediapipe/hands";
import type { WorkerInMessage, WorkerOutMessage, HandData } from "../types";
import { GestureProcessor, landmarksToMap } from "../gl/gestureUniform";

// ─── State ───────────────────────────────────

let hands: Hands | null = null;
let processor: GestureProcessor | null = null;
let stream: MediaStream | null = null;
let video: HTMLVideoElement | null = null;
let animId: number | null = null;
let running = false;

let canvasWidth = 1280;
let canvasHeight = 720;

// ─── Bootstrap ───────────────────────────────

self.onmessage = async (e: MessageEvent<WorkerInMessage>) => {
  const msg = e.data;

  switch (msg.type) {
    case "INIT": {
      canvasWidth = msg.canvasWidth;
      canvasHeight = msg.canvasHeight;
      try {
        await init();
        post({ type: "READY" });
      } catch (err) {
        post({ type: "ERROR", message: String(err) });
      }
      break;
    }

    case "START": {
      if (!running) {
        running = true;
        scheduleFrame();
      }
      break;
    }

    case "STOP": {
      running = false;
      if (animId !== null) {
        clearTimeout(animId);
        animId = null;
      }
      break;
    }

    case "RESIZE": {
      canvasWidth = msg.canvasWidth;
      canvasHeight = msg.canvasHeight;
      processor?.resize(canvasWidth, canvasHeight);
      break;
    }
  }
};

// ─── Init ────────────────────────────────────

async function init(): Promise<void> {
  processor = new GestureProcessor(canvasWidth, canvasHeight);

  // ── Camera ──────────────────────────────────
  stream = await navigator.mediaDevices.getUserMedia({
    video: {
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 60 },
      facingMode: "user",
    },
    audio: false,
  });

  // Workers can't use HTMLVideoElement directly in all browsers,
  // so we create one via the Offscreen approach where supported,
  // falling back to a standard element assigned via transferable.
  // For maximum compatibility we use a standard video element
  // owned by the worker via the OffscreenCanvas-free path.
  video = document.createElement("video"); // note: workers CAN do this in Chrome
  video.srcObject = stream;
  video.playsInline = true;
  video.muted = true;
  await video.play();

  // ── MediaPipe Hands ─────────────────────────
  hands = new Hands({
    locateFile: (file: string) =>
      `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`,
  });

  hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1, // 0=lite, 1=full — full is worth it on desktop
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.6,
  });

  hands.onResults(onResults);

  // Warm up — send one blank frame so WASM JIT compiles before first real frame
  await hands.send({ image: video });
}

// ─── Frame loop ──────────────────────────────

/**
 * We don't use requestAnimationFrame in a worker.
 * Instead we drive detection at ~60fps with setTimeout(0)
 * and let MediaPipe's internal scheduler throttle as needed.
 * This keeps CPU usage honest and avoids spinning.
 */
function scheduleFrame(): void {
  if (!running) return;
  animId = self.setTimeout(processFrame, 0) as unknown as number;
}

async function processFrame(): Promise<void> {
  if (!running || !hands || !video) return;

  try {
    await hands.send({ image: video });
  } catch {
    // MediaPipe can throw on bad frames — just skip
  }

  scheduleFrame();
}

// ─── Results handler ─────────────────────────

function onResults(results: Results): void {
  if (!processor) return;

  const handDataArray: HandData[] = [];

  if (results.multiHandLandmarks && results.multiHandedness) {
    const count = Math.min(
      results.multiHandLandmarks.length,
      results.multiHandedness.length,
      2,
    );

    for (let i = 0; i < count; i++) {
      const rawLandmarks = results.multiHandLandmarks[i];
      const rawHandedness = results.multiHandedness[i];

      if (!rawLandmarks || rawLandmarks.length < 21) continue;

      const handedness = rawHandedness.label as "Left" | "Right";
      const confidence = rawHandedness.score ?? 1;

      // MediaPipe mirrors the image — flip Left/Right to match
      // what the user sees (front-facing camera = mirrored)
      const corrected: HandData["handedness"] =
        handedness === "Left" ? "Right" : "Left";

      handDataArray.push({
        landmarks: landmarksToMap(rawLandmarks),
        handedness: corrected,
        confidence,
      });
    }
  }

  const gesture = processor.update(handDataArray);

  if (handDataArray.length === 0) {
    post({ type: "NO_HANDS" });
    // Still post the gesture so particles decay naturally
  }

  // Transfer the underlying ArrayBuffer — zero copy
  // We must detach and re-create packed next frame,
  // so processor uses a fresh Float32Array after transfer.
  const transfer = gesture.packed.buffer;

  self.postMessage({ type: "FRAME", gesture } satisfies WorkerOutMessage, {
    transfer: [transfer],
  });

  // Re-allocate packed buffer in processor after transfer
  // (processor.packed is now detached — reset it)
  resetProcessorBuffer();
}

// ─── Buffer reset after transfer ─────────────

/**
 * After Transferable postMessage, the Float32Array in the
 * processor is detached (byteLength = 0).
 * We reset it so the next frame can write into a fresh buffer.
 *
 * This is the only allocation in the hot path — 80 bytes,
 * once per frame. Unavoidable with zero-copy transfer.
 */
function resetProcessorBuffer(): void {
  if (!processor) return;
  // @ts-expect-error — accessing private field intentionally
  processor.packed = new Float32Array(20);
}

// ─── Cleanup ─────────────────────────────────

async function cleanup(): Promise<void> {
  running = false;

  if (animId !== null) {
    clearTimeout(animId);
    animId = null;
  }

  if (hands) {
    await hands.close();
    hands = null;
  }

  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }

  if (video) {
    video.srcObject = null;
    video = null;
  }

  processor = null;
}

self.addEventListener("unload", cleanup);

// ─── Typed post helper ───────────────────────

function post(msg: WorkerOutMessage, transfer?: Transferable[]): void {
  if (transfer?.length) {
    self.postMessage(msg, { transfer });
  } else {
    self.postMessage(msg);
  }
}

// ─── Null export (satisfy TS module check) ───
export {};
