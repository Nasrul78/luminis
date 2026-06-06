// ─────────────────────────────────────────────
//  LUMINIS — Particle System
// ─────────────────────────────────────────────
//
//  Owns all GPU resources for the particle sim:
//    - Two ping-pong VAOs + buffers (TF swap)
//    - One WebGLProgram (update + render modes)
//    - Gesture UBO
//    - Per-frame update() and draw() calls
//
//  CPU never touches particle data after init.
// ─────────────────────────────────────────────

import type {
  GLContext,
  ParticleConfig,
  ParticleSystem,
  GestureUniform,
  PingPongBuffer,
} from "../types";

import {
  buildProgram,
  createBuffer,
  createParticleVAO,
  createGestureUBO,
  createTransformFeedback,
  uploadGestureUBO,
  bindGestureBlock,
  initParticleData,
} from "./glUtils";

import vertSrc from "../shaders/particle.vert?raw";
import fragSrc from "../shaders/particle.frag?raw";

// ─── Transform Feedback varyings ─────────────
// Must match the `out` variable names in particle.vert
const TF_VARYINGS = ["tf_position", "tf_velocity", "tf_life"];

// ─── Factory ─────────────────────────────────

export function createParticleSystem(
  ctx: GLContext,
  config: ParticleConfig,
): ParticleSystem {
  const { gl, width, height } = ctx;

  // ── Compile program ───────────────────────
  const glProgram = buildProgram(gl, vertSrc, fragSrc, {
    transformFeedbackVaryings: TF_VARYINGS,
    transformFeedbackMode: gl.INTERLEAVED_ATTRIBS,
  });

  // ── Bind gesture UBO ──────────────────────
  bindGestureBlock(gl, glProgram.program);
  const gestureUBO = createGestureUBO(gl);

  // ── Init particle data ────────────────────
  const data = initParticleData(config.count, width, height);
  const bufA = createBuffer(gl, data, gl.DYNAMIC_COPY);
  const bufB = createBuffer(gl, data, gl.DYNAMIC_COPY);

  // ── VAOs ──────────────────────────────────
  // Each VAO describes how to read from its buffer.
  // During update: readVAO feeds TF which writes to writeBuf.
  // During render: readVAO feeds the draw call.
  const vaoA = createParticleVAO(gl, glProgram, bufA);
  const vaoB = createParticleVAO(gl, glProgram, bufB);

  // ── Transform Feedbacks ───────────────────
  // TF_A writes into bufA, TF_B writes into bufB.
  // When reading from vaoA we write via tfB, and vice versa.
  const tfA = createTransformFeedback(gl, bufA);
  const tfB = createTransformFeedback(gl, bufB);

  // ── Ping-pong state ───────────────────────
  // read  = VAO we read particle data FROM this frame
  // write = TF  we write updated data INTO this frame
  // After swap: read ↔ write
  let readVAO = vaoA;
  let writeVAO = vaoB;
  let writeTF = tfB; // TF bound to writeVAO's buffer
  let readTF = tfA;

  const pingPong: PingPongBuffer = {
    read: vaoA,
    write: vaoB,
    readBuf: bufA,
    writeBuf: bufB,
    transformFeedback: tfB,
    swap() {
      // Toggle read/write
      [readVAO, writeVAO] = [writeVAO, readVAO];
      [writeTF, readTF] = [readTF, writeTF];
      // Keep the public fields in sync (used by dispose)
      this.read = readVAO;
      this.write = writeVAO;
      this.transformFeedback = writeTF;
    },
  };

  // ── Resolve uniform locations ─────────────
  const u = glProgram.uniforms;

  // ── Frame counter ─────────────────────────
  let frameCount = 0;
  let startTime = performance.now();

  // ─── update ────────────────────────────────

  function update(gesture: GestureUniform): void {
    const now = performance.now();
    const elapsed = (now - startTime) * 0.001;
    const deltaTime = Math.min(1 / 30, 1 / 60); // cap at 30fps equivalent

    // Upload gesture data to UBO
    uploadGestureUBO(gl, gestureUBO, gesture.packed);

    gl.useProgram(glProgram.program);

    // Set update-mode uniforms
    gl.uniform1i(u["u_mode"]!, 0);
    gl.uniform2f(u["u_resolution"]!, ctx.width, ctx.height);
    gl.uniform1f(u["u_time"]!, elapsed);
    gl.uniform1f(u["u_deltaTime"]!, deltaTime);
    gl.uniform1f(u["u_decay"]!, config.decay);
    gl.uniform1f(u["u_turbulence"]!, config.turbulence);
    gl.uniform1f(u["u_speed"]!, config.speed);

    // Bind read VAO → feeds vertex shader
    gl.bindVertexArray(readVAO);

    // Bind write TF → captures shader outputs
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, writeTF);

    // Rasterization off during update pass
    gl.enable(gl.RASTERIZER_DISCARD);
    gl.beginTransformFeedback(gl.POINTS);

    gl.drawArrays(gl.POINTS, 0, config.count);

    gl.endTransformFeedback();
    gl.disable(gl.RASTERIZER_DISCARD);

    // Unbind to avoid feedback loop on next draw
    gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
    gl.bindVertexArray(null);

    // Swap: write buffer becomes read buffer next frame
    pingPong.swap();
    frameCount++;
  }

  // ─── draw ──────────────────────────────────

  function draw(): void {
    gl.useProgram(glProgram.program);

    // Render-mode uniforms
    gl.uniform1i(u["u_mode"]!, 1);
    gl.uniform2f(u["u_resolution"]!, ctx.width, ctx.height);
    gl.uniform1f(u["u_pointSize"]!, config.pointSize);

    // Colors
    gl.uniform4fv(u["u_colorA"]!, config.colorA);
    gl.uniform4fv(u["u_colorB"]!, config.colorB);

    // Read from the buffer that was just written by update()
    // After swap, readVAO points to the freshly updated data
    gl.bindVertexArray(readVAO);
    gl.drawArrays(gl.POINTS, 0, config.count);
    gl.bindVertexArray(null);
  }

  // ─── dispose ───────────────────────────────

  function dispose(): void {
    gl.deleteVertexArray(vaoA);
    gl.deleteVertexArray(vaoB);
    gl.deleteBuffer(bufA);
    gl.deleteBuffer(bufB);
    gl.deleteTransformFeedback(tfA);
    gl.deleteTransformFeedback(tfB);
    gl.deleteBuffer(gestureUBO);
    gl.deleteProgram(glProgram.program);
  }

  return {
    config,
    pingPong,
    updateProgram: glProgram,
    renderProgram: glProgram, // same program, different u_mode
    frameCount,
    update,
    draw,
    dispose,
  };
}

// ─── Adaptive particle count ─────────────────

/**
 * Adjusts particle count based on rolling FPS.
 * Call once per second from the main loop.
 * Returns a new config if count should change, null otherwise.
 *
 * Strategy:
 *   fps < 50  → reduce by 20%
 *   fps > 58  → increase by 10% (up to original max)
 */
export function adaptParticleCount(
  currentConfig: ParticleConfig,
  fps: number,
  maxCount: number,
): ParticleConfig | null {
  const count = currentConfig.count;

  if (fps < 50 && count > 50_000) {
    return {
      ...currentConfig,
      count: Math.max(50_000, Math.floor(count * 0.8)),
    };
  }

  if (fps > 58 && count < maxCount) {
    return {
      ...currentConfig,
      count: Math.min(maxCount, Math.floor(count * 1.1)),
    };
  }

  return null;
}
