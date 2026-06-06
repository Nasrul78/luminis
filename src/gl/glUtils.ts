// ─────────────────────────────────────────────
//  LUMINIS — WebGL2 Utilities
// ─────────────────────────────────────────────

import type { GLContext, GLProgram, LuminisConfig } from "../types";

// ─── Context ─────────────────────────────────

export function createGLContext(canvas: HTMLCanvasElement): GLContext {
  const gl = canvas.getContext("webgl2", {
    antialias: false, // particles don't need MSAA
    alpha: false, // opaque canvas, saves compositing
    depth: false, // no depth test needed for 2D particles
    stencil: false,
    preserveDrawingBuffer: false,
    powerPreference: "high-performance", // force discrete GPU on laptops
    failIfMajorPerformanceCaveat: false,
  }) as WebGL2RenderingContext | null;

  if (!gl) {
    throw new Error(
      "WebGL2 is not supported in this browser. " +
        "Please use Chrome 58+, Firefox 51+, or Edge 79+.",
    );
  }

  const pixelRatio = Math.min(window.devicePixelRatio ?? 1, 2); // cap at 2x
  const width = canvas.clientWidth * pixelRatio;
  const height = canvas.clientHeight * pixelRatio;

  canvas.width = width;
  canvas.height = height;
  gl.viewport(0, 0, width, height);

  // additive blending — particles glow naturally when dense
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);

  return { gl, canvas, width, height, pixelRatio };
}

export function resizeGLContext(ctx: GLContext): boolean {
  const { gl, canvas } = ctx;
  const pixelRatio = Math.min(window.devicePixelRatio ?? 1, 2);
  const width = canvas.clientWidth * pixelRatio;
  const height = canvas.clientHeight * pixelRatio;

  if (ctx.width === width && ctx.height === height) return false;

  canvas.width = width;
  canvas.height = height;
  gl.viewport(0, 0, width, height);
  ctx.width = width;
  ctx.height = height;
  ctx.pixelRatio = pixelRatio;
  return true;
}

// ─── Shader Compilation ──────────────────────

export function compileShader(
  gl: WebGL2RenderingContext,
  source: string,
  type: number, // gl.VERTEX_SHADER | gl.FRAGMENT_SHADER
): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("Failed to create shader object");

  // vite-plugin-glsl may inject a preamble before #version — strip and
  // re-prepend it as the guaranteed first line to avoid compile errors.
  const stripped = source.replace(/^\s*#version\s+[^\n]*\n?/, "");
  gl.shaderSource(shader, "#version 300 es\n" + stripped);
  gl.compileShader(shader);

  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader) ?? "Unknown error";
    const typeName = type === gl.VERTEX_SHADER ? "VERTEX" : "FRAGMENT";
    gl.deleteShader(shader);
    throw new Error(`[${typeName} SHADER] Compile error:\n${log}`);
  }

  return shader;
}

// ─── Program Linking ─────────────────────────

export interface ProgramOptions {
  /** For Transform Feedback programs — varyings to capture */
  transformFeedbackVaryings?: string[];
  /** gl.INTERLEAVED_ATTRIBS (default) or gl.SEPARATE_ATTRIBS */
  transformFeedbackMode?: number;
}

export function createProgram(
  gl: WebGL2RenderingContext,
  vertSrc: string,
  fragSrc: string,
  options: ProgramOptions = {},
): WebGLProgram {
  const vert = compileShader(gl, vertSrc, gl.VERTEX_SHADER);
  const frag = compileShader(gl, fragSrc, gl.FRAGMENT_SHADER);

  const program = gl.createProgram();
  if (!program) throw new Error("Failed to create program object");

  gl.attachShader(program, vert);
  gl.attachShader(program, frag);

  // Must be set BEFORE linking for transform feedback
  if (options.transformFeedbackVaryings?.length) {
    gl.transformFeedbackVaryings(
      program,
      options.transformFeedbackVaryings,
      options.transformFeedbackMode ?? gl.INTERLEAVED_ATTRIBS,
    );
  }

  gl.linkProgram(program);

  // Shaders are now baked into program — free them
  gl.detachShader(program, vert);
  gl.detachShader(program, frag);
  gl.deleteShader(vert);
  gl.deleteShader(frag);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program) ?? "Unknown error";
    gl.deleteProgram(program);
    throw new Error(`[PROGRAM] Link error:\n${log}`);
  }

  return program;
}

/**
 * Reflects all active uniforms and attribs from a linked program.
 * Returns a GLProgram with pre-resolved locations.
 */
export function reflectProgram(
  gl: WebGL2RenderingContext,
  program: WebGLProgram,
): GLProgram {
  const uniforms: Record<string, WebGLUniformLocation | null> = {};
  const attribs: Record<string, number> = {};

  const uniformCount = gl.getProgramParameter(
    program,
    gl.ACTIVE_UNIFORMS,
  ) as number;
  for (let i = 0; i < uniformCount; i++) {
    const info = gl.getActiveUniform(program, i);
    if (info) {
      // Strip [0] from array uniforms
      const name = info.name.replace(/\[0\]$/, "");
      uniforms[name] = gl.getUniformLocation(program, name);
    }
  }

  const attribCount = gl.getProgramParameter(
    program,
    gl.ACTIVE_ATTRIBUTES,
  ) as number;
  for (let i = 0; i < attribCount; i++) {
    const info = gl.getActiveAttrib(program, i);
    if (info) {
      attribs[info.name] = gl.getAttribLocation(program, info.name);
    }
  }

  return { program, uniforms, attribs };
}

/** Compile + link + reflect in one call */
export function buildProgram(
  gl: WebGL2RenderingContext,
  vertSrc: string,
  fragSrc: string,
  options: ProgramOptions = {},
): GLProgram {
  const program = createProgram(gl, vertSrc, fragSrc, options);
  return reflectProgram(gl, program);
}

// ─── Buffers ─────────────────────────────────

export function createBuffer(
  gl: WebGL2RenderingContext,
  data: Float32Array,
  usage: number = gl.DYNAMIC_COPY, // DYNAMIC_COPY for TF ping-pong
): WebGLBuffer {
  const buf = gl.createBuffer();
  if (!buf) throw new Error("Failed to create buffer");
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, data, usage);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);
  return buf;
}

/**
 * Each particle is 6 floats interleaved:
 *   [posX, posY, velX, velY, life, _pad]
 *
 * Stride: 6 × 4 = 24 bytes
 */
export const PARTICLE_STRIDE = 6; // floats per particle
export const PARTICLE_STRIDE_BYTES = PARTICLE_STRIDE * 4;

export function initParticleData(
  count: number,
  width: number,
  height: number,
): Float32Array {
  const data = new Float32Array(count * PARTICLE_STRIDE);
  for (let i = 0; i < count; i++) {
    const base = i * PARTICLE_STRIDE;
    data[base + 0] = Math.random() * width; // posX
    data[base + 1] = Math.random() * height; // posY
    data[base + 2] = (Math.random() - 0.5) * 0.5; // velX
    data[base + 3] = (Math.random() - 0.5) * 0.5; // velY
    data[base + 4] = Math.random(); // life (0–1)
    data[base + 5] = 0; // padding
  }
  return data;
}

// ─── VAO helpers ─────────────────────────────

/**
 * Creates a VAO that reads from buf with the standard
 * particle attribute layout (pos, vel, life).
 */
export function createParticleVAO(
  gl: WebGL2RenderingContext,
  program: GLProgram,
  buf: WebGLBuffer,
): WebGLVertexArrayObject {
  const vao = gl.createVertexArray();
  if (!vao) throw new Error("Failed to create VAO");

  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);

  const stride = PARTICLE_STRIDE_BYTES;

  const aPos = program.attribs["a_position"] ?? 0;
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, stride, 0);

  const aVel = program.attribs["a_velocity"] ?? 1;
  gl.enableVertexAttribArray(aVel);
  gl.vertexAttribPointer(aVel, 2, gl.FLOAT, false, stride, 8); // offset 8 bytes

  const aLife = program.attribs["a_life"] ?? 2;
  gl.enableVertexAttribArray(aLife);
  gl.vertexAttribPointer(aLife, 1, gl.FLOAT, false, stride, 16); // offset 16 bytes

  gl.bindVertexArray(null);
  gl.bindBuffer(gl.ARRAY_BUFFER, null);

  return vao;
}

// ─── Uniform Buffer Object (UBO) ─────────────

export const GESTURE_UBO_BINDING = 0; // binding point
export const GESTURE_UBO_SIZE = 80; // 2 hands × 10 floats × 4 bytes

export function createGestureUBO(gl: WebGL2RenderingContext): WebGLBuffer {
  const buf = gl.createBuffer();
  if (!buf) throw new Error("Failed to create UBO");
  gl.bindBuffer(gl.UNIFORM_BUFFER, buf);
  gl.bufferData(gl.UNIFORM_BUFFER, GESTURE_UBO_SIZE, gl.DYNAMIC_DRAW);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, GESTURE_UBO_BINDING, buf);
  gl.bindBuffer(gl.UNIFORM_BUFFER, null);
  return buf;
}

export function uploadGestureUBO(
  gl: WebGL2RenderingContext,
  ubo: WebGLBuffer,
  data: Float32Array, // must be exactly 20 floats (80 bytes)
): void {
  gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
  gl.bufferSubData(gl.UNIFORM_BUFFER, 0, data);
  gl.bindBuffer(gl.UNIFORM_BUFFER, null);
}

/** Bind a program's uniform block to the gesture UBO binding point */
export function bindGestureBlock(
  gl: WebGL2RenderingContext,
  program: WebGLProgram,
  blockName: string = "GestureBlock",
): void {
  const idx = gl.getUniformBlockIndex(program, blockName);
  if (idx === gl.INVALID_INDEX) {
    console.warn(`[UBO] Uniform block "${blockName}" not found in program`);
    return;
  }
  gl.uniformBlockBinding(program, idx, GESTURE_UBO_BINDING);
}

// ─── Transform Feedback ──────────────────────

export function createTransformFeedback(
  gl: WebGL2RenderingContext,
  writeBuf: WebGLBuffer,
): WebGLTransformFeedback {
  const tf = gl.createTransformFeedback();
  if (!tf) throw new Error("Failed to create TransformFeedback");
  gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, tf);
  gl.bindBufferBase(gl.TRANSFORM_FEEDBACK_BUFFER, 0, writeBuf);
  gl.bindTransformFeedback(gl.TRANSFORM_FEEDBACK, null);
  return tf;
}

// ─── GPU Tier Detection ───────────────────────

export function detectGPUTier(
  gl: WebGL2RenderingContext,
): LuminisConfig["gpuTier"] {
  const ext = gl.getExtension("WEBGL_debug_renderer_info");
  if (!ext) return "mid";

  const renderer = gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) as string;
  const r = renderer.toLowerCase();

  // Integrated / low-end
  if (
    r.includes("intel") ||
    r.includes("llvmpipe") ||
    r.includes("swiftshader") ||
    r.includes("mali-4") ||
    r.includes("adreno 5")
  )
    return "low";

  // High-end discrete
  if (
    r.includes("rtx") ||
    r.includes("rx 6") ||
    r.includes("rx 7") ||
    r.includes("radeon pro") ||
    r.includes("4080") ||
    r.includes("4090") ||
    r.includes("3080") ||
    r.includes("3090")
  )
    return "high";

  return "mid";
}

// ─── Frame Timing / FPS ──────────────────────

export class FPSCounter {
  private samples: number[] = [];
  private maxSamples: number;
  private last: number = performance.now();

  constructor(maxSamples = 60) {
    this.maxSamples = maxSamples;
  }

  tick(): number {
    const now = performance.now();
    const delta = now - this.last;
    this.last = now;
    this.samples.push(delta);
    if (this.samples.length > this.maxSamples) this.samples.shift();
    const avg = this.samples.reduce((a, b) => a + b, 0) / this.samples.length;
    return Math.round(1000 / avg);
  }

  get fps(): number {
    if (this.samples.length === 0) return 0;
    const avg = this.samples.reduce((a, b) => a + b, 0) / this.samples.length;
    return Math.round(1000 / avg);
  }
}

// ─── Cleanup ─────────────────────────────────

export function deleteProgram(gl: WebGL2RenderingContext, p: GLProgram): void {
  gl.deleteProgram(p.program);
}
