// ─────────────────────────────────────────────
//  LUMINIS — Particle Vertex Shader
//  particle.vert
//
//  Dual-purpose shader controlled by u_mode:
//    0 = UPDATE  (transform feedback pass)
//        reads  a_position, a_velocity, a_life
//        writes tf_position, tf_velocity, tf_life
//        via transform feedback — no rasterization
//
//    1 = RENDER  (draw pass)
//        reads  a_position, a_velocity, a_life
//        outputs gl_Position, gl_PointSize,
//                v_color, v_alpha for fragment shader
//
// ─────────────────────────────────────────────
#version 300 es
precision highp float;

// ─── Attributes ──────────────────────────────

layout(location = 0) in vec2  a_position;   // pixels
layout(location = 1) in vec2  a_velocity;   // pixels/frame
layout(location = 2) in float a_life;       // 0–1

// ─── Transform Feedback Outputs ──────────────
// Captured when u_mode == 0

out vec2  tf_position;
out vec2  tf_velocity;
out float tf_life;

// ─── Varyings to Fragment ─────────────────────
// Used when u_mode == 1

out vec4  v_color;
out float v_alpha;

// ─── Gesture UBO ─────────────────────────────
// 80 bytes, binding point 0
// Layout matches GestureUniform packed Float32Array

layout(std140) uniform GestureBlock {
  //        Hand 0          Hand 1
  vec4  g_tipVel[2];    // [tipX, tipY, velX, velY]
  vec4  g_spreadPalm[2];// [spread, palmX, palmY, strength]
  vec4  g_meta[2];      // [handedness, active, _pad, _pad]
};

// ─── Uniforms ────────────────────────────────

uniform int   u_mode;           // 0=update, 1=render
uniform vec2  u_resolution;     // canvas size in pixels
uniform float u_time;           // elapsed seconds
uniform float u_deltaTime;      // frame delta (capped)
uniform float u_decay;          // velocity decay  (0.95–0.99)
uniform float u_turbulence;     // noise strength
uniform float u_speed;          // base speed scalar
uniform float u_pointSize;      // base point size
uniform vec4  u_colorA;         // color at low speed
uniform vec4  u_colorB;         // color at high speed

// ─── Constants ───────────────────────────────

const float PI      = 3.14159265358979;
const float TWO_PI  = 6.28318530717959;
const float INV_255 = 0.00392156862;

// ─── Hash / Noise ────────────────────────────

// Hash: Wang hash on uvec2 → float in [0, 1)
float hash21(vec2 p) {
  uvec2 q = uvec2(floatBitsToUint(p.x), floatBitsToUint(p.y));
  q = q * 1664525u + 1013904223u;
  q.x += q.y * 1664525u;
  q.y += q.x * 1664525u;
  q  ^= (q >> 16u);
  return float(q.x ^ q.y) * (1.0 / float(0xffffffffu));
}

// 2D value noise for turbulence
float noise2(vec2 p) {
  vec2  i = floor(p);
  vec2  f = fract(p);
  vec2  u = f * f * (3.0 - 2.0 * f);   // smoothstep

  float a = hash21(i + vec2(0, 0));
  float b = hash21(i + vec2(1, 0));
  float c = hash21(i + vec2(0, 1));
  float d = hash21(i + vec2(1, 1));

  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Curl noise — divergence-free 2D flow field
// Gives particle movement that looks fluid / swirling
vec2 curlNoise(vec2 p, float t) {
  float eps = 0.1;
  float n1 = noise2(p + vec2(0.0,  eps) + t * 0.3);
  float n2 = noise2(p + vec2(0.0, -eps) + t * 0.3);
  float n3 = noise2(p + vec2( eps, 0.0) + t * 0.3);
  float n4 = noise2(p + vec2(-eps, 0.0) + t * 0.3);
  return vec2(n1 - n2, n4 - n3) / (2.0 * eps);
}

// ─── Gesture Force ───────────────────────────

/**
 * Compute attraction/repulsion force from one hand.
 * Particles are attracted toward palm center with
 * strength proportional to gesture intensity,
 * and pushed along fingertip velocity direction.
 */
vec2 gestureForce(
  vec2  pos,
  vec4  tipVel,
  vec4  spreadPalm,
  vec4  meta
) {
  float active   = meta.y;
  if (active < 0.5) return vec2(0.0);

  float strength = spreadPalm.w;
  vec2  palmPos  = spreadPalm.yz * u_resolution;
  vec2  tipPos   = tipVel.xy     * u_resolution;
  vec2  vel      = tipVel.zw;
  float spread   = spreadPalm.x;

  // Influence radius scales with spread (open hand = wider field)
  float radius   = mix(80.0, 300.0, spread) * u_resolution.x / 1280.0;

  // ── Palm attraction ────────────────────────
  vec2  toPalm   = palmPos - pos;
  float distPalm = length(toPalm) + 0.001;
  float falloff  = 1.0 - smoothstep(0.0, radius, distPalm);
  vec2  attract  = normalize(toPalm) * falloff * strength * 2.5;

  // ── Fingertip velocity push ────────────────
  // Particles near the fingertip get pushed along movement direction
  vec2  toTip    = tipPos - pos;
  float distTip  = length(toTip) + 0.001;
  float tipFall  = 1.0 - smoothstep(0.0, radius * 0.5, distTip);
  float velMag   = length(vel);
  vec2  push     = vel * tipFall * velMag * 3.0;

  // ── Spread repulsion ──────────────────────
  // Open palm pushes particles outward from palm center
  float repulse  = spread * falloff * 1.2;
  vec2  away     = normalize(-toPalm + vec2(0.001)) * repulse;

  return (attract + push + away) * u_speed;
}

// ─── UPDATE PASS ─────────────────────────────

void updateParticle() {
  vec2  pos  = a_position;
  vec2  vel  = a_velocity;
  float life = a_life;

  // ── Gesture forces ────────────────────────
  vec2 force = vec2(0.0);
  force += gestureForce(pos, g_tipVel[0], g_spreadPalm[0], g_meta[0]);
  force += gestureForce(pos, g_tipVel[1], g_spreadPalm[1], g_meta[1]);

  // ── Curl turbulence ───────────────────────
  vec2 noiseCoord = pos / u_resolution * 3.0;
  vec2 curl       = curlNoise(noiseCoord, u_time);
  force          += curl * u_turbulence * 60.0;

  // ── Integrate ─────────────────────────────
  vel  = vel * u_decay + force * u_deltaTime;

  // Speed cap — prevents runaway particles
  float spd = length(vel);
  if (spd > 12.0) vel = vel / spd * 12.0;

  pos += vel;

  // ── Life cycle ────────────────────────────
  // Life decays slowly; dead particles respawn at random screen pos
  life -= 0.0008;

  if (life <= 0.0 ||
      pos.x < -10.0 || pos.x > u_resolution.x + 10.0 ||
      pos.y < -10.0 || pos.y > u_resolution.y + 10.0)
  {
    // Respawn: random position, near-zero velocity
    float seed  = hash21(pos + vec2(u_time));
    float seed2 = hash21(pos + vec2(u_time * 1.3 + 7.1));
    pos  = vec2(seed, seed2) * u_resolution;
    vel  = vec2(
      (hash21(pos + 1.0) - 0.5) * 0.3,
      (hash21(pos + 2.0) - 0.5) * 0.3
    );
    life = 0.5 + hash21(pos + 3.0) * 0.5;
  }

  // ── Write to transform feedback ───────────
  tf_position = pos;
  tf_velocity = vel;
  tf_life     = life;
}

// ─── RENDER PASS ─────────────────────────────

void renderParticle() {
  // NDC transform
  vec2 ndc = (a_position / u_resolution) * 2.0 - 1.0;
  ndc.y    = -ndc.y;   // flip Y: WebGL NDC Y+ = up, canvas Y+ = down
  gl_Position = vec4(ndc, 0.0, 1.0);

  // Speed-based color
  float spd    = length(a_velocity);
  float t      = clamp(spd / 6.0, 0.0, 1.0);
  v_color      = mix(u_colorA, u_colorB, t);

  // Life-based alpha
  float lifeFade = smoothstep(0.0, 0.15, a_life) *
                   smoothstep(1.0, 0.85, a_life);

  v_alpha = lifeFade * clamp(t * 1.5 + 0.2, 0.0, 1.0);

  // Point size — larger when fast, scales with pixel ratio
  float dpr    = u_resolution.x / 1280.0;   // rough DPR proxy
  gl_PointSize = u_pointSize * (1.0 + t * 2.0) * dpr;
}

// ─── Main ────────────────────────────────────

void main() {
  if (u_mode == 0) {
    updateParticle();
  } else {
    renderParticle();
  }
}
