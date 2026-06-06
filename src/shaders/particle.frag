// ─────────────────────────────────────────────
//  LUMINIS — Particle Fragment Shader
//  particle.frag
//
//  Renders each particle as a soft gaussian disc.
//  Additive blending (set on GL state) means
//  dense clusters bloom naturally without any
//  post-process pass.
//
//  gl_PointCoord: (0,0) top-left → (1,1) bottom-right
//                 center = (0.5, 0.5)
// ─────────────────────────────────────────────
#version 300 es
precision mediump float;

in  vec4  v_color;
in  float v_alpha;

out vec4  fragColor;

void main() {
  // Distance from point center (0 = center, 1 = edge)
  vec2  coord = gl_PointCoord - 0.5;
  float dist  = length(coord) * 2.0;   // remap so edge = 1.0

  // Soft gaussian disc — tight core, feathered edge
  // sigma controls how sharp/soft the particle looks
  float sigma   = 0.45;
  float gaussian = exp(-(dist * dist) / (2.0 * sigma * sigma));

  // Hard discard outside unit circle — avoids square artifacts
  if (dist > 1.0) discard;

  float alpha = v_alpha * gaussian;

  // Boost core brightness for the bloom-like look with additive blend
  vec3 color = v_color.rgb * (1.0 + gaussian * 0.8);

  fragColor = vec4(color, alpha);
}
