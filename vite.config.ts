import { defineConfig } from "vite";
import glsl from "vite-plugin-glsl";
import { resolve } from "path";

export default defineConfig({
  plugins: [
    glsl({
      include: ["**/*.vert", "**/*.frag", "**/*.glsl"],
      minify: false,
    }),
  ],

  resolve: {
    alias: {
      "@": resolve(__dirname, "src"),
    },
  },

  worker: {
    format: "es", // ES module workers (Chrome 80+)
  },

  build: {
    target: "es2020",
    sourcemap: true,
  },

  server: {
    // Camera requires HTTPS or localhost — Vite's dev server
    // runs on localhost so getUserMedia works out of the box
    host: "localhost",
    port: 5173,
    headers: {
      // Required for SharedArrayBuffer (not used here, but
      // good practice for WASM-heavy apps)
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    },
  },
});
