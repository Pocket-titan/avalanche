import { defineConfig, type Plugin } from "vite";
import { spawn } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");

/** Rebuild the wasm crate when Rust or WGSL sources change, then full-reload the page. */
function rustWatch(): Plugin {
  let building = false;
  let queued = false;
  return {
    name: "rust-watch",
    apply: "serve",
    configureServer(server) {
      server.watcher.add(resolve(root, "crates"));
      const build = () => {
        if (building) {
          queued = true;
          return;
        }
        building = true;
        server.config.logger.info("[rust] rebuilding wasm…", { timestamp: true });
        const p = spawn(resolve(root, "scripts/build-wasm.sh"), { cwd: root, stdio: "inherit" });
        p.on("exit", (code) => {
          building = false;
          if (code === 0) {
            server.config.logger.info("[rust] done", { timestamp: true });
            server.ws.send({ type: "full-reload" });
          } else {
            server.config.logger.error("[rust] build failed", { timestamp: true });
          }
          if (queued) {
            queued = false;
            build();
          }
        });
      };
      server.watcher.on("change", (file) => {
        if (file.startsWith(resolve(root, "crates")) && /\.(rs|wgsl|toml)$/.test(file)) build();
      });
    },
  };
}

export default defineConfig({
  plugins: [rustWatch()],
  server: {
    // Don't let Vite's own HMR react to the generated wasm glue mid-build.
    watch: { ignored: ["**/target/**"] },
  },
  // Relative asset paths, so the build works from any sub-path (e.g. GitHub Pages /avalanche/).
  base: "./",
  build: { target: "es2022" },
  // `npm run build && npx vite preview` behind a quick tunnel (phone testing).
  preview: { allowedHosts: [".trycloudflare.com"] },
});
