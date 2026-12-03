import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  base: "/static/",
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/models": "http://127.0.0.1:8000",
      "/translate": "http://127.0.0.1:8000",
      "/speak": "http://127.0.0.1:8000",
      "/recognize_frame": "http://127.0.0.1:8000",
      "/status": "http://127.0.0.1:8000"
    }
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    emptyOutDir: true
  }
});
