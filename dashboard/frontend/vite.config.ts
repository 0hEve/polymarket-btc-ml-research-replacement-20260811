import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    proxy: {
      "/api": "http://localhost:8765",
      "/events": "http://localhost:8765",
      "/auth": { target: "http://localhost:8765", changeOrigin: true },
      "/account": { target: "http://localhost:8765", changeOrigin: true },
    },
  },
});
