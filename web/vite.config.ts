import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development, Vite serves the UI and forwards the API and WebSocket to the Python server.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://localhost:8000",
      "/ws": { target: "ws://localhost:8000", ws: true },
    },
  },
});
