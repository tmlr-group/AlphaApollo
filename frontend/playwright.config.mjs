import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./tests",
  workers: 1,
  timeout: 30000,
  use: {
    channel: "chrome",
    headless: true,
    viewport: { width: 1440, height: 1000 },
  },
});
