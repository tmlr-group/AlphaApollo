// Compatibility launcher; the canonical browser driver is owned by AlphaCore.
import { existsSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { resolve } from "node:path";

const source = process.env.ALPHA_CORE_GUI_SOURCE;
if (!source) {
  console.error("Set ALPHA_CORE_GUI_SOURCE explicitly for the Core frontend development driver.");
  process.exit(2);
}
const driver = resolve(source, "frontend/live.mjs");
if (!existsSync(driver)) {
  console.error("Set ALPHA_CORE_GUI_SOURCE to AlphaCore/apps/gui; the browser driver moved there.");
  process.exitCode = 2;
} else {
  const result = spawnSync(process.execPath, [driver, ...process.argv.slice(2)], { stdio: "inherit" });
  if (result.error) console.error(result.error.message);
  process.exitCode = result.status ?? 1;
}
