import { readFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
const root = new URL("../alphaapollo/workbench/web/", import.meta.url);
const html = readFileSync(new URL("index.html", root), "utf8");
const script = readFileSync(new URL("app.js", root), "utf8");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
if (new Set(ids).size !== ids.length) throw new Error("Duplicate DOM IDs");
for (const match of script.matchAll(/(?:\$|set|show)\("([\w-]+)"/g)) {
  if (!ids.includes(match[1]))
    throw new Error(`Missing DOM target: ${match[1]}`);
}
if (/innerHTML|outerHTML|eval\(/.test(script))
  throw new Error("Unsafe rendering primitive");
const check = spawnSync(
  process.execPath,
  ["--check", new URL("app.js", root).pathname],
  { stdio: "inherit" },
);
if (check.status) process.exit(check.status);
const hash = createHash("sha256");
for (const file of [
  "index.html",
  "app.js",
  "style.css",
  "apollo.png",
  "diana.png",
  "hebe.png",
]) {
  const content = readFileSync(new URL(file, root));
  if (
    file.endsWith(".png") &&
    (!content
      .subarray(0, 8)
      .equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) ||
      !html.includes(`src="/${file}"`))
  )
    throw new Error(`Missing or invalid branded asset: ${file}`);
  hash.update(content);
}
console.log(
  `Browser-native assets validated; no transpiler required. SHA256 ${hash.digest("hex")}`,
);
