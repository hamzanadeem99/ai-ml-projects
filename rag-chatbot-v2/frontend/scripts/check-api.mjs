// Fails when src/lib/api-types.ts is out of date with openapi/openapi.json, so the TypeScript types can
// never drift from the backend: regenerate with `npm run gen:api` after `rag export-openapi`.
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const out = join(mkdtempSync(join(tmpdir(), "api-types-")), "api-types.ts");
execFileSync("npx", ["openapi-typescript", "openapi/openapi.json", "-o", out], { stdio: "ignore" });
const fresh = readFileSync(out, "utf8");
const committed = readFileSync("src/lib/api-types.ts", "utf8");
if (fresh !== committed) {
  console.error("src/lib/api-types.ts is out of date. Run: npm run gen:api");
  process.exit(1);
}
console.log("api-types.ts matches openapi/openapi.json");
