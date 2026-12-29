const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

const root = path.join(__dirname, "../web/console");
const source = fs.readFileSync(path.join(root, "app.js"), "utf8");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8");

test("console exposes three complete choices and combines mount with mode", async () => {
  for (const choice of ["cpv", "table", "side"]) {
    assert.equal(html.split(`id="output-${choice}"`).length - 1, 1);
  }
  assert.doesNotMatch(html, /id="(?:output-impedance|gravity-table|gravity-side)"/);
  const requests = [];
  const state = { osc: { output_mode: "impedance", output_switch: { allowed: true },
    impedance: { gravity_settings: { mount: "table" } } }, requestGeneration: 0 };
  const scope = vm.createContext({ state, clientId: "browser-test", render() {}, phase() {},
    updateOscState(osc) { state.osc = osc; },
    async api(url, method, body) {
      requests.push({ url, method, body: JSON.parse(JSON.stringify(body)) });
      return { state: { ...state.osc, output_mode: body.mode,
        impedance: { gravity_settings: { mount: body.mount } } } };
    },
  });
  const start = source.indexOf("  function selectedOutput(");
  const end = source.indexOf("  const selectedAdapter", start);
  assert.ok(start >= 0 && end > start);
  const select = vm.runInContext(source.slice(start, end) + "\nselectOutputMode", scope);
  await select("impedance");
  await select("table");
  await select("side");
  await select("cpv");
  assert.deepEqual(requests, [
    { url: "/api/osc/output-mode", method: "POST", body: { mode: "impedance", mount: "side", client_id: "browser-test" } },
    { url: "/api/osc/output-mode", method: "POST", body: { mode: "cpv", client_id: "browser-test" } },
  ]);
});
