import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const bytes = readFileSync(new URL("results.json", import.meta.url));
const rows = JSON.parse(bytes);
export default async function checkTraining(browser, url, width) {
  const p = await browser.newPage({viewport: {width, height: 880}, acceptDownloads: true});
  const errors = [];
  p.on("pageerror", err => errors.push(err.message));
  try {
    await p.goto(url, {waitUntil: "domcontentloaded"});
    const link = p.locator('.local-bridge a[href="./training.html"]');
    await link.focus();
    await p.keyboard.press("Enter");
    await p.locator("#choose").waitFor();
    await p.locator("summary").focus();
    await p.keyboard.press("Enter");
    for (const f of rows.features) {
      await p.check('input[value="' + f + '"]');
      const local = rows.primary[f].local;
      for (const k of ["source","pool"]) {
        await p.check('input[value="' + k + '"]');
        assert.equal(await p.locator("#accuracy").innerText(), local.mean_person_accuracy_pct.toFixed(2) + "%");
        const expected = rows.fixed_panel[f].paired["local_minus_" + k];
        assert.ok((await p.locator("#fixed").textContent()).includes(expected.delta_pp.toFixed(2)));
        for (const i of [0,1,2,3,4]) {
          const cells = await p.locator("#counts tr").nth(i).locator("td").allTextContents();
          const values = [rows.primary[f][k].hits[i], local.hits[i], rows.windows_by_activity[i]];
          assert.deepEqual(cells, values.map(n=>n.toLocaleString("en-US")));
        }
        assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
      }
    }
    const file = p.waitForEvent("download");
    await p.click("[download]");
    assert.deepEqual(readFileSync(await (await file).path()), bytes);
    await p.route("**/training.json", route => route.fulfill({status:503,body:"unavailable"}));
    await p.reload();
    await p.getByText(/Results could not be loaded/).waitFor();
    assert.equal(await p.locator("#choose").isVisible(),false);
    assert.deepEqual(errors,[]);
    return {width, comparisons:4, activities:5, download:true, offline:true};
  } finally {
    await p.close();
  }
}
