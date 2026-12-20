import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (file) => readFileSync(new URL("../../results/hhar/" + file, import.meta.url));
const screen = JSON.parse(read("screen.json"));
const details = JSON.parse(read("summary.json"));
const csv = readFileSync(new URL("../public/phone-rules.csv", import.meta.url));
const percent = (x) => (x == null ? "—" : (100 * x).toFixed(2) + "%");

export default async function checkPhones(browser, url, width) {
  const page = await browser.newPage({ viewport: { width, height: 880 }, acceptDownloads: true });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  try {
    await page.goto(url);
    await page.locator("#phones-title + p").waitFor();
    await page.locator('.local-bridge a[href="./phones.html"]').focus();
    await page.keyboard.press("Enter");
    await page.locator("#devices tr").first().waitFor();
    const got = await page.evaluate(() => window.phoneStudy);
    assert.deepEqual(
      got,
      details.map((x, i) => ({ ...x, experiment: screen[i] })),
    );
    assert.equal(await page.locator("#accuracy").innerText(), "+6.43");
    let states = 0;
    for (const [i, record] of screen.entries()) {
      const grid = details[i];
      await page.locator('input[name=gap][value="' + record.max_gap_ms + '"]').check();
      await page.locator('input[name=offset][value="' + record.origin_ms + '"]').check();
      for (const key of ["answered", "opportunity", "screen", "clock_only", "uniform", "invariant"]) {
        assert.equal(
          await page.locator('[data-rule="' + key + '"] strong').innerText(),
          percent(record[key]),
        );
      }
      assert.deepEqual(
        await page.locator("#people b").allTextContents(),
        record.by_person.map((v) => (v > 0 ? "+" : "") + (100 * v).toFixed(2)),
      );
      for (const method of ["invariant", "axes", "majority"]) {
        await page.selectOption("#features", method);
        const cells = await page
          .locator("#devices tr")
          .evaluateAll((rows) => rows.map((r) => Array.from(r.querySelectorAll("td"), (c) => c.textContent)));
        assert.deepEqual(
          cells,
          grid.devices.map((d) => [
            d.returned.toLocaleString("en-US"),
            percent(d[method].answered),
            percent(d[method].effective),
          ]),
        );
        assert.equal(
          await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth),
          false,
        );
        states++;
      }
    }
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("a[download]").click(),
    ]);
    assert.deepEqual(readFileSync(await download.path()), csv);
    await page.goto(url + "#transfer");
    await page.locator('main a[href="./phones.html"]').waitFor();
    assert.deepEqual(errors, []);
    return { width, states, bytes: csv.length };
  } finally {
    await page.close();
  }
}
