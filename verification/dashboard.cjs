const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright-core");
const axe = require("axe-core");

const baseUrl = new URL(
  process.argv[2] || pathToFileURL(path.resolve(__dirname, "../docs/index.html")),
);
const reference = (file) => fs.readFile(path.resolve(__dirname, "..", file), "utf8");
const viewports = [
  { width: 1366, height: 920 },
  { width: 390, height: 844 },
  { width: 320, height: 740 },
  { width: 820, height: 980 },
];

// Exercise the rendered controls against the source CSV, independently of the
// JSON export. Run inside Chrome once to avoid thousands of protocol calls.
function checkRenderedRows({ name, header, rows }) {
  const el = (id) => document.getElementById(id);
  function change(id, value) {
    const control = el(id);
    control.value = String(value);
    if (control.value !== String(value)) throw Error(id + " did not accept " + value);
    control.dispatchEvent(
      new Event(control.tagName === "SELECT" ? "change" : "input", { bubbles: true }),
    );
  }

  function checkMixture(split, trials) {
    change("sensor", split);
    const positive = trials.filter((r) => r.xor_target === "1");
    const negative = trials.filter((r) => r.xor_target === "0");
    const methods = [
      ["direct", "raw_direct"],
      ["dot", "raw_dots"],
      ["amount", "A_direct"],
    ].map(([id, key]) => {
      const xor = (r) => r[key + "_xor"] === r.xor_target;
      const joint = trials.filter((r) => xor(r) && r[key + "_and"] === r.and_target);
      return {
        id,
        hit: positive.filter(xor).length / positive.length,
        reject: negative.filter(xor).length / negative.length,
        joint: 100 * joint.length / trials.length,
      };
    });
    function checkPercent(id, expected, p) {
      const text = el(id).textContent;
      // Accept rounding in either direction at an exact half hundredth.
      if (!/^\d+\.\d{2}%$/.test(text) || Math.abs(parseFloat(text) - expected) > 0.0050001)
        throw Error([split, p, id, text, expected].join(" "));
    }
    for (let p = 0; p <= 100; p++) {
      change("share", p);
      const scores = methods.map(({ id, hit, reject, joint }) => {
        const weighted = p * hit + (100 - p) * reject;
        checkPercent(id + "Rate", weighted, p);
        checkPercent(id + "Joint", joint, p);
        // Match chart points to the labeled 0–100% x and 30–100% y axes.
        const marker = el("mixPlot").querySelector(`g[data-series="${id}"]`);
        const line = el("mixPlot").querySelector(`path[data-series="${id}"]`);
        const point = marker.transform.baseVal.getItem(0).matrix;
        const y = (rate) => 133 - (rate - 0.3) * 172;
        if (Math.abs(point.e - (47 + 3.54 * p)) > 0.001 ||
            Math.abs(point.f - y(weighted / 100)) > 0.001 ||
            Math.abs(line.getPointAtLength(0).y - y(reject)) > 0.001 ||
            Math.abs(line.getPointAtLength(line.getTotalLength()).y - y(hit)) > 0.001)
          throw Error([split, p, id, "incorrect plot"].join(" "));
        return weighted;
      });
      const expected = scores[0] > scores[1] ? "Direct" : "Dot model";
      const answer = el("mixAnswer").textContent;
      const constant = Math.max(p, 100 - p).toFixed(2) + "%";
      const fixed = p === 50 ? "either answer" : p > 50 ? "always yes" : "always no";
      const gap = answer.match(/leads by (\d+\.\d{2}) points/);
      if (!answer.startsWith("Among the two raw models, " + expected) ||
          !gap || Math.abs(Number(gap[1]) - Math.abs(scores[0] - scores[1])) > 0.0050001 ||
          !answer.includes(fixed + " scores " + constant) || el("fraction").textContent !== p + "%")
        throw Error(split + " at " + p + "% gave " + answer);
      if (document.documentElement.scrollWidth > document.documentElement.clientWidth)
        throw Error(split + " overflow at " + p + "%");
    }
  }

  let traces = 0, jumps = 0, mixes = 0;
  const simultaneous = [];
  const data = rows.map((row) => Object.fromEntries(header.map((k, i) => [k, row[i]])));
  const splits = name === "replication" ? ["replication"] : ["cube", "holdout"];
  for (const split of splits) {
    const trials = split === "replication" ? data : data.filter((r) => r.split === split);
    if (split !== "cube") {
      checkMixture(split, trials);
      mixes += 101;
    }
    change("cohort", split);
    for (const letter of new Set(trials.map((r) => r.letter))) {
      change("scanLetter", letter);
      const samples = trials.filter((r) => r.letter === letter);
      const different = samples
        .filter((r) => r.raw_direct_xor !== r.raw_dots_xor)
        .map((r) => Number(r.repetition))
        .sort((a, b) => a - b);
      if (el("disagree").disabled !== (different.length === 0))
        throw Error(split + " disagreement control on " + letter);
      for (const r of samples) {
        const index = Number(r.repetition);
        const id = [split, letter, index].join(" ");
        change("traceSample", index);
        const actual = Array.from(el("traceGates").querySelectorAll("tbody tr"), (tr) =>
          Array.from(tr.cells, (cell) => cell.textContent),
        );
        const expected = [
          ["True", r.dot2 + ", " + r.dot4, r.xor_target, r.and_target],
          ["Direct", "—", r.raw_direct_xor, r.raw_direct_and],
          ["Dot model", r.raw_dot2 + ", " + r.raw_dot4, r.raw_dots_xor, r.raw_dots_and],
        ];
        if (JSON.stringify(actual) !== JSON.stringify(expected))
          throw Error(id + " rendered incorrect decisions " + JSON.stringify(actual));
        const correct = (ok) => ok ? "right" : "wrong";
        const verdicts = [["Direct", "raw_direct"], ["Dot model", "raw_dots"]].map(
          ([label, model]) => {
            const x = r[model + "_xor"] === r.xor_target;
            const y = r[model + "_and"] === r.and_target;
            return `${label} · XOR ${correct(x)}, AND ${correct(y)}, joint ${correct(x && y)}.`;
          },
        );
        const warnings = [];
        if (r.raw_dot2 !== r.dot2 && r.raw_dot4 !== r.dot4)
          warnings.push("Both dot errors cancel in XOR.");
        if (r.raw_direct_xor === "1" && r.raw_direct_and === "1")
          warnings.push("The direct pair (1,1) is impossible.");
        if (warnings.length === 2) simultaneous.push(id);
        const message = el("traceMessage");
        const lines = (selector) => Array.from(message.querySelectorAll(selector), (n) => n.textContent);
        if (!message.textContent.startsWith(letter + " · " + index + " · ") ||
            JSON.stringify(lines(".verdict")) !== JSON.stringify(verdicts) ||
            JSON.stringify(lines(".warning")) !== JSON.stringify(warnings))
          throw Error(id + " wrong verdicts or warnings: " + message.textContent);
        traces++;
        if (different.length) {
          const next = different.find((j) => j > index) ?? different[0];
          el("disagree").click();
          if (Number(el("traceSample").value) !== next)
            throw Error(id + " wrong next disagreement, expected " + next);
          jumps++;
        }
      }
    }
  }
  return { traces, jumps, mixes, simultaneous };
}

async function checkViewport(browser, viewport) {
  const { width } = viewport;
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1, acceptDownloads: true });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });

  const read = (id) => page.locator("#" + id).innerText();
  async function expectText(id, expected) {
    const actual = await read(id);
    assert.ok(
      actual.includes(expected),
      "#" + id + " should include " + expected + ", received " + actual,
    );
  }

  async function setRange(id, value) {
    await page.locator("#" + id).evaluate((control, next) => {
      control.value = next;
      control.dispatchEvent(new Event("input", { bubbles: true }));
    }, value);
  }

  async function checkLayout(stage) {
    const dimensions = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
    }));
    assert.ok(
      dimensions.scrollWidth <= dimensions.clientWidth,
      stage + " page overflow: " + JSON.stringify(dimensions),
    );
    return dimensions;
  }

  try {
    page.setDefaultTimeout(6000);
    const response = await page.goto(baseUrl.href);
    if (baseUrl.protocol !== "file:")
      assert.ok(
        response?.ok(),
        "Expected a successful document response, received " + response?.status(),
      );
    const documentUrl = new URL(page.url());
    documentUrl.hash = "";
    assert.match(await page.title(), /BrailleShift/);
    const headerLinks = page.locator("header nav a");
    assert.deepEqual(
      await headerLinks.evaluateAll((links) => links.map((link) => link.getAttribute("href"))),
      [
        "#inspect",
        "#icub",
        "#bristol",
        "#timing",
        "#replay",
        "https://github.com/HarryBurd33/BrailleShift",
      ],
    );

    async function checkAnchor(link, hash) {
      assert.equal(await page.locator(hash).count(), 1);
      const expected = new URL(hash, documentUrl);
      await link.click();
      await page.waitForURL(expected.href, { timeout: 5000 });
      const position = await page.locator(hash).evaluate((element) => ({
        top: element.getBoundingClientRect().top,
        viewportHeight: window.innerHeight,
      }));
      assert.ok(
        position.top >= -2 && position.top < position.viewportHeight,
        hash + " did not scroll into view",
      );
    }

    await expectText("comparison", "44.5%");
    await expectText("saving", "791");
    await expectText("gap", "12 fewer");
    await checkLayout("initial");

    assert.equal(await page.locator("h1").count(), 1);
    assert.equal(
      await page
        .locator("[id]")
        .evaluateAll((nodes) => new Set(nodes.map((n) => n.id)).size === nodes.length),
      true,
    );
    // The first Tab should bypass navigation without mouse input.
    await page.keyboard.press("Tab");
    assert.equal(
      await page.locator(".skip-link").evaluate((n) => n === document.activeElement),
      true,
    );
    await page.keyboard.press("Enter");
    await page.waitForURL(new URL("#decoding", documentUrl).href);
    await expectText("mixAnswer", "5.06 points");
    await expectText("mixScores", "Weighted XOR");
    await expectText("mixScores", "Observed joint");
    await expectText("amountRate", "71.58%");
    await expectText("amountJoint", "30.45%");
    await page.locator("#observed").click();
    await expectText("mixAnswer", "5.65 points");
    await expectText("mixAnswer", "70.00%");
    await page.locator("#share").focus();
    await page.keyboard.press("ArrowRight");
    await expectText("fraction", "31%");
    for (const weight of [0, 40, 41, 100, 30, 50]) {
      await setRange("share", weight);
      const p = weight / 100;
      const rate = (tp, tn) => (100 * ((p * tp) / 600 + ((1 - p) * tn) / 1400)).toFixed(2) + "%";
      await expectText("directRate", rate(541, 492));
      await expectText("dotRate", rate(350, 796));
      await expectText("amountRate", rate(511, 812));
      await expectText("directJoint", "43.90%");
      await expectText("dotJoint", "51.50%");
      await expectText("amountJoint", "30.45%");
      await expectText("mixAnswer", weight > 40 ? "Direct" : "Dot model");
    }
    await page.locator("#balanced").click();
    await expectText("traceMessage", "V");
    await expectText("recap", "both wrong on 14");
    await page.selectOption("#sensor", "replication");
    await expectText("directRate", "68.36%");
    await expectText("dotRate", "60.62%");
    await expectText("amountRate", "71.76%");
    await expectText("directJoint", "56.70%");
    await expectText("dotJoint", "69.80%");
    await expectText("amountJoint", "60.30%");
    await expectText("mixAnswer", "7.74 points");
    await expectText("traceMessage", "Y");
    await page.locator("#observed").click();
    await expectText("mixAnswer", "14.10 points");
    await expectText("nScans", "100");
    await page.locator("#letterCompare button").first().click();
    await expectText("traceMessage", "V");
    await page.locator("#showConflict").click();
    assert.equal(await page.locator("#cohort").inputValue(), "cube");
    assert.equal(await page.locator("#scanLetter").inputValue(), "H");
    assert.equal(await page.locator("#traceSample").inputValue(), "67");
    await expectText("traceMessage", "Direct · XOR right, AND wrong, joint wrong.");
    await expectText("traceMessage", "Dot model · XOR right, AND right, joint right.");
    await expectText("traceMessage", "Both dot errors cancel in XOR.");
    await expectText("traceMessage", "The direct pair (1,1) is impossible.");
    await checkLayout("both warnings");
    await page.selectOption("#sensor", "holdout");
    await page.locator("#balanced").click();
    const study = JSON.parse(await reference("decoding/results.json"));
    const replication = JSON.parse(await reference("replication/results.json"));
    for (const split of ["cube", "replication", "holdout"]) {
      await page.selectOption("#cohort", split);
      const letters = split === "replication" ? replication.holdout.letters : study[split].letters;
      const last = split === "replication" ? 99 : 199;
      assert.equal(Number(await page.locator("#traceSample").getAttribute("max")), last);
      assert.equal(await page.locator("#letterRows button").count(), Object.keys(letters).length);
      for (const [letter, summary] of Object.entries(letters)) {
        await page.locator('button[data-letter="' + letter + '"]').click();
        assert.equal(await page.locator("#scanLetter").inputValue(), letter);
        await expectText("recap", "corrected " + summary.paired.corrected + " direct");
        const differs = summary.paired.corrected + summary.paired.introduced > 0;
        assert.equal(await page.locator("#disagree").isEnabled(), differs);
        if (differs) {
          await page.locator("#disagree").click();
          const bits = await page
            .locator("#traceGates tbody tr")
            .evaluateAll((trs) => trs.map((row) => row.cells[2].textContent));
          assert.notEqual(bits[1], bits[2]);
        } else {
          await expectText("disagree", "No XOR disagreements");
        }
        await setRange("traceSample", last);
        await expectText("traceMessage", letter + " · " + last);
      }
    }
    await page.selectOption("#scanLetter", "V");
    await page.locator("#traceSample").focus();
    await page.keyboard.press("End");
    await expectText("repetition", "199");
    for (const hash of ["#inspect", "#icub", "#bristol", "#timing", "#replay"]) {
      await checkAnchor(page.locator('header nav a[href="' + hash + '"]'), hash);
    }
    await checkAnchor(page.locator('main a[href="#bristol"]'), "#bristol");

    for (const reference of ["G", "AT", "A"]) {
      await page.selectOption("#ref", reference);
      await expectText("gap", reference === "A" ? "13 more" : "12 fewer");
      for (const letter of ["all", ..."ABCDEFGHKLMNOPQR"]) {
        await page.selectOption("#iletter", letter);
        await expectText("iversus", letter === "all" ? "3,200 scans" : "200 scans");
        assert.doesNotMatch(await read("iedits"), /NaN/);
      }
      await page.selectOption("#iletter", "all");
    }
    await page.selectOption("#ref", "G");
    for (const pair of ["23", "25", "34", "35", "45", "24"]) {
      await page.selectOption("#dotpair", pair);
      await expectText("inote", pair === "24" ? "Primary" : "Secondary");
    }
    for (const [offset, flips] of [
      ["-100", "1,378"],
      ["100", "1,428"],
    ]) {
      await page.selectOption("#iclock", offset);
      await expectText("istress", flips);
    }

    for (const [value, message] of [
      [0, "4.400 ms"],
      [2175, "0.050 ms"],
      [2200, "First collision"],
      [2225, "overlap by 0.050 ms"],
      [3000, "1.600 ms"],
      [2200, "23.675 ms"],
    ]) {
      await setRange("noise", value);
      await expectText("collision", message);
    }
    for (const group of ["ABCF", "KLMP", "EHDG", "ORNQ"]) {
      await page.selectOption("#group", group);
      await expectText("rule", group);
    }

    const disclosures = await page.locator("details").all();
    assert.ok(disclosures.length >= 7);
    for (const disclosure of disclosures) {
      await disclosure.locator("summary").click();
      assert.equal(await disclosure.evaluate((element) => element.open), true);
    }
    assert.equal(await page.locator(".plotrow:not(.hdr)").count(), 12);
    for (const key of ["cube", "replication", "holdout"]) {
      await page.selectOption("#methodSplit", key);
      assert.equal(
        await page.locator("#controlsTable tbody tr").count(),
        key === "replication" ? 5 : 13,
      );
      await expectText(
        "controlsTable",
        key === "cube" ? "64.44%" : key === "replication" ? "60.62%" : "57.60%",
      );
    }
    assert.equal(await page.locator("#timing-table tbody tr").count(), 26);
    await expectText("timing-caution", "1,000 of 1,300");
    if (width === 1366 || width === 320) {
      await page.addScriptTag({ content: axe.source });
      const violations = await page.evaluate(async () => {
        const tags = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"];
        const audit = await window.axe.run(document, { runOnly: { type: "tag", values: tags } });
        return audit.violations.map((v) => [v.id, v.nodes.map((n) => n.target)]);
      });
      assert.deepEqual(violations, []);
    }

    const views = await page.locator("#view option").allTextContents();
    assert.ok(views.length > 0);
    for (const label of views) {
      await page.selectOption("#view", { label });
      await expectText("rank", "1,296");
    }
    for (const trace of ["early_wrong", "early_right", "fallback"]) {
      await page.selectOption("#case", trace);
      const max = Number(await page.locator("#step").getAttribute("max"));
      assert.ok(max > 1);
      for (let step = 1; step <= max; step++) {
        await setRange("step", step);
        await expectText("answer", step === max ? "true pair" : "needed");
      }
    }

    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#download").click(),
    ]);
    assert.equal(download.suggestedFilename(), "brailleshift-results.json");
    const results = JSON.parse(await fs.readFile(await download.path(), "utf8"));
    for (const [name, report, n] of [
      ["decoding", study, 5200],
      ["replication", replication, 1000],
    ]) {
      const { trace_columns, traces, ...aggregates } = results[name];
      assert.deepEqual(aggregates, report);
      const [header, ...rows] = (await reference(name + "/predictions.csv"))
        .trim()
        .split(/\r?\n/)
        .map((r) => r.split(","));
      assert.equal(rows.length, n);
      if (width === 320) {
        const rendered = await page.evaluate(checkRenderedRows, { name, header, rows });
        assert.equal(rendered.traces, n);
        assert.equal(rendered.mixes, 101);
        assert.deepEqual(rendered.simultaneous, name === "decoding" ? [
          "cube H 67", "cube K 45", "cube K 52", "cube K 74", "cube K 147", "cube O 183",
        ] : []);
        console.log(name + " displayed", rendered);
      }
      for (const r of rows) {
        const [, , letter, index] = r;
        assert.equal(
          traces[letter][index],
          trace_columns.map((field) => r[header.indexOf(field)]).join(""),
        );
      }
    }
    assert.equal(results.icub.n, 3200);
    assert.equal(results.edge.n, 791);
    assert.equal(results.edge.disagreement, 0);
    assert.equal(
      await page
        .locator("a[href^='#']")
        .evaluateAll((links) =>
          links.every((a) => document.getElementById(a.hash.slice(1)) !== null),
        ),
      true,
    );
    const dimensions = await checkLayout("after interaction");
    assert.deepEqual(errors, []);
    console.log(
      width +
        "px passed at " +
        documentUrl.href +
        " with " +
        views.length +
        " inspection options and document width " +
        dimensions.scrollWidth +
        "px",
    );
  } catch (error) {
    throw new Error(width + "px at " + page.url() + " failed: " + error.message, { cause: error });
  } finally {
    await page.close();
  }
}

async function main() {
  const browser = await chromium.launch({
    ...(process.env.CHROME_BIN
      ? { executablePath: process.env.CHROME_BIN }
      : { channel: "chrome" }),
    headless: true,
    args: ["--disable-background-networking", "--disable-component-update", "--no-first-run"],
  });
  try {
    for (const viewport of viewports) {
      await checkViewport(browser, viewport);
    }
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
