#!/usr/bin/env node
/**
 * Playwright E2E eval for player/index.html and player/basics.html.
 *
 * Usage: node evals/player_e2e_runner.cjs <baseUrl>
 */

const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');

const REPO_ROOT = path.resolve(__dirname, '..');
const LOCAL_PLAYWRIGHT_PATH = path.join(
  REPO_ROOT,
  'player',
  'pilots',
  'jasraj-precision-v1',
  'test-tools',
  'node_modules',
  'playwright'
);
const MAC_CHROME_PATH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

function loadPlaywright() {
  try {
    return require('playwright');
  } catch {
    return require(LOCAL_PLAYWRIGHT_PATH);
  }
}

function resolveExecutablePath() {
  if (process.env.PLAYWRIGHT_CHROME_PATH) return process.env.PLAYWRIGHT_CHROME_PATH;
  if (fs.existsSync(MAC_CHROME_PATH)) return MAC_CHROME_PATH;
  return undefined; // Use Playwright's bundled Chromium (Linux CI)
}

function httpRequest(url, method = 'GET', headers = {}) {
  return new Promise((resolve, reject) => {
    const req = http.request(url, { method, headers }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () =>
        resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks) })
      );
    });
    req.on('error', reject);
    req.end();
  });
}

async function main() {
  const baseUrl = (process.argv[2] || '').replace(/\/$/, '');
  if (!baseUrl) {
    console.error('Usage: node player_e2e_runner.cjs <baseUrl>');
    process.exit(2);
  }

  // Detect whether local MP3 audio is available on disk (absent on clean CI checkouts)
  let hasLocalAudio = false;
  if (process.env.E2E_SIMULATE_NO_AUDIO !== '1') {
    try {
      const catRes = await httpRequest(`${baseUrl}/catalog.json`);
      const catalog = JSON.parse(catRes.body.toString('utf8'));
      if (catalog.length > 0) {
        const first = catalog[0];
        const perfRes = await httpRequest(`${baseUrl}/data/${first.id}/performance.json`);
        const perf = JSON.parse(perfRes.body.toString('utf8'));
        if (perf.audio && !/^https?:\/\//.test(perf.audio)) {
          const head = await httpRequest(`${baseUrl}/data/${first.id}/${encodeURIComponent(perf.audio)}`, 'HEAD');
          hasLocalAudio = head.status === 200;
        }
      }
    } catch {
      hasLocalAudio = false;
    }
  }

  const { chromium } = loadPlaywright();
  const executablePath = resolveExecutablePath();
  const browser = await chromium.launch({
    headless: true,
    ...(executablePath ? { executablePath } : {}),
    args: ['--autoplay-policy=no-user-gesture-required'],
  });

  const checks = [];
  async function check(name, fn) {
    try {
      const detail = await fn();
      checks.push({ name, pass: true, ...(detail ? { detail } : {}) });
    } catch (err) {
      checks.push({ name, pass: false, error: err && err.message ? err.message : String(err) });
    }
  }

  try {
    // --- 1. Main player desktop session (local mode) ---
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();
    const pageErrors = [];
    const unexpectedFailures = [];
    const rangeStatuses = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('response', (res) => {
      const u = res.url();
      if (u.endsWith('.mp3')) rangeStatuses.push(res.status());
      const ignoreMissingMp3 = !hasLocalAudio && res.status() === 404 && u.endsWith('.mp3');
      if (
        res.status() >= 400 &&
        !ignoreMissingMp3 &&
        !u.endsWith('/config.json') &&
        !u.endsWith('/wah.json') &&
        !u.endsWith('/favicon.ico')
      ) {
        unexpectedFailures.push(`${res.status()} ${u}`);
      }
    });

    await check('load_player_and_catalog', async () => {
      await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
      await page.waitForFunction(
        (needAudio) => {
          const sel = document.getElementById('catalog');
          const audio = document.getElementById('audio');
          if (!sel || sel.options.length === 0 || !audio) return false;
          if (!needAudio) return document.getElementById('speed') && document.getElementById('mode');
          return audio.readyState >= 2 && audio.seekable.length > 0 && audio.duration > 60;
        },
        hasLocalAudio,
        { timeout: 15000 }
      );
      const count = await page.evaluate(() => document.getElementById('catalog').options.length);
      const wahDisabled = await page.evaluate(() => document.getElementById('wah').disabled);
      assert(count >= 4, `expected >=4 recordings in catalog, got ${count}`);
      assert.equal(wahDisabled, true, 'Wah! button must be disabled when paused');
      return { catalogCount: count, hasLocalAudio };
    });

    await check('play_and_range_206_seek', async () => {
      if (!hasLocalAudio) {
        // On clean CI checkouts without local MP3s, still verify serve.py HTTP 206 Range support
        const r = await httpRequest(`${baseUrl}/catalog.json`, 'GET', { Range: 'bytes=0-63' });
        assert.equal(r.status, 206, `expected serve.py HTTP 206 Range response, got ${r.status}`);
        assert(String(r.headers['content-range'] || '').startsWith('bytes 0-63/'), `bad Content-Range: ${r.headers['content-range']}`);
        assert.equal(r.body.length, 64, `expected 64 bytes, got ${r.body.length}`);
        return { mode: 'server-range-206-only', contentRange: r.headers['content-range'] };
      }

      await page.click('#play');
      await page.waitForFunction(() => document.getElementById('audio').currentTime > 0.2, { timeout: 8000 });
      const wahWhilePlaying = await page.evaluate(() => document.getElementById('wah').disabled);
      assert.equal(wahWhilePlaying, false, 'Wah! button must enable while playing');

      // Seek to 30s via player seek() and confirm it does NOT snap back to 0:00
      await page.evaluate(() => {
        if (typeof seek === 'function') seek(30.0);
        else document.getElementById('audio').currentTime = 30.0;
      });
      await page.waitForTimeout(450);
      const t = await page.evaluate(() => document.getElementById('audio').currentTime);
      assert(t >= 29.5 && t <= 34.0, `seek failed or snapped back: currentTime=${t}`);
      assert(rangeStatuses.includes(206), `expected HTTP 206 Range response for MP3, saw ${JSON.stringify(rangeStatuses)}`);
      return { currentTime: +t.toFixed(2), mp3Statuses: [...new Set(rangeStatuses)] };
    });

    await check('mode_toggle_and_speed_cycle', async () => {
      // Desktop #mode toggles Recording <-> Notes (muting/unmuting the recording element)
      await page.click('#mode');
      await page.waitForTimeout(120);
      const notesState = await page.evaluate(() => ({
        muted: document.getElementById('audio').muted,
        label: document.getElementById('mode').textContent,
      }));
      assert.equal(notesState.muted, true, 'audio should mute in Notes mode');
      assert(notesState.label.includes('Notes'), `unexpected mode label: ${notesState.label}`);

      await page.click('#mode');
      await page.waitForTimeout(120);
      const recState = await page.evaluate(() => ({
        muted: document.getElementById('audio').muted,
        label: document.getElementById('mode').textContent,
      }));
      assert.equal(recState.muted, false, 'audio should unmute in Recording mode');
      assert(recState.label.includes('Recording'), `unexpected mode label: ${recState.label}`);

      // Speed cycle 1 -> 0.75 -> 0.5 -> 1
      const rates = [];
      for (let i = 0; i < 3; i++) {
        await page.click('#speed');
        rates.push(await page.evaluate(() => document.getElementById('audio').playbackRate));
      }
      assert.deepEqual(rates, [0.75, 0.5, 1], `unexpected speed cycle: ${JSON.stringify(rates)}`);
      return { rates };
    });

    await check('keyboard_shortcut_isolation_in_feedback_dialog', async () => {
      // Pause first (only if audio is currently playing), then open feedback dialog by clicking #fb twice
      if (hasLocalAudio) {
        const isPlaying = await page.evaluate(() => !document.getElementById('audio').paused);
        if (isPlaying) {
          await page.click('#play');
          await page.waitForTimeout(100);
        }
      }
      const pausedBefore = await page.evaluate(() => document.getElementById('audio').paused);
      assert.equal(pausedBefore, true, 'expected paused before opening feedback');

      await page.click('#fb');
      await page.click('#fb');
      await page.waitForFunction(() => document.getElementById('fb-dialog').classList.contains('on'), { timeout: 3000 });
      await page.focus('#fb-text');
      await page.keyboard.type('s w n l ');
      await page.waitForTimeout(100);

      const state = await page.evaluate(() => ({
        paused: document.getElementById('audio').paused,
        text: document.getElementById('fb-text').value,
      }));
      assert.equal(state.paused, true, 'typing Space inside feedback textarea must not start playback');
      assert.equal(state.text, 's w n l ', `textarea value mismatch: ${JSON.stringify(state.text)}`);
      await page.click('#fb-cancel');
    });

    await check('manual_sam_marking_removed_from_ui', async () => {
      const samTapCalls = [];
      const onReq = (req) => {
        if (req.url().includes('/api/sam_taps/')) samTapCalls.push(req.url());
      };
      page.on('request', onReq);
      const beforeCount = await page.evaluate(() => (typeof samTimes === 'function' ? samTimes().length : 0));
      await page.keyboard.press('s');
      await page.keyboard.press('Shift+S');
      await page.waitForTimeout(120);
      const afterCount = await page.evaluate(() => (typeof samTimes === 'function' ? samTimes().length : 0));
      const helpText = await page.evaluate(() => document.getElementById('help-dialog').textContent || '');
      page.off('request', onReq);
      assert.equal(afterCount, beforeCount, `pressing S/Shift+S must not alter Sams (${beforeCount} -> ${afterCount})`);
      assert.deepEqual(samTapCalls, [], `pressing S must not call /api/sam_taps/: ${JSON.stringify(samTapCalls)}`);
      assert(!helpText.includes('Tap / remove nearest Sam'), 'shortcuts dialog must not advertise manual Sam tapping');
      return { samCount: afterCount };
    });

    await check('wah_animation_join_and_reduced_motion', async () => {
      const iconPathLen = await page.evaluate(() => {
        const p = document.querySelector('#i-wah path');
        return p ? (p.getAttribute('d') || '').length : 0;
      });
      assert(iconPathLen > 100, `expected non-empty #i-wah icon path, got len=${iconPathLen}`);

      await page.evaluate(() => {
        wahBurst(true, 1);
        for (let i = 0; i < 11; i++) wahBurst(true, 1);
      });
      await page.waitForTimeout(200);
      const live = await page.evaluate(() => {
        const pops = document.querySelectorAll('.wah-pop');
        const pop = pops[0];
        const svg = pop && pop.querySelector('.hand');
        const fill = svg && svg.querySelector('.palm-fill');
        const wrap = pop && pop.querySelector('.hand-wrap');
        const span = pop && pop.querySelector('span');
        const d = fill ? (fill.getAttribute('d') || '') : '';
        return {
          count: pops.length,
          viewBox: svg ? svg.getAttribute('viewBox') : null,
          dLen: d.length,
          hasNaN: d.includes('NaN'),
          transform: wrap ? wrap.style.transform : '',
          text: span ? span.textContent : '',
          whiteSpace: span ? getComputedStyle(span).whiteSpace : '',
          spanHeight: span ? Math.round(span.getBoundingClientRect().height) : 0,
        };
      });
      assert.equal(live.count, 1, `rapid Wah! calls must join into one pop, got ${live.count}`);
      assert.equal(live.viewBox, '0 0 72 90', `unexpected Wah! SVG viewBox: ${live.viewBox}`);
      assert(live.dLen > 100 && !live.hasNaN, `invalid Wah! SVG path: len=${live.dLen} hasNaN=${live.hasNaN}`);
      assert(live.transform.includes('translate3d('), `missing hand-wrap transform: ${live.transform}`);
      assert.equal(live.text, 'Wah! ×12', `expected joined label Wah! ×12, got ${live.text}`);
      assert.equal(live.whiteSpace, 'nowrap', `expected white-space:nowrap, got ${live.whiteSpace}`);
      assert(live.spanHeight > 0 && live.spanHeight <= 48, `Wah! ×12 wrapped vertically: height=${live.spanHeight}`);

      // Verify real CSS animationend removes the pop cleanly
      await page.waitForFunction(() => document.querySelectorAll('.wah-pop').length === 0, { timeout: 4500 });

      // Verify reduced-motion path renders final pose immediately, joins cleanly, and fades out
      const rmCtx = await browser.newContext({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' });
      try {
        const rmPage = await rmCtx.newPage();
        const rmErrors = [];
        rmPage.on('pageerror', (e) => rmErrors.push(e.message));
        await rmPage.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
        await rmPage.waitForFunction(() => typeof wahBurst === 'function', { timeout: 10000 });
        await rmPage.evaluate(() => { wahBurst(true, 1); wahBurst(true, 1); });
        const rm = await rmPage.evaluate(() => {
          const pops = document.querySelectorAll('.wah-pop');
          const d = pops[0] ? (pops[0].querySelector('.palm-fill').getAttribute('d') || '') : '';
          return {
            reduced: typeof wahReducedMotion === 'function' ? wahReducedMotion() : false,
            count: pops.length,
            text: pops[0] ? pops[0].querySelector('span').textContent : '',
            dLen: d.length,
            hasNaN: d.includes('NaN'),
          };
        });
        assert.equal(rm.reduced, true, 'expected wahReducedMotion() === true under reducedMotion: reduce');
        assert.equal(rm.count, 1, `reduced-motion Wah! join must keep 1 pop, got ${rm.count}`);
        assert.equal(rm.text, 'Wah! ×2', `unexpected reduced-motion join label: ${rm.text}`);
        assert(rm.dLen > 100 && !rm.hasNaN, `invalid reduced-motion SVG path: len=${rm.dLen} hasNaN=${rm.hasNaN}`);
        await rmPage.waitForFunction(() => document.querySelectorAll('.wah-pop').length === 0, { timeout: 3500 });
        assert.deepEqual(rmErrors, [], `reduced-motion pageErrors: ${JSON.stringify(rmErrors)}`);
      } finally {
        await rmCtx.close();
      }
      return { text: live.text, spanHeight: live.spanHeight, viewBox: live.viewBox };
    });

    await check('desktop_no_horizontal_overflow', async () => {
      const dims = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        clientWidth: document.documentElement.clientWidth,
      }));
      assert(dims.scrollWidth <= dims.clientWidth + 1, `desktop overflow: ${JSON.stringify(dims)}`);
      return dims;
    });

    await check('mobile_390_no_horizontal_overflow', async () => {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(150);
      const dims = await page.evaluate(() => ({
        scrollWidth: document.documentElement.scrollWidth,
        clientWidth: document.documentElement.clientWidth,
      }));
      assert(dims.scrollWidth <= dims.clientWidth + 1, `mobile overflow: ${JSON.stringify(dims)}`);
      return dims;
    });

    await check('zero_player_runtime_errors', async () => {
      assert.deepEqual(pageErrors, [], `pageErrors: ${JSON.stringify(pageErrors)}`);
      assert.deepEqual(unexpectedFailures, [], `unexpected 4xx/5xx: ${JSON.stringify(unexpectedFailures)}`);
    });

    await context.close();

    // --- 2. Read-only public mode parity ---
    const roCtx = await browser.newContext({ viewport: { width: 390, height: 844 } });
    const roPage = await roCtx.newPage();
    const roErrors = [];
    const localApiCalls = [];
    roPage.on('pageerror', (e) => roErrors.push(e.message));
    roPage.on('request', (req) => {
      const u = req.url();
      if (u.includes('/api/status/') || u.includes('/api/feedback/') || u.includes('/api/sam_taps/')) {
        localApiCalls.push(u);
      }
    });
    await roPage.route('**/config.json', (route) =>
      route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ readonly: true }) })
    );

    await check('readonly_mode_hides_local_controls_and_apis', async () => {
      await roPage.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
      await roPage.waitForFunction(() => document.getElementById('catalog').options.length > 0, { timeout: 15000 });
      await roPage.waitForTimeout(300);
      await roPage.click('#more-btn');
      await roPage.waitForTimeout(100);
      const hidden = await roPage.evaluate(() => {
        const fb = document.getElementById('fb');
        const fbList = document.getElementById('fb-list');
        const mnFb = document.getElementById('mn-fb');
        return {
          fbHidden: getComputedStyle(fb).display === 'none',
          fbListHidden: getComputedStyle(fbList).display === 'none',
          mnFbHidden: getComputedStyle(mnFb).display === 'none',
        };
      });
      assert.equal(hidden.fbHidden, true, 'feedback button must be hidden in readonly mode');
      assert.equal(hidden.fbListHidden, true, 'feedback list link must be hidden in readonly mode');
      assert.equal(hidden.mnFbHidden, true, 'mobile feedback menu item must be hidden in readonly mode');
      assert.deepEqual(localApiCalls, [], `readonly mode called local APIs: ${JSON.stringify(localApiCalls)}`);
      assert.deepEqual(roErrors, [], `readonly page errors: ${JSON.stringify(roErrors)}`);
    });
    await roCtx.close();

    // --- 3. /basics page smoke (desktop + mobile) ---
    const bCtx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const bPage = await bCtx.newPage();
    const bErrors = [];
    bPage.on('pageerror', (e) => bErrors.push(e.message));

    await check('basics_page_renders_desktop_and_mobile', async () => {
      const resp = await bPage.goto(`${baseUrl}/basics`, { waitUntil: 'domcontentloaded' });
      assert.equal(resp.status(), 200, `/basics returned ${resp.status()}`);
      await bPage.waitForTimeout(300);
      const desk = await bPage.evaluate(() => ({
        title: document.title,
        sw: document.documentElement.scrollWidth,
        cw: document.documentElement.clientWidth,
        thekaBtns: document.querySelectorAll('.theka-btn, [data-taal], button').length,
      }));
      assert(desk.sw <= desk.cw + 1, `/basics desktop overflow: ${JSON.stringify(desk)}`);
      await bPage.setViewportSize({ width: 390, height: 844 });
      await bPage.waitForTimeout(150);
      const mob = await bPage.evaluate(() => ({
        sw: document.documentElement.scrollWidth,
        cw: document.documentElement.clientWidth,
      }));
      assert(mob.sw <= mob.cw + 1, `/basics mobile overflow: ${JSON.stringify(mob)}`);
      assert.deepEqual(bErrors, [], `/basics pageErrors: ${JSON.stringify(bErrors)}`);
      return { title: desk.title, buttons: desk.thekaBtns };
    });
    await bCtx.close();
  } finally {
    await browser.close();
  }

  const passed = checks.filter((c) => c.pass).length;
  const failed = checks.length - passed;
  console.log(JSON.stringify({ passed, failed, total: checks.length, checks }, null, 2));
  process.exit(failed === 0 ? 0 : 1);
}

main().catch((err) => {
  console.error(err);
  process.exit(2);
});
