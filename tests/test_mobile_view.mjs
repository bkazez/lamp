#!/usr/bin/env node
/**
 * Deterministic mobile & desktop visibility, layout, rendered-pixel, and
 * touch-target verification for docs/index.html.
 *
 * Usage:
 *   node tests/test_mobile_view.mjs                  # serves local docs/
 *   node tests/test_mobile_view.mjs --url https://bkazez.github.io/lamp/
 */

import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { extname, join, resolve } from 'node:path';
import { homedir } from 'node:os';
import { pathToFileURL } from 'node:url';
import { inflateSync } from 'node:zlib';

const REPO_ROOT = resolve(import.meta.dirname, '..');
const DOCS_DIR = join(REPO_ROOT, 'docs');
const VTT_DIR = join(homedir(), 'Projects', 'visual-test-tools');

const args = process.argv.slice(2);
const urlArgIdx = args.indexOf('--url');
const TARGET_URL = urlArgIdx >= 0 ? args[urlArgIdx + 1] : null;
const EXPANDED_OUT_IDX = args.indexOf('--save-expanded');
const EXPANDED_OUT = EXPANDED_OUT_IDX >= 0 ? args[EXPANDED_OUT_IDX + 1] : null;
const PATTERN_OUT_IDX = args.indexOf('--save-pattern');
const PATTERN_OUT = PATTERN_OUT_IDX >= 0 ? args[PATTERN_OUT_IDX + 1] : null;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.pdf': 'application/pdf',
  '.fold': 'application/json; charset=utf-8',
};

function startStaticServer(rootDir) {
  return new Promise((resolveServer) => {
    const server = createServer((req, res) => {
      const cleanPath = (req.url || '/').split('?')[0];
      const rel = cleanPath === '/' ? 'index.html' : cleanPath.replace(/^\/+/, '');
      const full = resolve(rootDir, rel);
      if (!full.startsWith(rootDir) || !existsSync(full) || !statSync(full).isFile()) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      res.writeHead(200, { 'Content-Type': MIME[extname(full)] || 'application/octet-stream' });
      createReadStream(full).pipe(res);
    });
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address();
      resolveServer({ server, url: `http://127.0.0.1:${port}/` });
    });
  });
}

async function loadDeps() {
  let puppeteer = null;
  for (const pkgJson of [join(REPO_ROOT, 'package.json'), join(VTT_DIR, 'package.json')]) {
    if (!existsSync(pkgJson)) continue;
    try {
      const req = createRequire(pkgJson);
      const resolved = req.resolve('puppeteer');
      const mod = await import(pathToFileURL(resolved).href);
      puppeteer = mod.default || mod;
      break;
    } catch {
      // try next location
    }
  }
  if (!puppeteer) {
    puppeteer = (await import('puppeteer')).default;
  }

  let chromeArgs = [
    '--disable-features=WebUSB,WebHID,UsbDeviceDetection',
  ];
  let findTouchProblems = null;
  const chromeModPath = join(VTT_DIR, 'lib', 'chrome.mjs');
  if (existsSync(chromeModPath)) {
    const mod = await import(pathToFileURL(chromeModPath).href);
    if (Array.isArray(mod.CHROME_LAUNCH_ARGS)) chromeArgs = mod.CHROME_LAUNCH_ARGS;
  }
  const ttModPath = join(VTT_DIR, 'lib', 'touch-targets.mjs');
  if (existsSync(ttModPath)) {
    const mod = await import(pathToFileURL(ttModPath).href);
    findTouchProblems = mod.findProblems;
  }

  const executablePath = process.env.PUPPETEER_EXECUTABLE_PATH || undefined;
  return { puppeteer, chromeArgs, executablePath, findTouchProblems };
}

/** Decode an 8-bit RGB or RGBA PNG buffer into { width, height, channels, data }. */
function decodePNG(rawBuf) {
  const buf = Buffer.from(rawBuf);
  assert.equal(buf.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', 'Invalid PNG header');
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatChunks = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.subarray(pos + 4, pos + 8).toString('ascii');
    const chunk = buf.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;
    if (type === 'IHDR') {
      width = chunk.readUInt32BE(0);
      height = chunk.readUInt32BE(4);
      bitDepth = chunk[8];
      colorType = chunk[9];
    } else if (type === 'IDAT') {
      idatChunks.push(chunk);
    } else if (type === 'IEND') {
      break;
    }
  }
  assert.equal(bitDepth, 8, `Unsupported PNG bit depth: ${bitDepth}`);
  const bpp = colorType === 6 ? 4 : colorType === 2 ? 3 : 0;
  assert.ok(bpp > 0, `Unsupported PNG color type: ${colorType}`);

  const raw = inflateSync(Buffer.concat(idatChunks));
  const stride = width * bpp;
  const out = Buffer.alloc(height * stride);
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const rowIn = y * (stride + 1) + 1;
    const rowOut = y * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[rowIn + x];
      const a = x >= bpp ? out[rowOut + x - bpp] : 0;
      const b = y > 0 ? out[rowOut - stride + x] : 0;
      const c = x >= bpp && y > 0 ? out[rowOut - stride + x - bpp] : 0;
      let recon;
      if (filter === 0) recon = val;
      else if (filter === 1) recon = (val + a) & 0xff;
      else if (filter === 2) recon = (val + b) & 0xff;
      else if (filter === 3) recon = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) recon = (val + paeth(a, b, c)) & 0xff;
      else throw new Error(`Unsupported PNG filter ${filter}`);
      out[rowOut + x] = recon;
    }
  }
  return { width, height, bpp, data: out };
}

function measureRegionPixels(pngBuf, dpr, rectCss, predicate) {
  const img = decodePNG(pngBuf);
  const x0 = Math.max(0, Math.floor(rectCss.x0 * dpr));
  const x1 = Math.min(img.width, Math.ceil(rectCss.x1 * dpr));
  const y0 = Math.max(0, Math.floor(rectCss.y0 * dpr));
  const y1 = Math.min(img.height, Math.ceil(rectCss.y1 * dpr));
  let count = 0;
  let minX = img.width;
  let maxX = -1;
  let minY = img.height;
  let maxY = -1;
  for (let y = y0; y < y1; y++) {
    const row = y * img.width * img.bpp;
    for (let x = x0; x < x1; x++) {
      const i = row + x * img.bpp;
      const r = img.data[i];
      const g = img.data[i + 1];
      const b = img.data[i + 2];
      if (predicate(r, g, b)) {
        count++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  const area = Math.max(1, (x1 - x0) * (y1 - y0));
  return {
    count,
    fraction: count / area,
    bboxCss: count > 0
      ? {
          left: minX / dpr,
          right: maxX / dpr,
          top: minY / dpr,
          bottom: maxY / dpr,
          width: (maxX - minX) / dpr,
          height: (maxY - minY) / dpr,
        }
      : null,
  };
}

const isWarmLampPixel = (r, g, b) => r > 125 && g > 90 && b > 50 && (r - b) > 15;
const isNonBgPixel = (r, g, b) => Math.max(Math.abs(r - 20), Math.abs(g - 20), Math.abs(b - 20)) > 28;

async function waitForReady(page) {
  await page.waitForFunction(() => window.__LAMP_READY === true, { timeout: 20000 });
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  await new Promise((r) => setTimeout(r, 250));
}

async function getLayoutMetrics(page) {
  return page.evaluate(() => {
    const stage = document.getElementById('stage-3d').getBoundingClientRect();
    const canvas = document.querySelector('#stage-3d canvas')?.getBoundingClientRect() || null;
    const top = document.querySelector('.mobile-top').getBoundingClientRect();
    const insp = document.querySelector('.inspector').getBoundingClientRect();
    const toggle = document.getElementById('sheet-toggle').getBoundingClientRect();
    const drawer = document.getElementById('inspector-drawer').getBoundingClientRect();
    return {
      innerW: window.innerWidth,
      innerH: window.innerHeight,
      scrollW: document.documentElement.scrollWidth,
      stage: { w: stage.width, h: stage.height },
      canvas: canvas ? { w: canvas.width, h: canvas.height } : null,
      top: { top: top.top, bottom: top.bottom, h: top.height },
      insp: { left: insp.left, top: insp.top, right: insp.right, bottom: insp.bottom, w: insp.width, h: insp.height },
      toggle: { w: toggle.width, h: toggle.height, text: document.getElementById('sheet-toggle').textContent.trim(), expanded: document.getElementById('sheet-toggle').getAttribute('aria-expanded') },
      drawer: { w: drawer.width, h: drawer.height },
      isOpen: document.querySelector('.inspector').classList.contains('is-open'),
    };
  });
}

async function run() {
  const { puppeteer, chromeArgs, executablePath, findTouchProblems } = await loadDeps();
  let serverObj = null;
  const baseUrl = TARGET_URL || (serverObj = await startStaticServer(DOCS_DIR)).url;

  const browser = await puppeteer.launch({
    headless: 'shell',
    executablePath,
    args: chromeArgs,
  });

  const errors = [];
  try {
    const mobileViewports = [
      { name: 'iPhone Safari (390x664)', width: 390, height: 664, minOpenFrac: 0.72 },
      { name: 'iPhone Full (390x844)', width: 390, height: 844, minOpenFrac: 0.78 },
      { name: 'iPhone SE (375x667)', width: 375, height: 667, minOpenFrac: 0.72 },
      { name: 'iPhone Pro Max (430x932)', width: 430, height: 932, minOpenFrac: 0.80 },
      { name: 'Mobile Landscape (667x375)', width: 667, height: 375, minOpenFrac: 0.62 },
    ];

    for (const vp of mobileViewports) {
      const page = await browser.newPage();
      const pageErrors = [];
      page.on('pageerror', (err) => pageErrors.push(err.message));
      page.on('console', (msg) => {
        if (msg.type() === 'error') pageErrors.push(msg.text());
      });

      const dpr = 2;
      await page.setViewport({ width: vp.width, height: vp.height, hasTouch: true, isMobile: true, deviceScaleFactor: dpr });
      await page.setUserAgent('Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1');
      await page.goto(baseUrl, { waitUntil: 'domcontentloaded', timeout: 30000 });
      await waitForReady(page);

      const m = await getLayoutMetrics(page);
      assert.equal(pageErrors.length, 0, `${vp.name}: console/page errors: ${pageErrors.join('; ')}`);
      assert.ok(m.canvas && m.canvas.w === vp.width && m.canvas.h === vp.height, `${vp.name}: canvas size mismatch ${JSON.stringify(m.canvas)}`);
      assert.ok(m.scrollW <= vp.width, `${vp.name}: horizontal overflow scrollW=${m.scrollW} > ${vp.width}`);
      assert.equal(m.isOpen, false, `${vp.name}: mobile drawer should start collapsed`);

      const openTop = m.top.bottom;
      const openBottom = m.insp.top;
      const openH = openBottom - openTop;
      const openFrac = openH / vp.height;
      assert.ok(
        openFrac >= vp.minOpenFrac,
        `${vp.name}: open hero height ${openH.toFixed(1)}px (${(openFrac * 100).toFixed(1)}%) < ${(vp.minOpenFrac * 100).toFixed(0)}%`
      );

      const shot = await page.screenshot({ type: 'png' });
      const px = measureRegionPixels(
        shot,
        dpr,
        { x0: 0, x1: vp.width, y0: openTop + 2, y1: openBottom - 2 },
        isWarmLampPixel
      );
      assert.ok(px.count >= 5000, `${vp.name}: expected visible warm 3D lamp pixels above dock, got ${px.count}`);
      assert.ok(px.bboxCss && px.bboxCss.width >= vp.width * 0.20, `${vp.name}: lamp too narrow (${px.bboxCss?.width?.toFixed(1)}px)`);
      assert.ok(px.bboxCss && px.bboxCss.height >= openH * 0.28, `${vp.name}: lamp too short (${px.bboxCss?.height?.toFixed(1)}px in ${openH.toFixed(1)}px)`);
      // Verify the lamp is not clipped against the header or bottom dock
      assert.ok(px.bboxCss.top > openTop + 4, `${vp.name}: lamp top ${px.bboxCss.top.toFixed(1)} clips header ${openTop.toFixed(1)}`);
      assert.ok(px.bboxCss.bottom < openBottom - 4, `${vp.name}: lamp bottom ${px.bboxCss.bottom.toFixed(1)} clips dock ${openBottom.toFixed(1)}`);

      if (findTouchProblems) {
        const problems = await page.evaluate(findTouchProblems, { minSize: 44, minGap: 16 });
        assert.deepEqual(problems, [], `${vp.name} (collapsed): touch-target problems: ${problems.join('; ')}`);
      }

      console.log(
        `PASS ${vp.name}: open=${openH.toFixed(0)}px (${(openFrac * 100).toFixed(0)}%), ` +
        `lamp=${px.bboxCss.width.toFixed(0)}x${px.bboxCss.height.toFixed(0)}px (${px.count} px), dock=${m.insp.h.toFixed(0)}px`
      );

      // Test expanded controls, view switching, and orientation resize on 390x664
      if (vp.width === 390 && vp.height === 664) {
        await page.click('#sheet-toggle');
        await new Promise((r) => setTimeout(r, 300));
        const mOpen = await getLayoutMetrics(page);
        assert.equal(mOpen.isOpen, true, `${vp.name}: drawer should open after clicking Controls`);
        assert.equal(mOpen.toggle.text, 'Done');
        assert.equal(mOpen.toggle.expanded, 'true');
        assert.ok(mOpen.drawer.h > 180, `${vp.name}: drawer height too small (${mOpen.drawer.h})`);
        const openHExpanded = mOpen.insp.top - mOpen.top.bottom;
        assert.ok(openHExpanded >= 110, `${vp.name} (expanded): lamp area above sheet too small (${openHExpanded.toFixed(0)}px)`);

        if (findTouchProblems) {
          const problemsOpen = await page.evaluate(findTouchProblems, { minSize: 44, minGap: 16 });
          assert.deepEqual(problemsOpen, [], `${vp.name} (expanded): touch-target problems: ${problemsOpen.join('; ')}`);
        }

        const shotOpen = await page.screenshot({ type: 'png', ...(EXPANDED_OUT ? { path: EXPANDED_OUT } : {}) });
        const pxOpen = measureRegionPixels(
          shotOpen,
          dpr,
          { x0: 0, x1: vp.width, y0: mOpen.top.bottom + 2, y1: mOpen.insp.top - 2 },
          isWarmLampPixel
        );
        assert.ok(pxOpen.count >= 1200, `${vp.name} (expanded): lamp should remain visible above open drawer, got ${pxOpen.count} px`);
        console.log(
          `PASS ${vp.name} (expanded): open=${openHExpanded.toFixed(0)}px, lamp=${pxOpen.bboxCss.width.toFixed(0)}x${pxOpen.bboxCss.height.toFixed(0)}px (${pxOpen.count} px), touch-targets OK`
        );

        // Collapse via Done button
        await page.click('#sheet-toggle');
        await new Promise((r) => setTimeout(r, 250));
        assert.equal((await getLayoutMetrics(page)).isOpen, false, `${vp.name}: drawer should collapse after clicking Done`);

        // Switch to Strain view
        await page.click('#view-strain');
        await new Promise((r) => setTimeout(r, 300));
        const shotStrain = await page.screenshot({ type: 'png' });
        const pxStrain = measureRegionPixels(
          shotStrain,
          dpr,
          { x0: 0, x1: vp.width, y0: openTop + 2, y1: openBottom - 2 },
          isNonBgPixel
        );
        assert.ok(pxStrain.count >= 5000, `${vp.name} (strain): expected visible strain mesh, got ${pxStrain.count} px`);

        // Switch to Pattern view
        await page.click('#view-pattern');
        await new Promise((r) => setTimeout(r, 300));
        const shotPat = await page.screenshot({ type: 'png', ...(PATTERN_OUT ? { path: PATTERN_OUT } : {}) });
        const pxPat = measureRegionPixels(
          shotPat,
          dpr,
          { x0: 0, x1: vp.width, y0: openTop + 2, y1: openBottom - 2 },
          isNonBgPixel
        );
        assert.ok(pxPat.count >= 1500, `${vp.name} (pattern): expected visible 2D crease pattern, got ${pxPat.count} px`);

        // Switch back to Lit and test dynamic orientation change (portrait -> landscape -> portrait)
        await page.click('#view-lit');
        await new Promise((r) => setTimeout(r, 250));
        await page.setViewport({ width: 667, height: 375, hasTouch: true, isMobile: true, deviceScaleFactor: dpr });
        await new Promise((r) => setTimeout(r, 350));
        const mLand = await getLayoutMetrics(page);
        assert.equal(mLand.canvas.w, 667, 'Orientation resize canvas width mismatch');
        assert.equal(mLand.canvas.h, 375, 'Orientation resize canvas height mismatch');
        const shotLand = await page.screenshot({ type: 'png' });
        const pxLand = measureRegionPixels(
          shotLand,
          dpr,
          { x0: 0, x1: 667, y0: mLand.top.bottom + 2, y1: mLand.insp.top - 2 },
          isWarmLampPixel
        );
        assert.ok(pxLand.count >= 3000, `Orientation resize to landscape: lamp disappeared (${pxLand.count} px)`);
        console.log(`PASS ${vp.name} (strain + pattern + orientation resize): all visible`);
      }

      await page.close();
    }

    // Desktop regression test (1440x900)
    const desktopPage = await browser.newPage();
    const desktopErrors = [];
    desktopPage.on('pageerror', (err) => desktopErrors.push(err.message));
    desktopPage.on('console', (msg) => {
      if (msg.type() === 'error') desktopErrors.push(msg.text());
    });
    const dpr = 1;
    await desktopPage.setViewport({ width: 1440, height: 900, deviceScaleFactor: dpr });
    await desktopPage.goto(baseUrl, { waitUntil: 'domcontentloaded', timeout: 30000 });
    await waitForReady(desktopPage);
    const md = await getLayoutMetrics(desktopPage);
    assert.equal(desktopErrors.length, 0, `Desktop errors: ${desktopErrors.join('; ')}`);
    assert.ok(md.insp.left <= 30 && md.insp.w >= 280 && md.insp.w <= 360, `Desktop inspector box unexpected: ${JSON.stringify(md.insp)}`);
    assert.equal(md.toggle.w, 0, 'Desktop should hide mobile Controls toggle');
    const shotDesk = await desktopPage.screenshot({ type: 'png' });
    const pxDesk = measureRegionPixels(
      shotDesk,
      dpr,
      { x0: Math.ceil(md.insp.right) + 20, x1: 1440, y0: 20, y1: 880 },
      isWarmLampPixel
    );
    assert.ok(pxDesk.count >= 15000, `Desktop: expected large visible 3D lamp to right of inspector, got ${pxDesk.count} px`);
    console.log(
      `PASS Desktop (1440x900): inspector=${md.insp.w.toFixed(0)}x${md.insp.h.toFixed(0)}px, ` +
      `lamp=${pxDesk.bboxCss.width.toFixed(0)}x${pxDesk.bboxCss.height.toFixed(0)}px (${pxDesk.count} px)`
    );
    await desktopPage.close();
  } catch (err) {
    errors.push(err);
  } finally {
    await browser.close();
    if (serverObj) serverObj.server.close();
  }

  if (errors.length) {
    console.error(errors[0]);
    process.exit(1);
  }
  console.log('ALL MOBILE & DESKTOP VISIBILITY TESTS PASSED');
}

run();
