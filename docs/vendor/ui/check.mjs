import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { extname, join, relative, resolve } from 'node:path';

const DEFAULT_EXTS = new Set(['.tsx', '.ts', '.jsx', '.js', '.html', '.htm', '.njk', '.erb', '.svelte', '.vue', '.astro']);
const DEFAULT_IGNORE_DIRS = new Set(['node_modules', '.next', 'dist', 'build', '.git', 'vendor', 'coverage', '.vite', '_site']);

const VARIANT = '(?:[a-z0-9-]+:)*!?';
const BOUND_L = '(?<![A-Za-z0-9_-])';
const BOUND_R = '(?![A-Za-z0-9_-])';

const RAINBOW_HUES = 'slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose';

const RULES = [
  {
    id: 'font-size',
    modes: ['app'],
    re: new RegExp(`${BOUND_L}${VARIANT}text-(?:xs|sm|base|lg|xl|[2-9]xl|display(?:-lg)?|\\[\\d+(?:\\.\\d+)?(?:px|rem|em|vw|vh|clamp\\([^\\]]+\\))\\])${BOUND_R}`, 'g'),
    hint: 'Use text-meta (13px), text-body (15px), or text-title (24px).',
  },
  {
    id: 'font-size',
    modes: ['page'],
    re: new RegExp(`${BOUND_L}${VARIANT}text-(?:xs|sm|base|lg|xl|[2-9]xl|meta|title|\\[\\d+(?:\\.\\d+)?(?:px|rem|em|vw|vh|clamp\\([^\\]]+\\))\\])${BOUND_R}`, 'g'),
    hint: 'Use text-body (20px) and text-display / text-display-lg (52px / 85px).',
  },
  {
    id: 'font-weight',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}font-(?:thin|extralight|light|medium|bold|extrabold|black|\\[\\d+\\])${BOUND_R}`, 'g'),
    hint: 'Use strictly two weights: font-normal (400) or font-semibold (600).',
  },
  {
    id: 'tracking',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}tracking-(?:tighter|wide|wider|widest|\\[[^\\]]+\\])${BOUND_R}`, 'g'),
    hint: 'No fake small caps via wide tracking; use .small-caps or tracking-normal / tracking-tight.',
  },
  {
    id: 'color-palette',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}(?:bg|text|border|ring|divide|outline|decoration|fill|stroke|from|via|to)-(?:(?:${RAINBOW_HUES})(?:-(?:50|[1-9]00|950))?(?:/\\d+)?|\\[(?:#[0-9a-fA-F]{3,8}|rgba?\\([^\\]]+\\)|hsla?\\([^\\]]+\\)|oklch\\([^\\]]+\\))\\])${BOUND_R}`, 'g'),
    hint: 'Use semantic tokens (ground, surface, wash, ink, muted, faint, hair, line, accent, ok, warn, bad).',
  },
  {
    id: 'grid-columns',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}(?:grid-cols-(?:5|7|8|9|1[0-9]|2[0-9]|\\[repeat\\((?:5|7|8|9|1[0-9]),[^\\]]+\\])|col-span-(?:[7-9]|1[0-9]|2[0-9]))${BOUND_R}`, 'g'),
    hint: 'Use a 4-column or 6-column grid (grid-4, grid-6, grid-cols-1/2/3/4/6, col-span-1..6); never 12-column grids.',
  },
  {
    id: 'border-width',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}border(?:-[trblxy])?-(?:[2-9]|\\d{2,}|\\[\\d+(?:\\.\\d+)?px\\])${BOUND_R}`, 'g'),
    hint: 'Keep borders hairline (border = 1px) or use border-outline (2px hollow squircle) / .spinner.',
  },
  {
    id: 'shadow',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}(?:shadow-(?:2xs|xs|sm|md|lg|xl|2xl|inner|\\[[^\\]]+\\])|drop-shadow(?:-[a-z0-9\\[\\]]+)?)${BOUND_R}`, 'g'),
    hint: 'Keep surfaces flat; only popovers and sheets lift (shadow-none, shadow-pop, shadow-sheet).',
  },
  {
    id: 'radius',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}rounded(?:-[trblse]{1,2})?-(?:xs|[2-4]xl|\\[[^\\]]+\\])${BOUND_R}`, 'g'),
    hint: 'Use px smooth-corner radii: rounded-none, rounded-sm (6px), rounded-md (10px), rounded-lg (14px), rounded-xl (16px), rounded-full.',
  },
  {
    id: 'spacing-scale',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}-?(?:p|px|py|pt|pb|pl|pr|m|mx|my|mt|mb|ml|mr|gap|gap-x|gap-y|space-x|space-y|w|h|min-w|min-h|size)-(?:0\\.5|1\\.5|2\\.5|3\\.5|5|7|9|10|11|14|15|1[7-9]|[2-9]\\d)${BOUND_R}`, 'g'),
    hint: 'Use the short spacing scale: 0, px, 1 (4px), 2 (8px), 3 (12px), 4 (16px), 6 (24px), 8 (32px), 12 (48px), 16 (64px), or touch (44px) / bar / list / read / wide.',
  },
  {
    id: 'container-scale',
    modes: ['app', 'page'],
    re: new RegExp(`${BOUND_L}${VARIANT}max-w-(?:3xs|2xs|xs|sm|md|lg|xl|[2-7]xl)${BOUND_R}`, 'g'),
    hint: 'Use semantic widths: max-w-list (377px), max-w-read (610px), max-w-wide (1080px), or max-w-full.',
  },
  {
    id: 'adblock-name',
    modes: ['app', 'page'],
    re: /\b(?:class|className|id)\s*=\s*["'`][^"'`]*\b(?:share-btn|share-button|social-btn|social-bar|social-links|promo-banner|sponsor-box|ad-banner|popup-overlay)\b[^"'`]*["'`]/g,
    hint: 'Rename class/id so EasyList/Fanboy ad blockers cannot hide it.',
  },
  {
    id: 'adblock-href',
    modes: ['app', 'page'],
    re: /\bhref\s*=\s*["'`]https?:\/\/wa\.me\//g,
    hint: 'Build wa.me links at click time; AdGuard hides static a[href^="https://wa.me/"] elements.',
  },
];

const INLINE_FONT_SIZE = /\bfontSize\s*:/g;

function stripComments(source, ext) {
  if (ext === '.html' || ext === '.htm' || ext === '.njk' || ext === '.erb') {
    return source.replace(/<!--[\s\S]*?-->/g, (m) => m.replace(/[^\n]/g, ' '));
  }
  return source
    .replace(/\/\*[\s\S]*?\*\//g, (m) => m.replace(/[^\n]/g, ' '))
    .replace(/(^|\s)\/\/[^\n]*/g, (m) => m.replace(/[^\n]/g, ' '));
}

function collectFiles(root, targets, ignoreDirs, ignoreFiles) {
  const out = [];
  const roots = targets && targets.length ? targets.map((t) => resolve(root, t)) : [resolve(root)];

  function walk(dir) {
    if (!existsSync(dir)) return;
    const st = statSync(dir);
    if (st.isFile()) {
      if (DEFAULT_EXTS.has(extname(dir))) out.push(dir);
      return;
    }
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      const rel = relative(root, full).replace(/\\/g, '/');
      if (entry.isDirectory()) {
        if (ignoreDirs.has(entry.name) || ignoreDirs.has(rel)) continue;
        walk(full);
      } else if (DEFAULT_EXTS.has(extname(entry.name))) {
        if (ignoreFiles.has(entry.name) || ignoreFiles.has(rel)) continue;
        if (/\.(test|spec)\.[cm]?[jt]sx?$/.test(entry.name)) continue;
        out.push(full);
      }
    }
  }

  for (const r of roots) walk(r);
  return out;
}

export function sha256File(filePath) {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex');
}

export function verifyVendorManifest(vendorDir) {
  const dir = resolve(vendorDir);
  const manifestPath = join(dir, '.ui-manifest.json');
  if (!existsSync(manifestPath)) {
    return [`${dir}: missing .ui-manifest.json (run ui-sync)`];
  }
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'));
  const errors = [];
  for (const [name, expected] of Object.entries(manifest.files ?? {})) {
    const target = join(dir, name);
    if (!existsSync(target)) {
      errors.push(`${name}: missing from vendor/ui (re-run ui-sync)`);
      continue;
    }
    const actual = sha256File(target);
    if (actual !== expected) {
      errors.push(`${name}: modified locally (edit bkazez/ui and run ui-sync instead)`);
    }
  }
  return errors;
}

export function checkUI({
  root = process.cwd(),
  targets = [],
  mode = 'app',
  ignoreDirs = [],
  ignoreFiles = [],
  vendorDir = null,
  requireSmoothCornersIn = null,
} = {}) {
  const resolvedRoot = resolve(root);
  const skipDirs = new Set([...DEFAULT_IGNORE_DIRS, ...ignoreDirs]);
  const skipFiles = new Set(['opengraph-image.tsx', ...ignoreFiles]);
  const files = collectFiles(resolvedRoot, targets, skipDirs, skipFiles);
  const activeRules = RULES.filter((r) => r.modes.includes(mode));

  const violations = [];

  for (const file of files) {
    const raw = readFileSync(file, 'utf8');
    const ext = extname(file);
    const cleaned = stripComments(raw, ext);
    const rel = relative(resolvedRoot, file).replace(/\\/g, '/');

    for (const rule of activeRules) {
      const matches = cleaned.match(rule.re);
      if (matches) {
        const unique = [...new Set(matches.map((m) => m.trim()))];
        violations.push({
          file: rel,
          rule: rule.id,
          matches: unique,
          hint: rule.hint,
        });
      }
    }

    if (INLINE_FONT_SIZE.test(cleaned)) {
      violations.push({
        file: rel,
        rule: 'inline-font-size',
        matches: ['fontSize:'],
        hint: 'Avoid inline fontSize styles; use the semantic text-* scale.',
      });
    }
    INLINE_FONT_SIZE.lastIndex = 0;
  }

  if (vendorDir) {
    for (const err of verifyVendorManifest(resolve(resolvedRoot, vendorDir))) {
      violations.push({
        file: relative(resolvedRoot, resolve(resolvedRoot, vendorDir)).replace(/\\/g, '/'),
        rule: 'vendor-manifest',
        matches: [err],
        hint: 'Vendor directory must stay byte-identical to bkazez/ui via ui-sync.',
      });
    }
  }

  if (requireSmoothCornersIn) {
    const layoutPath = resolve(resolvedRoot, requireSmoothCornersIn);
    if (!existsSync(layoutPath) || !readFileSync(layoutPath, 'utf8').includes('smooth-corners')) {
      violations.push({
        file: requireSmoothCornersIn,
        rule: 'smooth-corners',
        matches: ['missing smooth-corners script'],
        hint: 'Load smooth-corners.js so rounded-* elements render with Apple continuous corners in Safari/Firefox.',
      });
    }
  }

  return violations;
}

export function formatViolations(violations) {
  return violations.map((v) => `${v.file} [${v.rule}]: ${v.matches.join(', ')}\n  → ${v.hint}`);
}
