(() => {
  const REACH = 1.528665;
  const curve = (r, d) => {
    const p = (x, y) => `${(x * r + d).toFixed(3)} ${(y * r + d).toFixed(3)}`;
    return `${p(0, REACH)}C${p(0, 1.088493)} ${p(0, 0.868407)} ${p(0.074911, 0.631494)}`
      + `C${p(0.16906, 0.372824)} ${p(0.372824, 0.16906)} ${p(0.631494, 0.074911)}C${p(0.868407, 0)} ${p(1.088493, 0)} ${p(REACH, 0)}`;
  };
  const svg = (size, body) => `url("data:image/svg+xml,${encodeURIComponent(
    `<svg xmlns='http://www.w3.org/2000/svg' width='${size}' height='${size}' viewBox='0 0 ${size} ${size}' preserveAspectRatio='none'>${body}</svg>`)}")`;
  const turn = (deg, size, body) => `<g transform='rotate(${deg} ${size / 2} ${size / 2})'>${body}</g>`;

  function mask(c) {
    const corner = `<path d='M${curve(c / REACH, 0)}V${c}H0Z'/>`;
    const at = ['0 0', '100% 0', '100% 100%', '0 100%'].map((pos, i) => `${svg(c, turn(i * 90, c, corner))} ${pos} / min(${c}px, 50%) min(${c}px, 50%) no-repeat`);
    const band = 'linear-gradient(#000 0 0) 50% 50% /';
    return [...at, `${band} calc(100% - ${2 * c - 1}px) 100% no-repeat`, `${band} 100% calc(100% - ${2 * c - 1}px) no-repeat`].join(', ');
  }
  function edge(c, width, color, fill) {
    const size = 3 * c, quarter = `<path d='M${curve((c - width / 2) / REACH, width / 2)}H${size / 2 + 1}' fill='none' stroke='${color}' stroke-width='${width}'/>`;
    const inside = fill ? [0, 90, 180, 270].map((a) => turn(a, size, `<path d='M${curve(c / REACH, 0)}H${size / 2 + 1}V${size / 2 + 1}H0Z' fill='${fill}'/>`)).join('') : '';
    const lines = [0, 90, 180, 270].map((a) => turn(a, size, quarter + `<path d='M${width / 2} ${c - 1}V${size / 2 + 1}' stroke='${color}' stroke-width='${width}'/>`)).join('');
    return `${svg(size, inside + lines)} ${c}${fill ? ' fill' : ''} / ${c}px stretch`;
  }

  const sheet = document.createElement('style');
  const scriptNonce = document.currentScript && document.currentScript.nonce;
  if (scriptNonce) sheet.nonce = scriptNonce;
  document.head.append(sheet);
  const probe = document.createElement('i');
  const resolve = (color) => {
    document.documentElement.append(probe);
    probe.style.color = color;
    const seen = getComputedStyle(probe).color;
    probe.remove();
    return seen;
  };

  function draw(native = CSS.supports('corner-shape', 'superellipse(1.7)')) {
    const radii = new Map(), widths = new Map(), fills = new Map();
    const sameEl = (sel, k) => sel === k || (sel.startsWith(k) && /^(?:\.|:(?!:)|\[|#)(?:[^\s>+~]*)$/.test(sel.slice(k.length)));
    const base = (map, sel) => [...map.keys()].filter((k) => sameEl(sel, k)).sort((a, b) => b.length - a.length)[0];
    const one = (sel, style) => {
      const out = [], radius = parseFloat(style.borderRadius);
      const prevR = radii.get(base(radii, sel));
      const prevFill = fills.get(base(fills, sel));
      if (style.borderRadius) radii.set(sel, /^[\d.]+px$/.test(style.borderRadius) && radius > 0 && radius < 99 ? radius : 0);
      const r = radii.get(base(radii, sel));
      if (!r) {
        if (parseFloat(style.borderRadius) === 0 || (style.borderRadius && prevR)) {
          return `${sel}{corner-shape:round;-webkit-mask:none;mask:none;border-image:none${prevFill ? `;background:${prevFill}` : ''}}`;
        }
        return '';
      }
      if (native) return style.borderRadius ? `${sel}{border-radius:${r * REACH}px;corner-shape:superellipse(1.7)}` : '';
      const c = Math.round(r * REACH), shadow = style.boxShadow && style.boxShadow !== 'none';
      const noBorder = style.borderStyle === 'none' || style.borderWidth === '0px' || /^0(?:px)?(?:\s|$)/.test(style.border);
      const line = style.border.match(/^([\d.]+)px solid (.+)$/);
      const prevW = widths.get(base(widths, sel));
      if (noBorder) widths.set(sel, 0);
      else if (line) widths.set(sel, Number(line[1]));
      const width = noBorder ? 0 : (line ? Number(line[1]) : prevW);
      const rawColor = line ? line[2] : style.borderColor;
      const color = rawColor && !/^(initial|inherit|unset|revert|none|transparent)$/i.test(rawColor) ? rawColor : '';
      if (style.borderRadius && !shadow) {
        out.push(`border-radius:0;-webkit-mask:${mask(c)};mask:${mask(c)};-webkit-box-decoration-break:clone;box-decoration-break:clone`);
      }
      if (noBorder && prevW) out.push(`border-image:none${prevFill ? `;background:${prevFill}` : ''}`);
      else if (width && color) {
        const fill = shadow && resolve(style.background || style.backgroundColor);
        if (fill) fills.set(sel, fill);
        out.push(`border-image:${edge(c, width, resolve(color), fill)}${fill ? ';background:none' : ''}`);
      }
      return out.length ? `${sel}{${out.join(';')}}` : '';
    };
    const walk = (rules) => [...rules].map((rule) => {
      if (rule.selectorText) return rule.selectorText.split(/,(?![^(]*\))/).map((s) => one(s.trim(), rule.style)).join('');
      return rule.media ? `@media ${rule.media.mediaText}{${walk(rule.cssRules)}}` : '';
    }).join('');
    sheet.textContent = [...document.styleSheets].filter((s) => s.ownerNode !== sheet)
      .map((s) => { try { return walk(s.cssRules); } catch { return ''; } }).join('');
  }
  draw();
  if (document.readyState !== 'complete') window.addEventListener('load', () => draw(), { once: true });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => draw());
  window.smoothCorners = draw;
})();
