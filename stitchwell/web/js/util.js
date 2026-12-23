// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
export const round = (value, digits = 2) => Number(value.toFixed(digits));
export const copy = (value) => JSON.parse(JSON.stringify(value));
export const newId = (length = 10) => Array.from(crypto.getRandomValues(new Uint8Array(length)), (byte) => (byte % 16).toString(16)).join('');
// The first characters of a text.  An emoji has several units, and half of one can't even be sent to the server.
export const shorten = (text, count) => [...new Intl.Segmenter().segment(text)].slice(0, count).map(({segment}) => segment).join('');
export const isMac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
export const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

export function debounce(action, delay) {
  let timer = 0;
  const later = (...values) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      timer = 0;
      action(...values);
    }, delay);
  };
  later.now = (...values) => {
    clearTimeout(timer);
    timer = 0;
    action(...values);
  };
  later.cancel = () => {
    clearTimeout(timer);
    timer = 0;
  };
  later.waiting = () => timer !== 0;
  return later;
}

// ------------------------------------------------------------------------------------------------ words and numbers

export const MM_PER_INCH = 25.4;
export const number = (value) => Math.round(value).toLocaleString('en-US');
export const plural = (count, one, many = `${one}s`) => `${number(count)} ${count === 1 ? one : many}`;
export const inches = (mm) => (mm / MM_PER_INCH).toFixed(2).replace(/0$/, '');
export const inUnit = (mm, unit) => (unit === 'mm' ? String(Math.round(mm * 10) / 10) : inches(mm));

export function sizeText(width, height, unit) {
  return unit === 'mm' ? `${Math.round(width)} × ${Math.round(height)} mm` : `${inches(width)} × ${inches(height)} in`;
}

// "2,5" is what many people in Europe type, "2 1/2" is what people with a ruler type.  Returns mm or null.
export function parseLength(text, unit) {
  const clean = text.trim().toLowerCase().replace(',', '.');
  const match = clean.match(/^(\d*\.?\d*)(?:\s+|-)?(?:(\d+)\/(\d+))?\s*(mm|cm|in|"|inch|inches)?$/);
  if (!match || !(match[1] || match[2])) return null;
  const amount = Number(match[1] || 0) + (match[2] ? Number(match[2]) / Number(match[3]) : 0);
  const factor = {mm: 1, cm: 10}[match[4]] ?? (match[4] ? MM_PER_INCH : unit === 'mm' ? 1 : MM_PER_INCH);
  return amount > 0 && Number.isFinite(amount) ? amount * factor : null;
}

// All sentences of the server have their lengths in mm: "13 mm" or "60 × 80 mm".  units.py does the same for the printed sheet.
export function inUnits(text, unit) {
  if (unit === 'mm' || !text) return text;
  return text.replace(/(?:(\d+(?:\.\d+)?) × )?(\d+(?:\.\d+)?) mm\b/g, (_, width, length) => `${width ? `${inches(Number(width))} × ` : ''}${inches(Number(length))} in`);
}

export function longDuration(minutes) {
  if (minutes < 60) return plural(Math.max(1, Math.round(minutes)), 'minute');
  const rounded = Math.round(minutes / 5) * 5;
  return plural(Math.floor(rounded / 60), 'hour') + (rounded % 60 ? ` ${rounded % 60} minutes` : '');
}

export function duration(minutes) {
  if (minutes < 60) return `${Math.max(1, Math.round(minutes))} min`;
  const hours = Math.floor(minutes / 60);
  const rest = Math.round((minutes % 60) / 5) * 5;
  return rest === 60 ? `${hours + 1} h` : rest ? `${hours} h ${rest} min` : `${hours} h`;
}

export function ago(isoTime) {
  const date = new Date(isoTime);
  const minutes = (Date.now() - date) / 60000;
  if (!Number.isFinite(minutes)) return '';
  if (minutes < 2) return 'Just now';
  if (minutes < 60) return `${Math.round(minutes)} minutes ago`;
  const today = new Date();
  const days = Math.round((new Date(today.getFullYear(), today.getMonth(), today.getDate()) -
    new Date(date.getFullYear(), date.getMonth(), date.getDate())) / 86400000);
  if (days <= 0) return 'Today';
  if (days === 1) return 'Yesterday';
  if (days < 7) return date.toLocaleDateString('en-US', {weekday: 'long'});
  return date.toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: date.getFullYear() === today.getFullYear() ? undefined : 'numeric'});
}

// --------------------------------------------------------------------------------------------------------- colors

export function rgb(hex) {
  return [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)];
}

function toLab(hex) {
  const [r, g, b] = rgb(hex).map((value) => {
    const part = value / 255;
    return part > 0.04045 ? ((part + 0.055) / 1.055) ** 2.4 : part / 12.92;
  });
  const [x, y, z] = [(0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047, 0.2126 * r + 0.7152 * g + 0.0722 * b,
    (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883].map((value) => (value > 0.008856 ? Math.cbrt(value) : 7.787 * value + 16 / 116));
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

const labCache = new Map();
export function lab(hex) {
  if (!labCache.has(hex)) labCache.set(hex, toLab(hex));
  return labCache.get(hex);
}

export function colorDistance(first, second) {
  const [a, b] = [lab(first), lab(second)];
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

// “1, 3 and 5”
export const listed = (values) => (values.length > 1 ? `${values.slice(0, -1).join(', ')} and ${values.at(-1)}` : String(values[0]));

export const capital = (text) => text.slice(0, 1).toUpperCase() + text.slice(1);

export const isLight = (hex) => lab(hex)[0] > 62;

// The way threads lie in a drawer: grays first, then around the color wheel, light to dark
export function byHue(threads) {
  const place = ({color}) => {
    const [l, a, b] = lab(color);
    const chroma = Math.hypot(a, b);
    if (chroma < 9) return [0, -l];
    const hue = (Math.atan2(b, a) * 180 / Math.PI + 360 + 15) % 360;
    return [1 + Math.floor(hue / 30), -l];
  };
  return [...threads].map((thread) => [place(thread), thread]).sort(([p], [q]) => p[0] - q[0] || p[1] - q[1]).map(([, thread]) => thread);
}

// Several steps of an applique can have the same color in the file, then they are called “#ffffff/2”
export const plainColor = (source) => source.slice(0, 7);

// The thread somebody has chosen for a color of an item.  null: it isn't stitched, undefined: nobody has chosen one
export const chosenThread = ({colors = {}}, source) => (source in colors ? colors[source] : colors[plainColor(source)]);

// What somebody has written about a color of an item.  model.py has the same rule.
export const noteOf = ({notes = {}}, source) => notes[source] ?? notes[plainColor(source)] ?? '';
