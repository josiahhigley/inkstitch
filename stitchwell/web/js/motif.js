// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The little embroidered branch on the first page.  It is stitched here, not drawn: satin leaves and petals, a stem in
// back stitch and french knots.

const TAU = Math.PI * 2;

function curve([x0, y0], [x1, y1], [x2, y2]) {
  return (t) => [(1 - t) ** 2 * x0 + 2 * t * (1 - t) * x1 + t * t * x2, (1 - t) ** 2 * y0 + 2 * t * (1 - t) * y1 + t * t * y2];
}

// Two halves of slanted satin with a vein in the middle
function leaf(x, y, angle, length, width) {
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const at = (u, v) => [x + cos * u - sin * v, y + sin * u + cos * v];
  const edge = (t) => width * Math.sin(Math.PI * Math.min(1, t) ** 0.75) * (1 - 0.15 * t);
  return [-1, 1].map((side) => {
    const points = [];
    for (let u = 0; u <= length; u += 0.36) {
      const t = u / length;
      const reach = Math.min(1, t + 0.13);
      points.push(...at(u, side * 0.12), ...at(reach * length, side * edge(reach)));
    }
    return points;
  });
}

function petal(x, y, angle, length, width) {
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const points = [];
  for (let u = 0; u <= length; u += 0.34) {
    const t = u / length;
    const half = width * Math.sin(Math.PI * (0.1 + 0.9 * t) ** 1.25) ** 0.7 + 0.25;
    for (const side of [-1, 1]) points.push(x + cos * (u + 0.1 * side) - sin * half * side, y + sin * (u + 0.1 * side) + cos * half * side);
  }
  return points;
}

function knot(x, y, radius) {
  const points = [];
  for (let turn = 0; turn < 2.4 * TAU; turn += 0.7) points.push(x + Math.cos(turn) * radius * (0.35 + turn / 24), y + Math.sin(turn) * radius * (0.35 + turn / 24));
  return points;
}

function stem(path, stitches) {
  // every stitch begins beside the end of the one before
  return Array.from({length: stitches}, (_, index) => [...path(index / stitches), ...path(Math.min(1, (index + 1.35) / stitches))]);
}

function flower(x, y, size, turn, petals = 5) {
  return Array.from({length: petals}, (_, index) => {
    const angle = turn + index * TAU / petals;
    return petal(x + Math.cos(angle) * size * 0.2, y + Math.sin(angle) * size * 0.2, angle, size, size * 0.42);
  });
}

function hearts(x, y, size) {
  return Array.from({length: 7}, (_, index) => {
    const angle = index * TAU / 6;
    const distance = index === 6 ? 0 : size;
    return knot(x + Math.cos(angle) * distance, y + Math.sin(angle) * distance, size * 0.62);
  });
}

export function branch() {
  const main = curve([-46, 5], [-8, 14], [44, -9]);
  const twig = curve([-17, 7.5], [-10, -6], [-2, -13]);
  const second = curve([12, 3.8], [22, 10], [27, 15]);
  const block = (color, runs) => ({color, runs: runs.map((points) => ({item: null, points}))});
  return [
    block('#4f7352', [...stem(main, 34), ...stem(twig, 9), ...stem(second, 8)]),
    block('#6f9a63', [leaf(-36, 7, -0.95, 14, 4), leaf(-27, 8.6, 0.85, 15, 4.2), leaf(28, -1, -1.3, 13, 3.7)].flat()),
    block('#3f6b57', [leaf(-7, 8.5, 1.05, 14, 4), leaf(38, -6.5, 0.35, 13, 3.6), leaf(-12, -3, -2.45, 11, 3.3)].flat()),
    block('#c8475a', flower(7, -3, 11.5, -0.35)),
    block('#e58a8f', flower(-1, -18, 8, 0.3)),
    block('#e9a23b', [...hearts(7, -3, 2.1), ...hearts(-1, -18, 1.5), knot(27.5, 15.5, 1.7), knot(31, 13, 1.4), knot(30.5, 18.5, 1.4), knot(46, -10, 1.7), knot(49, -14, 1.3)]),
  ];
}
