// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Still pictures of stitches, drawn with the same renderer as the hoop

import {createRenderer} from './renderer.js';
import {Scene} from './scene.js';

let shared = null;

function snapshot(target, scene, project, view, fabric, {hoop = null, colors} = {}) {
  shared ??= createRenderer(document.createElement('canvas'));
  shared.canvas.width = target.width;
  shared.canvas.height = target.height;
  shared.setSegments(scene.buffer, scene.count);
  shared.setItems(scene.matrices(project));
  shared.draw({view, hoop, fabric, colors: colors || {desk: '#ffffff', hoop: '#ffffff', shade: 0}, fine: true});
  target.getContext('2d').drawImage(shared.canvas, 0, 0);
}

// The stitches of a session, as large as possible in the canvas
// below: a part of the canvas which is covered by something else
export function paintSession(target, session, {margin = 6, bounds = null, below = 0} = {}) {
  const {project, scene} = session;
  const items = project.items.filter((item) => !item.hidden);
  const around = bounds || (items.length && scene.around(items));
  const fabric = {id: project.fabric, color: project.fabric_color};
  const zoom = around ? Math.min(target.width / (around.width + 2 * margin), (target.height - below) / (around.height + 2 * margin)) : 8;
  const [x, y] = around ? around.center : [0, 0];
  snapshot(target, scene, project, {x, y: y + below / 2 / zoom, zoom, ratio: 1}, fabric);
}

// Stitches which don't belong to a project: blocks as they come from the server
export function paintBlocks(target, blocks, fabric, {zoom, x = 0, y = 0}) {
  const scene = new Scene();
  scene.load({blocks, items: {}, checks: [], stats: null}, {items: []});
  scene.sync({items: []});
  snapshot(target, scene, {items: []}, {x, y, zoom, ratio: 1}, fabric);
}

let pending = new Map();

// A canvas for h() which always shows the stitches of the session.  hoop: the canvas is this hoop, and not only as large as the stitches
export function sessionCanvas(session, {below = 0, hoop = null, ...props} = {}) {
  return ['canvas', {
    ...props, 'aria-hidden': 'true',
    ref: (canvas) => {
      if (!canvas) return;
      canvas.session = session;
      Object.assign(canvas, {below, hoop});
      refresh(canvas);
    },
    'data-version': `${session.scene.version} ${JSON.stringify(session.project.items.map((item) => [item.x, item.y, item.width, item.rotation, item.hidden, item.settings.height]))} ${session.project.fabric}${session.project.fabric_color}`,
  }];
}

export function refreshCanvases() {
  for (const canvas of document.querySelectorAll('canvas[data-version]')) refresh(canvas);
}

function refresh(canvas) {
  const {session} = canvas;
  if (!session || !canvas.isConnected) return;
  const ratio = window.devicePixelRatio || 1;
  const [width, height] = [Math.round(canvas.clientWidth * ratio), Math.round(canvas.clientHeight * ratio)];
  const signature = `${canvas.dataset.version} ${width} ${height}`;
  if (!width || !height || pending.get(canvas) === signature) return;
  pending = new Map([...pending].filter(([other]) => other.isConnected));
  pending.set(canvas, signature);
  [canvas.width, canvas.height] = [width, height];
  paintSession(canvas, session, canvas.hoop ? {bounds: {...canvas.hoop, center: [0, 0]}, margin: 0} : {below: canvas.below * ratio});
}
