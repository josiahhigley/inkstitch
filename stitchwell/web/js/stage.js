// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The hoop on the screen: moving around in it, and moving, resizing and turning what is in it.

import {api} from './api.js';
import {fileOf, placeOf, WHOLE} from './pictures.js';
import {createRenderer, HOOP_EDGE} from './renderer.js';
import {turnItem} from './session.js';
import {calm, clamp, inUnit, isLight, isMac, round} from './util.js';

const REAL_SIZE = 96 / 25.4;
// Room for the buttons below the hoop
export const BOTTOM = 86;
const MIN_ZOOM = 0.12 * REAL_SIZE;
const MAX_ZOOM = 32 * REAL_SIZE;
// how far the hoop can be pushed away, as a part of the window
const FREE_SPACE = 0.4;
const HANDLE = 5;
const REACH = 11;
const SNAP = 6;
const TOLERANCE = 0.05;
// Purchased designs keep their stitches when they are resized
export const RESIZE_LIMIT = 0.1;

const TURN_CURSOR = `url("data:image/svg+xml,${encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" fill="none" stroke-linecap="round" stroke-linejoin="round"><path id="a" d="M18.5 9.5A7 7 0 1 0 19 13M19 5.5v4.3h-4.3" stroke="#fff" stroke-width="4"/><path d="M18.5 9.5A7 7 0 1 0 19 13M19 5.5v4.3h-4.3" stroke="#222" stroke-width="1.8"/></svg>')}") 12 12, grab`;

function element(className, parent, tag = 'div') {
  const result = document.createElement(tag);
  result.className = className;
  parent?.append(result);
  return result;
}

export class Stage {
  constructor() {
    this.root = element('stage');
    this.root.tabIndex = 0;
    this.root.setAttribute('role', 'application');
    this.canvas = element('stage-stitches', this.root, 'canvas');
    this.overlay = element('stage-overlay', this.root, 'canvas');
    this.canvas.setAttribute('aria-hidden', 'true');
    this.overlay.setAttribute('aria-hidden', 'true');
    this.pen = this.overlay.getContext('2d');
    this.renderer = createRenderer(this.canvas);
    this.renderer.onrestored = () => this.draw();
    this.canvas = this.renderer.canvas;
    this.bars = ['x', 'y'].map((axis) => this.scrollBar(axis));

    this.view = {x: 0, y: 0, zoom: REAL_SIZE, ratio: 1};
    this.size = {width: 0, height: 0};
    this.insets = {top: 18, right: 18, bottom: BOTTOM, left: 18};
    this.fitted = true;
    this.tool = 'select';
    this.space = false;
    this.unit = 'in';
    this.session = null;
    this.editor = null;
    this.player = null;
    this.highlight = -1;
    this.hover = null;
    this.action = null;
    this.guides = [];
    this.pictures = new Map();
    this.original = null;
    this.drawnVersion = -1;
    this.busyUntil = 0;
    this.fineWhileMoving = true;
    this.frames = [];
    // set by the page
    this.on = {menu() {}, edit() {}, text() {}, hint() {}, change() {}, zoom() {}};

    this.listen();
    new ResizeObserver(() => this.resized()).observe(this.root);
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
      this.colors = null;
      this.draw();
    });
  }

  // Show a session.  With an editor, things can be selected and changed.
  attach(session, {editable = false} = {}) {
    if (this.session === session) return;
    this.session = session;
    this.editor = editable ? session : null;
    this.drawnVersion = -1;
    this.hover = null;
    this.action = null;
    this.highlight = -1;
    this.original = null;
    this.fit(false);
    this.draw();
  }

  // The picture an item is made from instead of the stitches.  null: the stitches again
  showPicture(id) {
    this.original = id;
    this.draw();
  }

  // ----------------------------------------------------------------------------------------------------- the view

  resized() {
    const {clientWidth: width, clientHeight: height} = this.root;
    if (!width || !height) return;
    this.size = {width, height};
    if (this.fitted) this.fit(false);
    this.draw(true);
  }

  get hoop() {
    return this.session?.project.hoop || {width: 130, height: 180};
  }

  // Everything which has to be reachable, in mm
  content() {
    const {hoop} = this;
    const area = {left: -hoop.width / 2 - HOOP_EDGE, right: hoop.width / 2 + HOOP_EDGE, top: -hoop.height / 2 - HOOP_EDGE, bottom: hoop.height / 2 + HOOP_EDGE};
    const items = this.session ? this.session.project.items.filter((item) => !item.hidden) : [];
    const around = items.length && this.session.scene.around(items);
    if (!around) return area;
    return {left: Math.min(area.left, around.left), right: Math.max(area.right, around.right),
      top: Math.min(area.top, around.top), bottom: Math.max(area.bottom, around.bottom)};
  }

  // How far the view can go in one direction
  range(axis, zoom = this.view.zoom) {
    const area = this.content();
    const [low, high] = axis === 'x' ? [area.left, area.right] : [area.top, area.bottom];
    const visible = (axis === 'x' ? this.size.width : this.size.height) / zoom;
    const [start, end] = [low - FREE_SPACE * visible, high + FREE_SPACE * visible];
    const middle = (start + end) / 2;
    return {start, end, visible, content: high - low,
      min: Math.min(middle, start + visible / 2), max: Math.max(middle, end - visible / 2)};
  }

  fitView() {
    const {hoop, insets, size} = this;
    const width = Math.max(50, size.width - insets.left - insets.right);
    const height = Math.max(50, size.height - insets.top - insets.bottom);
    const zoom = clamp(Math.min(width / (hoop.width + 2 * HOOP_EDGE + 12), height / (hoop.height + 2 * HOOP_EDGE + 4)), MIN_ZOOM, MAX_ZOOM);
    return {zoom, x: (insets.right - insets.left) / 2 / zoom - 3, y: (insets.bottom - insets.top) / 2 / zoom};
  }

  fit(animated = true) {
    this.fitted = true;
    if (!this.size.width) return;
    this.go(this.fitView(), animated);
  }

  // Something lies over the lower edge.  A view which was moved by hand stays.
  coverBottom(height) {
    if (this.insets.bottom === height) return;
    this.insets.bottom = height;
    if (this.fitted) this.fit();
  }

  // Show one thing large
  focusOn(box) {
    const zoom = clamp(0.7 * Math.min(this.size.width / box.width, this.size.height / box.height), this.fitView().zoom, MAX_ZOOM);
    this.fitted = false;
    this.go({zoom, x: box.center[0], y: box.center[1]});
  }

  go(target, animated = true) {
    cancelAnimationFrame(this.travel);
    if (!animated || calm()) {
      Object.assign(this.view, target);
      this.limit();
      this.changedView();
      return;
    }
    const from = {...this.view};
    const start = performance.now();
    const step = (now) => {
      const t = clamp((now - start) / 240, 0, 1);
      const ease = 1 - (1 - t) ** 3;
      const zoom = from.zoom * (target.zoom / from.zoom) ** ease;
      // keep the way straight on the screen while the zoom changes
      const share = Math.abs(target.zoom - from.zoom) < 0.001 ? ease : (1 / from.zoom - 1 / zoom) / (1 / from.zoom - 1 / target.zoom);
      this.view.zoom = zoom;
      this.view.x = from.x + (target.x - from.x) * share;
      this.view.y = from.y + (target.y - from.y) * share;
      this.changedView();
      if (t < 1) this.travel = requestAnimationFrame(step);
    };
    this.travel = requestAnimationFrame(step);
  }

  limit() {
    for (const axis of ['x', 'y']) {
      const {min, max} = this.range(axis);
      this.view[axis] = clamp(this.view[axis], min, max);
    }
  }

  changedView() {
    this.moving();
    this.draw();
    this.on.zoom(this.view.zoom / REAL_SIZE);
  }

  get percent() {
    return this.view.zoom / REAL_SIZE;
  }

  pan(dx, dy) {
    cancelAnimationFrame(this.travel);
    this.fitted = false;
    this.view.x += dx / this.view.zoom;
    this.view.y += dy / this.view.zoom;
    this.limit();
    this.showBars();
    this.changedView();
  }

  // Zoom so that the point (from the left top corner of the stage) stays where it is
  zoomAt(zoom, x = this.size.width / 2, y = this.size.height / 2) {
    cancelAnimationFrame(this.travel);
    zoom = clamp(zoom, MIN_ZOOM, MAX_ZOOM);
    this.fitted = false;
    const {view} = this;
    const [dx, dy] = [x - this.size.width / 2, y - this.size.height / 2];
    view.x += dx / view.zoom - dx / zoom;
    view.y += dy / view.zoom - dy / zoom;
    view.zoom = zoom;
    this.limit();
    this.showBars();
    this.changedView();
  }

  zoomTo(percent) {
    this.fitted = false;
    this.go({zoom: clamp(percent * REAL_SIZE, MIN_ZOOM, MAX_ZOOM), x: this.view.x, y: this.view.y});
  }

  zoomStep(direction) {
    const steps = [0.12, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32];
    const now = this.percent;
    const next = direction > 0 ? steps.find((step) => step > now * 1.02) : [...steps].reverse().find((step) => step < now * 0.98);
    if (next) this.zoomTo(next);
  }

  toWorld(x, y) {
    return [(x - this.size.width / 2) / this.view.zoom + this.view.x, (y - this.size.height / 2) / this.view.zoom + this.view.y];
  }

  toScreen([x, y]) {
    return [(x - this.view.x) * this.view.zoom + this.size.width / 2, (y - this.view.y) * this.view.zoom + this.size.height / 2];
  }

  place(event) {
    const bounds = this.root.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }

  // ------------------------------------------------------------------------------------------------- scroll bars

  scrollBar(axis) {
    const track = element(`scroll-bar scroll-${axis}`, this.root);
    const thumb = element('scroll-thumb', track);
    track.setAttribute('aria-hidden', 'true');
    let drag = null;
    track.onpointerdown = (event) => {
      event.stopPropagation();
      event.preventDefault();
      if (event.button) return;
      const {start, end} = this.range(axis);
      const bounds = track.getBoundingClientRect();
      const length = axis === 'x' ? bounds.width : bounds.height;
      const position = axis === 'x' ? event.clientX - bounds.left : event.clientY - bounds.top;
      cancelAnimationFrame(this.travel);
      // a click beside the thumb goes there
      if (event.target === track) {
        this.view[axis] = start + position / length * (end - start);
        this.fitted = false;
        this.limit();
        this.changedView();
      }
      drag = {from: axis === 'x' ? event.clientX : event.clientY, view: this.view[axis], factor: (end - start) / length};
      track.setPointerCapture(event.pointerId);
      track.classList.add('dragging');
    };
    track.onpointermove = (event) => {
      if (!drag) return;
      this.view[axis] = drag.view + ((axis === 'x' ? event.clientX : event.clientY) - drag.from) * drag.factor;
      this.fitted = false;
      this.limit();
      this.changedView();
    };
    track.onpointerup = track.onpointercancel = () => {
      drag = null;
      track.classList.remove('dragging');
    };
    return {axis, track, thumb};
  }

  showBars() {
    this.root.classList.add('panning');
    clearTimeout(this.barTimer);
    this.barTimer = setTimeout(() => this.root.classList.remove('panning'), 900);
  }

  placeBars() {
    for (const {axis, track, thumb} of this.bars) {
      const {start, end, visible, content} = this.range(axis);
      const length = Math.min(1, visible / (end - start));
      const position = clamp((this.view[axis] - visible / 2 - start) / (end - start), 0, 1 - length);
      track.classList.toggle('needed', content > visible * 1.001);
      thumb.style.setProperty(axis === 'x' ? 'left' : 'top', `${position * 100}%`);
      thumb.style.setProperty(axis === 'x' ? 'width' : 'height', `${length * 100}%`);
    }
  }

  // ------------------------------------------------------------------------------------------ mouse and trackpad

  listen() {
    const {root} = this;
    const options = {passive: false};
    root.addEventListener('wheel', (event) => this.wheel(event), options);

    // Safari and Mac windows report a pinch like this, with the zoom since its beginning
    root.addEventListener('gesturestart', (event) => {
      event.preventDefault();
      this.gesture = {zoom: this.view.zoom, time: performance.now()};
    }, options);
    root.addEventListener('gesturechange', (event) => {
      event.preventDefault();
      if (!this.gesture || !(event.scale > 0)) return;
      this.gesture.time = performance.now();
      this.zoomAt(this.gesture.zoom * event.scale, ...this.place(event));
    }, options);
    root.addEventListener('gestureend', (event) => {
      event.preventDefault();
      this.gesture = null;
    }, options);

    root.addEventListener('pointerdown', (event) => this.down(event));
    root.addEventListener('pointermove', (event) => this.move(event));
    root.addEventListener('pointerup', (event) => this.up(event));
    root.addEventListener('pointercancel', () => this.cancel());
    root.addEventListener('pointerleave', () => {
      if (!this.action && this.hover) {
        this.hover = null;
        this.draw();
      }
    });
    root.addEventListener('dblclick', (event) => {
      if (!this.editor || this.tool !== 'select' || this.space || this.player?.active) return;
      const item = this.session.scene.find(this.session.project, ...this.toWorld(...this.place(event)), 4 / this.view.zoom);
      if (item) this.on.edit(item);
    });
    root.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      this.cancel();
      if (!this.editor || this.player?.active) return;
      const item = this.session.scene.find(this.session.project, ...this.toWorld(...this.place(event)), 4 / this.view.zoom);
      if (item && !this.editor.selection.has(item.id)) this.editor.select([item.id]);
      if (!item) this.editor.select([]);
      this.draw();
      this.on.menu(item, event);
    });
  }

  wheel(event) {
    event.preventDefault();
    // the end of a pinch is not always reported
    if (this.gesture && performance.now() - this.gesture.time < 250) return;
    this.gesture = null;
    const step = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? this.size.height : 1;
    let [dx, dy] = [event.deltaX * step, event.deltaY * step];
    if (event.ctrlKey || event.metaKey) {
      // Chromium reports a pinch as wheel with ctrl
      const factor = event.ctrlKey ? Math.exp(-clamp(dy, -40, 40) * 0.01) : Math.exp(-clamp(dy, -60, 60) * 0.005);
      this.zoomAt(this.view.zoom * factor, ...this.place(event));
      return;
    }
    // a mouse with one wheel goes sideways with shift
    if (event.shiftKey && !dx) [dx, dy] = [dy, 0];
    this.pan(dx, dy);
  }

  setTool(tool) {
    this.tool = tool;
    this.pointAt(this.pointer);
    this.draw();
    this.on.change();
  }

  setSpace(pressed) {
    if (this.space === pressed) return;
    this.space = pressed;
    this.pointAt(this.pointer);
  }

  get handTool() {
    return this.space || this.tool === 'hand' || !this.editor;
  }

  frame() {
    const {editor} = this;
    if (!editor || this.player?.active) return null;
    const items = editor.selected.filter((item) => !item.hidden);
    if (!items.length) return null;
    if (items.length === 1) {
      const box = this.session.scene.box(items[0]);
      return {items, corners: box.corners, center: box.center, angle: box.angle, width: box.width, height: box.height};
    }
    const {left, top, right, bottom, center, width, height} = this.session.scene.around(items);
    return {items, corners: [[left, top], [right, top], [right, bottom], [left, bottom]], center, angle: 0, width, height};
  }

  // Corners and the place for turning, in pixels
  handles(frame) {
    const [cos, sin] = [Math.cos(frame.angle), Math.sin(frame.angle)];
    const signs = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    const gap = 3;
    const corners = frame.corners.map((corner, index) => {
      const [x, y] = this.toScreen(corner);
      const [sx, sy] = signs[index];
      return [x + gap * (cos * sx - sin * sy), y + gap * (sin * sx + cos * sy)];
    });
    const middle = (first, second) => [(corners[first][0] + corners[second][0]) / 2, (corners[first][1] + corners[second][1]) / 2];
    const above = middle(0, 1);
    let turn = [above[0] + sin * 26, above[1] - cos * 26];
    let foot = above;
    if (turn[1] < 14 || turn[0] < 14 || turn[0] > this.size.width - 14) {
      foot = middle(2, 3);
      turn = [foot[0] - sin * 26, foot[1] + cos * 26];
    }
    return {corners, turn, foot};
  }

  handleAt(x, y) {
    const frame = this.frame();
    if (!frame) return null;
    const {corners, turn} = this.handles(frame);
    if (Math.hypot(x - turn[0], y - turn[1]) < REACH) return {type: 'turn', frame};
    const index = corners.findIndex((corner) => Math.hypot(x - corner[0], y - corner[1]) < REACH);
    return index < 0 ? null : {type: 'resize', frame, corner: index};
  }

  pointAt(point) {
    this.pointer = point;
    let cursor = 'default';
    let hover = null;
    if (this.action?.type === 'pan') cursor = 'grabbing';
    else if (this.handTool || this.player?.active) cursor = 'grab';
    else if (this.tool === 'text') cursor = 'text';
    else if (point) {
      const handle = this.handleAt(...point);
      if (handle?.type === 'turn') cursor = TURN_CURSOR;
      else if (handle) {
        const angle = ((handle.corner % 2 ? 135 : 45) + handle.frame.angle * 180 / Math.PI + 360 + 22.5) % 180;
        cursor = ['ew-resize', 'nwse-resize', 'ns-resize', 'nesw-resize'][Math.floor(angle / 45)];
      } else {
        const item = this.session.scene.find(this.session.project, ...this.toWorld(...point), 4 / this.view.zoom);
        if (item) {
          hover = item.id;
          cursor = this.editor.selection.has(item.id) ? 'move' : 'default';
        }
      }
    }
    this.root.style.cursor = cursor;
    if (hover !== this.hover) {
      this.hover = hover;
      this.draw();
    }
  }

  down(event) {
    if (this.action || !this.session) return;
    const point = this.place(event);
    this.root.focus({preventScroll: true});
    if (event.button === 1 || (event.button === 0 && (this.handTool || this.player?.active))) {
      event.preventDefault();
      this.action = {type: 'pan', last: point};
    } else if (event.button !== 0 || (isMac && event.ctrlKey)) {
      return;
    } else if (this.tool === 'text') {
      const world = this.toWorld(...point);
      this.on.text(world.map((value) => round(value, 1)));
      return;
    } else this.startAction(point, event);
    this.root.setPointerCapture(event.pointerId);
    this.pointAt(point);
    this.draw();
  }

  startAction(point, event) {
    const {editor} = this;
    const world = this.toWorld(...point);
    const handle = this.handleAt(...point);
    if (handle) {
      this.action = {...handle, start: point, world, moved: false};
      return;
    }
    const item = this.session.scene.find(this.session.project, ...world, 4 / this.view.zoom);
    if (!item) {
      this.action = {type: 'marquee', start: point, end: point, keep: event.shiftKey ? [...editor.selection] : []};
      if (!event.shiftKey) editor.select([]);
      return;
    }
    const already = editor.selection.has(item.id);
    const adds = event.shiftKey || event.metaKey;
    if (!already && adds) editor.toggle(item.id);
    else if (!already) editor.select([item.id]);
    // what is selected already may be dragged, so only the end of the click tells whether it is meant to be taken out
    this.action = {type: 'move', start: point, world, moved: false, copy: event.altKey, clicked: already ? item.id : null, adds};
  }

  move(event) {
    const point = this.place(event);
    const {action} = this;
    if (!action) {
      this.pointAt(point);
      return;
    }
    this.pointer = point;
    if (action.type === 'pan') {
      this.pan(action.last[0] - point[0], action.last[1] - point[1]);
      action.last = point;
      return;
    }
    if (action.type === 'marquee') {
      action.end = point;
      this.selectInside(action);
      this.draw();
      return;
    }
    if (!action.moved) {
      if (Math.hypot(point[0] - action.start[0], point[1] - action.start[1]) < 3) return;
      action.moved = true;
      this.begin(action);
      if (!this.action) return;
    }
    this.moving();
    const world = this.toWorld(...point);
    if (action.type === 'move') this.dragItems(action, world, event);
    else if (action.type === 'resize') this.dragCorner(action, world, event);
    else this.dragTurn(action, world, event);
    this.draw();
  }

  begin(action) {
    const {editor} = this;
    const items = editor.selected.filter((item) => !item.hidden);
    if (!items.length) {
      this.action = null;
      return;
    }
    action.ids = new Set(items.map((item) => item.id));
    action.around = this.session.scene.around(items);
    if (action.type === 'move' && action.copy) {
      action.copies = editor.copies(items);
      action.live = editor.startLive('Duplicate');
      editor.selection = new Set(action.copies.map((item) => item.id));
    } else action.live = editor.startLive({move: 'Move', resize: 'Resize', turn: 'Turn'}[action.type]);
    // what it can be aligned with
    const others = this.session.project.items.filter((item) => !item.hidden && (action.copy || !action.ids.has(item.id)));
    const centers = others.map((item) => this.session.scene.box(item).center);
    action.lines = [[0, ...centers.map(([x]) => x)], [0, ...centers.map(([, y]) => y)]];
    if (action.type === 'resize') action.limits = this.resizeLimits(items);
  }

  dragItems(action, world, event) {
    let [dx, dy] = [world[0] - action.world[0], world[1] - action.world[1]];
    if (event.shiftKey) [dx, dy] = Math.abs(dx) > Math.abs(dy) ? [dx, 0] : [0, dy];
    this.guides = [];
    if (!event.metaKey && !event.ctrlKey) {
      const tolerance = SNAP / this.view.zoom;
      const {center, left, right, top, bottom} = action.around;
      const {hoop} = this;
      const snap = (axis, delta, points) => {
        let best = null;
        for (const [position, lines] of points) {
          for (const line of lines) {
            const distance = line - position - delta;
            if (Math.abs(distance) < tolerance && (!best || Math.abs(distance) < Math.abs(best.distance) - 0.001)) best = {distance, line};
          }
        }
        if (!best) return delta;
        this.guides.push({axis, at: best.line});
        return delta + best.distance;
      };
      if (!event.shiftKey || dx) dx = snap('x', dx, [[center[0], action.lines[0]], [left, [-hoop.width / 2]], [right, [hoop.width / 2]]]);
      if (!event.shiftKey || dy) dy = snap('y', dy, [[center[1], action.lines[1]], [top, [-hoop.height / 2]], [bottom, [hoop.height / 2]]]);
    }
    const shift = (item) => {
      item.x = round(item.x + dx);
      item.y = round(item.y + dy);
      return item;
    };
    action.live.update((project) => {
      if (action.copies) project.items.push(...action.copies.map((item) => shift({...item})));
      else project.items.filter((item) => action.ids.has(item.id)).forEach(shift);
    });
  }

  // The factors a selection can be resized by without harm for purchased designs
  resizeLimits(items) {
    let [low, high] = [0, Infinity];
    for (const item of items) {
      const natural = this.session.scene.known.get(item.id)?.info?.natural_width;
      if (item.type !== 'design' || !natural) continue;
      const now = (item.width || natural) / natural;
      low = Math.max(low, Math.min(1, (1 - RESIZE_LIMIT) / now));
      high = Math.min(high, Math.max(1, (1 + RESIZE_LIMIT) / now));
    }
    return {low, high};
  }

  dragCorner(action, world, event) {
    const {frame, corner, limits} = action;
    const from = event.altKey ? frame.center : frame.corners[(corner + 2) % 4];
    const [ax, ay] = [frame.corners[corner][0] - from[0], frame.corners[corner][1] - from[1]];
    const [bx, by] = [world[0] - action.world[0] + ax, world[1] - action.world[1] + ay];
    let factor = Math.max((ax * bx + ay * by) / (ax * ax + ay * ay || 1), 3 / Math.max(frame.width, frame.height, 3));
    action.wish = factor;
    // it gets harder to pull beyond the limit
    if (factor > limits.high) factor = limits.high * (factor / limits.high) ** 0.2;
    if (factor < limits.low) factor = limits.low * (factor / limits.low) ** 0.2;
    action.over = action.wish > limits.high * 1.001 || action.wish < limits.low * 0.999;
    action.factor = factor;
    action.from = from;
    this.scaleLive(action, factor);
  }

  scaleLive({live, ids, from}, factor) {
    live.update((project) => project.items.filter((item) => ids.has(item.id)).forEach((item) => this.editor.scale(item, factor, ...from)));
  }

  dragTurn(action, world, event) {
    const [x, y] = action.frame.center;
    let degrees = (Math.atan2(world[1] - y, world[0] - x) - Math.atan2(action.world[1] - y, action.world[0] - x)) * 180 / Math.PI;
    const before = action.frame.items.length === 1 ? action.frame.items[0].rotation : 0;
    const total = before + degrees;
    const grid = event.shiftKey ? 15 : 90;
    const nearest = Math.round(total / grid) * grid;
    if (event.shiftKey || Math.abs(total - nearest) < 2.5) degrees = nearest - before;
    action.degrees = (((before + degrees) % 360) + 360) % 360;
    action.live.update((project) => project.items.filter((item) => action.ids.has(item.id)).forEach((item) => turnItem(item, degrees, x, y)));
  }

  selectInside(action) {
    const [x0, y0] = this.toWorld(Math.min(action.start[0], action.end[0]), Math.min(action.start[1], action.end[1]));
    const [x1, y1] = this.toWorld(Math.max(action.start[0], action.end[0]), Math.max(action.start[1], action.end[1]));
    const inside = this.session.project.items.filter((item) => {
      if (item.hidden) return false;
      const {left, right, top, bottom} = this.session.scene.around([item]);
      return left < x1 && right > x0 && top < y1 && bottom > y0;
    });
    const ids = [...new Set([...action.keep, ...inside.map((item) => item.id)])];
    if (ids.join() !== [...this.editor.selection].join()) this.editor.select(ids);
  }

  up(event) {
    const {action} = this;
    if (!action) return;
    this.action = null;
    this.guides = [];
    if (this.root.hasPointerCapture(event.pointerId)) this.root.releasePointerCapture(event.pointerId);
    if (action.moved && action.live) this.finish(action);
    else if (action.type === 'move' && action.clicked && action.adds) this.editor.toggle(action.clicked);
    else if (action.type === 'move' && action.clicked && this.editor.selection.size > 1) this.editor.select([action.clicked]);
    this.pointAt(this.place(event));
    this.draw();
    this.on.change();
  }

  finish(action) {
    const {limits, wish, live} = action;
    if (action.type !== 'resize' || !action.over) {
      live.commit();
      return;
    }
    const safe = wish > limits.high ? limits.high : limits.low;
    this.scaleLive(action, safe);
    live.commit();
    const {ids, from} = action;
    this.on.hint({
      larger: wish > 1,
      anyway: () => this.editor.edit('Resize', this.editor.project.items.filter((item) => ids.has(item.id)), (item) => this.editor.scale(item, wish / safe, ...from)),
    });
  }

  // Escape while dragging: everything as before
  cancel() {
    const {action} = this;
    if (!action) return false;
    this.action = null;
    this.guides = [];
    if (action.live) action.live.cancel();
    this.pointAt(this.pointer);
    this.draw();
    return true;
  }

  // ------------------------------------------------------------------------------------------------------- drawing

  moving() {
    this.busyUntil = performance.now() + 160;
  }

  // Draw with the next frame.  now: there must not be a gap, for example while the window changes its size.
  draw(now = false) {
    if (now) {
      cancelAnimationFrame(this.waiting);
      this.waiting = 0;
      this.paint();
    } else if (!this.waiting) {
      this.waiting = requestAnimationFrame(() => {
        this.waiting = 0;
        this.paint();
      });
    }
  }

  readColors() {
    const style = getComputedStyle(this.root);
    const read = (name) => style.getPropertyValue(name).trim();
    return {desk: read('--desk'), hoop: read('--hoop'), shade: Number(read('--hoop-shade')) || 0.2, accent: read('--accent'), text: read('--text-2'),
      danger: read('--danger'), font: style.fontFamily};
  }

  // Twice the resolution looks better, but only if the computer is fast enough for it while something moves
  quality(now) {
    if (this.view.ratio >= 1.5 || !this.renderer.gl) return false;
    const moving = now < this.busyUntil || this.player?.playing;
    if (!moving) {
      this.frames = [];
      return true;
    }
    if (this.lastFrame && now - this.lastFrame < 200) this.frames.push(now - this.lastFrame);
    if (this.fineWhileMoving && this.frames.length >= 6) {
      if (this.frames.slice(-6).reduce((sum, time) => sum + time, 0) / 6 > 26) this.fineWhileMoving = false;
    }
    return this.fineWhileMoving;
  }

  paint() {
    const {session, renderer, view, size} = this;
    if (!session || !size.width || !this.root.isConnected) return;
    const now = performance.now();
    this.colors ??= this.readColors();
    view.ratio = window.devicePixelRatio || 1;
    const [width, height] = [Math.round(size.width * view.ratio), Math.round(size.height * view.ratio)];
    for (const canvas of [this.canvas, this.overlay]) {
      if (canvas.width !== width || canvas.height !== height) [canvas.width, canvas.height] = [width, height];
    }

    const {scene, project} = session;
    if (this.drawnVersion !== scene.version || this.drawnScene !== scene) {
      renderer.setSegments(scene.buffer, scene.count);
      this.drawnVersion = scene.version;
      this.drawnScene = scene;
    }
    renderer.setItems(scene.matrices(project));
    const fine = this.quality(now);
    const player = this.player?.active ? this.player : null;
    const original = this.original && session.item(this.original);
    const position = original ? 0 : player ? player.position : scene.count;
    renderer.draw({
      view, hoop: project.hoop, fabric: {id: project.fabric, color: project.fabric_color}, colors: this.colors, fine,
      count: Math.ceil(position), part: player ? position - Math.ceil(position) + 1 : 1,
      highlight: player ? -1 : this.highlight,
    });
    this.lastFrame = now;
    this.paintOverlay(player);
    this.placeBars();
    this.painted?.(now);

    clearTimeout(this.refine);
    if (!fine && renderer.gl && view.ratio < 1.5) this.refine = setTimeout(() => this.draw(), Math.max(30, this.busyUntil - now + 10));
  }

  paintOverlay(player) {
    const {pen, view, size, colors, session} = this;
    const {project, scene} = session;
    pen.setTransform(view.ratio, 0, 0, view.ratio, 0, 0);
    pen.clearRect(0, 0, size.width, size.height);
    this.paintField(project);
    if (this.original && session.item(this.original)) {
      this.paintPicture(session.item(this.original));
      return;
    }
    if (player) {
      this.paintNeedle(player);
      return;
    }
    for (const item of project.items) if (!item.hidden && !scene.known.has(item.id)) this.paintPlaceholder(item);
    if (!this.editor) return;

    const outline = (corners, width, color, dash = []) => {
      pen.beginPath();
      corners.map((corner) => this.toScreen(corner)).forEach(([x, y], index) => (index ? pen.lineTo(x, y) : pen.moveTo(x, y)));
      pen.closePath();
      pen.setLineDash(dash);
      pen.strokeStyle = color;
      pen.lineWidth = width;
      pen.stroke();
      pen.setLineDash([]);
    };
    const hovered = this.hover && !this.editor.selection.has(this.hover) && session.item(this.hover);
    if (hovered && !this.action) {
      outline(scene.box(hovered).corners, 3, 'rgba(255, 255, 255, 0.5)');
      outline(scene.box(hovered).corners, 1.5, colors.accent);
    }
    for (const {axis, at} of this.guides) this.paintGuide(axis, at);
    const frame = this.frame();
    if (frame) {
      if (frame.items.length > 1) for (const item of frame.items) outline(scene.box(item).corners, 1, colors.accent, [3, 3]);
      this.paintFrame(frame);
    }
    if (this.action?.type === 'marquee') {
      const {start, end} = this.action;
      pen.fillStyle = colors.accent;
      pen.globalAlpha = 0.12;
      pen.fillRect(start[0], start[1], end[0] - start[0], end[1] - start[1]);
      pen.globalAlpha = 1;
      pen.strokeStyle = colors.accent;
      pen.lineWidth = 1;
      pen.strokeRect(start[0] + 0.5, start[1] + 0.5, end[0] - start[0], end[1] - start[1]);
    }
  }

  // The same rules as in checks.py.  Until there are new stitches, the boxes around the items have to do.
  howItFits() {
    const {session, hoop} = this;
    const around = session.scene.around(session.project.items.filter((item) => !item.hidden));
    if (!around) return 'inside';
    const [left, top, right, bottom] = session.current ? session.preview.stats.bounds : [around.left, around.top, around.right, around.bottom];
    const fits = (width, height) => width <= hoop.width + TOLERANCE && height <= hoop.height + TOLERANCE;
    // the machine puts every design in the middle
    if (!fits(right - left, bottom - top)) return fits(bottom - top, right - left) ? 'sideways' : 'large';
    return fits(2 * Math.max(-left, right), 2 * Math.max(-top, bottom)) ? 'inside' : 'outside';
  }

  // The area the needle can reach
  paintField(project) {
    const {pen, view, colors} = this;
    const {hoop} = project;
    const light = isLight(project.fabric_color);
    const [left, top] = this.toScreen([-hoop.width / 2, -hoop.height / 2]);
    const [width, height] = [hoop.width * view.zoom, hoop.height * view.zoom];
    const fit = this.howItFits();
    const outside = fit === 'outside' || fit === 'large';
    pen.beginPath();
    pen.roundRect(left, top, width, height, 3 * view.zoom);
    pen.lineCap = 'round';
    pen.setLineDash(outside ? [] : [5, 5]);
    pen.lineWidth = outside ? 2 : 1.25;
    pen.strokeStyle = outside ? colors.danger : light ? 'rgba(40, 30, 20, 0.34)' : 'rgba(255, 255, 255, 0.5)';
    pen.stroke();
    pen.setLineDash([]);

    // marks for the middle, like on the plastic grid which comes with the hoop
    pen.beginPath();
    const mark = 6;
    const [cx, cy] = [left + width / 2, top + height / 2];
    for (const [x, y, dx, dy] of [[cx, top, 0, mark], [cx, top + height, 0, -mark], [left, cy, mark, 0], [left + width, cy, -mark, 0]]) {
      pen.moveTo(x, y);
      pen.lineTo(x + dx, y + dy);
    }
    pen.lineWidth = 1.5;
    pen.stroke();
    if (!project.items.some((item) => !item.hidden)) {
      pen.beginPath();
      pen.moveTo(cx - 7, cy);
      pen.lineTo(cx + 7, cy);
      pen.moveTo(cx, cy - 7);
      pen.lineTo(cx, cy + 7);
      pen.stroke();
    }

    const label = top + height + HOOP_EDGE * view.zoom + 17;
    if (label < this.size.height - 40 && width > 150 && !this.player?.active) {
      pen.fillStyle = colors.text;
      pen.font = `500 11px ${colors.font}`;
      pen.textAlign = 'center';
      const size = `${inUnit(hoop.width, this.unit)} × ${inUnit(hoop.height, this.unit)} ${this.unit}`;
      pen.fillText({
        inside: `${hoop.name} hoop, you can stitch ${size}`, outside: 'Part of the design is outside of the hoop',
        large: 'Too big for the hoop', sideways: 'Too wide for the hoop, so it will be stitched sideways',
      }[fit], cx, label);
    }
  }

  paintGuide(axis, at) {
    const {pen, size, colors} = this;
    const [x, y] = this.toScreen([at, at]);
    pen.beginPath();
    if (axis === 'x') {
      pen.moveTo(Math.round(x) + 0.5, 0);
      pen.lineTo(Math.round(x) + 0.5, size.height);
    } else {
      pen.moveTo(0, Math.round(y) + 0.5);
      pen.lineTo(size.width, Math.round(y) + 0.5);
    }
    pen.strokeStyle = colors.danger;
    pen.lineWidth = 1;
    pen.stroke();
  }

  paintFrame(frame) {
    const {pen, colors, action} = this;
    const {corners, turn, foot} = this.handles(frame);
    const path = () => {
      pen.beginPath();
      corners.forEach(([x, y], index) => (index ? pen.lineTo(x, y) : pen.moveTo(x, y)));
      pen.closePath();
      pen.moveTo(...foot);
      pen.lineTo(...turn);
    };
    path();
    pen.strokeStyle = 'rgba(255, 255, 255, 0.65)';
    pen.lineWidth = 3.5;
    pen.stroke();
    path();
    pen.strokeStyle = colors.accent;
    pen.lineWidth = 1.5;
    pen.stroke();
    if (action?.type === 'move' && action.moved) return;

    pen.fillStyle = '#fff';
    pen.lineWidth = 1.5;
    for (const [x, y] of corners) {
      pen.save();
      pen.translate(x, y);
      pen.rotate(frame.angle);
      pen.beginPath();
      pen.roundRect(-HANDLE, -HANDLE, 2 * HANDLE, 2 * HANDLE, 2.5);
      pen.fill();
      pen.stroke();
      pen.restore();
    }
    pen.beginPath();
    pen.arc(...turn, HANDLE + 0.5, 0, 7);
    pen.fill();
    pen.stroke();

    if (action?.moved) {
      const {unit} = this;
      const {width, height} = this.session.scene.size(frame.items);
      const text = action.type === 'turn' ? `${Math.round(action.degrees)}°` : `${inUnit(width, unit)} × ${inUnit(height, unit)} ${unit}`;
      const bottom = Math.max(...corners.map(([, y]) => y));
      const middle = corners.reduce((sum, [x]) => sum + x, 0) / 4;
      this.paintLabel(action.over ? `${text}   Limit for purchased designs` : text, middle, Math.min(bottom + 24, this.size.height - 18));
    }
  }

  paintLabel(text, x, y) {
    const {pen, colors} = this;
    pen.font = `600 12px ${colors.font}`;
    const width = pen.measureText(text).width + 20;
    pen.beginPath();
    pen.roundRect(x - width / 2, y - 12, width, 24, 12);
    pen.fillStyle = 'rgba(28, 24, 22, 0.86)';
    pen.fill();
    pen.fillStyle = '#fff';
    pen.textAlign = 'center';
    pen.textBaseline = 'middle';
    pen.fillText(text, x, y + 0.5);
    pen.textBaseline = 'alphabetic';
  }

  // Until the first stitches of an item are there, its picture shows where it will be
  paintPlaceholder(item) {
    const {pen, colors} = this;
    const [width, height] = this.paintPicture(item, 0.45);
    const box = this.session.scene.box(item);
    pen.save();
    pen.translate(...this.toScreen(box.center));
    pen.rotate(box.angle);
    pen.setLineDash([6, 5]);
    pen.strokeStyle = colors.accent;
    pen.lineWidth = 1.5;
    pen.strokeRect(-width / 2, -height / 2, width, height);
    pen.restore();
  }

  paintPicture(item, alpha = 1) {
    const {pen, view} = this;
    const box = this.session.scene.box(item);
    const size = [box.width * view.zoom, box.height * view.zoom];
    const picture = item.file && this.picture(item.file, item.type);
    if (!picture?.complete || !picture.naturalWidth) return size;
    const [left, top, right, bottom] = item.settings?.crop || WHOLE;
    const file = item.type === 'picture' && fileOf(item.file);
    // browsers can only guess the size of some SVG files
    const [w, h] = file ? [file.width, file.height] : [picture.naturalWidth, picture.naturalHeight];
    const {part, center, width} = file ? placeOf(item, file, box) : {part: WHOLE, center: box.center, width: box.width};
    const scale = width * view.zoom / ((part[2] - part[0]) * w);
    pen.save();
    pen.translate(...this.toScreen(center));
    pen.rotate(box.angle);
    pen.globalAlpha = alpha;
    if (item.mirrored) pen.scale(-1, 1);
    const at = (x, y) => [(x - (part[0] + part[2]) / 2) * w * scale, (y - (part[1] + part[3]) / 2) * h * scale];
    // for the same reason a part of an SVG can only be drawn by covering the rest
    pen.beginPath();
    pen.rect(...at(left, top), (right - left) * w * scale, (bottom - top) * h * scale);
    pen.clip();
    pen.drawImage(picture, ...at(0, 0), w * scale, h * scale);
    pen.restore();
    return size;
  }

  picture(file, type) {
    if (!this.pictures.has(file)) {
      const image = new Image();
      image.onload = () => this.draw();
      image.src = type === 'picture' ? api.pictureUrl(file) : api.thumbnailUrl(file);
      this.pictures.set(file, image);
    }
    return this.pictures.get(file);
  }

  paintNeedle(player) {
    const point = player.needle();
    if (!point) return;
    const {pen, colors} = this;
    const [x, y] = this.toScreen(point);
    pen.beginPath();
    pen.arc(x, y, 6, 0, 7);
    pen.fillStyle = 'rgba(255, 255, 255, 0.9)';
    pen.fill();
    pen.strokeStyle = colors.accent;
    pen.lineWidth = 2;
    pen.stroke();
    pen.beginPath();
    pen.arc(x, y, 1.8, 0, 7);
    pen.fillStyle = colors.accent;
    pen.fill();
  }
}
