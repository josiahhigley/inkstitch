// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The main screen: list of items, the hoop and the toolbar.  What is on the right is in panel.js

import {BusyNote, PlayerBar, StageBox, Tools, ZoomControls} from './canvas.js';
import {openCopies} from './copies.js';
import {classes, h} from './dom.js';
import {adjustPicture, duplicate, goHome} from './flow.js';
import {openLettering} from './lettering.js';
import {Panel} from './panel.js';
import {itemName} from './session.js';
import {chooseFiles} from './start.js';
import {app} from './state.js';
import {Button, IconButton, openMenu, toast} from './ui.js';
import {clamp, isMac, shorten} from './util.js';

const ROW = 46;
const keys = isMac ? {command: '⌘', shift: '⇧', option: '⌥'} : {command: 'Ctrl+', shift: 'Shift+', option: 'Alt+'};
let renaming = null;
let drag = null;

export function HoopScreen() {
  const {editor, player} = app;
  return h('main', {class: 'work hoop', key: 'hoop'}, Toolbar(),
    h('div', {class: 'columns'},
      Layers(),
      h('section', {class: classes('canvas', player.active && 'watching'), 'aria-label': 'Hoop'}, StageBox(),
        player.active ? h('div', {class: 'canvas-bottom', key: 'player'}, PlayerBar()) : [
          h('div', {class: 'canvas-side', key: 'tools'}, Tools()),
          h('div', {class: 'canvas-bottom', key: 'zoom'}, ZoomControls(), SidewaysNote()),
          !editor.project.items.length && EmptyHoop(),
          editor.project.items.length > 0 && app.stage.tool === 'text' && h('div', {class: 'canvas-tip', key: 'tip'}, 'Click where the name should be'),
        ],
        BusyNote(editor)),
      Panel()));
}

// It fits, but not the way it lies there
function SidewaysNote() {
  const {editor} = app;
  const check = editor.preview?.checks.find(({id, fix}) => id === 'turned' && fix);
  return check && h('div', {class: 'float sideways', key: 'sideways'}, h('span', null, 'Fits sideways'), Button({label: check.fix.label, small: true, onClick: () => editor.fix(check)}));
}

function EmptyHoop() {
  return h('div', {class: 'empty-hoop', key: 'empty'}, h('b', null, 'The hoop is empty'), h('p', null, 'Drop a photo or a design here, or add a name.'),
    h('div', null, Button({label: 'Choose photo or design', kind: 'primary', onClick: () => chooseFiles()}), Button({label: 'Add a name', onClick: () => openLettering()})));
}

// ----------------------------------------------------------------------------------------------------------- toolbar

function Toolbar() {
  const {editor, player} = app;
  const undo = editor.past[editor.past.length - 1];
  const redo = editor.future[editor.future.length - 1];
  const name = (input) => {
    const value = input.value.trim();
    if (value && value !== editor.project.name) editor.change('Rename', (project) => { project.name = shorten(value, 80); }, {when: 'no'});
    delete input.dataset.typing;
    input.value = editor.project.name;
  };
  // the first sentence is the reason, the rest is what she can do
  const reason = editor.saved === 'failed' && editor.saveProblem?.match(/^.*?[.!?](?=\s|$)/)?.[0];
  const saved = {saved: 'Saved', saving: 'Saving…', failed: `Not saved, trying again… ${reason || ''}`.trim()}[editor.saved];
  return h('header', {class: 'toolbar'},
    Button({label: 'Projects', icon: 'chevronLeft', kind: 'plain', onClick: goHome}),
    h('span', {class: 'divider'}),
    IconButton({label: undo ? `Undo ${undo.label}` : 'Undo', icon: 'undo', shortcut: `${keys.command}Z`, disabled: !undo || player.active, onClick: () => editor.undo()}),
    IconButton({label: redo ? `Redo ${redo.label}` : 'Redo', icon: 'redo', shortcut: `${keys.shift}${keys.command}Z`, disabled: !redo || player.active, onClick: () => editor.redo()}),
    h('div', {class: 'title'},
      h('input', {
        type: 'text', class: 'title-name', 'aria-label': 'Name of the project', value: editor.project.name, spellcheck: 'false', autocomplete: 'off',
        style: {width: `${clamp(editor.project.name.length + 2, 8, 34)}ch`},
        onInput: (event) => { event.target.dataset.typing = '1'; }, onBlur: (event) => name(event.target),
        onKeydown: (event) => {
          if (event.key === 'Enter') event.target.blur();
          if (event.key === 'Escape') {
            event.target.value = editor.project.name;
            event.target.blur();
          }
        },
      }),
      h('span', {class: classes('title-state', editor.saved), role: editor.saved === 'failed' ? 'alert' : undefined, title: editor.saved === 'failed' ? editor.saveProblem : undefined}, saved)),
    Button({
      label: player.active ? 'Stop watching' : 'Watch it stitch', icon: player.active ? 'close' : 'play', kind: 'plain', disabled: !editor.preview?.blocks.length,
      onClick: () => (player.active ? player.close() : player.open(editor)),
    }));
}

// ------------------------------------------------------------------------------------------------------------ layers

const thumbs = new Map();

function thumbnail(item) {
  const {id} = item;
  const {scene} = app.editor;
  const known = scene.known.get(id);
  let entry = thumbs.get(id);
  if (!entry) {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 68;
    canvas.setAttribute('aria-hidden', 'true');
    thumbs.set(id, entry = {canvas, known: null});
  }
  if (known && entry.known !== known) {
    entry.known = known;
    scene.paint(entry.canvas, id);
  } else if (!known && !entry.original && item.type === 'picture') {
    // the picture itself, until it has stitches
    const picture = app.stage.picture(item.file, item.type);
    if (picture.complete && picture.naturalWidth) {
      const scale = 60 / Math.max(picture.naturalWidth, picture.naturalHeight);
      const [width, height] = [picture.naturalWidth * scale, picture.naturalHeight * scale];
      entry.original = true;
      entry.canvas.getContext('2d').drawImage(picture, 34 - width / 2, 34 - height / 2, width, height);
    }
  }
  return entry.canvas;
}

function Layers() {
  const {editor} = app;
  const items = [...editor.project.items].reverse();
  return h('nav', {class: 'layers', 'aria-label': 'In the hoop'},
    h('h2', null, 'In the hoop'),
    items.length ? h('ul', {class: classes('layer-list', drag && 'dragging'), onKeydown: listKeys}, items.map((item, index) => Layer(item, index, items.length))) :
      h('p', {class: 'nothing'}, 'Nothing here yet'),
    items.length > 1 && h('p', {class: 'layers-hint'}, 'The top one lies on top. Drag to change that.'),
    h('div', {class: 'layer-buttons'},
      Button({label: 'Photo or design', icon: 'plus', onClick: () => chooseFiles()}),
      Button({label: 'Name or monogram', icon: 'plus', onClick: () => openLettering()})));
}

function Layer(item, index, count) {
  const {editor} = app;
  const selected = editor.selection.has(item.id);
  const name = itemName(item);
  const kind = {picture: 'Picture', design: 'Design', text: 'Text'}[item.type];
  const problem = editor.preview?.checks.find((check) => check.item === item.id && check.level === 'error');
  let shift = 0;
  if (drag?.moved) {
    if (drag.id === item.id) shift = drag.dy;
    else if (index > drag.from && index <= drag.to) shift = -ROW;
    else if (index < drag.from && index >= drag.to) shift = ROW;
  }
  return h('li', {
    key: item.id, class: classes('layer', selected && 'selected', item.hidden && 'hidden', drag?.moved && drag.id === item.id && 'lifted'),
    style: {transform: shift ? `translateY(${shift}px)` : ''},
    onPointerdown: (event) => startDrag(event, item, index), onPointermove: (event) => moveDrag(event, count), onPointerup: endDrag, onPointercancel: () => { drag = null; app.update(); },
    onPointerenter: () => { app.stage.hover = item.hidden ? null : item.id; app.stage.draw(); }, onPointerleave: () => { app.stage.hover = null; app.stage.draw(); },
    onContextmenu: (event) => {
      event.preventDefault();
      if (!selected) editor.select([item.id]);
      const at = {x: event.clientX, y: event.clientY};
      openMenu(at, itemMenu(editor.selected, at), name);
    },
  },
  renaming === item.id ? h('div', {class: 'layer-main'}, h('span', {class: 'layer-picture', style: {'background-color': editor.project.fabric_color}, mount: thumbnail(item)}), h('input', {
    type: 'text', class: 'layer-rename', value: name, 'aria-label': 'Name', ref: (input) => input?.select(),
    onPointerdown: (event) => event.stopPropagation(),
    onKeydown: (event) => {
      event.stopPropagation();
      if (event.key === 'Enter') event.target.blur();
      if (event.key === 'Escape') {
        event.target.value = name;
        event.target.blur();
      }
    },
    onBlur: (event) => {
      renaming = null;
      if (event.target.value.trim() && event.target.value !== name) editor.rename(item, event.target.value);
      app.update();
    },
  })) : h('button', {
    type: 'button', class: 'layer-main', 'aria-pressed': String(selected), 'data-layer': item.id, 'aria-label': `${name}, ${kind}${item.hidden ? ', hidden' : ''}`,
    onClick: (event) => {
      if (drag?.moved) return;
      if (event.shiftKey || event.metaKey || event.ctrlKey) editor.toggle(item.id);
      else editor.select([item.id]);
      app.stage.draw();
    },
    onDblclick: () => { renaming = item.id; app.update(); },
  }, h('span', {class: 'layer-picture', style: {'background-color': editor.project.fabric_color}, mount: thumbnail(item)}), h('span', {class: 'layer-text'}, h('b', null, name), h('span', null, problem ? 'Has a problem' : item.hidden ? 'Not stitched' : kind))),
  IconButton({label: item.hidden ? `Show ${name}` : `Hide ${name}`, icon: item.hidden ? 'eyeOff' : 'eye', size: 18, class: classes('layer-eye', item.hidden && 'off'),
    onPointerdown: (event) => event.stopPropagation(), onClick: () => editor.hide([item], !item.hidden)}));
}

function startDrag(event, item, index) {
  if (event.button || renaming) return;
  drag = {id: item.id, from: index, to: index, start: event.clientY, dy: 0, moved: false, pointer: event.pointerId};
}

function moveDrag(event, count) {
  if (!drag || drag.pointer !== event.pointerId) return;
  drag.dy = event.clientY - drag.start;
  if (!drag.moved) {
    if (Math.abs(drag.dy) < 5 || count < 2) return;
    drag.moved = true;
    event.currentTarget.setPointerCapture(event.pointerId);
  }
  drag.dy = clamp(drag.dy, -drag.from * ROW - 8, (count - 1 - drag.from) * ROW + 8);
  drag.to = clamp(drag.from + Math.round(drag.dy / ROW), 0, count - 1);
  app.update();
}

function endDrag() {
  if (!drag) return;
  const {id, from, to, moved} = drag;
  if (!moved) {
    drag = null;
    return;
  }
  // the click which follows is not meant
  setTimeout(() => { drag = null; app.update(); }, 0);
  if (from !== to) app.editor.move(id, app.editor.project.items.length - 1 - to);
}

function listKeys(event) {
  const buttons = [...event.currentTarget.querySelectorAll('.layer-main')];
  const index = buttons.indexOf(document.activeElement);
  const step = {ArrowDown: 1, ArrowUp: -1}[event.key];
  if (!step || index < 0) return;
  event.preventDefault();
  event.stopPropagation();
  if (event.altKey) {
    const {id} = app.editor.project.items[buttons.length - 1 - index];
    app.editor.move(id, buttons.length - 1 - index - step);
  } else buttons[index + step]?.focus();
}

// ------------------------------------------------------------------------------------------------------------- menus

export function renameItem(item) {
  renaming = item.id;
  app.update();
}

export function editItem(item) {
  if (item.type === 'text') openLettering({item});
  else if (item.type === 'picture') adjustPicture(item);
  else app.stage.focusOn(app.editor.scene.box(item));
}

// at: where the menu is
export function itemMenu(items, at = null) {
  const {editor, stage} = app;
  if (!items.length) {
    return [
      {label: 'Add photo or design…', action: () => chooseFiles()},
      {label: 'Add name or monogram…', action: () => openLettering()},
      '-',
      ...(clipboard.length ? [{label: 'Paste', shortcut: `${keys.command}V`, action: () => pasteItems()}] : []),
      {label: 'Select all', shortcut: `${keys.command}A`, disabled: !editor.project.items.length, action: () => selectAll()},
      {label: 'Fit the hoop on the screen', shortcut: `${keys.command}0`, action: () => stage.fit()},
    ];
  }
  const [item] = items;
  const single = items.length === 1;
  const count = editor.project.items.length;
  const isAt = (start) => editor.project.items.slice(start, start + items.length).every((entry) => items.includes(entry));
  return [
    ...(single && item.type === 'text' ? [{label: 'Edit text…', action: () => openLettering({item})}, '-'] : []),
    ...(single && item.type === 'picture' ? [{label: 'Adjust picture…', action: () => adjustPicture(item)}, '-'] : []),
    {label: 'Copy', shortcut: `${keys.command}C`, action: () => copyItems(items)},
    ...(clipboard.length ? [{label: 'Paste', shortcut: `${keys.command}V`, action: () => pasteItems()}] : []),
    {label: 'Duplicate', shortcut: `${keys.command}D`, action: () => duplicate(items)},
    {label: 'Make several…', disabled: items.every((entry) => entry.hidden), action: () => openCopies(items, at)},
    ...(single ? [{label: 'Rename', action: () => renameItem(item)}] : []),
    {label: items.every((entry) => entry.hidden) ? 'Show' : 'Hide', action: () => editor.hide(items, !items.every((entry) => entry.hidden))},
    '-',
    {label: 'Center in the hoop', action: () => editor.center(items)},
    {label: 'Make it fit the hoop', disabled: items.some((entry) => entry.type === 'design'), action: () => editor.fitHoop(items)},
    {label: 'Turn right', action: () => editor.turn(items, 90)},
    {label: 'Turn left', action: () => editor.turn(items, -90)},
    {label: 'Flip', action: () => editor.flip(items)},
    ...(count > items.length ? ['-', {label: 'Put on top', shortcut: `${keys.shift}${keys.command}]`, disabled: isAt(count - items.length), action: () => editor.restack(items, Infinity)},
      {label: 'Put below everything', shortcut: `${keys.shift}${keys.command}[`, disabled: isAt(0), action: () => editor.restack(items, -Infinity)}] : []),
    '-',
    {label: 'Delete', shortcut: '⌫', danger: true, action: () => editor.remove(items)},
  ];
}

let clipboard = [];

export function copyItems(items = app.editor.selected) {
  if (items.length) clipboard = items;
}

export function pasteItems() {
  if (!clipboard.length) return;
  clipboard = duplicate(clipboard, 'Paste');
}

export function selectAll() {
  app.editor.select(app.editor.project.items.filter((item) => !item.hidden).map((item) => item.id));
  app.stage.draw();
}

export function resizeHint({larger, anyway}) {
  toast(larger ? 'Designs you bought look best at up to 110%. Beyond that, gaps can show between the stitches.' :
    'Designs you bought look best down to 90%. Below that, the stitches get crowded.', {id: 'resize', seconds: 9, action: {label: larger ? 'Make it bigger anyway' : 'Make it smaller anyway', run: anyway}});
}

