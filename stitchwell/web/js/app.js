// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import {api} from './api.js';
import {h, render} from './dom.js';
import {dropped} from './drop.js';
import {duplicate, goHome, loadProjects, openFiles, openFromFinder, openProject, showHoop} from './flow.js';
import {copyItems, editItem, HoopScreen, itemMenu, pasteItems, resizeHint, selectAll} from './hoop.js';
import {loadFonts, onLetteringDone, openLettering} from './lettering.js';
import {Player} from './player.js';
import {openSend, printSheet} from './send.js';
import {Session} from './session.js';
import {SetupScreen} from './setup.js';
import {refreshCanvases} from './snapshot.js';
import {Stage} from './stage.js';
import {chooseFiles, StartScreen} from './start.js';
import {app, setSetting, unit} from './state.js';
import {Button, cancelPopover, closeDialog, closePopover, DialogHost, isSecondClick, openDialog, openMenu, PAIR, placePopover, PopoverHost, SewingLine, toast, ToastHost} from './ui.js';
import {isMac, MM_PER_INCH} from './util.js';

const root = document.getElementById('app');

// ---------------------------------------------------------------------------------------------------------- the page

function Page() {
  const screens = {loading: Loading, broken: Broken, start: StartScreen, setup: SetupScreen, hoop: HoopScreen};
  return [
    h('div', {class: `screen ${app.screen}`, key: 'screen', inert: Boolean(app.dialog)}, screens[app.screen]()),
    app.dropping && app.screen !== 'start' && !app.setup && !app.dialog?.stays && h('div', {class: 'drop-veil', key: 'veil'}, h('div', null, h('b', null, 'Let go to add it to the hoop'))),
    app.opening?.files && app.screen !== 'start' && h('div', {class: 'opening note', key: 'opening', role: 'status'},
      h('span', null, app.opening.files.length === 1 ? `Opening “${app.opening.files[0]}”` : `Opening ${app.opening.files.length} files`), SewingLine()),
    DialogHost(),
    PopoverHost(),
    ToastHost(),
    h('div', {class: 'visually-hidden', key: 'spoken', role: 'status', 'aria-live': 'polite'}, app.spoken),
  ];
}

const Loading = () => h('div', {class: 'message', key: 'loading'}, SewingLine());
const Broken = () => h('div', {class: 'message', key: 'broken'}, h('h1', null, 'Stitchwell can’t start'), h('p', null, app.problem), Button({label: 'Try again', kind: 'primary', onClick: () => location.reload()}));

let waiting = 0;
function draw() {
  waiting = 0;
  render(Page(), root);
  placePopover();
  refreshCanvases();
}

app.update = () => {
  waiting ||= requestAnimationFrame(draw);
};

// Notes about work in progress count the seconds
setInterval(() => {
  const session = app.setup?.session || app.editor;
  if (session?.busy) app.update();
}, 500);

// ----------------------------------------------------------------------------------------------------------- commands

// Also used by the menu of the Mac app, see app.py
const COMMANDS = {
  new: () => goHome(),
  open: () => chooseFiles(),
  send: () => openSend(),
  print: () => printSheet(),
  undo: () => app.editor.undo(),
  redo: () => app.editor.redo(),
  duplicate: () => duplicate(),
  delete: () => app.editor.remove(),
  'select-all': () => selectAll(),
  'zoom-in': () => app.stage.zoomStep(1),
  'zoom-out': () => app.stage.zoomStep(-1),
  'zoom-fit': () => app.stage.fit(),
  'zoom-real': () => app.stage.zoomTo(1),
  forward: () => app.editor.restack(app.editor.selected, 1),
  backward: () => app.editor.restack(app.editor.selected, -1),
  'to-top': () => app.editor.restack(app.editor.selected, Infinity),
  'to-bottom': () => app.editor.restack(app.editor.selected, -Infinity),
  save: () => saveNow(),
  shortcuts: () => shortcuts(),
  copy: () => copyItems(),
  cut: () => {
    copyItems();
    app.editor.remove();
  },
  paste: () => pasteItems(),
};
const ANYWHERE = new Set(['new', 'open']);
const ALSO_IN_SETUP = new Set(['zoom-in', 'zoom-out', 'zoom-fit', 'zoom-real', 'save']);

function run(name) {
  if (!COMMANDS[name] || app.dialog || app.opening) return false;
  if (app.screen === 'setup' ? !ALSO_IN_SETUP.has(name) : app.screen !== 'hoop' && !ANYWHERE.has(name)) return false;
  if (app.player.active && !ALSO_IN_SETUP.has(name)) app.player.close();
  if (app.stage.action && app.screen === 'hoop') return true;
  COMMANDS[name]();
  app.stage.draw();
  app.update();
  return true;
}

// Nobody has to save, but many people are used to it and want to be sure
async function saveNow() {
  const {editor} = app;
  if (await editor.flush()) toast('Saved. Stitchwell saves by itself.', {id: 'save', seconds: 4});
  else toast(`Not saved yet. ${editor.saveProblem}`, {id: 'save', kind: 'problem'});
}

window.addEventListener('stitchwell-command', (event) => {
  // the menu may be chosen with a dialog open, there is nothing else which should happen then
  if (run(event.detail) || app.dialog) event.preventDefault();
});
window.addEventListener('stitchwell-files', (event) => {
  event.preventDefault();
  openFromFinder(event.detail.files, event.detail.isStart);
});

// ----------------------------------------------------------------------------------------------------------- keyboard

const isText = (element) => element?.matches?.('textarea, input:not([type="range"], [type="color"], [type="checkbox"], [type="file"])');

function shortcuts() {
  const command = isMac ? '⌘' : 'Ctrl';
  const groups = [
    ['Tools', [['Select and move', 'V'], ['Move around', 'H'], ['Move around for a moment', 'Space'], ['Add a name', 'T'], ['Show this list', '?']]],
    ['Items', [[unit() === 'mm' ? 'Move by 1 mm, 10 mm' : 'Move by 0.05 in, 0.5 in', '← ↑ ↓ →, with Shift'], ['Duplicate', `${command} D`], ['Duplicate while dragging', isMac ? 'Option' : 'Alt'], ['Delete', 'Delete'], ['Copy, paste', `${command} C, ${command} V`], ['Up, down in the list', `${command} ], ${command} [`], ['Select everything', `${command} A`], ['Undo, redo', `${command} Z, Shift ${command} Z`]]],
    ['View', [['Pan in every direction', 'Two fingers'], ['Zoom at the pointer', `Pinch, or ${command} and scroll`], ['Whole hoop', `${command} 0`], ['100%', `${command} 1`], ['Zoom in, out', `${command} +, ${command} −`]]],
  ];
  openDialog({label: 'Keyboard and trackpad', class: 'shortcuts', content: () => [
    h('h2', null, 'Keyboard and trackpad'),
    h('div', {class: 'shortcut-groups'}, groups.map(([title, entries]) => h('section', null, h('h3', null, title), h('dl', null, entries.map(([name, keys]) => h('div', null, h('dt', null, name), h('dd', null, keys))))))),
    h('div', {class: 'dialog-buttons'}, h('span', {class: 'spacer'}), Button({label: 'Close', kind: 'primary', 'data-first': true, onClick: closeDialog})),
  ]});
}

// The hoop only gets a ring for people who move through the page with the keyboard
window.addEventListener('keydown', (event) => event.key === 'Tab' && document.documentElement.classList.add('by-keys'), {capture: true});
window.addEventListener('pointerdown', () => document.documentElement.classList.remove('by-keys'), {capture: true});

window.addEventListener('keydown', (event) => {
  const {key} = event;
  const command = isMac ? event.metaKey : event.ctrlKey || event.metaKey;
  if (key === 'Escape') {
    if (app.stage.cancel()) event.preventDefault();
    else if (app.popover) cancelPopover();
    else if (app.dialog) closeDialog();
    else if (app.player.active) app.player.close();
    else if (app.stage.tool !== 'select') app.stage.setTool('select');
    else if (app.editor && app.screen === 'hoop' && app.editor.selection.size) app.editor.select([]);
    else return;
    app.stage.draw();
    event.preventDefault();
    return;
  }
  if (app.popover || app.dialog) return;
  const text = isText(event.target);
  if (command) {
    const lower = key.toLowerCase();
    // with Shift the key has another sign
    const [up, down] = event.shiftKey ? ['to-top', 'to-bottom'] : ['forward', 'backward'];
    const name = {']': up, '}': up, '[': down, '{': down, s: 'save', z: event.shiftKey ? 'redo' : 'undo', y: 'redo', d: 'duplicate', a: 'select-all', 0: 'zoom-fit', 1: 'zoom-real', '+': 'zoom-in', '=': 'zoom-in', '-': 'zoom-out', o: 'open', p: 'print', e: 'send', n: 'new'}[lower];
    // while something is typed these keys are about the text
    if (!name || (text && ['z', 'y', 'a', 'd', ']', '[', '}', '{'].includes(lower) && (lower !== 'z' || event.target.dataset.typing))) return;
    if (text && lower === 'z') event.target.blur();
    if (run(name)) event.preventDefault();
    else if (['+', '=', '-', '0', 'p', 'd', 's', '[', ']'].includes(lower)) event.preventDefault();
    return;
  }
  if (text || event.metaKey || event.ctrlKey) return;
  if (key === ' ') {
    const onControl = event.target.closest?.('button, input, a') && event.target !== document.body;
    // Buttons need the key, too: after a dialog one of them has the focus.  Dragging takes it away, then it isn't pressed.
    if (onControl) {
      if (!app.player.active) app.stage.setSpace(true);
      return;
    }
    event.preventDefault();
    if (app.player.active) {
      if (!event.repeat) app.player.playing ? app.player.pause() : app.player.play();
    } else app.stage.setSpace(true);
    return;
  }
  if (app.screen !== 'hoop') return;
  if (key === '?') {
    event.preventDefault();
    shortcuts();
    return;
  }
  const {editor, stage, player} = app;
  const arrow = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[key];
  if (player.active) {
    if (arrow && !isRange(event.target)) {
      player.pause();
      player.seek(Math.round(player.position) + (arrow[0] || arrow[1]) * (event.shiftKey ? 50 : 1));
      event.preventDefault();
    }
    return;
  }
  if (arrow) {
    if (isRange(event.target) || event.target.closest?.('[role="radiogroup"]')) return;
    const step = event.shiftKey ? 10 : 1;
    const length = unit() === 'mm' ? step : 0.05 * MM_PER_INCH * step;
    if (editor.selection.size) editor.nudge(arrow[0] * length, arrow[1] * length);
    else stage.pan(arrow[0] * step * 24, arrow[1] * step * 24);
    event.preventDefault();
  } else if (key === 'Delete' || key === 'Backspace') {
    editor.remove();
    event.preventDefault();
  } else if (key === 'Enter' && event.target === stage.root && editor.selection.size === 1) {
    editItem(editor.selected[0]);
    event.preventDefault();
  } else if (!event.altKey && {v: 1, h: 1, t: 1}[key.toLowerCase()]) {
    stage.setTool({v: 'select', h: 'hand', t: 'text'}[key.toLowerCase()]);
  }
});

const isRange = (element) => element?.matches?.('input[type="range"], select');

window.addEventListener('keyup', (event) => {
  if (event.key === ' ') app.stage?.setSpace(false);
});
window.addEventListener('blur', () => app.stage?.setSpace(false));

// The page itself never zooms
for (const name of ['gesturestart', 'gesturechange', 'gestureend']) document.addEventListener(name, (event) => event.preventDefault(), {passive: false});
document.addEventListener('wheel', (event) => (event.ctrlKey || event.metaKey) && event.preventDefault(), {passive: false});
document.addEventListener('contextmenu', (event) => !isText(event.target) && event.preventDefault());

document.addEventListener('pointerdown', (event) => {
  if (app.popover && !event.target.closest('.popover')) {
    // a second click on the button which has opened it closes it
    const {anchor, opened} = app.popover;
    if (anchor instanceof Element && anchor.contains(event.target)) {
      const stop = (click) => click.stopPropagation();
      anchor.addEventListener('click', stop, {capture: true, once: true});
      setTimeout(() => anchor.removeEventListener('click', stop, {capture: true}), 600);
      // but not if both are one double click
      if (performance.now() - opened < PAIR) return;
    }
    closePopover(false);
  }
}, {capture: true});

document.addEventListener('click', (event) => {
  if (!isSecondClick(event)) return;
  event.stopPropagation();
  event.preventDefault();
}, {capture: true});

// ---------------------------------------------------------------------------------------------- dropping and pasting

let depth = 0;
const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes('Files');

window.addEventListener('dragenter', (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  depth++;
  if (!app.dropping) {
    app.dropping = true;
    app.update();
  }
});
window.addEventListener('dragover', (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
});
window.addEventListener('dragleave', (event) => {
  if (!hasFiles(event)) return;
  depth = Math.max(0, depth - 1);
  if (!depth) {
    app.dropping = false;
    app.update();
  }
});
window.addEventListener('drop', (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  depth = 0;
  app.dropping = false;
  app.update();
  let place = null;
  if (app.screen === 'hoop' && app.editor.project.items.length && app.stage.root.contains(document.elementFromPoint(event.clientX, event.clientY))) {
    place = app.stage.toWorld(...app.stage.place(event)).map(Math.round);
  }
  dropped(event.dataTransfer).then((files) => openFiles(files, place)).catch((error) => toast(error.message, {kind: 'problem', seconds: 10}));
});
window.addEventListener('paste', (event) => {
  if (isText(document.activeElement) || app.dialog) return;
  const files = [...(event.clipboardData?.files || [])];
  if (files.length) openFiles(files);
  else if (app.screen === 'hoop') run('paste');
  event.preventDefault();
});
window.addEventListener('copy', (event) => {
  if (isText(document.activeElement) || app.screen !== 'hoop' || app.dialog || String(getSelection())) return;
  run('copy');
  // what was copied before in another program must not be pasted instead
  event.clipboardData?.setData('text/plain', '');
  event.preventDefault();
});

// ------------------------------------------------------------------------------------------------------------- start

const leave = () => {
  app.editor?.leave();
  if (app.info) api.saveSettings(app.settings).catch(() => {});
};
window.addEventListener('pagehide', leave);
document.addEventListener('visibilitychange', () => document.visibilityState === 'hidden' && app.editor?.leave());

async function begin() {
  app.update();
  app.stage = new Stage();
  app.player = new Player(app.stage, app.update);
  Object.assign(app.stage.on, {
    change: app.update,
    zoom: app.update,
    edit: editItem,
    hint: resizeHint,
    text: (at) => openLettering({at}),
    menu: (item, event) => {
      const at = {x: event.clientX, y: event.clientY};
      openMenu(at, itemMenu(item ? app.editor.selected : [], at), 'Item');
    },
  });
  // how long pictures take on this computer
  Session.onconversion = (seconds) => {
    const before = app.settings.conversion_seconds;
    setSetting('conversion_seconds', Math.round((before ? before * 0.6 + seconds * 0.4 : seconds) * 10) / 10);
  };
  onLetteringDone(showHoop);
  try {
    app.info = await api.app();
  } catch (error) {
    app.problem = error.message;
    app.screen = 'broken';
    app.update();
    return;
  }
  app.settings = app.info.settings || {};
  app.stage.unit = unit();
  if (app.settings.last_project) await openProject(app.settings.last_project);
  if (app.screen === 'loading') {
    app.screen = 'start';
    loadProjects();
  }
  loadFonts();
  app.update();
}

begin();
window.stitchwell = {app, run};
