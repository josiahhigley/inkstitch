// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Controls, menus, popovers, dialogs and short messages

import {classes, h} from './dom.js';
import {icon} from './icons.js';
import {app} from './state.js';
import {clamp} from './util.js';

// People who are used to double clicks press everything twice.  The second click of a pair must not hit what the first one has brought.
export const PAIR = 450;
const NEAR = 8;
let lastClick = null;

export function isSecondClick(event) {
  // clicks made with the keyboard have no place
  if (!event.detail) return false;
  // a click on a label is followed by one on its field
  const target = event.target.closest?.('label') || event.target.closest?.('button, a, input') || event.target;
  const now = {time: performance.now(), x: event.clientX, y: event.clientY, target, words: target.textContent};
  const last = lastClick;
  const isPair = last && now.time - last.time < PAIR && Math.hypot(now.x - last.x, now.y - last.y) < NEAR;
  if (isPair && (last.target !== target || last.words !== now.words)) return true;
  lastClick = now;
  return false;
}

const FOCUSABLE = 'button:not([disabled]), input:not([disabled]), textarea, select, a[href], [tabindex="0"]';

// ------------------------------------------------------------------------------------------------------- controls

export function Button({label, icon: name, onClick, kind = '', small = false, disabled = false, shortcut = '', title, children = [], ...rest}) {
  return h('button', {
    type: 'button', class: classes('button', kind, small && 'small', !label && !children.length && 'only-icon'), onClick, disabled,
    title: title || (shortcut ? `${label || rest['aria-label']} (${shortcut})` : undefined), ...rest,
  }, name && icon(name, small ? 16 : 18), label && h('span', null, label), children);
}

export function IconButton({label, icon: name, size = 20, active, shortcut, ...rest}) {
  return h('button', {
    type: 'button', 'aria-label': label, title: shortcut ? `${label} (${shortcut})` : label, 'aria-pressed': active === undefined ? undefined : String(active),
    ...rest, class: classes('icon-button', active && 'active', rest.class),
  }, icon(name, size));
}

export function Switch({label, detail, checked, onChange, disabled, children = []}) {
  return h('button', {
    type: 'button', role: 'switch', 'aria-checked': String(Boolean(checked)), class: 'switch-row', disabled, onClick: () => onChange(!checked),
  }, h('span', {class: 'switch-text'}, h('span', null, label), detail && h('small', null, detail), children), h('span', {class: 'switch'}, h('i')));
}

export function Segmented({label, value, options, onChange, compact = false}) {
  const choose = (event) => {
    const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
    if (!step) return;
    event.preventDefault();
    event.stopPropagation();
    const index = options.findIndex(([id]) => id === value);
    const next = (index + step + options.length) % options.length;
    onChange(options[next][0]);
    event.currentTarget.children[next].focus();
  };
  return h('div', {class: classes('segmented', compact && 'compact'), role: 'radiogroup', 'aria-label': label, onKeydown: choose},
    options.map(([id, text, name]) => h('button', {
      type: 'button', key: id, role: 'radio', 'aria-checked': String(id === value), tabindex: id === value ? 0 : -1, 'aria-label': text, title: name ? text : undefined,
      onClick: () => onChange(id),
    }, name ? icon(name, 18) : text)));
}

export function Slider({label, value, min, max, step = 1, text, onInput, onChange, ends}) {
  const share = clamp((value - min) / (max - min), 0, 1);
  return h('div', {class: 'slider'},
    h('div', {class: 'slider-head'}, h('span', null, label), text && h('output', null, text)),
    h('input', {
      type: 'range', min, max, step, value, 'aria-label': label, 'aria-valuetext': text, style: {'--share': share},
      onInput: (event) => onInput?.(Number(event.target.value)), onChange: (event) => onChange?.(Number(event.target.value)),
    }),
    ends && h('div', {class: 'slider-ends', 'aria-hidden': 'true'}, h('span', null, ends[0]), h('span', null, ends[1])));
}

// A text field which takes the value with Return or when it is left
export function Field({label, value, suffix, onCommit, onStep, disabled, ...rest}) {
  const commit = (input) => {
    if (!input.dataset.typing) return;
    delete input.dataset.typing;
    onCommit(input.value);
    input.value = value;
    app.update();
  };
  return h('label', {class: 'field'},
    label && h('span', null, label),
    h('span', {class: 'field-box'}, h('input', {
      type: 'text', value, disabled, autocomplete: 'off', spellcheck: 'false', ...rest,
      onInput: (event) => { event.target.dataset.typing = '1'; },
      onFocus: (event) => event.target.select(),
      onBlur: (event) => commit(event.target),
      onKeydown: (event) => {
        if (event.key === 'Enter') {
          commit(event.target);
          event.target.select();
        } else if (event.key === 'Escape' && event.target.dataset.typing) {
          event.stopPropagation();
          delete event.target.dataset.typing;
          event.target.value = value;
        } else if (onStep && (event.key === 'ArrowUp' || event.key === 'ArrowDown')) {
          event.preventDefault();
          delete event.target.dataset.typing;
          onStep((event.key === 'ArrowUp' ? 1 : -1) * (event.shiftKey ? 10 : 1));
        }
      },
    }), suffix && h('em', null, suffix)));
}

export function Swatch({color, size = 22, class: name = ''}) {
  return h('span', {class: classes('swatch', name), style: {'--thread': color, '--size': `${size}px`}, 'aria-hidden': 'true'});
}

// A progress line which is sewn from left to right.  done: 0...1 if it is known
export function SewingLine(done = null) {
  return h('svg', {class: classes('sewing-line', done !== null && 'measured'), viewBox: '0 0 120 8', 'aria-hidden': 'true', preserveAspectRatio: 'none'},
    h('line', {class: 'guide', x1: 2, x2: 118, y1: 4, y2: 4}), h('line', {class: 'thread', x1: 2, x2: done === null ? 118 : 2.1 + 116 * clamp(done, 0, 1), y1: 4, y2: 4}));
}

// ------------------------------------------------------------------------------------------------ popovers and menus

let opener = null;

// anchor: an element or {x, y}, around: an element with the anchor in it, then the popover is beside that, onClose: keeps what was typed
export function openPopover(popover) {
  if (!app.popover) opener = document.activeElement;
  // something may have been typed into the one before
  app.popover?.onClose?.();
  app.popover = {side: 'bottom', opened: performance.now(), ...popover};
  app.update();
}

export function closePopover(focusBack = true) {
  if (!app.popover) return;
  const {onClose} = app.popover;
  app.popover = null;
  if (focusBack && opener?.isConnected) opener.focus({preventScroll: true});
  opener = null;
  onClose?.();
  app.update();
}

// Esc leaves everything as it was, wherever the focus is
export function cancelPopover() {
  if (app.popover) app.popover.onClose = null;
  closePopover();
}

export function placePopover() {
  const element = document.querySelector('.popover');
  if (!element || !app.popover) return;
  const {anchor, side, around = anchor} = app.popover;
  // new stitches can replace the row to which it belongs, then it stays where it is
  if (anchor instanceof Element && !around.isConnected && element.style.left) return;
  const target = anchor instanceof Element ? around.getBoundingClientRect() : {left: anchor.x, right: anchor.x, top: anchor.y, bottom: anchor.y, width: 0, height: 0};
  const {offsetWidth: width, offsetHeight: height} = element;
  const [gap, edge] = [anchor instanceof Element ? 8 : 2, 10];
  let [left, top] = [target.left + target.width / 2 - width / 2, target.bottom + gap];
  if (side === 'menu') left = target.left;
  if (side === 'top') top = target.top - height - gap;
  if (side === 'left') [left, top] = [target.left - width - gap, target.top - 12];
  if (side === 'right') [left, top] = [target.right + gap, target.top - 12];
  if (side === 'left' && left < edge) left = target.right + gap;
  if ((side === 'bottom' || side === 'menu') && top + height > innerHeight - edge) top = Math.max(edge, target.top - height - gap);
  element.style.left = `${clamp(left, edge, Math.max(edge, innerWidth - width - edge))}px`;
  element.style.top = `${clamp(top, edge, Math.max(edge, innerHeight - height - edge))}px`;
}

function focusFirst(element, preferred) {
  const target = element.querySelector(preferred) || element.querySelector(FOCUSABLE) || element;
  target.focus({preventScroll: true});
}

export function PopoverHost() {
  const {popover} = app;
  if (!popover) return null;
  return h('div', {
    key: `popover ${popover.opened}`, class: classes('popover', popover.menu && 'menu', popover.class), role: popover.menu ? 'menu' : 'dialog', 'aria-label': popover.label, tabindex: -1,
    style: popover.width ? {width: `${popover.width}px`} : {},
    ref: (element) => {
      if (!element) return;
      placePopover();
      if (popover.menu) element.focus({preventScroll: true});
      else focusFirst(element, '[data-first]');
    },
    onKeydown: (event) => {
      if (popover.menu) menuKeys(event);
    },
  }, popover.menu ? popover.menu.map(MenuItem) : popover.content());
}

function MenuItem(entry, index) {
  if (entry === '-') return h('hr', {key: index});
  if (entry.heading) return h('div', {class: 'menu-heading', key: index}, entry.heading);
  return h('button', {
    type: 'button', key: index, role: entry.checked === undefined ? 'menuitem' : 'menuitemradio', 'aria-checked': entry.checked === undefined ? undefined : String(entry.checked),
    disabled: entry.disabled, class: classes('menu-item', entry.danger && 'danger'), tabindex: -1,
    onPointermove: (event) => event.currentTarget !== document.activeElement && event.currentTarget.focus({preventScroll: true}),
    onClick: () => {
      closePopover();
      entry.action();
    },
  }, h('span', {class: 'menu-mark'}, entry.checked ? icon('check', 14) : entry.color ? Swatch({color: entry.color, size: 14}) : null),
  h('span', {class: 'menu-label'}, entry.label), entry.shortcut && h('kbd', null, entry.shortcut));
}

function menuKeys(event) {
  const items = [...event.currentTarget.querySelectorAll('.menu-item:not([disabled])')];
  const index = items.indexOf(document.activeElement);
  const go = {ArrowDown: index + 1, ArrowUp: index < 0 ? items.length - 1 : index - 1, Home: 0, End: items.length - 1}[event.key];
  if (go !== undefined) {
    event.preventDefault();
    event.stopPropagation();
    items[(go + items.length) % items.length]?.focus();
  } else if (event.key === 'Tab') {
    event.preventDefault();
    closePopover();
  } else if (event.key.length === 1 && event.key !== ' ' && !event.metaKey && !event.ctrlKey) {
    event.stopPropagation();
    items.find((item) => item.textContent.toLowerCase().startsWith(event.key.toLowerCase()))?.focus();
  }
}

export function openMenu(anchor, menu, label = 'Menu') {
  openPopover({anchor, menu, label, side: 'menu'});
}

// ------------------------------------------------------------------------------------------------------- dialogs

let dialogOpener = null;

// content: a function which describes what is in the dialog
export function openDialog(dialog) {
  closePopover(false);
  if (!app.dialog) dialogOpener = document.activeElement;
  app.dialog = {opened: performance.now(), ...dialog};
  app.update();
}

export function closeDialog() {
  if (!app.dialog) return;
  const {onClose} = app.dialog;
  app.dialog = null;
  onClose?.();
  app.update();
  // after the page was drawn: until then nothing below the dialog can have the focus
  const target = dialogOpener;
  dialogOpener = null;
  requestAnimationFrame(() => target?.focus({preventScroll: true}));
}

export function DialogHost() {
  const {dialog} = app;
  if (!dialog) return null;
  return h('div', {
    key: `dialog ${dialog.opened}`, class: 'scrim',
    onPointerdown: (event) => {
      if (event.target === event.currentTarget && !dialog.stays && performance.now() - dialog.opened > PAIR) closeDialog();
    },
  }, h('div', {
    class: classes('dialog', dialog.class), role: 'dialog', 'aria-modal': 'true', 'aria-label': dialog.label, tabindex: -1,
    ref: (element) => element && focusFirst(element, '[data-first]'),
  }, dialog.content()));
}

// other: a third way out, {label, action}
export function ask({title, text, confirm, cancel = 'Cancel', other = null, danger = false, action, ...dialog}) {
  const close = (then) => () => {
    closeDialog();
    then();
  };
  openDialog({
    ...dialog, label: title, class: 'question', content: () => [
      h('h2', null, title), text && h('p', null, text),
      h('div', {class: 'dialog-buttons'}, other && [Button({label: other.label, onClick: close(other.action)}), h('span', {class: 'spacer'})],
        Button({label: cancel, onClick: closeDialog}), Button({label: confirm, kind: danger ? 'danger' : 'primary', 'data-first': true, onClick: close(action)})),
    ],
  });
}

// Several things at once: [[name, text], ...]
export function openMessages(title, messages) {
  openDialog({label: title, class: 'messages', content: () => [
    h('h2', null, title), h('dl', null, messages.map(([name, text]) => h('div', null, h('dt', null, name), h('dd', null, text)))),
    h('div', {class: 'dialog-buttons'}, h('span', {class: 'spacer'}), Button({label: 'Close', kind: 'primary', 'data-first': true, onClick: closeDialog})),
  ]});
}

// ------------------------------------------------------------------------------------------------- short messages

let toastId = 0;

// stays: it is still true when something else is opened
export function toast(text, {action = null, kind = '', seconds = 6, id = ++toastId, stays = false} = {}) {
  dismiss(id);
  const entry = {id, text, action, kind, stays};
  entry.timer = setTimeout(() => dismiss(id), seconds * 1000);
  app.toasts = [...app.toasts, entry].slice(-3);
  app.update();
}

export function dismiss(id) {
  // a new message with the same id has its own time
  clearTimeout(app.toasts.find((entry) => entry.id === id)?.timer);
  app.toasts = app.toasts.filter((entry) => entry.id !== id);
  app.update();
}

// What was wrong with something which is over now
export function dismissProblems() {
  for (const entry of app.toasts.filter((other) => other.kind === 'problem' && !other.stays)) dismiss(entry.id);
}

export function ToastHost() {
  return h('div', {class: 'toasts', role: 'status', 'aria-live': 'polite', key: 'toasts'}, app.toasts.map((entry) => h('div', {class: classes('toast', entry.kind), key: entry.id},
    entry.kind === 'problem' && icon('error', 18), h('span', null, entry.text),
    entry.action && h('button', {type: 'button', class: 'toast-action', onClick: () => { dismiss(entry.id); entry.action.run(); }}, entry.action.label),
    IconButton({label: 'Close', icon: 'close', size: 14, onClick: () => dismiss(entry.id)}))));
}
