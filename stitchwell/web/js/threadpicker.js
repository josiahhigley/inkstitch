// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import {classes, h} from './dom.js';
import {icon} from './icons.js';
import {app} from './state.js';
import {closePopover, Swatch} from './ui.js';
import {byHue} from './util.js';

let query = '';
let pointed = null;
let sorted = null;

export function resetPicker() {
  query = '';
  pointed = null;
}

const wordsOf = (text) => text.trim().toLowerCase().split(/\s+/).filter(Boolean);
// “Red” comes before “Amber Red”
const isExactly = (thread, text) => [thread.name.toLowerCase(), thread.number].includes(wordsOf(text).join(' '));
const search = (text) => sorted.filter((thread) => wordsOf(text).every((word) => `${thread.name} ${thread.number}`.toLowerCase().includes(word)))
  .sort((thread, other) => isExactly(other, text) - isExactly(thread, text));

// The colors of the machine as a thread chart.  inUse: threads of this design, which cost no additional thread change.
export function ThreadPicker({title, current, inUse = [], onPick, before = null, after = null}) {
  const {threads} = app.info;
  sorted ??= byHue(threads);
  const words = wordsOf(query);
  const found = search(query);
  const now = threads.find((thread) => thread.color.toLowerCase() === current?.toLowerCase());
  const shown = pointed || now;
  const option = (thread) => h('button', {
    type: 'button', key: thread.number, class: words.length ? 'thread-option' : 'thread-dot', style: {'--thread': thread.color}, 'aria-label': `${thread.name}, number ${thread.number}`,
    'aria-pressed': String(thread === now), tabindex: thread === (now && found.includes(now) ? now : found[0]) ? 0 : -1,
    onPointerenter: () => { pointed = thread; app.update(); }, onFocus: () => { pointed = thread; app.update(); },
    onClick: () => { closePopover(); onPick(thread.color.toLowerCase(), thread); },
  }, words.length > 0 && [h('span', {class: 'thread-dot'}), h('b', null, thread.name), h('span', null, thread.number)]);
  return h('div', {class: 'thread-picker'},
    title && h('h3', null, title),
    before,
    inUse.length > 0 && h('div', {class: 'thread-used'}, h('span', null, 'Already in this design'), h('div', {class: 'thread-row'}, inUse.map((color) => h('button', {
      type: 'button', key: color, class: 'thread-dot', style: {'--thread': color}, 'aria-label': `Use the same thread as ${color}`, title: 'Same thread, one change less',
      onClick: () => { closePopover(); onPick(color, null); },
    })))),
    h('label', {class: 'search'}, icon('search', 16), h('input', {
      type: 'search', placeholder: 'Name or number', 'aria-label': 'Search threads', value: query, 'data-first': true, autocomplete: 'off', spellcheck: 'false',
      onInput: (event) => { query = event.target.value; pointed = null; app.update(); },
      onKeydown: (event) => {
        if (event.key !== 'Enter') return;
        // the button which gets the focus back would take the key as a click
        event.preventDefault();
        // whoever types fast is ahead of the list
        const [thread] = search(event.target.value);
        if (!thread) return;
        closePopover();
        onPick(thread.color.toLowerCase(), thread);
      },
    })),
    h('div', {class: classes('thread-chart', words.length && 'named'), key: words.length ? 'named' : 'chart', role: 'group', 'aria-label': 'Brother threads', onPointerleave: () => { pointed = null; app.update(); }, onKeydown: chartKeys},
      found.map(option), !found.length && h('p', {class: 'nothing'}, 'No thread with this name')),
    !words.length && h('div', {class: 'thread-name'}, shown ? [Swatch({color: shown.color, size: 18}), h('b', null, shown.name), h('span', null, `Brother ${shown.number}`)] :
      h('span', null, 'Point at a thread to see its name')),
    after);
}

function chartKeys(event) {
  const dots = [...event.currentTarget.querySelectorAll('button')];
  const index = dots.indexOf(document.activeElement);
  const columns = dots.filter((dot) => dot.offsetTop === dots[0].offsetTop).length;
  const step = {ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns, ArrowUp: -columns}[event.key];
  if (!step || index < 0) return;
  event.preventDefault();
  dots[Math.max(0, Math.min(dots.length - 1, index + step))].focus();
}
