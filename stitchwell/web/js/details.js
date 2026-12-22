// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// How long it takes and how much thread it needs, before anything is stitched

import {h} from './dom.js';
import {icon} from './icons.js';
import {app, threadOf, unit} from './state.js';
import {threadSteps} from './threads.js';
import {openPopover, Swatch} from './ui.js';
import {duration, number, plural} from './util.js';

const METERS_PER_YARD = 0.9144;
const FIVE_MINUTES = 300000;

export function threadLength(meters) {
  const length = unit() === 'mm' ? meters : meters / METERS_PER_YARD;
  return `${length < 10 ? Math.max(length, 0.1).toFixed(1) : number(length)} ${unit() === 'mm' ? 'm' : 'yd'}`;
}

export function bobbinText(bobbins) {
  if (bobbins > 0.9) return `${bobbins.toFixed(1)} full ones`;
  return bobbins < 0.1 ? 'less than 10% of a full one' : `about ${Math.round(bobbins * 20) * 5}% of a full one`;
}

export function finishTime(minutes) {
  const end = new Date(Math.ceil((Date.now() + minutes * 60000) / FIVE_MINUTES) * FIVE_MINUTES);
  return end.toLocaleTimeString('en-US', {hour: 'numeric', minute: '2-digit'});
}

export function openDetails(anchor) {
  openPopover({anchor, side: 'left', label: 'Time and thread', width: 316, class: 'details', content: Details});
}

function Details() {
  const {editor} = app;
  const {stats} = editor.preview || {};
  if (!stats?.stitches) return h('p', {class: 'hint'}, 'Nothing to stitch yet');
  const steps = threadSteps(editor);
  const row = (name, value, note) => h('div', {key: name}, h('dt', null, name, note && h('small', null, note)), h('dd', null, value));
  return [
    h('header', null, h('b', null, `About ${duration(stats.minutes)}`), h('span', null, `Done around ${finishTime(stats.minutes)} if you start now`)),
    h('div', {class: 'time-bar', 'aria-hidden': 'true'}, steps.map((step) => h('i', {key: step.index, style: {'--thread': step.color, 'flex-grow': String(Math.max(step.minutes, 0.1))}}))),
    h('dl', null,
      row('Stitching', duration(stats.stitching_minutes), 'The machine shows only this time'),
      stats.changing_minutes > 0 && row('Changing threads', duration(stats.changing_minutes), `${plural(stats.thread_changes, 'change')}, about 1½ minutes each`),
      stats.changing_minutes > 0 && row('Longest time between changes', duration(stats.longest_minutes))),
    h('h3', null, 'Thread'),
    h('ol', null, steps.map((step) => h('li', {key: step.index}, Swatch({color: step.color, size: 18}),
      h('span', null, step.color === step.block.color ? step.name : threadOf(step.color)?.name || step.name), h('span', null, duration(step.minutes)), h('b', null, threadLength(step.length))))),
    h('dl', null,
      row('All threads', threadLength(stats.thread_length)),
      row('Bobbin', threadLength(stats.bobbin_length), bobbinText(stats.bobbins)),
      row('Thread cuts', number(stats.trims))),
    stats.bobbins > 0.9 && h('p', {class: 'details-note'}, icon('tip', 16), 'Have a second full bobbin ready.'),
    h('p', {class: 'hint'}, 'These are estimates. It takes longer if you set the machine to a slower speed.'),
  ];
}
