// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// What floats above the hoop: tools, zoom, the note about work in progress and the player

import {classes, h} from './dom.js';
import {icon} from './icons.js';
import {itemName} from './session.js';
import {app} from './state.js';
import {SPEEDS} from './player.js';
import {Button, IconButton, openMenu, SewingLine, Swatch} from './ui.js';
import {isMac, plural} from './util.js';

const command = isMac ? '⌘' : 'Ctrl+';

export function StageBox() {
  const {stage} = app;
  const session = app.setup?.session || app.editor;
  const {items, hoop} = session.project;
  stage.root.setAttribute('aria-label', `${hoop.name} hoop with ${plural(items.length, 'item')}. Use the list of items to select them, arrow keys to move them.`);
  return h('div', {class: 'stage-box', key: 'stage', mount: stage.root});
}

export function ZoomControls() {
  const {stage} = app;
  const presets = (event) => openMenu(event.currentTarget, [
    {label: 'Fit the hoop', shortcut: `${command}0`, checked: stage.fitted, action: () => stage.fit()},
    '-',
    ...[0.5, 1, 2, 4, 8].map((zoom) => ({label: zoom === 1 ? '100% (real size)' : `${zoom * 100}%`, shortcut: zoom === 1 ? `${command}1` : '',
      checked: !stage.fitted && Math.abs(stage.percent - zoom) < 0.01, action: () => stage.zoomTo(zoom)})),
  ], 'Zoom');
  return h('div', {class: 'float zoom', role: 'group', 'aria-label': 'Zoom'},
    IconButton({label: 'Zoom out', icon: 'minus', size: 18, shortcut: `${command}-`, onClick: () => stage.zoomStep(-1)}),
    h('button', {type: 'button', class: 'zoom-value', title: 'Zoom', 'aria-label': `Zoom ${Math.round(stage.percent * 100)}%`, onClick: presets}, `${Math.round(stage.percent * 100)}%`),
    IconButton({label: 'Zoom in', icon: 'plus', size: 18, shortcut: `${command}+`, onClick: () => stage.zoomStep(1)}),
    h('button', {type: 'button', class: 'fit', title: `Show the whole hoop (${command}0)`, onClick: () => stage.fit()}, icon('fit', 18), h('span', null, 'Fit')));
}

export function Tools() {
  const {stage} = app;
  return h('div', {class: 'float tools', role: 'toolbar', 'aria-label': 'Tools'}, [
    ['select', 'cursor', 'Select and move', 'V'], ['hand', 'hand', 'Move around', 'H'], ['text', 'type', 'Add a name', 'T'],
  ].map(([id, name, label, shortcut]) => IconButton({label, icon: name, shortcut, active: stage.tool === id, key: id, onClick: () => stage.setTool(id)})));
}

export function BusyNote(session) {
  const {busy, problem} = session;
  if (problem) {
    return h('div', {class: 'note problem', role: 'alert', key: 'note'}, icon('warning', 18), h('span', null, problem),
      Button({label: 'Try again', small: true, onClick: () => session.stitch(true)}));
  }
  if (!busy) return null;
  const seconds = Math.floor((Date.now() - busy.since) / 1000);
  const [picture] = busy.conversions;
  // quick answers don't need a note
  if (!picture && Date.now() - busy.since < 500) return null;
  const usual = Math.round((app.settings.conversion_seconds || 0) * busy.conversions.length);
  return h('div', {class: classes('note', picture && 'long'), role: 'status', key: 'note'},
    h('span', null, busy.progress?.text || (picture ? `Turning “${itemName(picture)}” into stitches` : 'Updating the stitches')), SewingLine(busy.progress?.fraction ?? null),
    picture && h('small', null, `${seconds} s${usual > 1 && usual >= seconds ? `, usually about ${usual} s` : ''}`));
}

export function PlayerBar() {
  const {player} = app;
  const {session, total, position, block} = player;
  const {blocks} = session.preview;
  const {blockStarts} = session.scene;
  const now = blocks[block];
  const share = (value) => `${value / Math.max(1, total) * 100}%`;
  return h('div', {class: 'float player', role: 'group', 'aria-label': 'Watch it stitch'},
    h('div', {class: 'player-head'}, Swatch({color: now.color, size: 18}), h('b', null, position >= total ? 'Finished' : now.machine_name),
      h('span', null, position >= total ? plural(blocks.length, 'thread') : `Thread ${block + 1} of ${blocks.length}`), h('span', {class: 'spacer'}),
      h('span', {class: 'player-count'}, `Stitch ${Math.round(position).toLocaleString('en-US')} of ${total.toLocaleString('en-US')}`),
      IconButton({label: 'Stop watching', icon: 'close', size: 16, onClick: () => player.close()})),
    h('div', {class: 'player-track'},
      h('div', {class: 'player-colors', 'aria-hidden': 'true'}, blocks.map((entry, index) => h('i', {
        key: index, style: {'--thread': entry.color, left: share(blockStarts[index]), width: share(blockStarts[index + 1] - blockStarts[index])},
      })), h('b', {style: {left: share(position)}})),
      h('input', {
        type: 'range', min: 0, max: total, step: 1, value: Math.round(position), 'aria-label': 'Position', 'aria-valuetext': `Stitch ${Math.round(position)}, ${now.machine_name}`,
        onInput: (event) => { player.pause(); player.seek(Number(event.target.value)); },
      })),
    h('div', {class: 'player-buttons'},
      IconButton({label: 'Previous thread', icon: 'previous', onClick: () => player.jump(-1)}),
      IconButton({label: player.playing ? 'Pause' : 'Play', icon: player.playing ? 'pause' : 'play', size: 24, class: 'play', shortcut: 'Space', onClick: () => (player.playing ? player.pause() : player.play())}),
      IconButton({label: 'Next thread', icon: 'next', onClick: () => player.jump(1)}),
      h('button', {type: 'button', class: 'player-speed', onClick: (event) => openMenu(event.currentTarget, SPEEDS.map(([speed, label]) => ({
        label, checked: player.speed === speed, action: () => { player.speed = speed; app.update(); },
      })), 'Speed')}, SPEEDS.find(([speed]) => speed === player.speed)[1], icon('chevronDown', 14))));
}

