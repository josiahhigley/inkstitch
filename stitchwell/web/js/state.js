// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import {api} from './api.js';
import {debounce, inUnits} from './util.js';

// What the page knows.  update() draws the page again with the next frame.
export const app = {
  info: null,
  settings: {},
  // 'loading', 'start', 'setup', 'hoop' or 'broken'
  screen: 'loading',
  problem: '',
  editor: null,
  setup: null,
  stage: null,
  player: null,
  projects: null,
  deleted: [],
  fonts: null,
  opening: null,
  dropping: false,
  popover: null,
  dialog: null,
  toasts: [],
  // read out by VoiceOver
  spoken: '',
  update() {},
};

const saveSettings = debounce(() => api.saveSettings(app.settings).catch(() => {}), 500);

export function setSetting(name, value) {
  if (JSON.stringify(app.settings[name]) === JSON.stringify(value)) return;
  app.settings[name] = value;
  saveSettings();
  app.update();
}

export const unit = () => (app.settings.unit === 'mm' ? 'mm' : 'in');
// A sentence of the server with its lengths in the unit which is chosen
export const said = (text) => inUnits(text, unit());
export const fabricOf = (project) => app.info.fabrics.find((fabric) => fabric.id === project.fabric) || app.info.fabrics[0];
// What has to be below the fabric.  Many stitches need more of it than usual, but the stitches may still be those for another fabric.
export function stabilizerOf({project, preview, scene}) {
  return (preview && scene.project.fabric === project.fabric && preview.stats.stabilizer) || fabricOf(project).stabilizer;
}

// What has to be on top of the fabric, "" if nothing.  Only the stitches tell whether there are small letters.
export function toppingOf({project, preview, scene}) {
  const known = preview && scene.project.fabric === project.fabric ? preview.stats.topping : null;
  return known ?? fabricOf(project).topping;
}

export const threadOf = (color) => app.info.threads.find((thread) => thread.color.toLowerCase() === color.toLowerCase());

export function say(text) {
  app.spoken = text;
  app.update();
}
