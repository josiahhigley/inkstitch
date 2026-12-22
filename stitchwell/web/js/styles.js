// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Small pictures of a picture in every style.  They are made one after another when the stitches somebody waits for are there, and as
// soon as something else is wanted the server stops working on them.

import {api, isOutdated} from './api.js';
import {fileOf} from './pictures.js';
import {pictureSettings} from './session.js';
import {app} from './state.js';

export const STYLES = ['filled', 'outline', 'sketch'];
const MOST = 40;
// Another style is worth a sentence if it needs less than this share of the time
const MUCH_QUICKER = 0.6;

// They stay the same when the size changes.  '': there is none, because it did not work.
const made = new Map();
const times = new Map();

function remember(map, key, value) {
  map.set(key, value);
  if (map.size > MOST) map.delete(map.keys().next().value);
}

const inStyle = (project, style) => ({...project, items: project.items.map((item) => ({...item, settings: {...pictureSettings(item), style}}))});

function pictureKey({items: [item], fabric, fabric_color: color}, style) {
  const {angles, ...settings} = pictureSettings(item);
  return JSON.stringify([item.file, {...settings, style}, item.colors, fabric, color]);
}

const timeKey = ({items, fabric}, style) => JSON.stringify([pictureKey({items, fabric}, style), items[0].width]);

export class StylePictures {
  constructor(session) {
    this.session = session;
    this.request = null;
    // the last picture of every style, it is shown until there is a new one
    this.shown = {};
  }

  // Has to be called after every change
  follow() {
    for (const style of STYLES) {
      const url = made.get(pictureKey(this.session.project, style));
      if (url) this.shown[style] = url;
    }
    if (!this.session.current || this.session.closed) this.stop();
    else if (!this.request) this.next();
  }

  stop() {
    this.request?.abort();
    this.request = null;
  }

  isOld(style) {
    return !made.has(pictureKey(this.session.project, style));
  }

  async next() {
    const {project} = this.session;
    const style = STYLES.find((name) => this.isOld(name));
    const {quickerStyle: quicker} = this;
    if (!style && (!quicker || times.has(timeKey(project, quicker)))) return;
    const request = (this.request = new AbortController());
    try {
      if (style) {
        const picture = await api.stylePicture({...inStyle(project, style), id: this.session.project.id}, request.signal);
        remember(made, pictureKey(project, style), URL.createObjectURL(picture));
      } else {
        const {stats, verdict} = await api.stitch({...inStyle(project, quicker), id: `${project.id}-quicker`}, request.signal);
        // nobody should be sent to a style which looks bad
        remember(times, timeKey(project, quicker), verdict?.grade === 'poor' ? Infinity : stats.minutes);
      }
    } catch (error) {
      if (this.request !== request) return;
      this.request = null;
      if (isOutdated(error)) return;
      // the symbol of the style stays
      if (style) remember(made, pictureKey(project, style), '');
      else remember(times, timeKey(project, quicker), Infinity);
    }
    if (this.request === request) this.request = null;
    this.follow();
    app.update();
  }

  // The style to compare with if this one needs too long
  get quickerStyle() {
    const {preview, project} = this.session;
    const [item] = project.items;
    const style = fileOf(item.file)?.kind === 'photo' ? 'sketch' : 'outline';
    return preview?.verdict?.slow && pictureSettings(item).style !== style ? style : null;
  }

  // {style, minutes} if another style is much quicker
  get quicker() {
    const style = this.quickerStyle;
    const minutes = style && times.get(timeKey(this.session.project, style));
    return minutes > 0 && minutes < MUCH_QUICKER * this.session.preview.stats.minutes ? {style, minutes} : null;
  }
}
