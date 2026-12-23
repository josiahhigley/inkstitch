// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Files and folders which are dropped.  Designs are often sold as a zip file, and the Mac makes a folder of it.

import {app} from './state.js';
import {toast} from './ui.js';

// More than this is somebody's collection
const MOST = 20;
const MOST_ENTRIES = 2000;

export const NOT_READABLE = 'It can’t be read. If it is a folder, open it and drop the pictures or designs in it.';

// Browsers give folders as files, too, and only notice it when they are sent
export async function isReadable(file) {
  try {
    await file.slice?.(0, 1).arrayBuffer();
    return true;
  } catch {
    return false;
  }
}

const extensionOf = ({name}) => name.split('.').pop().toLowerCase();
const titleOf = (file) => file.name.slice(0, -extensionOf(file).length - 1).toLowerCase();

// Like zip files, see uploads.py: every design once, and pictures only if there are no designs, because they show how it will look
export function choose(files, folder) {
  const {picture_extensions: pictures, design_extensions: designs} = app.info;
  const visible = files.filter(({name}) => !name.startsWith('.'));
  const order = (file) => (extensionOf(file) === 'pes' ? -1 : designs.indexOf(extensionOf(file)));
  const best = new Map();
  for (const file of visible.filter((entry) => designs.includes(extensionOf(entry)))) {
    const title = titleOf(file);
    if (!best.has(title) || order(file) < order(best.get(title))) best.set(title, file);
  }
  const zips = visible.filter((file) => extensionOf(file) === 'zip');
  const found = best.size || zips.length ? [...best.values(), ...zips] : visible.filter((file) => pictures.includes(extensionOf(file)));
  if (!found.length) throw new Error(`There are no pictures or designs in the folder “${folder}”.`);
  if (found.length > MOST) throw new Error(`There are ${found.length} ${best.size ? 'designs' : 'pictures'} in the folder “${folder}”. Open it and drop only the ones you need.`);
  return found;
}

// Pictures which don't just show how one of the designs will look: rose.jpg for rose_4x4.pes and rose_5x7.pes
function hasOtherPictures(files, chosen) {
  if (chosen.some((file) => extensionOf(file) === 'zip')) return false;
  const titles = chosen.map(titleOf);
  const shows = (title) => titles.some((other) => other.startsWith(title) || title.startsWith(other));
  return files.some((file) => !file.name.startsWith('.') && !chosen.includes(file) && app.info.picture_extensions.includes(extensionOf(file)) && !shows(titleOf(file)));
}

async function filesIn(folder) {
  const files = [];
  const folders = [folder];
  while (folders.length && files.length < MOST_ENTRIES) {
    const reader = folders.shift().createReader();
    // it gives them in parts
    for (let part = null; !part || part.length;) {
      part = await new Promise((resolve, reject) => { reader.readEntries(resolve, reject); });
      folders.push(...part.filter((entry) => entry.isDirectory));
      for (const entry of part.filter(({isFile}) => isFile)) files.push(await new Promise((resolve, reject) => { entry.file(resolve, reject); }));
    }
  }
  return files;
}

// The files of a drop.  The browser forgets them after the event, so everything has to be taken at once.
export async function dropped(transfer) {
  const files = [...transfer.files];
  const entries = [...transfer.items || []].filter(({kind}) => kind === 'file').map((item) => item.webkitGetAsEntry?.());
  const folders = entries.filter((entry) => entry?.isDirectory);
  if (!folders.length || entries.length !== files.length) return files;
  const found = files.filter((_, index) => !entries[index]?.isDirectory);
  for (const folder of folders) {
    const inside = await filesIn(folder);
    const chosen = choose(inside, folder.name);
    found.push(...chosen);
    if (hasOtherPictures(inside, chosen)) toast(`The pictures in “${folder.name}” are not opened together with its designs. If you want to stitch one, drop it by itself.`, {seconds: 10});
  }
  return found;
}
