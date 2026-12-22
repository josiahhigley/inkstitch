// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import {api} from './api.js';
import {classes, h} from './dom.js';
import {fabricImage} from './fabric.js';
import {confirmDelete, duplicateProject, isNotUsed, openFiles, openProject, renameProject, restoreProject} from './flow.js';
import {icon} from './icons.js';
import {openLettering} from './lettering.js';
import {branch} from './motif.js';
import {paintBlocks} from './snapshot.js';
import {app} from './state.js';
import {Button, closeDialog, IconButton, openDialog, openMenu, SewingLine} from './ui.js';
import {ago, plural} from './util.js';

const LINEN = '#eee6d8';
let renaming = null;
let chooser = null;

export function chooseFiles(at = null) {
  if (!chooser) {
    chooser = document.createElement('input');
    chooser.type = 'file';
    chooser.multiple = true;
    chooser.hidden = true;
    document.body.append(chooser);
  }
  const {picture_extensions: pictures, design_extensions: designs} = app.info;
  chooser.accept = ['image/*', ...pictures.map((extension) => `.${extension}`), ...designs.map((extension) => `.${extension}`), '.zip'].join();
  chooser.value = '';
  chooser.onchange = () => openFiles(chooser.files, at);
  chooser.click();
}

function paintMotif(canvas) {
  if (!canvas) return;
  const paint = () => {
    const {clientWidth: width, clientHeight: height} = canvas;
    if (!width || !canvas.isConnected) return;
    const ratio = window.devicePixelRatio || 1;
    [canvas.width, canvas.height] = [width * ratio, height * ratio];
    // in the left half, the text is beside it
    const zoom = Math.min(width / 208, height / 58);
    paintBlocks(canvas, branch(), {id: 'cotton', color: LINEN}, {zoom: zoom * ratio, x: 1 + width * 0.235 / zoom, y: -1});
  };
  paint();
  new ResizeObserver(() => requestAnimationFrame(paint)).observe(canvas);
}

export function StartScreen() {
  const busy = app.opening?.files;
  const font = app.fonts?.[0];
  return h('main', {class: 'start', key: 'start'}, h('div', {class: classes('start-page', app.projects?.length === 0 && 'first')},
    h('h1', null, 'What would you like to stitch?'),
    h('div', {class: 'start-choices'},
      h('section', {class: classes('drop', app.dropping && 'over', busy && 'busy'), 'aria-label': 'Photos and designs'},
        h('canvas', {class: 'drop-motif', ref: paintMotif, 'aria-hidden': 'true'}),
        h('svg', {class: 'drop-seam', 'aria-hidden': 'true'}, h('rect', {rx: 16, ry: 16})),
        h('div', {class: 'drop-text'},
          busy ? [
            h('h2', null, busy.length === 1 ? `Opening “${busy[0]}”` : `Opening ${busy.length} files`), SewingLine(),
          ] : [
            h('h2', null, app.dropping ? 'Let go to open it' : 'Drop a photo or a design here'),
            h('p', null, 'Photos, drawings and clip art. Designs you bought, also as a zip.'),
            Button({label: 'Choose photo or design', kind: 'primary large', onClick: () => chooseFiles()}),
          ])),
      h('button', {type: 'button', class: 'name-card', onClick: () => openLettering(), style: {'--fabric': fabricImage('tshirt', '#dfe6ea', 128)}},
        h('span', {class: 'name-sample'}, font ? h('img', {src: api.fontSampleUrl(font.id, 'Emma'), alt: '', draggable: 'false'}) : icon('letters', 40)),
        h('span', {class: 'name-text'}, h('b', null, 'Add a name or monogram'), h('span', null, 'Type it and pick from', h('br'), 'embroidery fonts')))),
    Recents()));
}

function Recents() {
  const {projects} = app;
  if (projects === null) return null;
  const deleted = deletedProjects();
  const trash = deleted.length > 0 && h('button', {type: 'button', class: 'link deleted-projects', key: 'deleted', onClick: openTrash}, plural(deleted.length, 'deleted project'));
  if (!projects.length) {
    return [h('section', {class: 'how', 'aria-label': 'How it works'}, [
      ['photo', 'Drop a picture', 'It turns into stitches by itself.'],
      ['check', 'Have a quick look', 'Pick the fabric, size and threads.'],
      ['usb', 'Send it to your machine', 'On a USB stick or with your phone.'],
    ].map(([name, title, text]) => h('div', null, icon(name, 22), h('b', null, title), h('span', null, text)))), trash];
  }
  return [h('section', {class: 'recents'}, h('h2', null, 'Your projects'),
    h('ul', null, projects.map((project) => ProjectCard(project)))), trash];
}

const deletedProjects = () => app.deleted.filter((project) => !isNotUsed(project));

function openTrash() {
  const putBack = async (project) => {
    await restoreProject(project);
    if (!deletedProjects().length) closeDialog();
  };
  openDialog({label: 'Deleted projects', class: 'trash', content: () => [
    h('h2', null, 'Deleted projects'),
    h('ul', null, deletedProjects().map((project) => h('li', {key: project.id}, ProjectPicture(project),
      h('div', null, h('b', null, project.name), h('span', null, ago(project.changed))), Button({label: 'Put back', onClick: () => putBack(project)})))),
    h('div', {class: 'dialog-buttons'}, h('span', {class: 'spacer'}), Button({label: 'Close', 'data-first': true, onClick: closeDialog})),
  ]});
}

// Its size is known as soon as it has stitches, and then it has a picture, too
function ProjectPicture(project) {
  return h('span', {class: 'project-picture'}, project.width > 0 && h('img', {
    src: api.projectThumbnailUrl(project), alt: '', loading: 'lazy', draggable: 'false', onLoad: (event) => showPicture(event.target),
    onError: (event) => { event.target.hidden = true; },
  }), icon('hoop', 34));
}

// The picture ends where the design ends, the fabric goes on
function showPicture(image) {
  const dot = document.createElement('canvas');
  dot.width = dot.height = 1;
  const pen = dot.getContext('2d');
  pen.drawImage(image, 0, 0, 1, 1, 0, 0, 1, 1);
  const [red, green, blue, alpha] = pen.getImageData(0, 0, 1, 1).data;
  if (alpha > 250) image.parentElement.style.background = `rgb(${red}, ${green}, ${blue})`;
  image.classList.add('ready');
}

function ProjectCard(project) {
  const menu = (anchor) => openMenu(anchor, [
    {label: 'Open', action: () => openProject(project.id)},
    {label: 'Rename…', action: () => { renaming = project.id; app.update(); }},
    {label: 'Duplicate', action: () => duplicateProject(project)},
    '-',
    {label: 'Delete', danger: true, action: () => confirmDelete(project)},
  ], project.name);
  return h('li', {key: project.id, class: classes('project', app.opening?.project === project.id && 'opening'), onContextmenu: (event) => {
    event.preventDefault();
    menu({x: event.clientX, y: event.clientY});
  }},
  h('button', {type: 'button', class: 'project-open', 'aria-label': `Open ${project.name}`, onClick: () => openProject(project.id)}, ProjectPicture(project)),
  h('div', {class: 'project-text'},
    renaming === project.id ? h('input', {
      type: 'text', class: 'project-name', value: project.name, 'aria-label': 'Name of the project', ref: (input) => input?.select(),
      onKeydown: (event) => {
        if (event.key === 'Enter') event.target.blur();
        if (event.key === 'Escape') {
          event.target.value = project.name;
          event.target.blur();
        }
      },
      onBlur: (event) => {
        renaming = null;
        renameProject(project, event.target.value);
        app.update();
      },
    }) : h('b', {onDblclick: () => { renaming = project.id; app.update(); }}, project.name),
    h('span', null, ago(project.changed))),
  IconButton({label: `More for ${project.name}`, icon: 'more', class: 'project-more', onClick: (event) => menu(event.currentTarget)}));
}
