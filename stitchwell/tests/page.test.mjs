// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Tests of the page without a browser.  test_page.py runs them, because the modules have to be copied first.
// h() makes plain descriptions of the elements, so what is on the screen can be read and clicked without drawing it.

import assert from 'node:assert/strict';
import {afterEach, beforeEach, test} from 'node:test';

const {PAGE} = process.env;
const nothing = () => {};
const element = () => ({focus: nothing, classList: {contains: () => false}});
// The page paints the fabrics itself
const pen = {createImageData: (width, height) => ({data: new Uint8ClampedArray(4 * width * height)}), putImageData: nothing};
const canvas = () => ({getContext: () => pen, toDataURL: () => ''});

globalThis.document = {
  querySelector: () => null, querySelectorAll: () => [], documentElement: element(), activeElement: element(), addEventListener: nothing, createElement: canvas,
};
globalThis.window = globalThis;
// the one of Node takes gigabytes of address space
globalThis.FormData = class { append() {} };
globalThis.addEventListener = nothing;
globalThis.matchMedia = () => ({matches: false, addEventListener: nothing});
globalThis.requestAnimationFrame = (action) => setTimeout(action, 0);
if (!globalThis.navigator) globalThis.navigator = {platform: 'MacIntel', userAgent: ''};

const load = (name) => import(`${PAGE}/${name}.js`);
const {app} = await load('state');
const {Editor, Session, newItem, newProject} = await load('session');
const {Panel} = await load('panel');
const {openSend} = await load('send');
const {openLettering} = await load('lettering');
const {duplicateProject, goHome, openFiles} = await load('flow');
const {PlayerBar} = await load('canvas');
const {Player} = await load('player');
const {api} = await load('api');
const {StartScreen} = await load('start');
const {Stage} = await load('stage');
const {ThreadPicker} = await load('threadpicker');
const {closeDialog, openDialog} = await load('ui');

// ------------------------------------------------------------------------------------------------------------ helpers

const FABRICS = [{id: 'cotton', name: 'Cotton (woven)', color: '#e6e2d9', stabilizer: 'Tear-away, medium', topping: '', needle: '75/11 embroidery', hooping: 'Hoop it.', tip: ''},
  {id: 'tshirt', name: 'T-shirt', color: '#c9ccd1', stabilizer: 'Cut-away, two layers', topping: '', needle: '75/11 ballpoint', hooping: 'Hoop it.', tip: ''}];
const THREADS = [['Black', '#000000', '900'], ['Red', '#ed171f', '800'], ['Teal Green', '#008777', '534']].map(([name, color, number]) => ({name, color, number}));
const FONT = {id: 'script', name: 'Script', min: 10, max: 80, size: 20, styles: ['script'], colors: 1};

let requests = [];
let answers = {};

// answers: {'PUT /api/projects': (body) => answer or an Error}, the longest beginning of the path wins
globalThis.fetch = async (path, {method, body} = {}) => {
  const request = {method, path, body: typeof body === 'string' ? JSON.parse(body) : body};
  requests.push(request);
  const name = Object.keys(answers).filter((start) => `${method} ${path}`.startsWith(start)).sort((a, b) => b.length - a.length)[0];
  const answer = name ? await answers[name](request.body) : {};
  if (answer instanceof Error) return {ok: false, status: 500, json: async () => ({error: answer.message})};
  return {ok: true, status: 200, json: async () => structuredClone(answer)};
};
const sent = (start) => requests.filter(({method, path}) => `${method} ${path}`.startsWith(start));

const all = (tree, found) => [tree].flat(9).filter(Boolean).flatMap((node) => [...(node.type !== '#text' && found(node) ? [node] : []), ...all(node.children || [], found)]);
const textOf = (tree) => [tree].flat(9).filter(Boolean).map((node) => node.text ?? textOf(node.children)).join(' ').replace(/\s+/g, ' ').trim();
const byClass = (tree, name) => all(tree, ({props}) => String(props.class || '').split(' ').includes(name));
const button = (tree, label) => {
  const [found] = all(tree, (node) => node.type === 'button' && [textOf(node), node.props['aria-label']].includes(label));
  assert.ok(found, `there is no button “${label}” in: ${textOf(tree)}`);
  return found;
};
const click = (tree, label) => button(tree, label).props.onClick({currentTarget: element(), target: element()});
const dialog = () => app.dialog.content();
const wait = (milliseconds = 20) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });

async function until(condition) {
  for (let tries = 0; tries < 200; tries++) {
    if (condition()) return;
    await wait(10);
  }
  assert.fail(`never happened: ${condition}`);
}

function info(item, width = 40, height = 20, colors = ['#000000']) {
  return {width, height, natural_width: width, natural_height: height, colors, notes: [], errors: [], center: [0, 0], x: item.x, y: item.y};
}

function stitchesFor(project, {checks = [], bounds = [-20, -10, 20, 10], blocks = [], ...stats} = {}) {
  const [left, top, right, bottom] = bounds;
  return {
    checks, items: Object.fromEntries(project.items.map((item) => [item.id, info(item, right - left, bottom - top)])),
    blocks: blocks.length ? blocks : [{color: '#000000', machine_name: 'Black', stitches: 900, minutes: 2, hint: '', runs: []}],
    stats: {
      width: right - left, height: bottom - top, bounds, stitches: 900, thread_changes: 0, minutes: 2, stitching_minutes: 2, changing_minutes: 0, longest_minutes: 2, trims: 0,
      thread_length: 3, bobbin_length: 1, bobbins: 0.1, stiffness: 'soft', stabilizer: 'Tear-away, medium', offset: [0, 0], ...stats,
    },
  };
}

function open(values = {}, options = {}) {
  const item = newItem('text', {settings: {text: 'Mia', font: 'script', height: 20}});
  const project = {...newProject(), name: 'Mia', items: [item], ...values};
  app.editor = new Editor(project, nothing);
  app.editor.preview = stitchesFor(project, options);
  app.editor.scene.load(app.editor.preview, project);
  app.editor.scene.sync(project);
  // up to date
  app.editor.stitch = async () => {};
  Object.defineProperty(app.editor, 'current', {value: true, configurable: true});
  app.screen = 'hoop';
  return app.editor;
}

function typeInto(field, value) {
  const target = {dataset: {}, value, select: nothing};
  field.props.onInput({target});
  field.props.onKeydown({key: 'Enter', target, preventDefault: nothing, stopPropagation: nothing});
}

const widthField = () => all(Panel(), ({type, props}) => type === 'input' && props['aria-label']?.startsWith('Width'))[0];

beforeEach(() => {
  requests = [];
  answers = {
    'GET /api/projects': () => ({projects: []}), 'GET /api/fonts': () => ({fonts: [FONT]}), 'GET /api/drives': () => ({drives: []}),
    'POST /api/stitch': (project) => stitchesFor(project),
  };
  Object.assign(app, {
    info: {fabrics: FABRICS, threads: THREADS, hoops: [], platform: 'darwin', min_size: 1, max_size: 400}, settings: {unit: 'in'}, editor: null, setup: null, opening: null, projects: [], deleted: [], fonts: [FONT], toasts: [],
    player: {active: false}, screen: 'start', stage: {draw: nothing, attach: nothing, setTool: nothing, root: element(), resizeLimits: () => ({low: 0, high: Infinity})}, update: nothing,
  });
});

afterEach(() => {
  if (app.dialog) closeDialog();
  app.editor?.close({giveUp: true});
  for (const {timer} of app.toasts) clearTimeout(timer);
});

// ------------------------------------------------------------------------------------------------------------- saving

test('changes which can not be saved are not lost on the way to the projects', async () => {
  const editor = open();
  answers['PUT /api/projects'] = () => new Error('Your disk is full.');
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await goHome();
  assert.equal(app.editor, editor);
  assert.match(textOf(dialog()), /not saved yet Your disk is full/);

  answers['PUT /api/projects'] = () => ({});
  click(dialog(), 'Try again');
  await until(() => app.screen === 'start');
  assert.equal(sent('PUT /api/projects').at(-1).body.items[0].x, 7);
});

test('whoever leaves without the last changes is not asked again', async () => {
  const editor = open();
  answers['PUT /api/projects'] = () => new Error('Your disk is full.');
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await goHome();
  click(dialog(), 'Leave without them');
  assert.equal(app.screen, 'start');
  assert.ok(editor.givenUp);
});

test('a project is only left when its last change has arrived', async () => {
  const editor = open();
  let arrived = false;
  answers['PUT /api/projects'] = async () => {
    await wait(50);
    arrived = true;
    return {};
  };
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await goHome();
  assert.ok(arrived);
  assert.equal(app.screen, 'start');
});

test('an older version never arrives after a newer one', async () => {
  const editor = open();
  const order = [];
  answers['PUT /api/projects'] = async ({items: [{x}]}) => {
    await wait(x === 1 ? 60 : 5);
    order.push(x);
    return {};
  };
  editor.change('Move', (project) => { project.items[0].x = 1; });
  const first = editor.saveNow();
  editor.change('Move', (project) => { project.items[0].x = 2; });
  assert.ok(await editor.flush());
  await first;
  assert.deepEqual(order, [1, 2]);
});

// --------------------------------------------------------------------------------------------------------------- size

test('an unlikely size is not used, but the other unit is offered', () => {
  const editor = open();
  typeInto(widthField(), '55');
  assert.equal(editor.project.items[0].settings.height, 20);
  const [message] = app.toasts;
  assert.match(message.text, /^55 in is far too big for the hoop. Did you mean 55 mm\?$/);
  message.action.run();
  assert.equal(editor.project.items[0].settings.height, 27.5);
});

test('a normal size is used', () => {
  const editor = open();
  typeInto(widthField(), '3');
  assert.equal(editor.project.items[0].settings.height, 38.1);
  assert.deepEqual(app.toasts, []);
});

test('what lies on its side is as wide as it looks', () => {
  const editor = open();
  assert.equal(widthField().props.value, '1.57');
  editor.turn(editor.project.items, 90);
  assert.equal(widthField().props.value, '0.79');
  assert.match(textOf(Panel()), /20 × 40 mm/);
  typeInto(widthField(), '1');
  assert.equal(editor.project.items[0].settings.height, 25.4);
});

test('no size is ever too big for the server', () => {
  const editor = open();
  const [item] = editor.project.items;
  editor.edit('Resize', [item], (entry) => editor.scale(entry, 1000, 0, 0));
  assert.equal(editor.project.items[0].settings.height, 400);
  editor.edit('Resize', [item], (entry) => editor.scale(entry, 0.000001, 0, 0));
  assert.equal(editor.project.items[0].settings.height, 1);
});

test('checks of old stitches do not say that everything is fine', () => {
  const editor = open();
  assert.match(textOf(Panel()), /Everything looks good/);
  editor.problem = 'Stitchwell is not answering.';
  assert.doesNotMatch(textOf(Panel()), /Everything looks good/);
});

test('the hoop has the same rules as the checks', () => {
  const howItFits = (...bounds) => {
    const session = open({}, {bounds});
    return Stage.prototype.howItFits.call({session, hoop: session.project.hoop});
  };
  assert.equal(howItFits(-65, -90, 65, 90), 'inside');
  assert.equal(howItFits(-75, -20, 75, 20), 'sideways');
  assert.equal(howItFits(-75, -75, 75, 75), 'large');
  assert.equal(howItFits(-10, -90, 70, 60), 'outside');
});

// ----------------------------------------------------------------------------------------------------------- stabilizer

test('the panel and the steps at the machine name the stabilizer as the server does', async () => {
  const shown = () => textOf(all(Panel(), ({type}) => type === 'dl')).match(/Stabilizer (.*) Needle/)[1];
  answers['POST /api/export'] = () => ({file: 'Mia.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  const editor = open({}, {stabilizer: 'Tear-away, medium, two layers'});
  assert.equal(shown(), 'Tear-away, medium, two layers');
  openSend();
  click(dialog(), 'Save');
  await until(() => /At the machine/.test(textOf(dialog())));
  assert.match(textOf(dialog()), /Hoop it with tear-away, medium, two layers\./);
  closeDialog();
  // the stitches for the new fabric are not there yet
  editor.change('Change fabric', (project) => { project.fabric = 'tshirt'; });
  assert.equal(shown(), 'Cut-away, two layers');
});

// ------------------------------------------------------------------------------------------------- steps of an applique

const block = (color, machine_name, item, values = {}) => ({color, machine_name, stitches: 90, minutes: 1, thread_length: 1, stop: false, hint: '', runs: [{item, points: [0, 0, 9, 0, 9, 9]}], ...values});

function openApplique(names) {
  const item = newItem('design', {name: 'Bear', file: 'bear.pes'});
  const blocks = [block('#000000', names[0], item.id, {hint: 'Lay the fabric over this line', stop: true}),
    block('#000000', names[1], item.id, {hint: 'Trim the fabric close to the stitches'}), block('#ed171f', 'Red', item.id), block('#000000', 'Black', item.id)];
  const project = {...newProject(), items: [item]};
  const editor = open(project, {blocks, thread_changes: 3});
  Object.assign(editor.preview.items[item.id], {colors: ['#000000', '#ed171f']});
  editor.scene.load(editor.preview, project);
  editor.scene.sync(project);
  return editor;
}

const threadRows = () => byClass(Panel(), 'thread-text').map((row) => textOf(row));

test('what has to be done at a stop is more important than which thread it is', () => {
  openApplique(['Black', 'Black']);
  assert.deepEqual(threadRows(), ['Black Lay the fabric over this line', 'Black Trim the fabric close to the stitches', 'Red 90 stitches', 'Black Same thread as 1']);
});

test('the steps of Brother’s software have the names which the machine shows', () => {
  openApplique(['Applique position', 'Applique']);
  assert.deepEqual(threadRows(), ['Applique position Lay the fabric over this line', 'Applique Trim the fabric close to the stitches', 'Red 90 stitches', 'Black 90 stitches']);
  // nobody has a thread which is called “Applique position”
  click(Panel(), 'More for Red');
  assert.deepEqual(app.popover.menu.filter((entry) => entry.color).map(({label}) => label), ['Black']);
  openSend();
  click(dialog(), 'Show how');
  assert.match(textOf(dialog()), /The machine calls the first step “Applique position”\. The machine stops 3 times for the next step\./);
  closeDialog();
});

test('the steps at the machine say what to do with the fabric', async () => {
  answers['POST /api/export'] = () => ({file: 'Bear.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  openApplique(['Black', 'Black']);
  openSend();
  click(dialog(), 'Save');
  await until(() => /At the machine/.test(textOf(dialog())));
  assert.match(textOf(dialog()), /Start with Black\. The machine stops 3 times for the next step\./);
  assert.match(textOf(byClass(dialog(), 'stops')), /^Thread 1 Lay the fabric over this line Thread 2 Trim the fabric close to the stitches$/);
});

// ---------------------------------------------------------------------------------------------------- send to the machine

const WARNING = {id: 'resized', level: 'warning', title: '“Rose” is 35% smaller than the original', detail: 'They get crowded.', item: null, fix: null};

test('warnings are shown before saving, but they do not stop it', () => {
  open({}, {checks: [WARNING]});
  openSend();
  assert.match(textOf(byClass(dialog(), 'warning')), /35% smaller/);
  assert.ok(!button(dialog(), 'Save').props.disabled);
});

test('the send dialog tells how to get to the same place in the hoop', async () => {
  answers['POST /api/export'] = () => ({file: 'Mia.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  const fix = {label: 'Center it', changes: []};
  const said = async (offset, unit) => {
    app.settings.unit = unit;
    open({}, {offset, checks: offset?.some(Boolean) ? [{...WARNING, id: 'off-center', title: 'The machine stitches it in the middle', detail: 'Here it is 30 mm above it.', fix}] : []});
    openSend();
    const before = textOf(byClass(dialog(), 'warning'));
    click(dialog(), 'Save');
    await until(() => /At the machine/.test(textOf(dialog())));
    const after = textOf(byClass(dialog(), 'steps'));
    closeDialog();
    return [before, after];
  };
  for (const [offset, unit, words] of [[[-10, -30.4], 'in', '1.2 in up and 0.4 in left'], [[-10, -30.4], 'mm', '30 mm up and 10 mm left'], [[0, 40], 'in', '1.6 in down'], [[12.5, 0], 'mm', '13 mm right']]) {
    const [before, after] = await said(offset, unit);
    assert.match(before, new RegExp(`On the machine it starts in the middle Move it ${words} with the arrows on its screen. Center it$`));
    assert.doesNotMatch(before, /30 mm above/);
    assert.match(after, new RegExp(`On the machine it starts in the middle. Move it ${words} with the arrows on its screen.`));
  }
  assert.match((await said(null, 'in'))[1], /There is no room to move it to the same place as here\. Hoop your fabric so that/);
  assert.doesNotMatch((await said([0, 0], 'in')).join(), /in the middle/);
});

test('errors and old stitches stop saving', () => {
  const editor = open({}, {checks: [{...WARNING, id: 'too-large', level: 'error', title: 'Too big for the hoop'}]});
  openSend();
  assert.ok(button(dialog(), 'Save').props.disabled);
  editor.preview.checks = [];
  assert.ok(!button(dialog(), 'Save').props.disabled);
  Object.defineProperty(editor, 'current', {value: false});
  assert.ok(button(dialog(), 'Save').props.disabled);
});

test('the name for the machine stays', () => {
  open();
  openSend();
  const [name] = all(dialog(), ({type}) => type === 'input');
  name.props.onInput({target: {value: 'Emma bib'}});
  closeDialog();
  assert.equal(app.editor.project.name, 'Emma bib');
});

test('the project is called like its text, until it gets a name of its own', () => {
  const editor = open();
  const {id} = editor.project.items[0];
  editor.editText(id, {settings: {text: 'Zoë', font: 'script', height: 20}});
  assert.equal(editor.project.name, 'Zoë');
  editor.change('Rename', (project) => { project.name = 'Bib'; });
  editor.editText(id, {settings: {text: 'Lia', font: 'script', height: 20}});
  assert.equal(editor.project.name, 'Bib');
});

test('long names are not cut in the middle of an emoji', () => {
  const editor = open();
  const [item] = editor.project.items;
  const family = '👩‍👩‍👧';
  editor.rename(item, `${'a'.repeat(79)}👶🏽b`);
  assert.equal(editor.project.items[0].name, `${'a'.repeat(79)}👶🏽`);
  editor.editText(item.id, {name: '', settings: {text: `${'a'.repeat(59)}${family}b`, font: 'script', height: 20}});
  editor.change('Delete', (project) => { Object.assign(project, {items: [], name: 'Untitled'}); });
  editor.addItems([newItem('text', {settings: {text: `${'a'.repeat(59)}${family}b`}})], 'Add');
  assert.equal(editor.project.name, `${'a'.repeat(59)}${family}`);
});

test('the player counts as many stitches as the panel', () => {
  const editor = openApplique(['Black', 'Black']);
  editor.preview.stats.stitches = 360;
  const player = app.player = new Player({...app.stage, coverBottom: nothing}, nothing);
  player.open(editor);
  player.pause();
  // two lines for each thread
  assert.equal(player.total, 8);
  assert.match(textOf(PlayerBar()), /Stitch 0 of 360/);
  player.seek(2);
  assert.match(textOf(PlayerBar()), /Thread 2 of 4 Stitch 90 of 360/);
  player.seek(8);
  assert.match(textOf(PlayerBar()), /Stitch 360 of 360/);
});

// ---------------------------------------------------------------------------------------------------- names and monograms

test('the threads for the letters and the frame of a monogram have names', async () => {
  answers['POST /api/stitch'] = (project) => {
    const answer = stitchesFor(project);
    answer.items[project.items[0].id].colors = ['#000001', '#000000'];
    return answer;
  };
  const settings = {text: 'KLM', font: 'script', height: 20, monogram: 'classic', frame: 'circle'};
  const swatches = () => byClass(dialog(), 'thread-button').map(({props}) => props['aria-label']);
  const show = async (colors) => {
    const editor = open();
    openLettering({item: {...editor.project.items[0], settings, colors}});
    await until(() => sent('POST /api/stitch').length && swatches().length === 2);
    return swatches();
  };
  assert.deepEqual(await show({}), ['Letters: Black', 'Frame: Black']);
  assert.deepEqual(await show({'#000000': '#008777', '#000001': '#ed171f'}), ['Letters: Teal Green', 'Frame: Red']);
  // the server must not give the frame the thread of the letters, or it could not be shown in another one
  assert.deepEqual(sent('POST /api/stitch').at(-1).body.items[0].colors, {'#000001': '#000001'});
});

test('the fonts show the beginning of a text with emoji', async () => {
  const editor = open();
  const text = `${'a'.repeat(17)}👶👶`;
  openLettering({item: {...editor.project.items[0], settings: {text, font: 'script', height: 20}}});
  const [image] = all(dialog(), ({type}) => type === 'img');
  assert.equal(image.props['data-source'], api.fontSampleUrl('script', `${'a'.repeat(17)}👶`));
});

test('a file does not throw away what is typed just now', async () => {
  open();
  openLettering();
  await openFiles([{name: 'rose.pes'}]);
  assert.equal(app.dialog?.class, 'lettering');
  assert.match(app.toasts[0].text, /Finish the name first/);
  assert.deepEqual(sent('POST /api/files'), []);
});

test('Return takes the thread and nothing else', () => {
  let picked = null;
  let prevented = false;
  const [search] = all(ThreadPicker({current: '#000000', inUse: [], onPick: (color) => { picked = color; }}), ({type}) => type === 'input');
  search.props.onKeydown({key: 'Enter', target: {value: 'teal'}, preventDefault: () => { prevented = true; }, stopPropagation: nothing});
  assert.equal(picked, '#008777');
  assert.ok(prevented, 'the button which gets the focus back would be pressed by the same key');
});

test('the focus goes back after the dialog has been taken away', async () => {
  const order = [];
  app.update = () => { order.push('draw'); };
  document.activeElement = {focus: () => { order.push('focus'); }};
  openDialog({label: 'Test', content: () => []});
  order.length = 0;
  closeDialog();
  await wait();
  assert.deepEqual(order, ['draw', 'focus']);
});

// ------------------------------------------------------------------------------------------------------------ projects

test('a duplicated project gets a picture', async () => {
  const project = {...newProject(), name: 'Mia', items: [newItem('text')]};
  answers[`GET /api/projects/${project.id}`] = () => project;
  await duplicateProject({id: project.id, name: 'Mia'});
  const [twin] = sent('PUT /api/projects');
  assert.equal(twin.body.name, 'Mia copy');
  assert.notEqual(twin.body.id, project.id);
  assert.equal(sent('POST /api/stitch')[0].body.id, twin.body.id);
});

test('deleted projects can be put back', async () => {
  Object.assign(app, {screen: 'start', deleted: [{id: 'a1', name: 'Bib', changed: '2026-01-01T10:00:00+00:00', width: 0, height: 0}]});
  click(StartScreen(), '1 deleted project');
  assert.match(textOf(dialog()), /Bib/);
  click(dialog(), 'Put back');
  await until(() => !app.dialog);
  assert.equal(sent('POST /api/projects/a1/restore').length, 1);
});

test('stitches which are only shown in other colors are stitched once', async () => {
  const project = {...newProject(), items: [newItem('text')]};
  const session = new Session(project, nothing, {colors: {}});
  await session.stitch();
  session.project = {...project, items: [{...project.items[0], colors: {'#000000': '#ed171f'}}]};
  await session.stitch();
  assert.equal(sent('POST /api/stitch').length, 1);
  assert.ok(session.current);
});
