// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// A very small way to describe the page: h() makes descriptions, render() changes only what is different.
// Focus, scroll positions and running animations survive, because elements are kept.

const SVG_NS = 'http://www.w3.org/2000/svg';
const SVG_TAGS = new Set(['svg', 'path', 'g', 'circle', 'rect', 'line', 'polyline', 'ellipse', 'defs', 'clipPath', 'use', 'text']);
const AS_PROPERTY = new Set(['value', 'checked', 'disabled', 'indeterminate', 'innerHTML', 'tabIndex', 'hidden', 'selected', 'inert']);

function flatten(children, result = []) {
  for (const child of children) {
    if (Array.isArray(child)) flatten(child, result);
    else if (child !== null && child !== undefined && child !== false && child !== true) {
      result.push(typeof child === 'object' ? child : {type: '#text', text: String(child)});
    }
  }
  return result;
}

export function h(type, props, ...children) {
  props = props || {};
  if (typeof type === 'function') return type({...props, children});
  return {type, props, key: props.key, children: flatten(children), el: null};
}

function setProp(el, name, value, old) {
  if (name === 'key' || name === 'ref' || name === 'mount') return;
  if (name.startsWith('on')) {
    // a handler which returns false would stop the browser from doing its part
    el[name.toLowerCase()] = value ? (event) => { value(event); } : null;
  } else if (name === 'style') {
    const next = value || {};
    for (const key of Object.keys(old || {})) if (!(key in next)) el.style.removeProperty(key);
    for (const [key, entry] of Object.entries(next)) if (!old || old[key] !== entry) el.style.setProperty(key, entry);
  } else if (name === 'value') {
    // Never overwrite what is being typed
    if (el.value !== String(value) && !(el === document.activeElement && el.dataset.typing)) el.value = value;
  } else if (AS_PROPERTY.has(name)) {
    if (el[name] !== value) el[name] = value ?? (typeof el[name] === 'boolean' ? false : '');
  } else if (value === null || value === undefined || value === false) {
    el.removeAttribute(name);
  } else {
    el.setAttribute(name, value === true ? '' : value);
  }
}

function create(vnode) {
  if (vnode.type === '#text') return (vnode.el = document.createTextNode(vnode.text));
  const el = SVG_TAGS.has(vnode.type) ? document.createElementNS(SVG_NS, vnode.type) : document.createElement(vnode.type);
  vnode.el = el;
  if (vnode.props.mount) el.append(vnode.props.mount);
  else for (const child of vnode.children) el.append(create(child));
  // after the children, because the value of a select needs its options
  for (const [name, value] of Object.entries(vnode.props)) setProp(el, name, value);
  if (vnode.props.ref) queueMicrotask(() => vnode.props.ref(el));
  return el;
}

function remove(vnode) {
  dispose(vnode);
  vnode.el.remove();
}

function dispose(vnode) {
  if (vnode.props?.ref) vnode.props.ref(null);
  for (const child of vnode.children || []) dispose(child);
}

function patch(old, next) {
  const el = (next.el = old.el);
  if (next.type === '#text') {
    if (old.text !== next.text) el.nodeValue = next.text;
    return;
  }
  if (next.props.mount) {
    if (el.firstChild !== next.props.mount || el.childNodes.length > 1) el.replaceChildren(next.props.mount);
    next.children = [];
  } else patchChildren(el, old.children, next.children);
  for (const name of Object.keys(old.props)) if (!(name in next.props)) setProp(el, name, undefined, old.props[name]);
  for (const [name, value] of Object.entries(next.props)) {
    if (value !== old.props[name] || AS_PROPERTY.has(name)) setProp(el, name, value, old.props[name]);
  }
}

function patchChildren(el, oldChildren, children) {
  const keyed = new Map();
  const free = [];
  for (const child of oldChildren) {
    if (child.key !== undefined && child.key !== null) keyed.set(child.key, child);
    else free.push(child);
  }
  const used = new Set();
  let position = 0;
  for (const child of children) {
    let match;
    if (child.key !== undefined && child.key !== null) match = keyed.get(child.key);
    else {
      let index = position;
      while (index < free.length && free[index].type !== child.type) index++;
      if (index < free.length) {
        match = free[index];
        position = index + 1;
      }
    }
    if (match && match.type === child.type && !used.has(match)) {
      used.add(match);
      patch(match, child);
    } else create(child);
  }
  for (const child of oldChildren) if (!used.has(child)) remove(child);
  let place = el.firstChild;
  for (const child of children) {
    if (child.el === place) place = place.nextSibling;
    else el.insertBefore(child.el, place);
  }
}

export function render(children, root) {
  const next = flatten([children]);
  patchChildren(root, root.vnodes || [], next);
  root.vnodes = next;
}

export function classes(...names) {
  return names.filter(Boolean).join(' ');
}
