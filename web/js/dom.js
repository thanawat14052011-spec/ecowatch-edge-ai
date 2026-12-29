export const $ = (id) => document.getElementById(id);

/** Builds an element. Strings become text nodes, so user input is never parsed as HTML. */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs ?? {})) {
    if (name === 'onclick') el.addEventListener('click', value);
    else if (value != null) el.setAttribute(name, value);
  }
  el.append(...children.flat().filter((child) => child != null && child !== false));
  return el;
}

export function icon(name) {
  const svgNs = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(svgNs, 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(svgNs, 'use');
  use.setAttribute('href', `./icons/ui.svg#${name}`);
  svg.append(use);
  return svg;
}

export function notice(status, iconName, ...content) {
  return h('div', { class: `notice is-${status}` }, icon(iconName), h('div', null, ...content));
}

let toastTimer;

/** Short message at the bottom. One with an action button stays longer; `sticky` stays until used. */
export function toast(message, { label, run, sticky = false } = {}) {
  const el = $('toast');
  clearTimeout(toastTimer);
  const button =
    label &&
    h('button', { class: 'btn btn-secondary btn-small', type: 'button', onclick: () => ((el.hidden = true), run()) }, label);
  el.replaceChildren(h('span', null, message), ...(button ? [button] : []));
  el.hidden = false;
  if (!sticky) toastTimer = setTimeout(() => (el.hidden = true), label ? 10000 : 5000);
}

/** Draws the centre square of a photo or video frame, the same area the model looks at. */
export function drawSquare(canvas, source, width, height) {
  const side = Math.min(width, height);
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, (width - side) / 2, (height - side) / 2, side, side, 0, 0, canvas.width, canvas.height);
}
