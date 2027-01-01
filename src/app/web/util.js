import { render, useState, useEffect, useRef, useMemo, useCallback, useLayoutEffect } from './vendor/standalone.module.js';
import { html, tx, txm, nomG, traducir, idioma } from './idioma.js';
export { html, tx, txm, nomG, idioma, render, useState, useEffect, useRef, useMemo, useCallback, useLayoutEffect };

export async function api(ruta, datos, crudo) {
  const op = datos === undefined ? { method: 'GET' } : crudo
    ? { method: 'POST', body: datos, headers: { 'Content-Type': 'application/octet-stream', 'X-Nombre': encodeURIComponent(crudo) } }
    : { method: 'POST', body: JSON.stringify(datos), headers: { 'Content-Type': 'application/json' } };
  const r = await fetch(ruta, op);
  let j;
  try { j = await r.json(); } catch (e) { throw new Error(tx`respuesta inválida del servidor (${r.status})`); }
  traducir(j, /reacciones|propelentes|equilibrio/.test(ruta));
  if (!r.ok || j.error) {
    const e = new Error(j.error || (r.status === 404 ? tx`el servidor no conoce ${ruta.split('?')[0]}: es de otra versión del programa. Ciérralo y vuelve a abrirlo` : tx`error ${r.status}`));
    e.cancelado = !!j.cancelado;
    throw e;
  }
  return j;
}

export const fx = (x, n = 2) => (x === null || x === undefined || !isFinite(x) ? '—' : Number(x).toFixed(n));
export const num = (v, d) => { const x = parseFloat(String(v ?? '').replace(',', '.')); return isFinite(x) ? x : d; };
export const nC = (n) => n + (n === 1 ? tx(' cara') : tx(' caras'));
export const COLORES = ['#e6f1f8', '#4de1ff', '#ffb648', '#ff8a5c', '#b48cff', '#5cffb0', '#ff6fae', '#c9d86b', '#7fa8ff', '#ffd36b'];
export const rgb = (h) => { const n = parseInt(h.slice(1), 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
export const mezcla = (a, b, t) => a.map((x, i) => x * (1 - t) + b[i] * t);
export const TIPOS_BC = [
  { k: 'in_m', n: tx('Entrada · caudal másico'), e: tx('entrada') }, { k: 'in_p', n: tx('Entrada · presión total'), e: tx('entrada') },
  { k: 'out', n: tx('Salida · presión'), e: tx('salida') }, { k: 'wall', n: tx('Pared'), e: tx('pared') }, { k: 'sym', n: tx('Simetría'), e: tx('simetría') },
];
export const ESTADO = { corriendo: tx('corriendo'), ok: tx('listo'), error: tx('error'), cancelado: tx('cancelado'), suelto: tx('sigue aparte') };
export const TBK = Object.fromEntries(TIPOS_BC.map((t) => [t.k, t]));

// Las tres corridas (la misma tabla está en src/remote/paquete.py). malla y sal: archivos del proyecto; aj: dónde guarda sus ajustes
export const CASOS = {
  '2d': { n: tx('Corrida 2D'), corto: '2D', en: tx('en 2D'), malla: 'malla_2d', sal: 'cfd', dim: 2, aj: null },
  '3d': { n: tx('Corrida 3D'), corto: '3D', en: tx('en 3D'), malla: 'malla_3d', sal: 'cfd3d', dim: 3, aj: 'cfd3' },
  cuna: { n: tx('Corrida cuña'), corto: tx('cuña'), en: tx('la cuña'), malla: 'malla_cuna', sal: 'cfdcuna', dim: 'cuna', aj: 'cfdcuna' },
};
export const casoDe = (info) => (info.dim === 3 ? '3d' : info.dim === 'cuna' ? 'cuna' : '2d');
export const gr = (x) => String(+Number(x).toFixed(2)) + '°';
// corte: { theta, desfase } si el 2D es plano; angulo: el de la cuña
export const tituloCaso = (k, { corte, angulo } = {}) => (k === '3d' ? tx('3D completo') : k === 'cuna' ? tx('Cuña periódica') + (angulo ? tx` de ${gr(angulo)}` : '')
  : corte ? tx`2D plano · θ ${gr(corte.theta)}${corte.desfase ? tx` · a ${fx(corte.desfase, 1)} mm del eje` : ''}` : tx('2D axisimétrico'));

// Ayuda: un «?» junto al rótulo. El texto sale en un globo (ratón encima, clic o tabulador) y cerrado no ocupa sitio.
// Regla de la interfaz: aquí va solo lo que hace falta para usar el programa; las ecuaciones están en docs/ECUACIONES.md.
let globo = null, reloj = 0;                    // hay uno solo a la vez en todo el programa
const cierra = () => { clearTimeout(reloj); if (!globo) return; render(null, globo.el); globo.el.remove(); globo.b.setAttribute('aria-expanded', 'false'); globo = null; };
const luego = (f, ms) => { clearTimeout(reloj); reloj = setTimeout(f, ms); };
function abre(b, texto, fijo) {
  if (globo && globo.b === b) { clearTimeout(reloj); globo.fijo = globo.fijo || fijo; return; }
  cierra();
  const el = document.createElement('div'); el.className = 'globo'; el.setAttribute('role', 'tooltip');
  el.onpointerenter = () => clearTimeout(reloj); el.onpointerleave = () => { if (globo && !globo.fijo) luego(cierra, 200); };
  document.body.append(el); render(texto, el); globo = { el, b, fijo }; b.setAttribute('aria-expanded', 'true');
  const r = b.getBoundingClientRect(), w = el.offsetWidth, h = el.offsetHeight, abajo = r.bottom + 6 + h <= innerHeight - 8 || r.top < h + 14;
  el.style.left = Math.max(8, Math.min(r.left - 10, innerWidth - w - 8)) + 'px';
  el.style.top = Math.max(8, Math.min(abajo ? r.bottom + 6 : r.top - 6 - h, innerHeight - h - 8)) + 'px';
}
window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && globo) { cierra(); e.stopImmediatePropagation(); } }, true);      // Esc cierra el globo antes que la ventana
window.addEventListener('pointerdown', (e) => { if (globo && !globo.el.contains(e.target) && !globo.b.contains(e.target)) cierra(); }, true);
window.addEventListener('scroll', (e) => { if (globo && !globo.el.contains(e.target)) cierra(); }, true);
window.addEventListener('resize', cierra);
export function Ayuda({ de, children }) {
  const b = useRef(null);
  useEffect(() => { const mio = b.current; if (!de) mio.setAttribute('aria-label', tx('Ayuda: ') + mio.parentElement.innerText.replace(/\s*\?[^]*$/, ''));
    return () => { if (globo && globo.b === mio) cierra(); }; }, []);
  return html`<button type="button" class="ay" ref=${b} aria-label=${tx('Ayuda') + (de ? ': ' + de : '')} aria-expanded="false"
    onPointerEnter=${(e) => e.pointerType === 'mouse' && luego(() => b.current && abre(b.current, children, false), 150)}
    onPointerLeave=${() => (globo && globo.b === b.current ? !globo.fijo && luego(cierra, 200) : clearTimeout(reloj))}
    onFocus=${(e) => e.target.matches(':focus-visible') && abre(b.current, children, false)} onBlur=${() => globo && globo.b === b.current && !globo.fijo && cierra()}
    onClick=${(e) => { e.preventDefault(); e.stopPropagation(); if (globo && globo.b === b.current && globo.fijo) cierra(); else abre(b.current, children, true); }}>?</button>`;
}
const Rot = (l, a) => (a ? html`<span class="rot"><span>${l}</span><${Ayuda} de=${l}>${a}<//></span>` : l);

// pequeños componentes. a: ayuda del campo, si hace falta
export const Campo = ({ l, v, on, ancho, dis, tipo, ph, a }) => html`<label class=${'campo' + (ancho ? ' ancho' : '')}>${Rot(l, a)}
  <input value=${v ?? ''} placeholder=${ph || ''} disabled=${dis} type=${tipo || 'text'} onInput=${(e) => on && on(e.target.value)} /></label>`;
export const Sel = ({ l, v, opts, on, ancho, dis, a }) => html`<label class=${'campo' + (ancho ? ' ancho' : '')}>${Rot(l, a)}
  <select value=${String(v)} disabled=${dis} onChange=${(e) => on(e.target.value)}>
    ${opts.map((o, i) => html`<option value=${String(o.v ?? i)}>${o.n ?? o}</option>`)}</select></label>`;
export const RO = ({ l, v, ancho, a }) => html`<div class=${'campo' + (ancho ? ' ancho' : '')}>${Rot(l, a)}<span class="ro">${v}</span></div>`;
export const Seg = ({ opts, v, on }) => html`<div class="seg">${opts.map((o, i) => html`<button class=${i === v ? 'on' : ''} onClick=${() => on(i)}>${o}</button>`)}</div>`;
export const Prog = ({ f }) => html`<div class=${'prog' + (f == null ? ' ind' : '')}><i style=${f == null ? '' : `width:${Math.round(100 * f)}%`}></i></div>`;
