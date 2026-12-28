// Idioma de la interfaz. El español está escrito en el código y es la clave; idiomas/en.json trae el inglés.
//   html`<b>Malla ${n}</b>`   las plantillas se traducen solas: cada texto entre etiquetas y cada atributo visible
//   tx('Listo')  tx`${n} caras`   cadenas sueltas
//   txm(mensaje)   lo que escribe Python: llega en español y se reconoce por su forma, con los huecos {0}, {1}…
// Los nombres que pone el usuario viajan en los huecos y no se tocan; los que pone el programa («entrada 1», «Tapa 2») se guardan como nacieron y solo
// cambian al dibujarlos (nomG). programa/revisar_idioma.py dice qué falta por traducir.
import { html as base } from './vendor/standalone.module.js';

const pedido = new URLSearchParams(location.search).get('idioma');            // ?idioma=en fuerza uno; ?idioma=xx marca con ⟦⟧ lo traducido
export const idioma = pedido ? (pedido === 'es' ? 'es' : 'en') : document.documentElement.lang === 'en' ? 'en' : 'es';
document.documentElement.lang = idioma;
const D = idioma === 'es' ? null : await (await fetch('idiomas/en.json')).json();
const marca = pedido === 'xx' ? (s) => `⟦${s}⟧` : (s) => s;

const VISIBLES = new Set(['title', 'alt', 'titulo', 'unidad', 'l', 'a', 'placeholder', 'ph', 'aria-label', 'k', 'v', 'ut']);
const busca = (clave) => (D.interfaz[clave] === undefined ? null : marca(D.interfaz[clave]));
const rellena = (s, v) => s.replace(/\{(\d+)\}/g, (_, i) => v[i]);
const bordes = (s) => [s.match(/^\s*/)[0], s.trim().replace(/\s+/g, ' '), s.trim() ? s.match(/\s*$/)[0] : ''];

// Nombres que pone el programa a grupos, tapas y canales. Una corrida reconoce sus grupos por el nombre: por eso no se cambia el dato.
const AUTO = new Map([['pared', 'wall'], ['entrada', 'inlet'], ['salida', 'outlet'], ['grupo', 'group'], ['Tapa', 'Cap'], ['Canal', 'Channel'], ['recinto (abierto)', 'enclosure (open)']]
  .map(([es, en]) => (idioma === 'es' ? [en, es] : [es, en])));
export function nomG(s) {
  if (typeof s !== 'string' || s.length > 40) return s;
  const m = /^(\D+?)( \d+)?$/.exec(s), r = m && AUTO.get(m[1]);
  return r ? marca(r + (m[2] || '')) : s;
}

// ---------------------------------------------------------------- plantillas html`…`
// Se junta la plantilla con sus huecos marcados, se cambia cada texto y se vuelve a cortar. El inglés puede llevar los huecos en otro orden.
const H = (i) => `\u0001${i}\u0002`, HUECO = /\u0001(\d+)\u0002/g;
function trozo(s, texto) {
  if (texto) for (const m of s.matchAll(HUECO)) texto.add(+m[1]);
  if (!D) return s;
  const [a, m, z] = bordes(s), reales = [];
  const clave = m.replace(HUECO, (_, i) => { let k = reales.indexOf(i); if (k < 0) k = reales.push(i) - 1; return `{${k}}`; });
  const en = busca(clave);
  return en === null ? s : a + rellena(en, reales.map(H)) + z;
}
function plantilla(st) {
  const T = st.map((s, i) => s + (i < st.length - 1 ? H(i) : '')).join('');
  let out = '', i = 0; const texto = new Set();                                // qué huecos son texto y no atributos
  while (i < T.length) {
    let j = T.indexOf('<', i); if (j < 0) j = T.length;
    if (j > i) out += trozo(T.slice(i, j), texto);
    for (i = j; i < T.length && T[i] !== '>';) {
      if (T[i] !== '"' && T[i] !== "'") { out += T[i++]; continue; }
      const k = T.indexOf(T[i], i + 1), at = /([\w-]+)=$/.exec(T.slice(j, i));
      out += T[i] + (at && VISIBLES.has(at[1]) ? trozo(T.slice(i + 1, k)) : T.slice(i + 1, k)) + T[i]; i = k + 1;
    }
    if (i < T.length) { out += '>'; i++; }
  }
  const partes = out.split(HUECO);                                             // texto, número, texto, número…
  return { st: partes.filter((_, k) => k % 2 === 0), orden: partes.filter((_, k) => k % 2).map(Number), texto };
}
const HECHAS = new WeakMap();
export function html(st, ...v) {
  let c = HECHAS.get(st); if (!c) HECHAS.set(st, c = plantilla(st));
  const w = v.map((x, i) => (c.texto.has(i) ? nomG(x) : x));
  return D ? base(c.st, ...c.orden.map((i) => w[i])) : base(st, ...w);
}

// ---------------------------------------------------------------- cadenas sueltas
export function tx(s, ...w) {
  const una = typeof s === 'string', es = una ? s : s.map((q, i) => q + (i < s.length - 1 ? `{${i}}` : '')).join('');
  const v = w.map(nomG);
  if (!D) return una ? s : rellena(es, v);
  const [a, m, z] = bordes(es), en = busca(m);
  return una ? (en === null ? s : a + en + z) : rellena(en === null ? es : a + en + z, v);
}

// ---------------------------------------------------------------- mensajes de Python
const PATRONES = !D ? [] : Object.entries(D.python).filter(([k]) => /\{\d+\}/.test(k)).map(([k, en]) => {
  const orden = [], re = k.split(/(\{\d+\})/).map((q) => { const m = /^\{(\d+)\}$/.exec(q); if (m) { orden.push(+m[1]); return '([^]*?)'; } return q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }).join('');
  const fijo = k.split(/\{\d+\}/);
  return { re: new RegExp(`^${re}$`), en, orden, largo: fijo.reduce((x, y) => x + y.length, 0), seña: fijo.reduce((x, y) => (y.length > x.length ? y : x)) };
}).sort((x, y) => y.largo - x.largo);                                           // el más concreto primero
const VISTOS = new Map();                                                       // un registro son cientos de líneas que casi no cambian
export function txm(s) {
  if (!D || typeof s !== 'string' || !s.trim()) return s;
  let r = VISTOS.get(s); if (r === undefined) { r = traduce(s); if (VISTOS.size > 5000) VISTOS.clear(); VISTOS.set(s, r); }
  return r;
}
function traduce(s) {
  const lin = s.split('\n');
  const [, a, m, z] = /^([\s·›✗]*)([^]*?)(\s*)$/.exec(s);
  if (D.python[m] !== undefined) return a + marca(D.python[m]) + z;
  if (lin.length <= 4) for (const p of PATRONES) {
    if (!m.includes(p.seña)) continue;
    const r = p.re.exec(m); if (!r) continue;
    const v = []; p.orden.forEach((i, k) => { v[i] = r[k + 1]; });
    // lo que va entre comillas es un nombre del usuario: no se toca
    return a + marca(p.en.replace(/(“?)\{(\d+)\}/g, (_, c, i) => c + (c ? nomG(v[i]) : txm(v[i])))) + z;
  }
  for (const c of ['\n', ' · ', ', ', ' + ']) if (m.includes(c)) return a + m.split(c).map(txm).join(c) + z;       // varias frases seguidas
  return a + m.replace(/^(\D+?(?: \d+)?)( [+-][\d.]+)?$/, (_, n, v) => nomG(n) + (v || '')) + z;      // «entrada 1 +0.043»
}

// Los textos que manda el servidor están siempre en estos campos; lo demás son datos o nombres del usuario.
const CAMPOS = new Set(['titulo', 'msg', 'error', 'log', 'vista', 'motivo', 'impide', 'avisos', 'desc', 'etiqueta', 'fuente', 'fase', 'nota_cfd', 'reaccion_n']);
export function traducir(o, nombres) {
  if (!D || !o || typeof o !== 'object') return o;
  if (Array.isArray(o)) { if (o.length && typeof o[0] === 'object') o.forEach((x) => traducir(x, nombres)); return o; }
  for (const k in o) {
    const x = o[k];
    if (typeof x === 'string') { if (CAMPOS.has(k) || (nombres && k === 'nombre' && !o.usuario)) o[k] = txm(x); }
    else if (CAMPOS.has(k) && Array.isArray(x)) o[k] = x.map((y) => (typeof y === 'string' ? txm(y) : traducir(y, nombres)));
    else if (k !== 'proy') traducir(x, nombres);
  }
  return o;
}
