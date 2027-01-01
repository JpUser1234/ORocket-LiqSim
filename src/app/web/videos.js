// Videos del gas y de la pared: los hace src/sim/render_general.py con ParaView; aquí se piden y se reproducen.
import { html, tx, txm, idioma, useState, useEffect, api, fx, Campo, Sel, Ayuda, Prog } from './util.js';

const CAMPOS = [{ v: 'T', n: tx('Temperatura') }, { v: 'p', n: tx('Presión') }, { v: 'M', n: 'Mach' }, { v: 'Y', n: tx('Productos de la combustión') }, { v: 'G', n: tx('Giro alrededor del eje') }];
const QUE = { gas2d: tx('Gas 2D'), gas3d: tx('Gas 3D'), gascuna: tx('Gas de la cuña'), pared: tx('Pared') };
const mio = (st, e) => (st.trabajos || []).find((t) => t.tipo === 'render' && t.proyecto === st.proyecto && (!e || t.estado === e));

export function PanelVideos({ st, act }) {
  const Z = st.resultado || {}, a = { alto: '1080', segundos: '8', orbita: true, campo: 'T', ...((st.proy.ajustes || {}).video || {}) };
  const opts = [Z.cfd && { v: 'gas2d', n: tx`Gas de la Corrida 2D${Z.cfd.info.plano ? tx(' (plano)') : ''} · ${Z.cfd.serie.t_ms.length} cuadros` }, Z.cfdcuna && { v: 'gascuna', n: tx`Gas de la cuña de ${+Z.cfdcuna.info.angulo.toFixed(2)}° · ${Z.cfdcuna.serie.t_ms.length} cuadros` }, Z.cfd3d && { v: 'gas3d', n: tx`Gas de la Corrida 3D · ${Z.cfd3d.serie.t_ms.length} cuadros` },
    Z.termico && !Z.termico.viejo && { v: 'pared', n: tx`Temperatura de la pared · ${Z.termico.serie.t.length} cuadros` }].filter(Boolean);
  const que = opts.some((o) => o.v === a.que) ? a.que : opts.length ? opts[0].v : null;
  const set = (o) => act.setProy({ ajustes: { ...(st.proy.ajustes || {}), video: { ...((st.proy.ajustes || {}).video || {}), ...o } } });
  const tr = mio(st, 'corriendo'), ult = mio(st);
  return html`<section class="tarj act"><h3>Hacer un video <${Ayuda}>Sale de los cuadros guardados. Si el del gas se ve a saltos, baja «Guardar cada» y vuelve a correr. Con el mismo nombre se reemplaza el anterior; el .mp4 para compartir queda en la carpeta.<//></h3>
    ${!opts.length ? html`<p class="aviso">Primero hace falta una corrida del CFD o un térmico: los videos salen de sus cuadros guardados.</p>` : html`
    <div class="campos"><${Sel} l="Qué se ve" v=${que} opts=${opts} on=${(v) => set({ que: v })} ancho />
      ${que !== 'pared' ? html`<${Sel} l="Color" v=${a.campo} opts=${CAMPOS} on=${(v) => set({ campo: v })} />` : null}
      <${Campo} l="Duración (s)" v=${a.segundos} on=${(v) => set({ segundos: v })} />
      <${Sel} l="Tamaño" v=${a.alto} opts=${[{ v: '1080', n: '1920 × 1080' }, { v: '720', n: '1280 × 720' }, { v: '480', n: tx('854 × 480 (rápido)') }]} on=${(v) => set({ alto: v })} /></div>
    <label class="casilla"><input type="checkbox" checked=${a.orbita} onChange=${(e) => set({ orbita: e.target.checked })} /><span>La cámara gira despacio</span></label>
    <div class="fila">${tr ? html`<button class="tb peligro" onClick=${() => act.cancelar(tr.id)}>Cancelar</button>` : html`<button class="tb pri" onClick=${() => act.lanzarVideo({ ...a, que })}>Hacer video ▸</button>`}
      <button class="tb" onClick=${() => act.fuera('videos')}>Abrir la carpeta</button></div>`}
    ${tr ? html`<div class="res" style="border-left-color:var(--cian)"><span class="mono" style="font-size:12px">${tr.progreso.msg || tx('arrancando…')}</span><${Prog} f=${tr.progreso.frac ?? null} /></div>` : null}
    ${ult && ult.estado === 'error' ? html`<p class="error">✗ ${(ult.log || '').trim().split('\n').pop()}</p>` : null}</section>`;
}

export function CentroVideos({ st }) {
  const [V, setV] = useState(null), [sel, setSel] = useState(null);
  const corre = !!mio(st, 'corriendo');
  useEffect(() => { let vivo = true; api('/api/videos').then((r) => { if (vivo) { setV(r.videos); setSel(null); } }).catch(() => vivo && setV([])); return () => { vivo = false; }; }, [st.proyecto, corre]);
  if (!V || !V.length) return html`<div class="imgbox" style="padding:24px;gap:10px"><span class="lab">Videos</span><p class="nota">${!V ? tx('Buscando…') : corre ? tx('Haciendo el primero…') : tx('Todavía no hay videos en este proyecto.')}</p></div>`;
  const v = V.find((x) => x.nombre === sel) || V[0], u = (e) => `/api/archivo?ruta=render/${v.nombre}.${e}&t=${encodeURIComponent(v.t)}`;
  return html`<div class="imgbox"><div class="fila"><span class="lab">${QUE[v.que]} · ${v.titulo}</span><span class="mono" style="margin-left:auto;font-size:11px;color:var(--txt3)">${v.nombre}.mp4 · ${fx(v.segundos, 1)} s · ${v.mb} MB · ${v.t}</span></div>
      <video key=${v.nombre + v.t} controls loop autoplay muted poster=${u('png')} style="width:100%;display:block"><source src=${u('webm')} type="video/webm" /><source src=${u('mp4')} type="video/mp4" /></video></div>
    ${V.length > 1 ? html`<div class="tira">${V.map((x) => html`<button class=${x === v ? 'on' : ''} onClick=${() => setSel(x.nombre)}><img src=${`/api/archivo?ruta=render/${x.nombre}.png&t=${encodeURIComponent(x.t)}`} alt="" /><span>${QUE[x.que]} · ${x.titulo.split(' [')[0]}</span></button>`)}</div>` : null}`;
}
