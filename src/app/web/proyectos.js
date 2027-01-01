// Ventana Proyectos: abrir uno, liberar espacio borrando partes suyas (corridas, mallas, videos…) o borrarlo entero.
// Borrar pide siempre un segundo clic en un aviso que dice qué se pierde: no hay papelera.
import { html, tx, txm, idioma, useState, useEffect, api, fx, Ayuda, Prog } from './util.js';

export const peso = (b) => (b >= 1e9 ? `${fx(b / 1e9, 2)} GB` : b >= 1e6 ? `${fx(b / 1e6, b >= 1e7 ? 0 : 1)} MB` : `${fx(b / 1e3, 0)} kB`);
const fecha = (t) => new Date(t * 1000).toLocaleDateString(idioma, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
const PIERDE = { mallas: tx('para volver a correr hay que mallar otra vez'), termico: tx('los grupos de pared con «La del térmico» quedan sin temperatura hasta calcularlo otra vez'),
  remoto: tx('el cuaderno de Colab y el registro de Modal'), registros: tx('los textos de cada trabajo') };

export function VentanaProyectos({ st, act }) {
  const [U, setU] = useState(null), [err, setErr] = useState(null), [ver, setVer] = useState(null);
  const [marc, setMarc] = useState([]), [pide, setPide] = useState(null), [oc, setOc] = useState(false);
  const leer = () => api('/api/uso').then(setU).catch((e) => setErr(e.message));
  useEffect(() => { leer(); }, []);
  const cerrar = () => act.set({ ventana: null });
  const abrirFila = (n) => { setVer(ver === n ? null : n); setMarc([]); setPide(null); setErr(null); };
  const borrar = async () => {
    setOc(true); setErr(null);
    try { await act.borrar(pide.nombre, pide.partes); setPide(null); setMarc([]); if (pide.partes === 'todo') setVer(null); await leer(); } catch (e) { setErr(e.message); }
    setOc(false);
  };
  const total = U ? U.proyectos.reduce((s, p) => s + p.bytes, 0) : 0, mayor = U ? Math.max(1, ...U.proyectos.map((p) => p.bytes)) : 1;
  return html`<div class="velo" onClick=${(e) => e.target === e.currentTarget && !oc && cerrar()}><div class="ventana brk" role="dialog" aria-modal="true" aria-labelledby="proy-tit">
    <header><div><span class="lab rot">Proyectos guardados <${Ayuda}>Clic en un proyecto para ver en qué se va el espacio y borrar solo una parte. Lo que más ocupa son los cuadros de las corridas y la malla tetra.<//></span><h2 id="proy-tit">Proyectos</h2>
        <p class="mono" style="margin:6px 0 0;font-size:12px;color:var(--txt3)">${U ? tx`${U.proyectos.length} proyecto${U.proyectos.length === 1 ? '' : 's'} · ${peso(total)} · quedan ${peso(U.libre)} libres en el disco` : tx('midiendo…')}</p></div>
      <button class="tb cerrar" onClick=${cerrar} disabled=${oc} aria-label="Cerrar">×</button></header>
    <div class="cuerpo">
      ${err ? html`<p class="error">✗ ${err}</p>` : null}
      ${!U ? html`<${Prog} />` : U.proyectos.map((p) => {
        const on = ver === p.nombre, act_ = p.nombre === st.proyecto, K = Object.entries(p.partes), suma = marc.reduce((s, k) => s + (p.partes[k] ? p.partes[k].bytes : 0), 0);
        const pr = pide && pide.nombre === p.nombre ? pide : null;
        return html`<section class=${'tarj' + (on ? ' act' : '')} style="gap:10px">
          <div class="fila" style="flex-wrap:nowrap"><button class="pnom" onClick=${() => abrirFila(p.nombre)} aria-expanded=${on}><b>${p.nombre}</b><span>${act_ ? tx('abierto · ') : ''}${p.step ? '' : tx('sin modelo · ')}${fecha(p.modificado)}</span></button>
            <span class="barra"><i style=${`width:${Math.max(1, 100 * p.bytes / mayor)}%`}></i></span><span class="mono" style="width:70px;text-align:right;font-size:12px;color:var(--cian);flex:none">${peso(p.bytes)}</span>
            <button class="tb chico" disabled=${act_} onClick=${() => { cerrar(); act.abrir(p.nombre); }}>Abrir</button>
            <button class="tb chico peligro" disabled=${!!p.impide} onClick=${() => { setVer(p.nombre); setErr(null); setPide({ nombre: p.nombre, partes: 'todo', bytes: p.bytes }); }}>Borrar…</button></div>
          ${p.impide ? html`<p class="aviso">› No se puede borrar nada ahora: ${p.impide}.</p>` : null}
          ${pr ? html`<div class="res" role="alertdialog" style="border-left-color:var(--mal)"><b style="font-size:15px;color:var(--mal)">${pr.partes === 'todo' ? tx`¿Borrar «${p.nombre}» entero?` : tx`¿Borrar ${pr.partes.map((k) => txm(p.partes[k].n)).join(', ')}?`}</b>
              <span class="mono" style="font-size:12px;line-height:1.55;color:var(--txt2)">${pr.partes === 'todo' ? tx`Se borra su carpeta: el STEP${p.step ? '' : tx(' (no tiene)')}, las tapas, los grupos, las mallas y todas las corridas. Se liberan ${peso(pr.bytes)}.`
                : tx`Se liberan ${peso(pr.bytes)}. El modelo, las tapas y los grupos quedan.${pr.partes.filter((k) => PIERDE[k]).map((k) => ` ${txm(p.partes[k].n)}: ${PIERDE[k]}.`).join('')}`} No se puede deshacer.</span>
              ${oc ? html`<${Prog} />` : null}
              <div class="fila"><button class="tb" disabled=${oc} onClick=${() => setPide(null)}>No, dejarlo</button><button class="tb peligro" disabled=${oc} onClick=${borrar}>Sí, borrar para siempre</button></div></div>`
          : on ? html`<div class="partes">${K.length ? K.map(([k, v]) => html`<label class="casilla"><input type="checkbox" disabled=${!!p.impide} checked=${marc.includes(k)} onChange=${(e) => setMarc(e.target.checked ? [...marc, k] : marc.filter((x) => x !== k))} /><span style="flex:1">${txm(v.n)}</span><span class="mono" style="font-size:12px;color:var(--txt3)">${peso(v.bytes)}</span></label>`)
                : html`<p class="nota">No tiene mallas ni corridas: solo el modelo.</p>`}</div>
              ${K.length ? html`<div class="fila"><button class="tb chico" onClick=${() => setMarc(marc.length === K.length ? [] : K.map(([k]) => k))}>${marc.length === K.length ? tx('Ninguna') : tx('Marcar todas')}</button>
                <button class="tb chico peligro" disabled=${!marc.length || !!p.impide} onClick=${() => setPide({ nombre: p.nombre, partes: marc, bytes: suma })}>Borrar lo marcado${marc.length ? ` · ${peso(suma)}` : ''}…</button></div>` : null}` : null}
        </section>`; })}
    </div>
    <footer><span style="flex:1"></span><button class="tb" disabled=${oc} onClick=${cerrar}>Listo</button></footer>
  </div></div>`;
}
