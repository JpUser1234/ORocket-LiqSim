// Refrigeración: los canales por donde pasa un líquido. Cada uno es un hueco del STEP entre dos tapas, marcado a mano.
// La geometría la saca gmsh (src/app/geom.py); el balance está en src/sim/refrigeracion.py.
import { html, tx, txm, nomG, idioma, useState, useEffect, fx, num, Campo, Sel, Ayuda, Seg, Prog } from './util.js';
import { esEnt } from './geo.js';

const COL = ['#5c9dff', '#7dffb0', '#b48cff', '#ff6fae', '#ffd75c'];
export const colorCanal = (i) => COL[i % COL.length];
export const canalDe = (st) => (st.proy.canales || []).find((c) => c.id === st.canalSel) || (st.proy.canales || [])[0];

// lo que impide usar un canal, o null
export function faltaCanal(c, st) {
  const r = (st.vols || {})[c.id], T = (st.proy.tapas || []).filter((t) => t.on !== false).map((t) => t.id);
  if (!c.semilla) return tx('falta la semilla: una cara por dentro del canal');
  if (!r) return tx('falta sacar el canal del modelo');
  if (r.estado === 'fuga') return tx('el canal no está cerrado: tapa todas sus aberturas');
  if (r.estado !== 'cerrado') return tx('la semilla no cayó en ningún hueco');
  for (const [k, n] of [['entra', tx('entrada')], ['sale', tx('salida')]]) {
    if (!c[k] || !T.includes(c[k])) return tx`elige la tapa de ${n}`;
    if (r.mojadas['tapa:' + c[k]] === undefined) return tx`la tapa de ${n} no toca este canal`;
  }
  if (c.entra === c.sale) return tx('la entrada y la salida son la misma tapa');
  if (!c.de && !(num(c.mdot, 0) > 0)) return tx('falta el caudal');
  return null;
}

export function PanelRefri({ st, D, act }) {
  const [err, setErr] = useState(null);
  useEffect(() => { if (!st.cuerpos && st.modelo) act.leerCuerpos().catch((e) => setErr(e.message)); }, [st.modelo, st.cuerpos]);
  const L = st.proy.canales || [], c = canalDe(st), B = st.cuerpos, V = B ? B.valores.refrigeracion : null;
  if (!st.modelo) return html`<p class="aviso">Primero importa un STEP.</p>`;
  const set = (o) => act.setProy({ canales: L.map((x) => (x.id === c.id ? { ...x, ...o } : x)) });
  const nuevo = () => {
    let k = 1; while (L.some((x) => x.id === 'V' + k)) k++;
    act.setProy({ canales: [...L, { id: 'V' + k, n: tx('Canal ') + k, tipo: 'refrigerante', on: true, semilla: null, entra: '', sale: '', liquido: V.liquido, de: '', mdot: '', T: String(V.T_entrada_K), p: String(V.p_entrada_psi), rug: String(V.rugosidad_um) }] });
    act.set({ canalSel: 'V' + k, capa: 'solido' });
  };
  const r = c && (st.vols || {})[c.id], falta = c && faltaCanal(c, st);
  const T = (st.proy.tapas || []).filter((t) => t.on !== false);
  // con el canal ya sacado, solo se ofrecen las tapas que lo tocan
  const ops = [{ v: '', n: tx('elige una tapa…') }, ...T.filter((t) => !r || !r.mojadas || r.mojadas['tapa:' + t.id] !== undefined).map((t) => ({ v: t.id, n: `${nomG(t.nombre)} · Ø${fx(2 * t.radio)}` }))];
  const ent = D.grupos.filter((g) => esEnt(g)), pick = c && st.picking === 'canal:' + c.id;
  return html`
  <section class="tarj act"><h3>Canales con líquido <${Ayuda}>Un canal es un hueco del modelo entre dos tapas: por una entra el líquido y por la otra sale. Antes de empezar, crea en Geometría → Volumen de gas una tapa en cada abertura del canal.<//></h3>
    ${L.length ? html`<${Seg} opts=${L.map((x) => x.n)} v=${L.indexOf(c)} on=${(i) => act.set({ canalSel: L[i].id, picking: null })} />` : html`<p class="nota">Ninguno todavía.</p>`}
    <button class="tb" disabled=${!V} onClick=${nuevo}>＋ Canal</button>${err ? html`<p class="error">✗ ${err}</p>` : null}
  </section>
  ${c ? html`<section class="tarj"><h3><span class="dot" style=${'background:' + colorCanal(L.indexOf(c))}></span>${c.n}</h3>
    <div class="campos"><${Campo} l="Nombre" v=${nomG(c.n)} on=${(v) => set({ n: v })} /><${Sel} l="Qué es" v=${c.tipo} opts=${[{ v: 'refrigerante', n: tx('Refrigerante') }, { v: 'alimentacion', n: tx('Línea de alimentación') }]} on=${(v) => set({ tipo: v })} /></div>
    <span class="mono" style="font-size:12px">${c.semilla ? tx`Semilla: ${D.nombre(c.semilla.cara)}` : tx('Sin semilla')}</span>
    <button class=${'tb' + (pick ? ' pri' : '')} onClick=${() => act.set(pick ? { picking: null } : { picking: 'canal:' + c.id, capa: 'solido' })}>${pick ? tx('Cancelar · clic en una cara de dentro del canal') : tx('Elegir la semilla en el visor')}</button>
    ${st.sacando === c.id ? html`<${Prog} /><button class="tb chico peligro" onClick=${() => act.cortar()}>Cancelar</button>` : r && r.estado === 'cerrado' ? html`<div class="kv"><span>Volumen</span><span>${fx(r.volumen / 1000, 2)} cm³</span><span>Pared mojada</span><span>${fx(Object.entries(r.mojadas).reduce((s, [k, v]) => s + (k.startsWith('tapa:') ? 0 : v), 0) / 100, 1)} cm²</span></div>`
      : c.semilla ? html`<button class="tb pri" onClick=${() => act.sacarCanal(c.id)}>Sacar el canal del modelo</button>` : null}
    ${r && r.estado === 'cerrado' ? html`<${Seg} opts=${[tx('Ver el motor'), tx('Ver el líquido')]} v=${st.capa === 'canal' ? 1 : 0} on=${(i) => act.set({ capa: i ? 'canal' : 'solido' })} />` : null}
    <div class="campos"><${Sel} l="Entra por" v=${c.entra} opts=${ops} on=${(v) => set({ entra: v })} /><${Sel} l="Sale por" v=${c.sale} opts=${ops} on=${(v) => set({ sale: v })} /></div>
    <label class="casilla"><input type="checkbox" checked=${c.on !== false} onChange=${(e) => set({ on: e.target.checked })} /><span>Usarlo en el térmico</span></label>
    ${falta ? html`<p class="aviso">› ${falta[0].toUpperCase() + falta.slice(1)}.</p>` : html`<p class="mono ok" style="margin:0;font-size:12px">✓ Listo: se calcula con el térmico de la pared.</p>`}
    <button class="tb chico peligro" style="align-self:flex-start" onClick=${() => { act.setProy({ canales: L.filter((x) => x.id !== c.id) }); act.set({ canalSel: null, capa: 'solido' }); }}>Quitar este canal</button>
  </section>
  <section class="tarj"><h3>Qué pasa por dentro</h3>
    <div class="campos"><${Sel} l="Líquido" a="El N₂O no está: faltan los datos de su viscosidad y su conductividad." v=${c.liquido} opts=${B ? B.valores.refrigerantes.map((q) => ({ v: q.k, n: txm(q.n) })) : [{ v: c.liquido, n: c.liquido }]} on=${(v) => set({ liquido: v })} ancho />
      <${Sel} l="Caudal" v=${c.de || ''} opts=${[{ v: '', n: tx('a mano') }, ...ent.map((g) => ({ v: g.n, n: tx`el que entra por «${g.n}» en el CFD` }))]} on=${(v) => set({ de: v })} ancho />
      ${c.de ? null : html`<${Campo} l="Caudal (kg/s)" v=${c.mdot} on=${(v) => set({ mdot: v })} />`}<${Campo} l="Entra a (K)" v=${c.T} on=${(v) => set({ T: v })} />
      <${Campo} l="Presión de entrada (psi)" v=${c.p} on=${(v) => set({ p: v })} /><${Campo} l="Rugosidad (µm)" a="1.5 tubo estirado · 6 maquinado fino · 10 a 30 impreso en metal · 45 acero comercial." v=${c.rug} on=${(v) => set({ rug: v })} /></div></section>` : null}`;
}

// ---------------------------------------------------------------- resultados, dentro de la pantalla del térmico
export function ResultadoCanales({ R, k, Grafica }) {
  const I = R.info, S = R.serie, N = (a) => a.map((x) => x ?? NaN);
  if (!(I.canales || []).length) return null;
  return html`${I.canales.map((c) => { const y = S.canales[c.id], P = c.perfil, v = (q) => (y[q][k] ?? NaN);
    if (!P) return null;
    return html`<section class="tarj"><h3>${c.n} · ${txm(c.liquido)}</h3>
      <div class="kv"><span>Líquido</span><span>${fx(c.mdot, 4)} kg/s · ${fx(c.T_ent, 0)} → ${fx(c.T_sal, 0)} K · ${fx(c.p_ent_psi, 0)} → ${fx(c.p_sal_psi, 0)} psi</span><span>Calor que recoge</span><span>${fx(c.Q_kW, 1)} kW</span>
        <span>Pared del canal</span><span>hasta ${fx(c.T_pared, 0)} K · ${fx(c.q_max / 1e6, 2)} MW/m²</span><span>Canal</span><span>${fx(c.L_mm, 0)} mm · D_h ${fx(c.Dh_mm[0], 2)}–${fx(c.Dh_mm[1], 2)} mm · sección ${fx(c.A_mm2[0], 1)}–${fx(c.A_mm2[1], 1)} mm²</span>
        ${c.supercritico ? html`<span>Presión</span><span>por encima de la crítica: no hierve, se vuelve gas poco a poco</span>` : null}
        ${isFinite(v('T_sal')) ? html`<span>En este cuadro</span><span>sale a ${fx(v('T_sal'), 0)} K con ${fx(v('Q_kW'), 1)} kW</span>` : html`<span>En este cuadro</span><span>ya no pasa líquido</span>`}</div></section>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:12px">
      <${Grafica} titulo=${tx`${c.n}: temperatura a lo largo, al apagar`} t=${P.s} ut="mm" et="s" series=${[{ n: tx('pared'), c: '#ff8a5c', y: N(P.Tw_max) }, ...(P.Tsat.some((x) => x !== null) ? [{ n: tx('ebullición'), c: '#b48cff', y: N(P.Tsat) }] : []), { n: tx('líquido'), c: '#5c9dff', y: N(P.Tb) }]} unidad="K" />
      <${Grafica} titulo=${tx`${c.n}: película h`} t=${P.s} ut="mm" et="s" series=${[{ n: 'h', c: '#5c9dff', y: N(P.h).map((x) => x / 1e3) }]} unidad="kW/m²K" />
      <${Grafica} titulo=${tx`${c.n}: calor que entra`} t=${P.s} ut="mm" et="s" series=${[{ n: 'q', c: '#ffb648', y: N(P.q).map((x) => x / 1e6) }]} unidad="MW/m²" />
      <${Grafica} titulo=${tx`${c.n}: presión`} t=${P.s} ut="mm" et="s" series=${[{ n: 'p', c: '#7dffb0', y: N(P.p_psi) }]} unidad="psi" /></div>`; })}`;
}
