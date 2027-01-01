// Térmico de la pared: panel de ajustes y pantalla de resultados (superficie 3D con temperatura, corte, curvas).
// Todo se calcula en src/sim/termico_general.py; aquí solo se piden y se muestran los cuadros.
import { html, tx, txm, idioma, useState, useEffect, useRef, api, fx, num, Campo, Sel, Ayuda, Seg, Prog, CASOS } from './util.js';
import { Visor } from './visor.js';
import { faltaCanal, ResultadoCanales } from './refri.js';

const C = (K) => (K === null || K === undefined ? '—' : `${fx(K, 0)} K`);
const RAD = [{ v: 'leckner', n: tx('Bandas de H₂O y CO₂ (Leckner)') }, { v: 'gris', n: tx('Gas gris (ε fija)') }, { v: 'ninguna', n: tx('Sin radiación') }];

export function ajustesTermico(st) {
  const V = st.cuerpos ? st.cuerpos.valores : {}, a = (st.proy.ajustes || {}).termico || {}, Z = st.resultado || {};
  // un 2D plano no sirve: sus velocidades y presiones no son las del motor redondo
  const sirve = (k) => { const R = Z[CASOS[k].sal]; return !!R && !R.info.plano; };
  const cfd = CASOS[a.cfd] && sirve(a.cfd) ? a.cfd : ['2d', 'cuna', '3d'].find(sirve) || '2d';
  return { h: V.h, t_encendido_s: V.t_encendido_s, t_total_s: V.t_total_s, T_ini: V.T_ini, h_ext: V.h_ext, radiacion: V.radiacion, f_h: '1.0', h_contacto: '0', materiales: {}, ...a, cfd };
}

export function PanelTermico({ st, act }) {
  const [err, setErr] = useState(null);
  useEffect(() => { if (!st.cuerpos && st.modelo) act.leerCuerpos().catch((e) => setErr(e.message)); }, [st.modelo, st.cuerpos]);
  const B = st.cuerpos, Z = st.resultado || {}, a = ajustesTermico(st);
  const set = (o) => act.setProy({ ajustes: { ...(st.proy.ajustes || {}), termico: { ...((st.proy.ajustes || {}).termico || {}), ...o } } });
  const tr = (st.trabajos || []).find((t) => t.tipo === 'termico' && t.estado === 'corriendo' && t.proyecto === st.proyecto);
  const ult = (st.trabajos || []).find((t) => t.tipo === 'termico' && t.proyecto === st.proyecto);
  const R = Z.termico, I = R && R.info, G = Z[CASOS[a.cfd].sal] && !Z[CASOS[a.cfd].sal].info.plano ? Z[CASOS[a.cfd].sal] : null;
  const matDe = (i) => (a.materiales || {})[i] || (B && B.defecto);
  if (!st.modelo) return html`<p class="aviso">Primero importa un STEP.</p>`;
  return html`
  <section class="tarj act"><h3>Pared del motor</h3>
    ${!G ? html`<p class="aviso">${Z.cfd && Z.cfd.info.plano ? tx('La Corrida 2D es un corte plano y no sirve para el calor: corre el 2D axisimétrico, la cuña o el 3D.') : tx('Falta una corrida del CFD: el calor sale del gas que toca la pared.')}</p>` : null}
    <div class="campos"><${Sel} l="Gas de la" v=${a.cfd} opts=${['2d', 'cuna', '3d'].map((k) => { const q = Z[CASOS[k].sal]; return { v: k, n: CASOS[k].n + (!q ? tx(' (no hay)') : q.info.plano ? tx(' (corte plano: no sirve)') : ` · ${fx(q.info.t_ms, k === '2d' ? 2 : 3)} ms`) }; })} on=${(v) => set({ cfd: v })} />
      <${Campo} l="Vóxel del metal (mm)" a="El lado de la celda del metal. Que quepan varias en la pared más delgada." v=${a.h} on=${(v) => set({ h: v })} />
      <${Campo} l="Encendido (s)" v=${a.t_encendido_s} on=${(v) => set({ t_encendido_s: v })} /><${Campo} l="Tiempo total (s)" v=${a.t_total_s} on=${(v) => set({ t_total_s: v })} />
      <${Campo} l="T inicial (K)" v=${a.T_ini} on=${(v) => set({ T_ini: v })} /><${Campo} l="h exterior (W/m²K)" v=${a.h_ext} on=${(v) => set({ h_ext: v })} />
      <${Campo} l="Factor de la h de Bartz" a="Multiplica el calor que da el gas. La correlación acierta a ±30 %: prueba 0.7 y 1.3 para ver el margen." v=${a.f_h} on=${(v) => set({ f_h: v })} />${B && B.cuerpos.length > 1 ? html`<${Campo} l="Contacto entre piezas (W/m²K)" a="0 = contacto perfecto, como si fueran una sola pieza. Con juntas u holguras reales suele estar entre 1 000 y 20 000." v=${a.h_contacto} on=${(v) => set({ h_contacto: v })} />` : null}
      <${Sel} l="Radiación del gas" v=${a.radiacion} opts=${RAD} on=${(v) => set({ radiacion: v })} ancho /></div>
    <div class="fila">${tr ? html`<button class="tb peligro" onClick=${() => act.cancelar(tr.id)}>Cancelar</button>` : html`<button class="tb pri" disabled=${!B || !G} onClick=${() => act.lanzarTermico(a)}>Calcular ▸</button>`}</div>
    ${(st.proy.canales || []).filter((c) => c.on !== false).map((c) => { const f = faltaCanal(c, st); return f ? html`<p class="aviso">› «${c.n}»: ${f}. No se calculará hasta que esté completo, o apágalo en Refrigeración.</p>` : html`<p class="mono ok" style="margin:0;font-size:12px">✓ Refrigera «${c.n}»</p>`; })}
    ${(st.proy.canales || []).some((c) => c.on !== false) ? html`<label class="casilla"><input type="checkbox" checked=${!!a.sigue_apagado} onChange=${(e) => set({ sigue_apagado: e.target.checked })} /><span>El líquido sigue pasando después del apagado</span></label>` : null}
    ${tr ? html`<div class="res" style="border-left-color:var(--cian)"><span class="mono" style="font-size:12px">${tr.progreso.msg || tx('arrancando…')}</span><${Prog} f=${tr.progreso.frac ?? null} /></div>` : null}
    ${ult && ult.estado === 'error' ? html`<p class="error">✗ ${(ult.log || '').trim().split('\n').pop()}</p>` : null}${err ? html`<p class="error">✗ ${err}</p>` : null}
  </section>
  <section class="tarj"><h3>Material de cada cuerpo <${Ayuda}>«Límite» es la temperatura desde la que le queda poca resistencia; es orientativa. Para añadir un material: entradas.py → MATERIALES.<//></h3>
    ${!B ? html`<p class="nota">${err ? tx('No se pudo leer el STEP.') : tx('Leyendo los cuerpos del STEP…')}</p>` : B.cuerpos.map((c, i) => {
      const m = B.materiales.find((q) => q.k === matDe(i)) || B.materiales[0];
      return html`<div class="cuerpo-mat"><${Sel} l=${`${txm(c.n)} · ${fx(c.vol_cad / 1000, 1)} cm³ · ${[0, 1, 2].map((d) => fx(c.caja[d + 3] - c.caja[d], 0)).join('×')} mm`} v=${m.k} opts=${B.materiales.map((q) => ({ v: q.k, n: txm(q.n) }))} on=${(v) => set({ materiales: { ...(a.materiales || {}), [i]: v } })} ancho />
        <span class="mono">k ${fx(m.k300, 0)} → ${fx(m.k800, 0)} W/mK (300 → 800 K) · límite ${C(m.T_lim)} · funde desde ${C(m.T_sol)}</span></div>`;
    })}</section>`;
}

export function CentroTermico({ st, act, Grafica }) {
  const R = st.resultado && st.resultado.termico, caja = useRef(null), V = useRef(null);
  const [n, setN] = useState(null), [play, setPlay] = useState(false), [corte, setCorte] = useState(true), [ang, setAng] = useState(0), [esc, setEsc] = useState(null), [err, setErr] = useState(null);
  const N = R ? R.serie.t.length : 0, fin = R && R.info.estado === 'ok' ? R.serie.t.findIndex((x) => x >= R.info.opciones.t_encendido - 1e-6) : -1, k = n === null ? (fin >= 0 ? fin : N - 1) : Math.min(n, N - 1), corrida = R ? `${st.proyecto}|${R.info.t}|${R.info.clave}` : null, eje = st.modelo ? st.modelo.eje : null;
  useEffect(() => { if (!corrida || !caja.current) return undefined; V.current = new Visor(caja.current); window.__visorT = V.current; return () => { V.current.destruir(); V.current = null; }; }, [!!corrida]);
  useEffect(() => {                                    // la superficie: una vez por corrida
    if (!corrida || !st.modelo) return undefined;
    let vivo = true; setEsc(null); setErr(null);
    api('/api/termico_malla').then((M) => { if (!vivo || !V.current) return; V.current.setTermico(M, eje); V.current.setCorteTermico(corte, ang); setEsc({ ...M, id: Math.random() }); }).catch((e) => vivo && setErr(e.message));
    return () => { vivo = false; };
  }, [corrida, eje]);
  useEffect(() => {                                    // el cuadro: colores de la superficie y del corte
    if (!esc || k < 0 || !V.current) return undefined;
    let vivo = true;
    api(`/api/termico_T?n=${k}&v=${N}`).then((r) => { if (vivo && V.current) { V.current.setTemperaturas(r.T); setEsc((x) => (x && (x.escala[0] !== r.escala[0] || x.escala[1] !== r.escala[1]) ? { ...x, escala: r.escala } : x)); } }).catch(() => {});
    return () => { vivo = false; };
  }, [k, N, esc && esc.id]);
  useEffect(() => {
    if (!esc || !V.current) return undefined;
    V.current.setCorteTermico(corte, ang);
    if (!corte || k < 0) return undefined;
    const p = V.current.planoCAD(); if (!p) return undefined;
    let vivo = true; const v = (q) => [q.x, q.y, q.z].map((x) => x.toFixed(5)).join(','), im = new Image();
    im.onload = () => { if (vivo && V.current) V.current.setImagenCorte(im); };
    im.src = `/api/termico_corte?n=${k}&o=${v(p.o)}&a=${v(p.a)}&u=${v(p.u)}&lim=${p.lim.map((x) => x.toFixed(3)).join(',')}&v=${N}-${encodeURIComponent(R.info.t)}`;
    return () => { vivo = false; };
  }, [corte, ang, k, N, esc && esc.id, esc && esc.escala[1]]);
  useEffect(() => { if (!play || !N) return undefined; const id = setInterval(() => setN((x) => ((x === null ? 0 : x) + 1) % N), 160); return () => clearInterval(id); }, [play, N]);
  const corre = (st.trabajos || []).some((t) => t.tipo === 'termico' && t.estado === 'corriendo' && t.proyecto === st.proyecto);
  if (!R) return html`<div class="imgbox" style="padding:24px;gap:10px"><span class="lab">Térmico de la pared</span><p class="nota">${corre ? tx('Calculando: los cuadros van saliendo aquí.') : tx('Todavía no hay un cálculo. Elige la corrida, el material de cada cuerpo y pulsa Calcular.')}</p></div>`;
  const I = R.info, S = R.serie, ton = I.opciones.t_encendido, e = esc && esc.escala, viejo = R.viejo;
  const chk = (b, t) => html`<div class="chk"><i style=${'color:' + (b ? 'var(--ok)' : 'var(--aviso)')}>${b ? '✓' : '!'}</i><span>${t}</span></div>`;
  return html`
    ${viejo ? html`<p class="aviso">› Este resultado es de otro STEP: vuelve a calcular.</p>` : null}
    ${I.estado !== 'ok' && !corre ? html`<p class="aviso">› El cálculo se cortó a los ${fx(S.t[N - 1], 2)} s: esto es lo que alcanzó a guardar.</p>` : null}
    <div class="visor brk" ref=${caja}><div class="vbar">
        <${Seg} opts=${[tx('Iso'), tx('Lado'), tx('Frente'), tx('Atrás')]} v=${-1} on=${(i) => V.current && V.current.vista(['iso', 'lado', 'frente', 'atras'][i])} />
        <${Seg} opts=${[tx('Corte')]} v=${corte ? 0 : -1} on=${() => setCorte(!corte)} />
        ${corte ? html`<input type="range" min="-90" max="90" step="5" value=${ang} style="width:120px" onInput=${(x) => setAng(+x.target.value)} title="giro del plano de corte alrededor del eje" />` : null}</div>
      ${e ? html`<div class="escala-t"><span>${fx(e[1], 0)} K</span><i style=${`background:linear-gradient(to top,${Array.from({ length: 9 }, (_, i) => { const L = V.current && V.current.term ? V.current.term.lut : null, q = 3 * Math.round(i * 255 / 8); return L ? `rgb(${L[q]},${L[q + 1]},${L[q + 2]})` : '#000'; }).join(',')})`}></i><span>${fx(e[0], 0)} K</span></div>` : null}
      <div class="vpie"><span>t = ${fx(S.t[k], 2)} s · ${S.t[k] <= ton + 1e-6 ? tx('encendido') : tx`apagado hace ${fx(S.t[k] - ton, 1)} s`}</span><span class="ok">lado del gas ${C(S.T_gas[k])} · exterior ${C(S.T_ext[k])}</span></div>
      ${err ? html`<div class="vacio"><p class="error">✗ ${err}</p></div>` : null}</div>
    <div class="imgbox"><div class="fila"><button class="tb chico" onClick=${() => setPlay(!play)}>${play ? tx('Pausa') : tx('Reproducir')}</button>
      <input type="range" min="0" max=${N - 1} value=${k} style="flex:1" aria-label="instante" onInput=${(x) => { setPlay(false); setN(+x.target.value); }} /><span class="mono" style="font-size:11px;color:var(--txt3)">cuadro ${k + 1} / ${N}</span></div></div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:12px">
      <${Grafica} titulo="Temperatura máxima" t=${S.t} ut="s" series=${[{ n: tx('lado del gas'), c: '#ff8a5c', y: S.T_gas }, { n: tx('exterior'), c: '#4de1ff', y: S.T_ext.map((x) => x ?? NaN) }]} unidad="K" />
      <${Grafica} titulo="Flujo de calor máximo" t=${S.t} ut="s" series=${[{ n: tx('convección'), c: '#ffb648', y: S.q_conv.map((x) => x / 1e6) }, { n: tx('radiación'), c: '#ff6fae', y: S.q_rad.map((x) => x / 1e6) }]} unidad="MW/m²" />
      <${Grafica} titulo="Calor acumulado" t=${S.t} ut="s" series=${[{ n: tx('entra del gas'), c: '#ffb648', y: S.Q_conv.map((x, i) => (x + S.Q_rad[i]) / 1e3) }, { n: tx('en el metal'), c: '#ff8a5c', y: S.E_alm.map((x) => x / 1e3) }, { n: tx('sale al aire'), c: '#4de1ff', y: S.Q_ext.map((x) => -x / 1e3) }, ...(S.Q_liq ? [{ n: tx('se lleva el líquido'), c: '#5c9dff', y: S.Q_liq.map((x) => -x / 1e3) }] : [])]} unidad="kJ" />
      ${S.fundido_g && I.cuerpos.some((c) => c.fundido_g > 0) ? html`<${Grafica} titulo="Metal fundido" t=${S.t} ut="s" series=${I.cuerpos.map((c, i) => ({ n: txm(c.n), c: ['#ff5d5d', '#ffb648', '#4de1ff', '#b48cff', '#7dffb0'][i % 5], y: S.fundido_g[i], m: c.fundido_g })).filter((s) => s.m > 0)} unidad="g" />` : null}
      <section class="tarj"><h3>Cada cuerpo ${I.cuerpos.some((c) => c.t_sol !== null) ? html`<${Ayuda}>Aquí el metal fundido se queda en su sitio. En el motor el gas se lo lleva: lo real es peor que esto.<//>` : null}</h3>${I.cuerpos.map((c) => html`<div class="cuerpo-res"><b>${txm(c.n)}</b><span>${txm(c.material_n)} · máx ${C(c.T_max)} a los ${fx(c.t_max, 1)} s</span>
        <span class=${c.t_sol !== null ? 'mal' : c.t_lim !== null ? 'ojo' : 'bien'}>${c.t_sol !== null ? tx`✗ empieza a fundir (${C(c.T_sol)}) a los ${fx(c.t_sol, 2)} s${c.masa_g ? tx` · hasta ${fx(c.fundido_g, c.fundido_g < 10 ? 2 : 0)} g líquidos (${fx(100 * c.fundido_g / c.masa_g, 1)} % de la pieza)` : ''}` : c.t_lim !== null ? tx`! pasa de ${C(c.T_lim)} a los ${fx(c.t_lim, 2)} s · hasta ${fx(100 * c.frac_lim, 1)} % de su masa` : tx`✓ no llega a ${C(c.T_lim)}`}</span></div>`)}</section>
    </div>
    <${ResultadoCanales} R=${R} k=${k} Grafica=${Grafica} />
    <section class="tarj"><h3>Comprobaciones</h3>
      ${chk(Math.abs(S.error[N - 1]) < 1e-6, tx`Energía: entra − sale = acumulada, con error ${Math.abs(S.error[N - 1]).toExponential(1)}`)}
      ${chk(!I.area_cad || Math.abs(I.area_mojada / I.area_cad - 1) < 0.1, tx`Área que toca el gas: ${fx(I.area_mojada, 0)} mm² en la malla${I.area_cad ? tx`, ${fx(I.area_cad, 0)} en el CAD` : ''}`)}
      ${chk(I.cuerpos.every((c) => Math.abs(c.vol / c.vol_cad - 1) < 0.02), tx`Volumen de metal: ${fx(100 * (I.cuerpos.reduce((s, c) => s + c.vol, 0) / I.cuerpos.reduce((s, c) => s + c.vol_cad, 0) - 1), 2)} % contra el CAD`)}
      ${(I.avisos || []).map((x) => html`<p class="aviso">› ${x}</p>`)}
      <p class="nota">${I.celdas.toLocaleString()} celdas de ${I.h} mm · gas de la corrida ${I.cfd.toUpperCase()} a ${fx(I.t_cfd_ms, 3)} ms (Pc ${fx(I.pc_psi, 0)} psi) · h de Bartz hasta ${fx(I.h0[1], 0)} W/m²K · ${I.t}</p></section>`;
}
