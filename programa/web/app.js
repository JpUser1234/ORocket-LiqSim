// Programa del motor: árbol a la izquierda, visor o resultados al centro, inspector a la derecha.
// Todo el cálculo lo hace el servidor local (programa/servidor.py); aquí solo se arma el estado y se dibuja.
import { html, tx, txm, nomG, idioma, ESTADO, render, useState, useEffect, useRef, useMemo, useCallback, api, fx, num, nC, COLORES, TBK, Campo, Sel, RO, Ayuda, Seg, Prog, rgb, mezcla, CASOS, casoDe, tituloCaso, gr } from './util.js';
import { Visor } from './visor.js';
import { derivar, G0, EditorGrupo, Seccion, Paso0, Paso1, Paso2, Paso3, valP, CentroMalla, mallaVieja, TarjetaEje } from './geo.js';
import { reac, llaveEq, PanelReaccion, VentanaReaccion, VentanaEjecutar, VentanaImportar } from './ventanas.js';
import { PanelTermico, CentroTermico } from './termico.js';
import { Campo3D } from './gas3d.js';
import { PanelVideos, CentroVideos } from './videos.js';
import { VentanaProyectos, peso } from './proyectos.js';
import { PanelRefri, ResultadoCanales, canalDe, colorCanal, faltaCanal } from './refri.js';

const COL_TIPO = { Plano: '#8fa3b5', Cilindro: '#6f8fa8', Cono: '#b09a7c', Toro: '#9a86b0', 'B-spline': '#7da08a', Esfera: '#a08a8a' };
const NEUTRO = [0.36, 0.42, 0.48], OSCURO = [0.17, 0.21, 0.25], GAS = [0.20, 0.42, 0.55], AMBAR = rgb('#ffb648');
const PASOS = [[tx('Importar'), 'STEP'], [tx('Volumen de gas'), tx('semilla · tapas')], [tx('Contornos'), tx('grupos · BC')], [tx('Modo y malla'), tx('2D · cuña · 3D')]];

// =================================================================================================== visor
function VisorPanel({ st, D, act }) {
  const caja = useRef(null), V = useRef(null);
  const [tip, setTip] = useState(null);
  const stRef = useRef(st); stRef.current = st;
  const DRef = useRef(D); DRef.current = D;
  useEffect(() => {
    V.current = new Visor(caja.current, {
      onPick: (h, e) => act.pick(h, e),
      onHover: (h, e) => setTip(h && e ? { h, x: e.clientX, y: e.clientY } : null),
    });
    window.__visor = V.current;
  }, []);
  useEffect(() => { if (st.modelo) V.current.setModelo(st.modelo); else V.current.limpiar(); }, [st.modelo]);
  useEffect(() => { V.current.setGas(D.cerrado ? st.gas : null); if (!D.cerrado && st.capa === 'gas') act.set({ capa: 'solido' }); }, [st.gas, D.cerrado]);
  const canal = st.sel === 'refri' ? canalDe(st) : null, vol = canal ? (st.vols || {})[canal.id] : null, colC = canal ? rgb(colorCanal((st.proy.canales || []).indexOf(canal))) : null;
  useEffect(() => { V.current.setCanal(vol && vol.estado === 'cerrado' ? vol : null); }, [vol, st.modelo]);
  useEffect(() => { if (st.sel !== 'refri' && st.capa === 'canal') act.set({ capa: 'solido' }); }, [st.sel]);
  useEffect(() => { V.current.setCapa(st.capa); }, [st.capa]);
  useEffect(() => { V.current.setAristas(st.aristas); }, [st.aristas]);
  useEffect(() => { V.current.setPluma(st.pluma); }, [st.pluma]);
  useEffect(() => { V.current.setCorte(st.corte, st.angCorte, st.desfCorte); }, [st.corte, st.angCorte, st.desfCorte]);
  useEffect(() => { V.current.setEjeVisible((st.sel === 'geo' && st.paso === 0) || st.sel === 'cfd:eje'); }, [st.sel, st.paso, st.modelo]);
  useEffect(() => { V.current.setTapas((st.proy.tapas || [])); }, [st.proy.tapas]);
  useEffect(() => { const q = canal ? canal.semilla : st.proy.semilla; V.current.setSemilla(q ? q.punto : null); }, [st.proy.semilla, canal]);
  useEffect(() => { V.current.setSeleccion(st.seleccion); }, [st.seleccion]);
  const modo = st.sel === 'geo' ? Math.min(st.paso, 2) : (st.sel.startsWith('cfd') ? 2 : 0);      // 0 tipos · 1 volumen · 2 grupos
  useEffect(() => { V.current.setSemillaVisible((st.sel === 'geo' && st.paso === 1) || st.sel === 'refri'); }, [st.sel, st.paso]);
  // rótulo de cada tapa, con su papel
  useEffect(() => {
    if (canal) { V.current.setRotulos(!st.modelo ? [] : D.tapasOn.filter((t) => !vol || !vol.mojadas || vol.mojadas['tapa:' + t.id] !== undefined).map((t) => ({ punto: t.centro, txt: nomG(t.nombre), sub: t.id === canal.entra ? tx('entra el líquido') : t.id === canal.sale ? tx('sale el líquido') : `Ø${fx(2 * t.radio)}`, color: t.id === canal.entra ? '#5c9dff' : t.id === canal.sale ? '#ff8a5c' : '#4de1ff' }))); return; }
    V.current.setRotulos(modo === 0 || !st.modelo ? [] : D.tapasOn.map((t) => {
      const id = 'tapa:' + t.id, ab = id === D.boca, g = D.grupoDe(id);
      const r = modo === 1 || !g ? [ab ? tx('boca abierta') : `Ø${fx(2 * t.radio)}`, '#4de1ff'] : ab ? [tx`${g.n} · boca abierta`, g.c] : g === D.g0 ? [tx('sin asignar · pared'), '#ffb648'] : [g.n, g.c];
      return { punto: t.centro, txt: nomG(t.nombre), sub: r[0], color: r[1] };
    }));
  }, [modo, D, st.modelo, canal, vol]);
  // colores: dependen del paso (tipo de cara, mojada o no, grupo)
  useEffect(() => {
    V.current.setColorDe((id, capa) => {
      const c = D.CF[id];
      if (canal) {
        if (c && c.tapa) return rgb(id === 'tapa:' + canal.entra ? '#5c9dff' : id === 'tapa:' + canal.sale ? '#ff8a5c' : '#4de1ff');
        if (capa === 'canal') return colC;
        if (canal.semilla && canal.semilla.cara === id && !vol) return rgb('#5cffb0');
        return vol && vol.mojadas && vol.mojadas[id] !== undefined ? mezcla(colC, NEUTRO, 0.35) : NEUTRO;
      }
      if (modo === 0) {
        if (!c) return NEUTRO;
        if (c.tapa) return rgb('#4de1ff');
        return mezcla(rgb(COL_TIPO[c.tipo] || '#8a8f96'), NEUTRO, 0.25);
      }
      if (modo === 1) {
        if (st.proy.semilla && st.proy.semilla.cara === id) return rgb('#5cffb0');
        if (c && c.tapa) return rgb('#4de1ff');
        if (capa === 'pluma') return rgb('#4de1ff');
        if (capa === 'gas') return GAS;
        return D.cerrado && D.moj[id] !== undefined ? mezcla(rgb('#4de1ff'), NEUTRO, 0.55) : NEUTRO;
      }
      const g = D.grupoDe(id);
      if (!g) return c && c.tapa ? [0.25, 0.3, 0.34] : capa === 'pluma' ? rgb('#4de1ff') : OSCURO;
      if (g !== D.g0) return rgb(g.c);
      return c && c.tapa ? mezcla(AMBAR, NEUTRO, 0.45) : capa === 'solido' ? mezcla(rgb(g.c), NEUTRO, 0.6) : GAS;
    });
  }, [modo, D, st.proy.semilla, canal, vol]);

  const M = st.modelo;
  const t = tip && tip.h ? D.CF[tip.h.id] : null;
  const g = tip && tip.h ? D.grupoDe(tip.h.id) : null;
  const subir = (f) => f && act.importar(f);
  const [encima, setEncima] = useState(false);
  return html`<div class="visor brk" ref=${caja}
      onDragOver=${(e) => { e.preventDefault(); setEncima(true); }} onDragLeave=${() => setEncima(false)}
      onDrop=${(e) => { e.preventDefault(); setEncima(false); subir(e.dataTransfer.files[0]); }}>
    ${M ? html`<div class="vbar">
      <${Seg} opts=${[tx('Iso'), tx('Lado'), tx('Frente'), tx('Atrás')]} v=${-1} on=${(i) => window.__visor.vista(['iso', 'lado', 'frente', 'atras'][i])} />
      <${Seg} opts=${[tx('Sólido'), tx('Gas')]} v=${st.capa === 'gas' ? 1 : 0} on=${(i) => (i === 1 && !D.cerrado ? act.aviso(tx('Todavía no hay un volumen de gas cerrado.')) : act.set({ capa: i ? 'gas' : 'solido' }))} />
      ${st.capa === 'gas' && D.cerrado && st.gas.visor_rec ? html`<${Seg} opts=${[tx('Pluma')]} v=${st.pluma ? 0 : -1} on=${() => act.set({ pluma: !st.pluma })} />` : null}
      <${Seg} opts=${[tx('Corte')]} v=${st.corte ? 0 : -1} on=${() => act.set({ corte: !st.corte, desfCorte: 0 })} />
      ${st.corte ? html`<input type="range" min="-90" max="90" step="5" value=${st.angCorte} style="width:120px" onInput=${(e) => act.set({ angCorte: +e.target.value, desfCorte: 0 })} title="giro del plano de corte alrededor del eje" />` : null}
      <${Seg} opts=${[tx('Aristas')]} v=${st.aristas ? 0 : -1} on=${() => act.set({ aristas: !st.aristas })} />
    </div>` : null}
    ${!M && !st.sinModelo && !st.ocupado ? html`<div class="vacio"><div class=${'soltar' + (encima ? ' encima' : '')}>
        <span class="lab">Geometría del motor</span>
        <b style="font-size:18px;letter-spacing:.08em">ARRASTRA AQUÍ UN .STEP</b>
        <span class="mono" style="font-size:12px;color:var(--txt3)">Un solo archivo, en una pieza o en varias.</span>
        <div class="fila"><label class="tb pri" style="cursor:pointer">Elegir archivo…<input type="file" accept=".step,.stp,.STEP,.STP" style="display:none" onChange=${(e) => subir(e.target.files[0])} /></label>
          <button class="tb" onClick=${() => act.importarDemo()}>Motor de prueba</button></div></div></div>` : null}
    ${t && tip ? html`<div class="tip" style=${`left:${Math.min(tip.x - caja.current.getBoundingClientRect().left + 14, caja.current.clientWidth - 300)}px;top:${tip.y - caja.current.getBoundingClientRect().top + 14}px`}>
      <b>${D.nombre(tip.h.id)}</b>${g ? html` · <span style=${'color:' + g.c}>${g.n}</span>` : null}<br />${t.desc}<br />${fx(t.area, 1)} mm²</div>` : null}
    ${M && modo === 2 && D.cerrado ? html`<div class="leyenda">${[...D.grupos, ...(D.gRec === D.aire && D.moj.recinto !== undefined ? [D.aire] : [])].filter((q) => D.carasDe(q).length).map((q) => html`<span><i style=${'background:' + (q === D.g0 && st.capa === 'gas' ? '#4f8fb0' : q.c)}></i>${q.n}</span>`)}</div>` : null}
    ${M ? html`<div class="vpie"><span>${(st.picking || '').startsWith('canal:') ? tx('Clic en una cara de dentro del canal (usa Corte para verla) · Esc cancela') : st.picking === 'semilla' ? tx('Clic en una cara de la cavidad para poner la semilla · Esc cancela') : st.sel === 'geo' && st.paso === 2 ? tx('Clic en una tapa o cara: suma o quita · Esc limpia') : tx('Arrastra: girar · rueda: zoom · clic derecho: mover')}</span>
      ${D.cerrado ? html`<span class="ok">gas del motor ${fx(st.gas.volumen / 1000, 1)} cm³${st.gas.volumen_recinto && st.pluma && st.capa === 'gas' ? tx` · pluma ${fx(st.gas.volumen_recinto / 1000, 0)} cm³` : ''}</span>` : null}
      <span style="margin-left:auto">${st.seleccion.length ? tx`${nC(st.seleccion.length)} elegida${st.seleccion.length > 1 ? 's' : ''}` : ''}</span></div>` : null}
    ${st.ocupado ? html`<${Ocupado} o=${st.ocupado} act=${act} />` : null}
    ${!M && !st.ocupado && st.sinModelo ? html`<div class="vacio"><div class="soltar"><span class="lab">El modelo no se cargó</span><b style="font-size:16px">${st.sinModelo}</b>
      <span class="mono" style="font-size:12px;color:var(--txt3)">El proyecto está abierto y sus tapas y grupos siguen guardados.</span>
      <div class="fila"><button class="tb pri" onClick=${() => act.cargar()}>Leer el STEP otra vez</button><label class="tb" style="cursor:pointer">Importar otro .step…<input type="file" accept=".step,.stp,.STEP,.STP" style="display:none" onChange=${(e) => subir(e.target.files[0])} /></label></div></div></div>` : null}
  </div>`;
}

// Pantalla de carga: en qué va gmsh, cuánto lleva y un botón para cortarlo. Nunca hay que matar el programa.
function Ocupado({ o, act }) {
  const [e, setE] = useState(null);
  const [t0] = useState(Date.now());
  const [, tic] = useState(0);
  useEffect(() => {
    let vivo = true;
    const f = async () => { try { const r = await api('/api/ocupado'); if (vivo) setE(r.tarea); } catch (x) { /* el servidor está ocupado o es viejo */ } if (vivo) tic((n) => n + 1); };
    f(); const k = setInterval(f, 700);
    return () => { vivo = false; clearInterval(k); };
  }, []);
  const seg = Math.round((Date.now() - t0) / 1000);
  return html`<div class="ocupado"><div role="status"><span class="lab">${o.t || tx('Trabajando')}<span style="margin-left:auto">${seg} s</span></span><span>${o.msg}</span>
    <span class="ahora">${e ? `› ${txm(e.nombre)}${e.msg ? ': ' + e.msg : ''}` : tx('› esperando al servidor')}</span><${Prog} />
    ${e && e.fusionando ? html`<span class="nota">Si hay roscas modeladas puede no terminar. Sin unirlos se ve el modelo, pero no se puede sacar el gas.</span>` : null}
    ${e ? html`<div class="fila">${e.fusionando ? html`<button class="tb chico" onClick=${() => act.cortar('fusion')}>Seguir sin unirlos</button>` : null}
      <button class="tb chico peligro" onClick=${() => act.cortar()}>Cancelar</button></div>` : null}</div></div>`;
}

// =================================================================================================== gráficas
function Grafica({ titulo, t, series, unidad, alto = 150, ref0, ut = 'ms', et = 't' }) {
  const [hx, setHx] = useState(null);
  if (!t || t.length < 2) return html`<div class="imgbox"><span class="lab">${titulo}</span><p class="nota">Sin datos todavía.</p></div>`;
  const W = 600, H = alto, m = { l: 46, r: 10, t: 10, b: 20 };
  const ys = series.flatMap((s) => s.y.filter((v) => isFinite(v)));
  if (ref0 !== undefined) ys.push(ref0);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const t0 = t[0], t1 = t[t.length - 1];
  const X = (v) => m.l + (v - t0) / (t1 - t0 || 1) * (W - m.l - m.r), Y = (v) => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);
  const k = hx === null ? null : t.reduce((b, v, i) => (Math.abs(v - hx) < Math.abs(t[b] - hx) ? i : b), 0);
  const mover = (e) => { const r = e.currentTarget.getBoundingClientRect(); const x = (e.clientX - r.left) / r.width * W; setHx(t0 + (x - m.l) / (W - m.l - m.r) * (t1 - t0)); };
  return html`<div class="imgbox"><div class="fila"><span class="lab">${titulo}</span>
      ${series.length > 1 ? series.map((s) => html`<span class="mono" style="font-size:11px;color:var(--txt3);display:flex;gap:5px;align-items:center"><span style=${'display:inline-block;width:14px;height:2px;background:' + s.c}></span>${s.n}</span>`) : null}
      <span class="mono" style="margin-left:auto;font-size:11px;color:var(--txt2)">${k !== null ? `${et} ${fx(t[k], 3)} ${ut} · ` + series.map((s) => `${series.length > 1 ? s.n + ' ' : ''}${fx(s.y[k], 3)}`).join(' · ') + ' ' + unidad : `${series.length === 1 ? fx(series[0].y[series[0].y.length - 1], 3) + ' ' + unidad : unidad}`}</span></div>
    <svg viewBox=${`0 0 ${W} ${H}`} style="width:100%;height:auto;display:block" onMouseMove=${mover} onMouseLeave=${() => setHx(null)}>
      ${[0, 0.5, 1].map((f) => { const v = lo + f * (hi - lo); return html`<line x1=${m.l} x2=${W - m.r} y1=${Y(v)} y2=${Y(v)} stroke="rgba(77,225,255,.08)" /><text x=${m.l - 6} y=${Y(v) + 4} fill="#7f93a3" font-size="10" text-anchor="end" font-family="JetBrains Mono,monospace">${Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2)}</text>`; })}
      ${ref0 !== undefined ? html`<line x1=${m.l} x2=${W - m.r} y1=${Y(ref0)} y2=${Y(ref0)} stroke="#3d5566" stroke-dasharray="4 4" />` : null}
      <text x=${m.l} y=${H - 4} fill="#7f93a3" font-size="10" font-family="JetBrains Mono,monospace">${fx(t0, 3)} ${ut}</text>
      <text x=${W - m.r} y=${H - 4} fill="#7f93a3" font-size="10" text-anchor="end" font-family="JetBrains Mono,monospace">${fx(t1, 3)} ${ut}</text>
      ${series.map((s) => html`<polyline fill="none" stroke=${s.c} stroke-width="2" stroke-linejoin="round" points=${s.y.map((v, i) => `${X(t[i]).toFixed(1)},${Y(v).toFixed(1)}`).join(' ')} />`)}
      ${k !== null ? html`<line x1=${X(t[k])} x2=${X(t[k])} y1=${m.t} y2=${H - m.b} stroke="#bfeefa" stroke-width="1" opacity=".5" />${series.map((s) => html`<circle cx=${X(t[k])} cy=${Y(s.y[k])} r="4" fill=${s.c} stroke="#05080d" stroke-width="2" />`)}` : null}
    </svg></div>`;
}

const ESCALAS = { T: [tx('Temperatura'), 'K', 'linear-gradient(90deg,#000004,#57106e,#bc3754,#f98e09,#fcffa4)'], p: [tx('Presión'), 'psi', 'linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)'],
  M: ['Mach', '', 'linear-gradient(90deg,#0d0887,#7e03a8,#cc4778,#f89540,#f0f921)'], Y: [tx('Fracción de productos'), '', 'linear-gradient(90deg,#00224e,#3a486b,#7c7b78,#bcaf6f,#fee838)'],
  G: [tx('Giro alrededor del eje'), 'm/s', 'linear-gradient(90deg,#3b4cc0,#8db0fe,#dddddd,#f49a7b,#b40426)'] };
const CAMPOS_VER = [['T', 'T'], ['p', 'p'], ['M', 'Mach'], ['Y', tx('Productos')], ['G', tx('Giro')]];

// vista: null = solo los cortes; si no, { v: 0 en 3D · 1 en cortes, on, hijo: el visor }
function Campo2D({ info, src, campo, setCampo, t, vista }) {
  const [nom, un, grad] = ESCALAS[campo];
  const rg = info.rangos[campo], hay = CAMPOS_VER.filter((x) => info.rangos[x[0]]);      // las corridas viejas no guardaron el giro
  const en3d = vista && vista.v === 0;
  return html`<div class="imgbox">
    <div class="fila">${vista ? html`<${Seg} opts=${['3D', tx('Cortes')]} v=${vista.v} on=${vista.on} />` : null}
      <span class="lab rot">${en3d ? html`<span>${nom} · t ${fx(t, 3)} ms</span><${Ayuda}>Arrastra para girar, rueda para acercar. «Mitad» y «Cuarto» abren el motor a lo largo del eje; «A través» lo corta de lado a lado. «Volumen» dibuja el chorro entero, y con «Sin corte» también el gas de dentro: lo frío, lento, sin girar o sin reaccionar se ve transparente. La barra de al lado lo hace más o menos denso.${(info.liquidos || []).some(Boolean) ? tx(' Lo blanco son gotas de líquido.') : ''}<//>` : html`<span>${nom} · ${{ '3d': tx('cortes 3D'), cuna: tx`cuña de ${gr(info.angulo || 0)}, vuelta completa` }[casoDe(info)] || (info.plano ? tx`corte plano a θ ${gr(info.plano.theta)}` : tx('corte meridiano (espejado)'))} · t ${fx(t, 3)} ms</span><${Ayuda}>${info.vista ? info.vista : info.plano ? tx`El plano entero, sin espejo${info.voltear ? tx('; entradas a la izquierda') : ''}.` : info.voltear ? tx('Entradas a la izquierda; el eje es la línea horizontal del centro.') : tx('El eje es la línea horizontal del centro.')} Lo transparente es sólido o está fuera del gas.${(info.liquidos || []).some(Boolean) ? tx(' Los puntos blancos son gotas de líquido.') : ''}<//>`}</span>
      <div style="margin-left:auto"><${Seg} opts=${hay.map((x) => x[1])} v=${hay.findIndex((x) => x[0] === campo)} on=${(i) => setCampo(hay[i][0])} /></div></div>
    ${en3d ? vista.hijo : html`<div style="background:#05080d;border:1px dashed rgba(77,225,255,.12);padding:6px"><img src=${src} style="width:100%;image-rendering:auto;display:block" alt=${nom} /></div>`}
    <div class="fila mono" style="font-size:11px;color:var(--txt3);flex-wrap:nowrap"><span>${fx(rg[0], rg[1] > 50 ? 0 : 1)} ${un}</span>
      <div style=${'flex:1;height:8px;background:' + grad}></div><span>${fx(rg[1], rg[1] > 50 ? 0 : 1)} ${un}</span></div>
  </div>`;
}

// =================================================================================================== CFD
const corriendo = (st, caso) => (st.trabajos || []).some((t) => t.tipo === 'cfd' && t.estado === 'corriendo' && t.proyecto === st.proyecto && t.dim === caso);
function CentroCFD({ st, act, caso }) {
  const K = CASOS[caso], R = st.resultado && st.resultado[K.sal];
  const malla = st.resultado && st.resultado[K.malla];
  const [pedido, setCampo] = useState('T'), [v3, setV3] = useState(1);
  if (!R) return html`<div class="imgbox" style="padding:20px;gap:12px"><span class="lab">CFD · ${tituloCaso(caso, { corte: st.proy.corte2d })}</span>
    <p class="nota">Todavía no hay corridas. Pasos: cerrar el gas → contornos → mallar ${K.corto} → Ejecutar.</p>
    ${malla ? html`<img src=${`/api/archivo?ruta=${K.malla}.png&t=${malla.t}`} style="width:100%" alt="Malla" />` : null}</div>`;
  const I = R.info, S = R.serie;
  const n = S.t_ms.length - 1, campo = I.rangos[pedido] ? pedido : 'T';
  const md = Object.entries(S.mdot);
  const contC = Object.fromEntries((I.contornos || []).map((c) => [c.n, c.c]));
  return html`
    <${Campo2D} info=${I} src=${`/api/archivo?ruta=${K.sal}/vivo_${campo}.png&t=${n}`} campo=${campo} setCampo=${setCampo} t=${S.t_ms[n]}
      vista=${{ v: v3, on: setV3, hijo: v3 ? null : html`<${Campo3D} st=${st} caso=${caso} dim=${K.dim} n=${n} N=${n + 1} campo=${campo} corre=${corriendo(st, caso)} />` }} />
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px">
      <${Grafica} titulo="Presión de cámara y de alimentación" t=${S.t_ms} series=${[{ n: tx('cámara'), c: '#bfeefa', y: S.pc_psi }, ...Object.entries({ ...(S.p_entrada || {}), ...((S.liquido || {}).p_alim || {}) }).map(([k, v], i) => ({ n: k, c: contC[k] || COLORES[(i + 1) % COLORES.length], y: v }))]} unidad="psi" />
      <${Grafica} titulo=${S.mdot_boca ? tx('Empuje en la boca') : tx('Empuje en las salidas')} t=${S.t_ms} series=${[{ n: 'F', c: '#ffb648', y: S.empuje_N }]} unidad="N" />
      <${Grafica} titulo="Caudal por contorno (+ entra)" t=${S.t_ms} series=${(S.mdot_boca ? [...md.filter(([k]) => (I.contornos.find((c) => c.n === k) || {}).t !== 'out'), [tx('boca'), S.mdot_boca.map((v) => -v)]] : md).map(([k, v], i) => ({ n: k, c: contC[k] || (k === 'boca' ? '#4de1ff' : COLORES[(i + 1) % COLORES.length]), y: v }))} unidad="kg/s" ref0=${0} />
      ${S.liquido ? html`<${Grafica} titulo="Líquido: lo que se evapora y lo que escapa" t=${S.t_ms} series=${[{ n: tx('se evapora'), c: '#8fdcff', y: S.liquido.evapora_kgs }, { n: tx('escapa sin evaporar'), c: '#ff8a5c', y: S.liquido.escape_kgs }]} unidad="kg/s" ref0=${0} />` : null}
      <${Grafica} titulo="Temperatura máxima" t=${S.t_ms} series=${[{ n: tx('Tmax'), c: '#ff8a5c', y: S.Tmax }]} unidad="K" />
    </div>`;
}

function PanelCFD({ st, D, act, caso }) {
  const aj = st.proy.ajustes || {}, K = CASOS[caso], d3 = caso !== '2d';
  const c = act.ajustesCFD(caso);
  const setT = (o) => (K.aj ? act.setProy({ ajustes: { ...aj, [K.aj]: { ...(aj[K.aj] || {}), ...o } } }) : setC(o));
  const setC = (o) => act.setProy({ ajustes: { ...aj, cfd: { ...(aj.cfd || {}), ...o } } });
  const mio = (t) => t.tipo === 'cfd' && t.proyecto === st.proyecto && t.dim === caso;
  const tr = (st.trabajos || []).find((t) => mio(t) && t.estado === 'corriendo');
  const ult = (st.trabajos || []).find(mio);
  const R = st.resultado && st.resultado[K.sal];
  const m2 = st.resultado && st.resultado[K.malla];
  const S = R && R.serie, I = R && R.info;
  const rx = reac(st), vieja = m2 && D.cerrado ? mallaVieja(m2, st, D) : null;
  const impide = D.probs[0] || (vieja ? tx`${vieja}: vuelve a mallar ${K.en}.` : null) || (rx.P && !rx.P.cfd_ok ? `${rx.P.nombre}: ${rx.P.nota_cfd}` : null);
  const k = S ? S.t_ms.length - 1 : -1;
  const entra = S ? Object.entries(S.mdot).reduce((s, [n, v]) => s + Math.max(0, v[k]), 0) : 0;
  const Lq = S && S.liquido, entraL = Lq ? (I.liquido || []).reduce((s, q) => s + Math.max(0, (S.mdot[q.n] || [])[k] || 0), 0) : 0;
  const sale = (!S ? 0 : S.mdot_boca ? S.mdot_boca[k] : Object.entries(S.mdot).reduce((s, [n, v]) => s + Math.max(0, -v[k]), 0)) + (Lq ? Lq.escape_kgs[k] : 0);      // con pluma, lo que cruza la boca
  const chk = (b, t) => html`<div class="chk"><i style=${'color:' + (b === null ? 'var(--txt4)' : b ? 'var(--ok)' : 'var(--aviso)')}>${b === null ? '·' : b ? '✓' : '!'}</i><span>${t}</span></div>`;
  const pasosN = I && I.dt_ns ? (num(c.t_fin_ms, 1) * 1e-3) / (I.dt_ns * 1e-9) : null;
  return html`
  <section class="tarj act"><h3>${tituloCaso(caso, { corte: m2 ? m2.corte : st.proy.corte2d, angulo: m2 && m2.angulo })}</h3>
    ${!m2 ? html`<p class="aviso">Falta la malla (Geometría → Modo y malla → Mallar ${K.corto}).</p>` : html`<div class="kv"><span>Malla</span><span>${m2.adaptativa ? tx`adaptativa · de ${m2.adaptativa.h_min} a ${m2.adaptativa.h_max} mm` : `${d3 ? m2.n.join(' × ') : `${m2.nx} × ${m2.nr}`} · h ${m2.h} mm`} · ${m2.fluido.toLocaleString()} celdas</span><span>Mallada</span><span>${m2.t}</span><span>Reacción</span><span>${rx.P ? rx.P.nombre : rx.clave} · O/F ${rx.of} <a href="#" onClick=${(e) => { e.preventDefault(); act.set({ ventana: 'reaccion' }); }}>editar</a></span></div>`}
    <div class="campos"><${Campo} l="Tiempo a simular (ms)" v=${c.t_fin_ms} on=${(x) => setT({ t_fin_ms: x })} /><${Campo} l="Guardar cada (ms)" a="Cada cuánto se guarda un cuadro. Más seguido = videos más fluidos y más disco." v=${c.dt_guardar_ms} on=${(x) => setT({ dt_guardar_ms: x })} />
      <${Campo} l="CFL" a="El largo de cada paso de tiempo. Más chico = más estable y más lento. Bájalo solo si la corrida se rompe." v=${c.cfl} on=${(x) => setC({ cfl: x })} /><${Campo} l="Mezcla turbulenta D_t (m²/s)" a="Cuánto mezclan los remolinos más chicos que una celda. Si es muy bajo, los chorros tardan en mezclarse y sale gas sin quemar." v=${c.d_turb} on=${(x) => setC({ d_turb: x })} /><${Sel} l="Estado inicial" a="«Cámara llena» llega antes al estado estable; «Todo aire» arranca en frío." v=${c.inicial} opts=${[{ v: 'camara', n: tx('Cámara llena de productos') }, { v: 'aire', n: tx('Todo aire (arranque en frío)') }]} on=${(x) => setC({ inicial: x })} />
      ${d3 ? html`<${Sel} l="Precisión" v=${c.precision} opts=${[{ v: '64', n: tx('float64 (recomendada)') }, { v: '32', n: tx('float32 (~2× rápida en GPU)') }]} on=${(x) => setT({ precision: x })} />
        <${Sel} l="Guardar en cada cuadro" a="Con todo el volumen, el visor 3D puede cortar cada cuadro por donde quieras. Con solo los cortes ocupa unas 10 veces menos." v=${String(c.volumen)} opts=${[{ v: '1', n: tx('Todo el volumen') }, { v: '0', n: tx('Solo los cortes') }]} on=${(x) => setT({ volumen: x })} />` : null}</div>
    ${d3 && m2 && String(c.volumen) !== '0' ? html`<${RO} l="Espacio en disco, hasta" v=${`~${peso(6 * m2.fluido * (num(c.t_fin_ms, 1) / Math.max(num(c.dt_guardar_ms, 0.025), 1e-6) + 1))}`} ancho />` : null}
    ${caso === '3d' && m2 && m2.adaptativa ? html`<label class="casilla"><input type="checkbox" checked=${!!c.seguir} onChange=${(e) => setT({ seguir: e.target.checked })} /><span class="rot"><span>La malla sigue al flujo</span><${Ayuda}>Parte celdas donde el gas cambia de golpe (llama, choques, chorros) y las junta donde ya no. Más celdas = más lento: empieza sin esta opción.<//></span></label>
      ${c.seguir ? html`<div class="campos"><${Sel} l="Partir hasta" v=${String(num(c.seguir_mm, m2.h / 2))} opts=${[1, 2, 4].map((q) => ({ v: String(m2.h / q), n: `${m2.h / q} mm` }))} on=${(x) => setT({ seguir_mm: x })} /></div>
        ` : null}` : null}
    <label class="casilla"><input type="checkbox" checked=${!!c.parar} onChange=${(e) => setC({ parar: e.target.checked })} /><span>Parar antes si el motor ya está estable (±1 %)</span></label>
    ${d3 && m2 && I && I.pasos ? html`<${RO} l=${tx`Tiempo estimado (con el ritmo de la última corrida${I.dispositivo && I.dispositivo !== 'cpu' ? tx(', en GPU') : ''})`} v=${`~${fx((I.s_paso || I.seg / I.pasos) * pasosN * m2.fluido / I.celdas / 60, 0)} min`} ancho />` : null}
    ${pasosN ? html`<${RO} l="Pasos estimados (con el Δt de la última corrida)" v=${Math.round(pasosN).toLocaleString()} ancho />` : null}
    <div class="fila">${tr ? html`<button class="tb peligro" onClick=${() => act.cancelar(tr.id)}>Cancelar</button>` : html`<button class="tb pri" disabled=${!m2 || !!impide} onClick=${() => act.set({ ventana: 'ejecutar:' + caso })}>Ejecutar…</button>`}
      ${R && !tr ? html`<button class="tb" disabled=${!!impide} onClick=${() => act.lanzarCFD(true, caso)}>Continuar ${c.t_fin_ms} ms más</button>` : null}</div>
    ${impide && m2 ? html`<p class="error">✗ ${impide}</p>` : null}${D.avisos.map((p) => html`<p class="aviso">› ${p}</p>`)}
    ${(m2 && m2.fuera || []).map((q) => html`<p class="aviso">› «${q.n}»: ${q.tapa} no pasa por el corte, en esta corrida no existe.</p>`)}
    ${tr ? html`<div class="res" style="border-left-color:var(--cian)"><span class="mono" style="font-size:12px">${tr.progreso.msg || tx('arrancando…')}</span><${Prog} f=${tr.progreso.frac ?? null} /></div>` : null}
  </section>
  ${S ? html`<section class="tarj"><h3>Último instante · t ${fx(S.t_ms[k], 3)} ms <${Ayuda}>La Pc se mide en el gas lento de la cámara. Empuje e Isp valen cuando lo que entra iguala a lo que sale; antes, la cámara todavía se llena o se vacía.${caso === 'cuna' ? tx` Se calculó en ${gr(I.angulo)}, pero caudales, masa y empuje ya son los de la vuelta completa.` : ''}<//></h3>
    ${I.plano ? html`<p class="aviso">› Corte plano a θ ${gr(I.plano.theta)} con ${fx(I.plano.prof, 1)} mm de fondo: su Pc, su Mach y su empuje no son los del motor redondo.</p>` : null}
    <div class="kv"><span>Pc (gas quemado lento)</span><span>${fx(S.pc_psi[k], 1)} psi</span>
      ${Object.entries({ ...(S.p_entrada || {}), ...((Lq || {}).p_alim || {}) }).map(([n, v]) => html`<span>p alimentación ${n}</span><span>${fx(v[k], 1)} psi · ΔP ${fx(v[k] - S.pc_psi[k], 1)} psi</span>`)}<span>Empuje</span><span>${fx(S.empuje_N[k], 1)} N</span>
      <span>ṁ entra · sale</span><span>${fx(entra, 3)} · ${fx(sale, 3)} kg/s</span><span>Isp aprox.</span><span>${entra > 0 ? fx(S.empuje_N[k] / (entra * 9.80665), 0) + ' s' : '—'}</span>
      ${S.Q_pared_kW ? html`<span>Calor a la pared</span><span>${fx(S.Q_pared_kW[k], 1)} kW</span><span>Rozamiento</span><span>${fx(S.F_roce_N[k], 1)} N</span>` : null}<span>T máx · Mach máx</span><span>${fx(S.Tmax[k], 0)} K · ${fx(S.Mmax[k], 2)}</span>
      ${S.wmax && S.wmax[k] > 0 ? html`<span>Giro máx |u_θ|</span><span>${fx(S.wmax[k], 1)} m/s</span>` : null}<span>Sin quemar</span><span>${fx(S.sin_quemar_g[k], 3)} g de reactivos en el dominio</span>
      ${Lq ? html`<span>Líquido en vuelo</span><span>${fx(Lq.liquido_g[k], 3)} g · gotas D32 ${fx(Lq.d32_um[k], 0)} µm</span><span>Líquido que se evapora</span><span>${fx(Lq.evapora_kgs[k], 3)} de ${fx(entraL, 3)} kg/s</span>
        <span>Escapa sin evaporar</span><span>${fx(Lq.escape_kgs[k], 4)} kg/s · ${entraL > 0 ? fx(100 * Lq.escape_kgs[k] / entraL, 1) : '—'} %</span>` : null}
      <span>Tc del equilibrio</span><span>${fx(I.Tc, 0)} K (${I.reaccion_n || 'E85 + N₂O'}, O/F ${I.of})</span><span>Δt · pasos</span><span>${fx(I.dt_ns, 1)} ns · ${(I.pasos || 0).toLocaleString()} en ${fx(I.seg, 0)} s</span></div>
    ${chk(I.residuo_equilibrio < (I.tol_equilibrio || 1e-10), tx`Equilibrio de presiones: residuo ${I.residuo_equilibrio.toExponential(1)}`)}
    ${chk(entra > 0 ? Math.abs(entra - sale) / entra < 0.01 : null, tx`Régimen: ṁ que entra ≈ ṁ que sale (${entra > 0 ? fx(100 * (sale - entra) / entra, 1) : '—'} %)`)}
    ${I.regimen ? chk(I.regimen.ok, tx`${I.regimen.ok ? tx('Estable') : tx('Aún no es estable')}: en ${fx(I.regimen.t_residencia_ms, 2)} ms, desbalance medio ${fx(100 * I.regimen.desbalance, 1)} % · deriva de la Pc ${fx(100 * I.regimen.deriva, 1)} %`) : null}
    ${S.M_aire[k] > 0 ? chk(S.M_aire[k] < 0.5, tx`Aire lejano: Mach máx ${fx(S.M_aire[k], 2)}${S.M_aire[k] < 0.5 ? '' : tx(' (alto: agranda el recinto)')}`) : null}
  </section>` : null}
  ${ult ? html`<section class="tarj"><h3>Registro</h3><pre class="mono" style="margin:0;max-height:220px;overflow:auto;font-size:10.5px;line-height:1.45;color:var(--txt3);white-space:pre-wrap">${ult.log}</pre></section>` : null}`;
}

function PanelIni({ st, act }) {
  const aj = st.proy.ajustes || {};
  const c = { inicial: 'camara', ...(aj.cfd || {}) };
  const r = reac(st);
  return html`<section class="tarj act"><h3>Estado inicial <${Ayuda}>«Cámara llena» arranca con gas caliente y quieto a la presión de abajo: llega antes al estado estable. «Todo aire» arranca en frío.<//></h3>
    <${Seg} opts=${[tx('Cámara llena de productos'), tx('Todo aire')]} v=${c.inicial === 'aire' ? 1 : 0} on=${(i) => act.setProy({ ajustes: { ...aj, cfd: { ...c, inicial: i ? 'aire' : 'camara' } } })} />
    <${RO} l="Presión inicial (la Pc de referencia de Reacción)" v=${r.pc_psi + ' psi'} />
  </section>`;
}

function PanelGrupoCFD({ st, D, act, gid }) {
  const G = D.grupos, g = G.find((x) => x.id === gid);
  if (!g) return html`<p class="aviso">Ese grupo ya no existe.</p>`;
  const editar = (o) => act.setProy({ grupos: G.map((x) => (x.id === g.id ? { ...x, ...o } : x)) });
  return html`<section class="tarj act"><h3><span class="dot" style=${'background:' + g.c}></span>${g.n} <span class="mono" style="margin-left:auto;font-size:11px;color:var(--txt3);letter-spacing:0">${TBK[g.t].n}</span></h3>
    <div class="kv"><span>Caras</span><span>${nC(D.carasDe(g).length)} · ${fx(D.areaDe(D.carasDe(g)), 1)} mm²</span></div>
    <${EditorGrupo} g=${g} D=${D} cambiar=${editar} />
    <button class="tb chico" style="align-self:flex-start" onClick=${() => act.set({ sel: 'geo', paso: 2, gA: g.id })}>Editar sus caras en Contornos</button></section>`;
}

function Resultados({ st, act }) {
  const Z = st.resultado || {};
  const [dim, setDim] = useState(null);
  const hay = Object.keys(CASOS).filter((q) => Z[CASOS[q].sal]), caso = hay.includes(dim) ? dim : hay[0] || '2d', K = CASOS[caso], d3 = caso !== '2d';
  const R = Z[K.sal];
  const [n, setN] = useState(null);
  const [pedido, setCampo] = useState('T');
  const [play, setPlay] = useState(false);
  const [v3, setV3] = useState(0), visto = useRef(-1);
  const N = R ? R.serie.t_ms.length : 0;
  const k = n === null ? N - 1 : Math.min(n, N - 1);
  useEffect(() => {
    if (!play || !N) return;
    // en 3D se espera a que el cuadro esté dibujado antes de pasar al siguiente
    const id = setInterval(() => setN((x) => (x === null ? 0 : v3 === 0 && visto.current !== x ? x : (x + 1) % N)), 180);
    return () => clearInterval(id);
  }, [play, N, v3]);
  const campo = R && R.info.rangos[pedido] ? pedido : 'T';
  if (!R) return html`<div class="imgbox" style="padding:20px"><span class="lab">Resultados</span><p class="nota">Todavía no hay corridas en este proyecto.</p></div>`;
  return html`${hay.length > 1 ? html`<div class="fila"><${Seg} opts=${hay.map((q) => CASOS[q].n)} v=${hay.indexOf(caso)} on=${(i) => { setDim(hay[i]); setN(null); }} /></div>` : null}
    <${Campo2D} info=${R.info} src=${`/api/cuadro?dim=${K.dim}&n=${k}&campo=${campo}&v=${N}`} campo=${campo} setCampo=${setCampo} t=${R.serie.t_ms[k]}
      vista=${{ v: v3, on: setV3, hijo: v3 ? null : html`<${Campo3D} key=${caso} st=${st} caso=${caso} dim=${K.dim} n=${k} N=${N} campo=${campo} corre=${corriendo(st, caso)} alMostrar=${(q) => { visto.current = q; }} />` }} />
    <div class="imgbox"><div class="fila"><button class="tb chico" onClick=${() => setPlay(!play)}>${play ? tx('Pausa') : tx('Reproducir')}</button>
      <input type="range" min="0" max=${N - 1} value=${k} style="flex:1" onInput=${(e) => { setPlay(false); setN(+e.target.value); }} />
      <span class="mono" style="font-size:11px;color:var(--txt3)">cuadro ${k + 1} / ${N}</span><${Ayuda}>Cada cuadro es un instante guardado de la corrida. Para verlos en 3D o compartirlos: Render → Videos.<//></div></div>`;
}

// =================================================================================================== árbol y app
function Arbol({ st, D, act }) {
  const N = (id, txt, et, extra = {}) => html`<button class=${'nodo' + (st.sel === id ? ' on' : '') + (extra.hijo ? ' hijo' : '')} onClick=${() => act.set({ sel: id })}>
    ${extra.c ? html`<span class="pt" style=${'background:' + extra.c}></span>` : null}<span>${txt}</span>${et ? html`<span class="et">${et}</span>` : null}</button>`;
  const M = st.modelo;
  return html`<nav class="izq arbol">
    <h4>Geometría</h4>
    ${N('geo', tx('Motor'), M ? (D.cerrado ? tx('gas ✓') : tx('gas ✗')) : tx('vacío'))}
    <h4>Reacción</h4>${N('reac', reac(st).P ? reac(st).P.nombre : reac(st).clave, 'O/F ' + reac(st).of)}
    <h4>CFD · JAX</h4>
    ${[['cfd', '2d'], ['cfd:cuna', 'cuna'], ['cfd:3d', '3d']].map(([id, q]) => { const R = st.resultado && st.resultado[CASOS[q].sal];
      return N(id, CASOS[q].n, (st.trabajos || []).some((t) => t.tipo === 'cfd' && t.estado === 'corriendo' && t.proyecto === st.proyecto && t.dim === q) ? tx('corriendo') : R ? fx(R.info.t_ms, q === '2d' ? 2 : 3) + ' ms' : ''); })}
    ${N('cfd:ini', tx('Estado inicial'), '', { hijo: true, c: '#3d5566' })}
    ${D.grupos.map((g) => N('cfd:g:' + g.id, g.n, TBK[g.t] ? TBK[g.t].e : g.t, { hijo: true, c: g.c }))}
    ${N('cfd:eje', tx('Eje'), !M || !M.eje ? '' : st.proy.eje ? tx('a mano') : tx('auto'), { hijo: true, c: '#3d5566' })}
    <h4>Refrigeración</h4>${N('refri', tx('Canales con líquido'), !(st.proy.canales || []).length ? '' : st.proy.canales.every((c) => c.on === false || !faltaCanal(c, st)) ? st.proy.canales.length + ' ✓' : tx('incompleto'))}
    <h4>Térmico</h4>${N('term', tx('Pared del motor'), (st.trabajos || []).some((t) => t.tipo === 'termico' && t.estado === 'corriendo' && t.proyecto === st.proyecto) ? tx('corriendo') : st.resultado && st.resultado.termico ? fx(Math.max(...st.resultado.termico.serie.T_gas), 0) + ' K' : '')}
    <h4>Render</h4>${N('render', tx('Videos'), (st.trabajos || []).some((t) => t.tipo === 'render' && t.estado === 'corriendo' && t.proyecto === st.proyecto) ? tx('corriendo') : '')}
    <h4>Resultados</h4>${N('res', tx('Campos en el tiempo'), (() => { const R = Object.values(CASOS).map((q) => (st.resultado || {})[q.sal]).find(Boolean); return R ? R.serie.t_ms.length + tx(' cuadros') : ''; })())}
  </nav>`;
}

function Top({ st, D, act }) {
  const [nuevo, setNuevo] = useState(false);
  const [nom, setNom] = useState('');
  const corr = (st.trabajos || []).filter((t) => t.estado === 'corriendo');
  return html`<header class="top">
    <div class="marca"><svg width="26" height="26" viewBox="0 0 26 26"><path d="M13 2 L24 13 L13 24 L2 13 Z" fill="none" stroke="#4de1ff" stroke-width="1.5" /><circle cx="13" cy="13" r="3" fill="#4de1ff" /></svg>
      <div><h1>Motor · CFD</h1><small>${st.proyecto ? tx('proyecto ') + st.proyecto : '—'}</small></div></div>
    <select style="width:180px" value=${st.proyecto || ''} onChange=${(e) => (e.target.value === '__nuevo' ? setNuevo(true) : act.abrir(e.target.value))}>
      ${(st.proyectos || []).map((p) => html`<option value=${p.nombre}>${p.nombre}${p.step ? '' : tx(' (vacío)')}</option>`)}<option value="__nuevo">＋ Nuevo proyecto…</option></select>
    <button class="tb chico" style="margin-left:-8px" onClick=${() => act.set({ ventana: 'proyectos' })} title="Ver cuánto ocupa cada proyecto y borrar lo que no uses">Proyectos</button>
    ${nuevo ? html`<input style="width:160px" placeholder="nombre" value=${nom} onInput=${(e) => setNom(e.target.value)} onKeyDown=${(e) => { const v = e.target.value.trim(); if (e.key === 'Enter' && v) { act.abrir(v); setNuevo(false); setNom(''); } if (e.key === 'Escape') setNuevo(false); }} />
      <button class="tb chico" onClick=${() => { if (nom.trim()) { act.abrir(nom.trim()); setNuevo(false); setNom(''); } }}>Crear</button>` : null}
    <span class="esp"></span>
    ${st.modelo ? html`<div class="stat"><b>Modelo</b>${st.modelo.archivo}</div><div class="stat"><b>Gas del motor</b>${D.cerrado ? fx(st.gas.volumen / 1000, 1) + ' cm³' : '—'}</div>` : null}
    ${corr.length ? html`<div class="stat" style="min-width:180px"><b>${corr[0].titulo}</b>${corr[0].progreso.msg || '…'}<${Prog} f=${corr[0].progreso.frac ?? null} /></div>` : null}
    <span class="mono" style="font-size:11px;color:${st.guardado === 'guardando' ? 'var(--aviso)' : 'var(--txt4)'}">${st.guardado === 'guardando' ? tx('guardando…') : st.guardado ? tx('guardado') : ''}</span>
    <div class="idioma" role="group" aria-label="Idioma">${[['es', 'Español'], ['en', 'English']].map(([k, n]) => html`<button class=${k === idioma ? 'on' : ''} lang=${k} title=${n} aria-pressed=${k === idioma} onClick=${() => k !== idioma && act.idioma(k)}>${k.toUpperCase()}</button>`)}</div>
    <button class="tb pri" onClick=${() => act.set({ sel: 'cfd' })}>Ejecutar</button>
  </header>`;
}

function Cola({ st, act }) {
  const [abierto, setAbierto] = useState(null);
  const T = st.trabajos || [];
  if (!T.length) return null;
  const col = { corriendo: 'var(--cian)', ok: 'var(--ok)', error: 'var(--mal)', cancelado: 'var(--txt4)' };
  return html`<div class="cola"><h3>Trabajos <${Ayuda}>Clic en uno para leer su registro. También se guardan en la carpeta del proyecto.<//></h3>
    ${T.slice(0, 6).map((t) => html`<div class="trab"><span class="d" style=${'background:' + col[t.estado]}></span>
      <span style="cursor:pointer" onClick=${() => setAbierto(abierto === t.id ? null : t.id)}>${t.titulo} · <span style=${'color:' + col[t.estado]}>${ESTADO[t.estado] || t.estado}</span>${t.progreso && t.progreso.msg ? ' · ' + t.progreso.msg : ''}</span>
      <span style="color:var(--txt4)">${fx(t.dur, 0)} s</span>
      ${t.estado === 'corriendo' ? html`<button class="tb chico peligro" onClick=${() => act.cancelar(t.id)}>Cancelar</button>` : html`<button class="tb chico" onClick=${() => setAbierto(abierto === t.id ? null : t.id)}>Log</button>`}
      ${abierto === t.id ? html`<pre>${t.log}</pre>` : null}</div>`)}</div>`;
}

const G = { ts: null, otra: false };   // temporizadores compartidos entre renders
const PROY0 = { archivo: null, divisiones: [], tapas: [], semilla: null, grupos: null, recinto: null, ajustes: {}, eje: null, corte2d: null, canales: null };

function App() {
  const [st, setSt] = useState({ sel: 'geo', paso: 0, modelo: null, gas: null, proy: PROY0, seleccion: [], picking: null, bordes: [], gA: null,
    cuerpos: null, capa: 'solido', pluma: true, corte: false, angCorte: 0, desfCorte: 0, aristas: true, trabajos: [], resultado: null, ocupado: null, toast: null, proyectos: [], proyecto: null,
    calculandoGas: false, gasViejo: false, sinModelo: null, porImportar: null, ventana: null, reacciones: null, eqs: {}, guardado: '' });
  const S = useRef(st); S.current = st;
  window.__app = { st: () => S.current };          // para depurar desde la consola del navegador
  // S.current se actualiza ya, sin esperar al dibujo: lo que viene después en la misma función lee el estado nuevo
  const set = useCallback((o) => { S.current = { ...S.current, ...(typeof o === 'function' ? o(S.current) : o) }; setSt(S.current); }, []);
  const D = useMemo(() => derivar(st), [st.modelo, st.gas, st.proy, st.gasViejo]);

  const aviso = (msg, mal) => { set({ toast: { msg, mal } }); clearTimeout(aviso.t); aviso.t = setTimeout(() => set({ toast: null }), mal ? 9000 : 4500); };
  const fallo = (e) => { set({ ocupado: null }); if (e.cancelado) return aviso(tx('Cancelado.')); console.error(e); aviso(String(e.message || e), true); };

  // ---------------------------------------------------------------- guardado automático
  const tGuardar = useRef(null);
  // antes de mallar o correr: que el disco tenga lo último, sin esperar al guardado automático
  const guardarYa = async () => { if (!tGuardar.current) return; clearTimeout(tGuardar.current); tGuardar.current = null; await api('/api/guardar', { nombre: S.current.proyecto, estado: S.current.proy }); set({ guardado: 'ok' }); };
  const guardar = (proy) => {
    clearTimeout(tGuardar.current);
    set({ guardado: 'guardando' });
    const nombre = S.current.proyecto;
    tGuardar.current = setTimeout(() => { tGuardar.current = null; api('/api/guardar', { nombre, estado: proy }).then(() => set({ guardado: 'ok' })).catch(fallo); }, 700);
  };
  const tGas = useRef(null);
  const setProy = (o, recalc) => {
    const proy = { ...S.current.proy, ...o };
    const tocaGas = ['tapas', 'semilla', 'recinto', 'divisiones', 'eje'].some((k) => k in o);
    // el corte del 2D plano no cambia el volumen de gas, solo la sección: se vuelve a cortar sin dar el gas por perdido
    const forma = (c) => (c ? `${num(c.theta, 0)}|${num(c.desfase, 0)}` : ''), tocaCorte = 'corte2d' in o && forma(o.corte2d) !== forma(S.current.proy.corte2d);
    set({ proy, ...(tocaGas ? { gasViejo: true } : {}) });
    if ('tapas' in o && (proy.canales || []).length) { clearTimeout(G.tc); G.tc = setTimeout(async () => { await guardarYa().catch(() => {}); act.leerCanales(); }, 400); }      // un canal cuyas tapas cambiaron deja de valer
    guardar(proy);
    if ((tocaGas || tocaCorte) && proy.semilla && recalc !== false) { clearTimeout(tGas.current); tGas.current = setTimeout(() => act.calcularGas(), 500); }
  };

  // ---------------------------------------------------------------- acciones
  const act = {
    set, aviso, setProy,
    async abrir(nombre) {
      await guardarYa().catch(() => {});
      try {
        const r = await api('/api/abrir', { nombre });
        set({ proyecto: r.nombre, modelo: null, sinModelo: null, proy: { ...PROY0, ...r.estado }, gas: null, gasViejo: false, calculandoGas: false, seleccion: [], bordes: [], picking: null, ocupado: null, sel: 'geo', paso: 0, capa: 'solido', gA: null, resultado: null, cuerpos: null, vols: {}, canalSel: null, sacando: null });
        act.leerCanales(); act.listar(); act.refrescar();
        if (r.hay_step) await act.cargar(r.mb);
      } catch (e) { fallo(e); }
    },
    // lee el STEP del proyecto abierto; si se cancela, el proyecto sigue abierto con su estado intacto
    async cargar(mb) {
      const nombre = S.current.proyecto;
      set({ sinModelo: null, ocupado: { t: tx('Proyecto ') + nombre, msg: tx`Se lee el STEP${mb ? ` (${fx(mb, 1)} MB)` : ''} y se analizan sus caras.` } });
      try {
        const r = await api('/api/modelo', {});
        if (S.current.proyecto !== nombre) return;
        const P = { ...S.current.proy, cuerpos: r.cuerpos };
        set({ proy: P, modelo: r.modelo, gas: r.gas || null, gasViejo: !!(P.semilla && !r.gas), ocupado: null, paso: r.modelo ? (r.gas ? 2 : 1) : 0, capa: r.gas ? 'gas' : 'solido' });
        if (r.modelo && !r.modelo.sin_fusionar && P.semilla && !r.gas) act.calcularGas(P);
      } catch (e) { if (S.current.proyecto !== nombre) return; set({ sinModelo: e.cancelado ? tx('Se canceló la lectura.') : tx('gmsh no pudo leerlo.') }); fallo(e); }
    },
    // borra un proyecto entero (partes = 'todo') o parte de sus datos; si era el abierto, pasa al más reciente
    async borrar(nombre, partes) {
      await guardarYa().catch(() => {});         // que nada quede por escribirse después en esa carpeta
      if (partes === 'todo' && nombre === S.current.proyecto) clearTimeout(tGas.current);
      const r = await api('/api/borrar', { nombre, partes, confirmo: nombre });
      aviso(tx`Listo: se liberaron ${fx(r.bytes / 1e6, 1)} MB.`);
      await act.listar();
      if (r.abierto) { set({ proyecto: null, modelo: null }); const q = S.current.proyectos[0]; act.abrir(q ? q.nombre : 'demo'); }
      else if (nombre === S.current.proyecto) await act.refrescar();
      act.sondear();
    },
    async cortar(que) { try { await api('/api/cortar', { que: que || 'todo' }); } catch (e) { fallo(e); } },
    // con un modelo ya abierto, primero se pregunta: importar encima borra tapas y grupos
    importar(file) {
      if (!file) return undefined;
      if (!/\.(step|stp)$/i.test(file.name)) return aviso(tx('El archivo tiene que ser .step o .stp'), true);
      if (S.current.proy.archivo || S.current.modelo) return set({ ventana: 'importar', porImportar: file });
      return act.traer(file, false);
    },
    async traer(file, nuevo) {
      set({ ventana: null, porImportar: null });
      await guardarYa().catch(() => {});
      set({ ocupado: { t: tx('Copiando ') + file.name, msg: tx`${fx(file.size / 1e6, 1)} MB a la carpeta del proyecto.` } });
      try {
        const buf = await file.arrayBuffer();
        await act.recibido(await api('/api/importar' + (nuevo ? '?nuevo=' + encodeURIComponent(file.name.replace(/\.(step|stp)$/i, '')) : ''), buf, file.name));
      } catch (e) { fallo(e); }
    },
    // el STEP ya está en la carpeta del proyecto: se muestra vacío y se lee aparte, con su botón de cancelar
    async recibido(r) {
      set({ proyecto: r.nombre, modelo: null, sinModelo: null, proy: { ...PROY0, ...r.estado }, gas: null, gasViejo: false, seleccion: [], bordes: [], picking: null, sel: 'geo', paso: 0, capa: 'solido', gA: null, ocupado: null, cuerpos: null });
      act.listar(); act.refrescar();
      await act.cargar(r.mb);
    },
    async importarDemo(nuevo) {
      if (nuevo !== true && (S.current.proy.archivo || S.current.modelo)) return set({ ventana: 'importar', porImportar: 'demo' });
      set({ ventana: null, porImportar: null });
      await guardarYa().catch(() => {});
      try { await act.recibido(await api('/api/importar', { demo: true, ...(nuevo ? { nuevo: tx('Motor de prueba') } : {}) })); } catch (e) { fallo(e); }
      return undefined;
    },
    async reemplazarDemo() { try { await guardarYa().catch(() => {}); await act.recibido(await api('/api/importar', { demo: true })); } catch (e) { fallo(e); } },
    pick(h, e) {
      const s = S.current;
      if ((s.picking || '').startsWith('canal:')) {
        const id = s.picking.slice(6);
        if (!h || h.id.startsWith('tapa:') || h.capa !== 'solido') return aviso(tx('La semilla va en una cara del sólido, por dentro del canal.'));
        set({ picking: null, ocupado: { t: tx('Semilla'), msg: tx('punto a 0.3 mm de la cara, del lado sin material…') } });
        api('/api/semilla', { cara: h.id, punto: h.punto }).then((r) => { set((q) => ({ ocupado: null, vols: { ...q.vols, [id]: null } })); setProy({ canales: s.proy.canales.map((c) => (c.id === id ? { ...c, semilla: { cara: h.id, punto: r.punto } } : c)) }); act.sacarCanal(id); }).catch(fallo);
        return;
      }
      if (s.picking === 'semilla') {
        if (!h || h.id.startsWith('tapa:') || h.capa === 'gas') return aviso(tx('La semilla va en una cara del sólido que toca la cavidad.'));
        set({ picking: null, ocupado: { t: tx('Semilla'), msg: tx('punto a 0.3 mm de la cara, del lado sin material…') } });
        api('/api/semilla', { cara: h.id, punto: h.punto }).then((r) => { set({ ocupado: null }); setProy({ semilla: { cara: h.id, punto: r.punto } }); }).catch(fallo);
        return;
      }
      if (!h) { if (!(s.sel === 'geo' && s.paso === 2)) set({ seleccion: [], bordes: [] }); return; }
      const multi = (s.sel === 'geo' && s.paso === 2) || (e && (e.shiftKey || e.ctrlKey || e.metaKey));
      const sel = multi ? (s.seleccion.includes(h.id) ? s.seleccion.filter((x) => x !== h.id) : [...s.seleccion, h.id]) : [h.id];
      set({ seleccion: sel });
      if (sel.length === 1 && !sel[0].startsWith('tapa:') && sel[0] !== 'recinto' && /^\d+$/.test(sel[0])) {
        set({ bordes: null });
        api('/api/bordes?cara=' + encodeURIComponent(sel[0])).then((r) => set({ bordes: r.bordes })).catch(() => set({ bordes: [] }));
      } else set({ bordes: [] });
    },
    async dividir(c, ri, ro) {
      const M = S.current.modelo, eje = M.eje;
      if (!(ro > ri)) return aviso(tx('El radio exterior tiene que ser mayor que el interior.'), true);
      let centro = c.p, normal = c.n;
      if (c.transversal && eje) { const s = c.s[0]; centro = eje.o.map((o, i) => o + s * eje.a[i]); }
      const divs = [...(S.current.proy.divisiones || []), { centro, normal, r_in: ri, r_out: ro, cara: c.id }];
      await act.rehacerDivisiones(divs);
    },
    // cambia el eje: la posición de cada cara y tapa se vuelve a medir, y el corte del gas se rehace. eje = null: el automático
    async ponerEje(eje) {
      set({ ocupado: { t: tx('Eje'), msg: tx('Se mide cada cara respecto al eje nuevo…') } });
      try {
        const r = await api('/api/eje', { eje }), M = S.current.modelo;
        const e = r.eje, tapas = (S.current.proy.tapas || []).map((t) => ({ ...t, s: e ? t.centro.reduce((q, x, i) => q + (x - e.o[i]) * e.a[i], 0) : t.s }));
        set({ modelo: { ...M, caras: r.caras, eje: r.eje, ejes: r.ejes, largo: r.largo, diam: r.diam }, ocupado: null });
        setProy({ eje: r.dado, tapas });
        aviso(e ? tx`Eje cambiado: ${Math.round(100 * e.frac)} % del área gira en torno a él.${e.frac < 0.5 ? tx(' Es poco: revisa que sea la recta que querías.') : ''} Hay que volver a mallar.` : tx('El modelo no tiene un eje de revolución: ponlo a mano.'));
      } catch (e) { fallo(e); }
    },
    async quitarDivision(i) { await act.rehacerDivisiones(S.current.proy.divisiones.filter((_, k) => k !== i)); },
    async rehacerDivisiones(divs) {
      set({ ocupado: { t: tx('Dividiendo'), msg: tx('gmsh imprime la división y se reconoce cada cara para conservar su número…') } });
      try {
        const r = await api('/api/dividir', { divisiones: divs, eje: S.current.proy.eje });
        const rm = r.modelo.remap || {};
        const map = (id) => (rm[id] ? rm[id] : [id]);
        const p = S.current.proy;
        const grupos = p.grupos ? p.grupos.map((g) => ({ ...g, caras: g.caras.flatMap((id) => (id.startsWith('tapa:') ? [id] : map(id))) })) : p.grupos;
        const semilla = p.semilla ? { ...p.semilla, cara: map(p.semilla.cara)[0] } : null;
        const tapas = (p.tapas || []).map((t) => ({ ...t, cara: map(t.cara)[0] }));
        set({ modelo: r.modelo, ocupado: null, seleccion: [] });
        const canales = (p.canales || []).map((c) => (c.semilla ? { ...c, semilla: { ...c.semilla, cara: map(c.semilla.cara)[0] } } : c));
        set({ vols: {} });
        setProy({ divisiones: divs, grupos, semilla, tapas, canales });
        aviso(tx`Listo: ${r.modelo.n_caras} caras.`);
      } catch (e) { fallo(e); }
    },
    tapa(id, cambios) {
      const T = S.current.proy.tapas || [];
      setProy({ tapas: cambios === null ? T.filter((t) => t.id !== id) : T.map((t) => (t.id === id ? { ...t, ...cambios } : t)) }, !(cambios && 'nombre' in cambios));
    },
    nuevaTapa(b) {
      const T = S.current.proy.tapas || [];
      if (T.some((t) => Math.hypot(...t.centro.map((x, i) => x - b.centro[i])) < 1e-3 && Math.abs(t.radio - b.radio) < 1e-3)) return aviso(tx('Esa tapa ya existe.'));
      let k = 1; while (T.some((t) => t.id === 'T' + k)) k++;
      setProy({ tapas: [...T, { id: 'T' + k, nombre: tx('Tapa ') + k, centro: b.centro, normal: b.normal, radio: b.radio, cara: b.cara, s: b.s, on: true }] });
    },
    // canales de refrigeración: los que ya se sacaron y siguen valiendo, y sacar uno
    async leerCanales() { const p = S.current.proyecto; try { const r = await api('/api/canales'); if (S.current.proyecto === p) set({ vols: r.canales }); } catch (e) { /* sin canales */ } },
    async sacarCanal(id) {
      const s = S.current, c = (s.proy.canales || []).find((x) => x.id === id), deP = s.proyecto;
      if (!c || !c.semilla) return;
      set({ sacando: id });
      try {
        await guardarYa();
        const r = await api('/api/canal', { id });
        if (S.current.proyecto === deP) set((q) => ({ vols: { ...q.vols, [id]: r }, sacando: null }));
      } catch (e) { if (S.current.proyecto === deP) { set({ sacando: null }); fallo(e); } }
    },
    async calcularGas(proy) {
      const s = S.current, P = proy || s.proy;
      if (!P.semilla) return;
      if (s.calculandoGas) { G.otra = true; return; }
      set({ calculandoGas: true });
      const deP = s.proyecto;                 // si se cambia de proyecto mientras calcula, el resultado no es de este
      const tapas = (P.tapas || []).filter((t) => t.on !== false).map((t) => ({ id: t.id, nombre: t.nombre, centro: t.centro, normal: t.normal, radio: t.radio }));
      const rec = P.recinto && P.recinto.on ? { on: true, desde: P.recinto.desde, largo: num(P.recinto.largo, 120), radio: num(P.recinto.radio, 60) } : null;
      try {
        const g = await api('/api/gas', { semilla: P.semilla.punto, tapas, recinto: rec, eje: P.eje || null, corte: P.corte2d ? { theta: num(P.corte2d.theta, 0), desfase: num(P.corte2d.desfase, 0) } : null });
        if (S.current.proyecto !== deP) return;
        set({ gas: g, gasViejo: false, calculandoGas: false });
        if (!S.current.proy.grupos) setProy({ grupos: [G0()] });
      } catch (e) { if (S.current.proyecto !== deP) return; set({ calculandoGas: false }); fallo(e); }
      if (G.otra) { G.otra = false; act.calcularGas(); }
    },
    // Los textos se traducen al cargar la página: se guarda lo pendiente y se vuelve a cargar. Las corridas siguen en el servidor.
    async idioma(k) { try { await guardarYa(); await api('/api/idioma', { idioma: k }); location.search = ''; if (!location.search) location.reload(); } catch (e) { fallo(e); } },
    equipo: () => api('/api/equipo'),
    ajustesCFD(caso) {
      const aj = S.current.proy.ajustes || {}, k = CASOS[caso].aj;
      return { t_fin_ms: '1.0', dt_guardar_ms: '0.025', cfl: '0.4', inicial: 'camara', d_turb: '0.01', precision: '64', volumen: '1', parar: true, ...(aj.cfd || {}), ...(k ? { t_fin_ms: '0.1', dt_guardar_ms: '0.01', ...(aj[k] || {}) } : {}) };
    },
    opcionesCFD: (caso, c, r) => ({ reaccion: r.clave, dim: CASOS[caso].dim, precision: c.precision, t_fin_ms: num(c.t_fin_ms, 1), dt_guardar_ms: num(c.dt_guardar_ms, 0.025), cfl: num(c.cfl, 0.4), d_turb: num(c.d_turb, 0.01), tau_ms: num(r.tau_ms, 0.3), of: num(r.of, 2), p_ini_psi: num(r.pc_psi, 255.46), inicial: c.inicial, parar_regimen: c.parar ? 0.01 : 0, volumen: caso === '2d' || String(c.volumen) !== '0', ...(caso === '3d' && c.seguir && ((S.current.resultado || {}).malla_3d || {}).adaptativa ? { seguir: num(c.seguir_mm, S.current.resultado.malla_3d.h / 2) } : {}) }),
    async leerCuerpos() { const p = S.current.proyecto, r = await api('/api/cuerpos'); if (S.current.proyecto === p) set({ cuerpos: r }); },
    async lanzarTermico(a) {
      try { await guardarYa(); await api('/api/termico', a); aviso(tx('Térmico lanzado.')); act.sondear(); } catch (e) { fallo(e); }
    },
    async lanzarVideo(a) { try { await guardarYa(); await api('/api/render', a); act.sondear(); } catch (e) { fallo(e); } },
    async mallar(tipo, h, k, mas) {
      try { await guardarYa(); await api('/api/mallar', { tipo, h, ...(k ? { k } : {}), ...(mas || {}) }); aviso(tx`Malla ${tipo === 'cuna' ? tx`de la cuña de ${gr(360 / k)}` : tipo.toUpperCase() + (mas ? tx(' adaptativa') : '')} lanzada (h ${h} mm).`); act.sondear(); } catch (e) { fallo(e); }
    },
    async lanzarCFD(continuar, caso) {
      const c = act.ajustesCFD(caso), r = reac(S.current);
      try {
        await guardarYa();
        await api('/api/cfd', { ...act.opcionesCFD(caso, c, r), continuar: !!continuar });
        aviso(tx('CFD lanzado: la primera vez JAX compila (~10–30 s) antes del primer paso.')); act.sondear();
      } catch (e) { fallo(e); }
    },
    async colab(caso) { await guardarYa(); return api('/api/colab', act.opcionesCFD(caso, act.ajustesCFD(caso), reac(S.current))); },
    fuera: (que) => api('/api/abrir_fuera', { que }).catch(fallo),
    async traerColab(f) {
      const r = await api('/api/traer', f, f.name);
      aviso(tx`Resultados de Colab: ${r.cuadros} cuadros hasta ${fx(r.t_ms, 3)} ms (${CASOS[r.dim].corto}).`); await act.refrescar(); set({ ventana: null });
    },
    modal: (refrescar) => api('/api/modal' + (refrescar ? '?refrescar=1' : '')),
    async lanzarModal(caso, mo, banco, continuar) {
      const c = act.ajustesCFD(caso), r = reac(S.current);
      try {
        await guardarYa();
        await api('/api/modal_lanzar', { ...act.opcionesCFD(caso, c, r), continuar: !!continuar, gpu: mo.gpu, tope_usd: num(mo.tope, 0), acepto: mo.ok === true, banco });
        aviso(banco ? tx('Midiendo en Modal: unos minutos la primera vez.') : tx('Lanzada en Modal. Los cuadros van llegando solos.')); act.sondear();
      } catch (e) { fallo(e); }
    },
    async cancelar(id) { try { await api('/api/cancelar', { id }); act.sondear(); } catch (e) { fallo(e); } },
    async propelentes() {
      try { const r = await api('/api/propelentes'); set({ propelentes: r.propelentes }); } catch (e) { fallo(e); }
    },
    // Guarda o borra una reacción hecha por el usuario y vuelve a leer la biblioteca. Devuelve la clave, o null si no se pudo.
    async reaccion(accion, datos) {
      try {
        const r = await api('/api/reaccion_' + accion, datos), B = await api('/api/reacciones'), c = r.clave || datos.clave;
        set((q) => ({ reacciones: B, eqs: Object.fromEntries(Object.entries(q.eqs || {}).filter(([k]) => !k.startsWith(c + '|'))) }));
        return c;
      } catch (e) { fallo(e); return null; }
    },
    async equilibrio(clave, of, pc_psi) {
      try { const r = await api('/api/equilibrio', { clave, of, pc_psi }); set((q) => ({ eqs: { ...q.eqs, [llaveEq(clave, of, pc_psi)]: r } })); } catch (e) { fallo(e); }
    },
    async listar() { try { set({ proyectos: (await api('/api/proyectos')).proyectos }); } catch (e) { /* nada */ } },
    async refrescar() { try { set({ resultado: await api('/api/resultado') }); } catch (e) { /* sin resultados */ } },
    async sondear() {
      try {
        const r = await api('/api/trabajos');
        const antes = S.current.trabajos || [];
        set({ trabajos: r.trabajos, viejo: r.viejo !== false });      // un servidor que no lo dice es de antes de este aviso
        const corr = r.trabajos.some((t) => t.estado === 'corriendo');
        const termino = antes.some((a) => a.estado === 'corriendo' && r.trabajos.some((t) => t.id === a.id && t.estado !== 'corriendo'));
        if (termino) {
          act.refrescar();
          const t = r.trabajos.find((t) => antes.some((a) => a.id === t.id && a.estado === 'corriendo'));
          if (t) aviso(`${t.titulo}: ${ESTADO[t.estado] || t.estado}`, t.estado === 'error');
        } else if (corr && r.trabajos.some((t) => (t.tipo === 'cfd' || t.tipo === 'termico') && t.estado === 'corriendo')) act.refrescar();
        clearTimeout(G.ts); G.ts = setTimeout(() => act.sondear(), corr ? 1500 : 6000);
      } catch (e) { clearTimeout(G.ts); G.ts = setTimeout(() => act.sondear(), 6000); }
    },
  };

  window.__app.act = act;
  useEffect(() => {
    (async () => {
      try {
        const p = await api('/api/proyectos');
        set({ proyectos: p.proyectos });
        await act.abrir(p.actual || (p.proyectos[0] && p.proyectos[0].nombre) || 'demo');
      } catch (e) { fallo(e); }
      act.sondear();
    })();
    api('/api/reacciones').then((r) => set({ reacciones: r })).catch(fallo);
    // Esc cierra primero la ventana que haya encima; sin ventana, limpia la selección
    api('/api/salud').catch(() => aviso(tx('El servidor que responde es de una versión anterior del programa. Cierra todas sus ventanas y vuelve a abrirlo.'), true));
    const tecla = (e) => { if (e.key === 'Escape') set(S.current.ventana ? { ventana: null } : { picking: null, seleccion: [], bordes: [] }); };
    window.addEventListener('keydown', tecla);
    return () => window.removeEventListener('keydown', tecla);
  }, []);

  // ---------------------------------------------------------------- composición
  const enGeo = st.sel === 'geo';
  const enCFD = st.sel.startsWith('cfd');
  const conVisor = enGeo || st.sel === 'reac' || st.sel === 'refri' || st.sel.startsWith('cfd:g:') || st.sel === 'cfd:eje';
  const corrida = { cfd: '2d', 'cfd:cuna': 'cuna', 'cfd:3d': '3d' }[st.sel];
  let derecha;
  if (enGeo) {
    const ok = [!!st.modelo, D.cerrado, D.cerrado && !D.probs.length && !D.avisos.length, Object.values(CASOS).some((q) => st.resultado && st.resultado[q.malla])];
    derecha = html`<div class="pasos">${PASOS.map(([t, d], i) => html`<button class=${st.paso === i ? 'on' : ''} onClick=${() => set({ paso: i, picking: null, ...(i === 2 && D.cerrado ? { capa: 'gas' } : {}) })}>
        <b>${i + 1} · ${t}</b><span><span class=${ok[i] ? 'ok' : 'no'}>${ok[i] ? '✓' : '○'}</span> ${d}</span></button>`)}</div>
      ${!st.modelo && st.paso > 0 ? html`<p class="aviso">Primero importa un STEP.</p>` : html`<${[Paso0, Paso1, Paso2, Paso3][st.modelo ? st.paso : 0]} st=${st} D=${D} act=${act} />`}`;
  } else if (st.sel === 'reac') derecha = html`<${PanelReaccion} st=${st} act=${act} />`;
  else if (corrida) derecha = html`<${PanelCFD} key=${corrida} st=${st} D=${D} act=${act} caso=${corrida} />`;
  else if (st.sel === 'cfd:ini') derecha = html`<${PanelIni} st=${st} act=${act} />`;
  else if (st.sel.startsWith('cfd:g:')) derecha = html`<${PanelGrupoCFD} st=${st} D=${D} act=${act} gid=${st.sel.slice(6)} />`;
  else if (st.sel === 'cfd:eje') derecha = html`<${TarjetaEje} st=${st} D=${D} act=${act} />`;
  else if (st.sel === 'refri') derecha = html`<${PanelRefri} st=${st} D=${D} act=${act} />`;
  else if (st.sel === 'term') derecha = html`<${PanelTermico} st=${st} act=${act} />`;
  else if (st.sel === 'render') derecha = html`<${PanelVideos} st=${st} act=${act} />`;
  else {
    const hay = Object.values(CASOS).filter((q) => (st.resultado || {})[q.sal]);
    derecha = html`<section class="tarj act"><h3>Corridas guardadas</h3>
      ${hay.length ? html`<div class="kv">${hay.map((q) => { const R = st.resultado[q.sal]; return html`<span>${q.n}</span><span>${fx(R.info.t_ms, 2)} ms · ${R.serie.t_ms.length} cuadros</span>`; })}</div>
        <button class="tb" onClick=${() => set({ sel: 'render' })}>Hacer un video ▸</button>` : html`<p class="nota">Ninguna todavía.</p>`}</section>`;
  };

  return html`<div class="app">
    <${Top} st=${st} D=${D} act=${act} />
    <${Arbol} st=${st} D=${D} act=${act} />
    <main class="centro">
      <div style=${conVisor ? 'display:contents' : 'display:none'}><${VisorPanel} st=${st} D=${D} act=${act} /></div>
      ${enGeo && st.paso === 3 && D.cerrado ? html`<${CentroMalla} st=${st} D=${D} />` : null}
      ${corrida || st.sel === 'cfd:ini' ? html`<${CentroCFD} key=${corrida || '2d'} st=${st} act=${act} caso=${corrida || '2d'} />` : null}
      ${st.sel === 'res' ? html`<${Resultados} st=${st} act=${act} />` : null}
      ${st.sel === 'term' ? html`<${CentroTermico} key=${st.proyecto} st=${st} act=${act} Grafica=${Grafica} />` : null}
      ${st.sel === 'render' ? html`<${CentroVideos} key=${st.proyecto} st=${st} />` : null}
      <${Cola} st=${st} act=${act} />
    </main>
    <aside class="der">${derecha}</aside>
    ${st.ventana === 'reaccion' ? html`<${VentanaReaccion} st=${st} act=${act} />` : null}
    ${(st.ventana || '').startsWith('ejecutar:') ? html`<${VentanaEjecutar} st=${st} act=${act} caso=${st.ventana.slice(9)} />` : null}
    ${st.ventana === 'importar' && st.porImportar ? html`<${VentanaImportar} st=${st} act=${act} />` : null}
    ${st.ventana === 'proyectos' ? html`<${VentanaProyectos} st=${st} act=${act} />` : null}
    ${st.viejo ? html`<div class="franja">El programa se actualizó desde que lo abriste. Ciérralo y vuelve a abrirlo para usar la versión nueva.</div>` : null}
    ${st.toast ? html`<div class=${'toast' + (st.toast.mal ? ' mal' : '')}>${st.toast.msg}</div>` : null}
  </div>`;
}

document.getElementById('app').replaceChildren();      // quita el «Cargando…» de index.html
render(html`<${App} />`, document.getElementById('app'));
