// Ventanas encima del programa (no se mueven): la reacción química y dónde correr. Y la tarjeta de la reacción en uso.
// Los números salen de src/combustion/reacciones.py (equilibrio propio); aquí no se calcula química.
import { html, tx, txm, idioma, useState, useEffect, fx, num, Campo, RO, Ayuda, Seg, Prog, Sel, CASOS, tituloCaso } from './util.js';

const TONOS = ['#4de1ff', '#2f9fb8', '#1f6f82', '#7f93a3', '#3d5566', '#56707f'];
const RADIA = { H2O: '#ffb648', CO2: '#ff8a5c' };
const sub = (t) => t.split(',')[0].replace(/\d/g, (d) => '₀₁₂₃₄₅₆₇₈₉'[d]);
const colorEsp = (n, i) => RADIA[n] || TONOS[i % TONOS.length];

// Reacción guardada en el proyecto, con los valores del preset donde falten.
export function reac(st) {
  const B = st.reacciones, r = ((st.proy.ajustes || {}).reac) || {};
  const clave = r.clave || (B && B.activa) || 'E85_N2O';
  const P = B && B.presets.find((p) => p.clave === clave);
  return { clave, of: r.of ?? String(P ? P.OF : 2), pc_psi: r.pc_psi ?? String(B ? +B.Pc_psi.toFixed(2) : 255.46), tau_ms: r.tau_ms ?? String(B ? B.tau_ms : 0.3), P };
}
export const llaveEq = (c, of, pc) => `${c}|${num(of, 0).toFixed(4)}|${num(pc, 0).toFixed(2)}`;
// Resumen calculado para esos valores, si ya existe: el del preset o uno pedido antes.
export function resumenDe(st, c, of, pc) {
  const B = st.reacciones, P = B && B.presets.find((p) => p.clave === c);
  if (P && Math.abs(P.OF - num(of, -1)) < 1e-6 && Math.abs(B.Pc_psi - num(pc, -1)) < 0.01) return P;
  return (st.eqs || {})[llaveEq(c, of, pc)] || null;
}
const valida = (of, pc) => num(of, 0) >= 0.05 && num(of, 0) <= 50 && num(pc, 0) >= 1 && num(pc, 0) <= 5000;
// Pide el equilibrio de lo que se está viendo, un momento después de la última tecla.
function useEquilibrio(st, act, c, of, pc) {
  const R = resumenDe(st, c, of, pc), ok = valida(of, pc);
  useEffect(() => {
    if (R || !ok || !st.reacciones) return undefined;
    const t = setTimeout(() => act.equilibrio(c, num(of, 2), num(pc, 255.46)), 600);
    return () => clearTimeout(t);
  }, [c, of, pc, !!R, ok, !!st.reacciones]);
  return { R, ok };
}

const mezclaN = (phi) => (phi > 1.02 ? tx('rica') : phi < 0.98 ? tx('pobre') : tx('estequiométrica'));
const Dato = ({ k, v }) => html`<div class="dato"><span>${k}</span><b>${v}</b></div>`;
const Barra = ({ R }) => html`<div class="barra" aria-hidden="true">${R.productos.map(([n, x], i) => html`<span style=${`flex:0 0 ${100 * x}%;background:${colorEsp(n, i)}`}></span>`)}</div>`;
const Ecs = ({ R, grande }) => html`<div class="ecs">${R.ecuaciones.map((e) => { const [i, d] = e.split(' → '); return grande ? html`<span style="font-size:14px;line-height:1.6">${e}</span>` : html`<span>${i} →<br /><i>${d}</i></span>`; })}</div>`;

// ============================================================================ tarjeta del panel derecho
export function PanelReaccion({ st, act }) {
  const r = reac(st), { R, ok } = useEquilibrio(st, act, r.clave, r.of, r.pc_psi);
  if (!st.reacciones) return html`<section class="tarj am"><h3>Reacción</h3><${Prog} /></section>`;
  const P = r.P;
  if (!P) return html`<section class="tarj am"><h3>Reacción</h3><p class="error">«${r.clave}» no está en entradas.REACCIONES.</p><button class="tb" onClick=${() => act.set({ ventana: 'reaccion' })}>Elegir otra ▸</button></section>`;
  return html`<section class="tarj am">
    <div class="fila" style="align-items:flex-start;flex-wrap:nowrap"><div style="flex:1;min-width:0"><h3>Reacción configurada <${Ayuda}>Lo que se quema en el CFD. «Editar» cambia los propelentes, la O/F o la presión. Qué entra por cada orificio se elige en Contornos.<//></h3>
        <p style="margin:6px 0 0;font-size:18px;font-weight:600;letter-spacing:.06em">${P.nombre}</p><p class="mono" style="margin:2px 0 0;font-size:11px;color:var(--txt3);text-transform:uppercase">${P.etiqueta}</p></div>
      <button class="tb pri" aria-haspopup="dialog" onClick=${() => act.set({ ventana: 'reaccion' })}>Editar ▸</button></div>
    <span class="lab" style="font-size:10px">Estequiométrica · combustión completa</span><${Ecs} R=${P} />
    ${R ? html`<div class="datos"><${Dato} k="O/F" v=${fx(R.OF)} /><${Dato} k="O/F estequiométrica" v=${fx(R.OF_est)} /><${Dato} k="φ (dosado)" v=${`${fx(R.phi)} · ${mezclaN(R.phi)}`} /><${Dato} k="T cámara" v=${fx(R.Tc, 0) + ' K'} />
        <${Dato} k="MW productos" v=${fx(R.MW) + tx(' g/mol')} /><${Dato} k="γ congelado" v=${fx(R.gamma, 3)} /><${Dato} k="c* (equilibrio)" v=${fx(R.cstar, 0) + ' m/s'} /><${Dato} k="Δh reacción" v=${fx(R.dhR_MJ_kg) + tx(' MJ/kg')} />
        <${Dato} k="Pc de referencia" v=${r.pc_psi + ' psi'} /><${Dato} k="τ de combustión" v=${r.tau_ms + ' ms'} /><${Dato} k="ε del gas (radiación)" v=${fx(R.eps_g, 3)} /><${Dato} k="q_rad a pared de 600 K" v=${fx(R.q_rad_MW_m2) + tx(' MW/m²')} /></div>
      <span class="lab" style="font-size:10px">Productos en equilibrio · fracción molar</span><${Barra} R=${R} />
      <div class="esps">${R.productos.map(([n, x], i) => html`<span><i style=${'background:' + colorEsp(n, i)}></i>${sub(n)} ${fx(x, 3)}${RADIA[n] ? html` <em>radia</em>` : null}</span>`)}</div>`
    : ok ? html`<div class="mono" style="font-size:12px;color:var(--txt3);display:flex;flex-direction:column;gap:8px">Calculando el equilibrio a O/F ${r.of} (unos segundos)…<${Prog} /></div>` : html`<p class="error">O/F o Pc fuera de rango.</p>`}
    ${P.cfd_ok ? null : html`<p class="aviso">› ${P.nota_cfd}</p>`}
  </section>`;
}

// ============================================================================ reacción hecha por el usuario
const nuevoComp = (p, frac = '1') => ({ p, frac, nombre: '', formula: '', T_K: '298.15', h_kJ_mol: '', liquido: true, vapor: '' });
export const formNuevo = () => ({ clave: null, nombre: '', OF: '2', oxidante: [nuevoComp('O2_g')], combustible: [nuevoComp('C2H5OH')] });
export const formDe = (P) => ({ clave: P.clave, nombre: P.nombre, OF: String(P.OF), ...Object.fromEntries(['oxidante', 'combustible'].map((k) => [k, P.editable[k].map((c) => ({ ...nuevoComp(c.p || '', String(+c.frac.toFixed(5))), ...(c.p ? {} : { nombre: c.nombre, formula: c.formula, T_K: String(c.T_K), h_kJ_mol: String(c.h_kJ_mol ?? ''), liquido: c.liquido, vapor: c.vapor || '' }) }))])) });
function FormReaccion({ st, act, f, set, alGuardar, alBorrar, salir }) {
  const [ocup, setOcup] = useState(false), [borra, setBorra] = useState(false);
  useEffect(() => { if (!st.propelentes) act.propelentes(); }, []);
  const L = st.propelentes;
  if (!L) return html`<${Prog} />`;
  const cambia = (lado, i, o) => set((g) => ({ ...g, [lado]: g[lado].map((c, j) => (j === i ? { ...c, ...o } : c)) }));
  const vapores = Object.entries(L).filter(([, c]) => c.vapor);
  // al editar, el servidor manda la especie del vapor; aquí se elige por propelente
  const claveVapor = (v) => (!v ? '' : L[v] ? v : (vapores.find(([, c]) => c.vapor === v) || [''])[0]);
  const guardar = async () => {
    setOcup(true);
    const limpia = (c) => (c.p ? { p: c.p, frac: c.frac } : { ...c, vapor: claveVapor(c.vapor) });
    const k = await act.reaccion('guardar', { ...f, oxidante: f.oxidante.map(limpia), combustible: f.combustible.map(limpia) });
    setOcup(false); if (k) alGuardar(k, f.OF);
  };
  const lado = (k, titulo, l) => { const suma = f[k].reduce((s, c) => s + num(c.frac, 0), 0);
    return html`<section class="tarj"><h3>${titulo} <${Ayuda}>Las fracciones en masa de este lado tienen que sumar 1.<//><span style=${'margin-left:auto;color:' + (Math.abs(suma - 1) < 0.005 ? 'var(--ok)' : 'var(--aviso)')}>Σ ${fx(suma, 3)}</span></h3>
      ${f[k].map((c, i) => html`<div class="comp" key=${k + i}><div class="campos tres">
        <label class="campo"><span>Componente</span><select value=${c.p} onChange=${(e) => cambia(k, i, { p: e.target.value })}>
          ${Object.entries(L).filter(([, x]) => x.lado === l || x.lado === 'a').map(([q, x]) => html`<option value=${q}>${x.nombre}</option>`)}<option value="">Otro (a mano)</option></select></label>
        <${Campo} l="Fracción en masa" v=${c.frac} on=${(x) => cambia(k, i, { frac: x })} />
        ${f[k].length > 1 ? html`<button class="tb chico" style="align-self:end" onClick=${() => set((g) => ({ ...g, [k]: g[k].filter((_, j) => j !== i) }))}>Quitar</button>` : null}</div>
        ${c.p ? html`<span class="mono" style="font-size:11px;color:var(--txt3)">${L[c.p].fase} · ${fx(L[c.p].T_K, 0)} K · ${L[c.p].fuente}</span>`
          : html`<div class="campos tres"><${Campo} l="Nombre" v=${c.nombre} on=${(x) => cambia(k, i, { nombre: x })} /><${Campo} l="Fórmula (C12H26)" v=${c.formula} on=${(x) => cambia(k, i, { formula: x })} /><${Campo} l="T de entrada (K)" v=${c.T_K} on=${(x) => cambia(k, i, { T_K: x })} />
            <${Campo} l="h de formación (kJ/mol)" a="La del estado en que entra: si es líquido, la del líquido y no la de su vapor. Los elementos (O₂, H₂, N₂, C) a 298 K valen 0. Si entra a otra temperatura, súmale lo que cuesta llevarlo hasta ella." v=${c.h_kJ_mol} on=${(x) => cambia(k, i, { h_kJ_mol: x })} />
            <label class="campo"><span>Entra como</span><select value=${c.liquido ? '1' : '0'} onChange=${(e) => cambia(k, i, { liquido: e.target.value === '1' })}><option value="1">Líquido</option><option value="0">Gas</option></select></label>
            <label class="campo"><span class="rot">cp del vapor como el de… <${Ayuda}>Elige la molécula más parecida. Sin este dato la reacción sirve para el equilibrio, pero no para el CFD.<//></span><select value=${claveVapor(c.vapor)} onChange=${(e) => cambia(k, i, { vapor: e.target.value })}><option value="">No sé (solo equilibrio)</option>${vapores.map(([q, x]) => html`<option value=${q}>${x.nombre}</option>`)}</select></label></div>`}</div>`)}
      <button class="tb chico" style="align-self:flex-start" onClick=${() => set((g) => ({ ...g, [k]: [...g[k], nuevoComp('H2O', '0')] }))}>＋ Componente</button></section>`; };
  return html`<div class="detalle">
    <section class="tarj am"><h3>${f.clave ? tx('Editar reacción') : tx('Reacción nueva')}</h3><div class="campos"><${Campo} l="Nombre de la reacción" v=${f.nombre} on=${(x) => set((g) => ({ ...g, nombre: x }))} /><${Campo} l="O/F de diseño" v=${f.OF} on=${(x) => set((g) => ({ ...g, OF: x }))} /></div></section>
    ${lado('oxidante', tx('Oxidante'), 'o')}${lado('combustible', tx('Combustible'), 'c')}
    <div class="fila"><button class="tb pri" disabled=${ocup || !f.nombre.trim()} onClick=${guardar}>${ocup ? tx('Calculando…') : tx('Calcular y guardar ▸')}</button><button class="tb" onClick=${salir}>Volver</button>
      ${f.clave ? html`<button class="tb" style="margin-left:auto" onClick=${async () => { if (!borra) return setBorra(true); if (await act.reaccion('borrar', { clave: f.clave })) alBorrar(f.clave); else setBorra(false); return undefined; }}>${borra ? tx('¿Borrar? Pulsa otra vez') : tx('Borrar reacción')}</button>` : null}</div></div>`;
}

// ============================================================================ ventana de la reacción
const TABS = [tx('Reactivos'), tx('Reacción'), tx('Energía'), tx('Productos · radiación')];
export function VentanaReaccion({ st, act }) {
  const r0 = reac(st);
  const [v, setV] = useState({ clave: r0.clave, of: r0.of, pc_psi: r0.pc_psi, tau_ms: r0.tau_ms });
  const [tab, setTab] = useState(0);
  const [form, setForm] = useState(null);
  const B = st.reacciones;
  const { R: calc, ok } = useEquilibrio(st, act, v.clave, v.of, v.pc_psi);
  const cerrar = () => act.set({ ventana: null });
  if (!B) return html`<div class="velo"><div class="ventana cut"><div class="cuerpo"><span class="lab">Cargando la biblioteca…</span><${Prog} /></div></div></div>`;
  const P = B.presets.find((p) => p.clave === v.clave) || B.presets[0];
  const R = calc || P, espera = !calc && ok;       // mientras calcula se ven los del preset, marcados como tales
  const set = (o) => setV({ ...v, ...o });
  const elegir = (p) => { setForm(null); set(p.clave === r0.clave ? { clave: r0.clave, of: r0.of, pc_psi: r0.pc_psi, tau_ms: r0.tau_ms } : { clave: p.clave, of: String(p.OF), pc_psi: v.pc_psi }); };
  const tauOk = num(v.tau_ms, 0) > 0;
  const usar = () => { act.setProy({ ajustes: { ...(st.proy.ajustes || {}), reac: { ...v } } }); cerrar(); act.aviso(tx`Reacción: ${P.nombre} a O/F ${v.of}.`); };
  const tMax = Math.max(...R.barrido_OF_Tc.map((q) => q[1]));
  const lados = [...R.oxidante.map((c) => [tx('Oxidante'), c]), ...R.combustible.map((c) => [tx('Combustible'), c])];
  return html`<div class="velo" onClick=${(e) => e.target === e.currentTarget && cerrar()}><div class="ventana brk ancha" role="dialog" aria-modal="true" aria-labelledby="rx-tit">
    <header><div style="border-left-color:var(--aviso)"><span class="lab">Química · reacción</span><h2 id="rx-tit">${P.nombre}</h2>
        <p class="mono" style="margin:6px 0 0;font-size:12px;color:var(--txt3);text-transform:uppercase">${P.etiqueta} · Pc ${fx(R.Pc_bar, 1)} bar · equilibrio químico</p></div>
      <button class="tb cerrar" onClick=${cerrar} aria-label="Cerrar">×</button></header>
    <div class="rx">
      <nav aria-label="Biblioteca de reacciones"><p class="lab rot">// Biblioteca <${Ayuda}>Elige una para verla. No cambia nada hasta que pulses «Usar esta reacción». Con «Personalizada» armas la tuya.<//></p>
        ${B.presets.map((p) => html`<button class=${'lib' + (p.clave === v.clave ? ' on' : '')} aria-current=${p.clave === v.clave} onClick=${() => elegir(p)}>
          <b>${p.nombre}</b><small>${p.etiqueta}</small><span>Tc ${fx(p.Tc, 0)} K · O/F ${fx(p.OF)}${p.clave === r0.clave ? html`<i> · en uso</i>` : null}</span></button>`)}
        <button class="tb" style="justify-content:flex-start" onClick=${() => setForm(formNuevo())}>＋ Personalizada</button></nav>
      ${form ? html`<${FormReaccion} st=${st} act=${act} f=${form} set=${setForm} salir=${() => setForm(null)}
          alGuardar=${(k, of) => { setForm(null); set({ clave: k, of: String(of).replace(',', '.') }); act.aviso(tx('Reacción guardada.')); }} alBorrar=${(k) => { setForm(null); if (v.clave === k) set({ clave: B.activa, of: String((B.presets.find((p) => p.clave === B.activa) || B.presets[0]).OF) }); act.aviso(tx('Reacción borrada.')); }} />` : html`<div class="detalle">
        ${P.usuario ? html`<button class="tb chico" style="align-self:flex-start" onClick=${() => setForm(formDe(P))}>Editar o borrar esta reacción</button>` : null}
        <${Seg} opts=${TABS} v=${tab} on=${setTab} />
        ${espera ? html`<div class="mono aviso" style="display:flex;flex-direction:column;gap:6px">Calculando a O/F ${v.of} y ${v.pc_psi} psi… mientras tanto se ven los valores del preset (O/F ${fx(P.OF)}).<${Prog} /></div>` : null}
        ${!ok ? html`<p class="error">La O/F va de 0.05 a 50 y la Pc de 1 a 5000 psi.</p>` : null}
        ${tab === 0 ? html`<section class="tarj"><h3>Reactivos tal como entran <${Ayuda}>h es la entalpía de cada uno en el estado en que entra; los elementos a 298 K valen 0.<//></h3>
          <div style="overflow-x:auto"><table class="t"><tr><th>Lado</th><th>Componente</th><th>Fórmula</th><th>Fr. masa</th><th>Fase</th><th>T entrada</th><th>h (kJ/mol)</th><th>h_vap</th></tr>
            ${lados.map(([l, c]) => html`<tr><td>${l}</td><td><span style="color:var(--txt)">${c.nombre}</span><br /><small style="color:var(--txt4)">${c.fuente}</small></td><td>${c.formula}</td><td class="num">${fx(c.frac_masa, 3)}</td><td>${c.fase}</td><td class="num">${fx(c.T_K, c.T_K < 100 ? 1 : 0)} K</td><td class="num">${c.h_kJ_mol > 0 ? '+' : ''}${fx(c.h_kJ_mol)}</td><td class="num">${c.hvap_kJ_mol === null ? '—' : fx(c.hvap_kJ_mol)}</td></tr>`)}</table></div></section>` : null}
        ${tab === 1 ? html`<section class="tarj"><h3>Reacción global</h3><span class="lab" style="font-size:10px">Estequiométrica · todo el C a CO₂ y todo el H a H₂O</span><${Ecs} R=${R} grande=${true} />
          <div class="campos tres"><${Campo} l="O/F de la simulación" a="Kilos de oxidante por kilo de combustible con que se calcula la llama. El caudal de cada entrada se pone aparte, en Contornos." v=${v.of} on=${(x) => set({ of: x })} /><${Campo} l="Pc de referencia (psi)" a="La presión a la que se calcula el equilibrio, y con la que arranca la cámara si empieza llena." v=${v.pc_psi} on=${(x) => set({ pc_psi: x })} /><${Campo} l="τ de combustión (ms)" a="Lo que tardan en quemarse los propelentes ya mezclados. Más chico = llama más corta. Si no lo conoces, deja el que viene." v=${v.tau_ms} on=${(x) => set({ tau_ms: x })} />
            <${RO} l="O/F estequiométrica" v=${fx(R.OF_est)} /><${RO} l="φ = O/F_est / O/F" a="Más de 1: sobra combustible (mezcla rica). Menos de 1: sobra oxidante." v=${ok ? tx`${fx(R.OF_est / num(v.of, 1))} · mezcla ${mezclaN(R.OF_est / num(v.of, 1))}` : '—'} /><${RO} l="Modelo" v="Equilibrio · 19 especies C-H-O-N" /></div></section>` : null}
        ${tab === 2 ? html`<section class="tarj"><h3>Energía y rendimiento <${Ayuda}>c* e Isp son los de una tobera ideal con ε = 4 a la Pc de referencia: el techo, no lo que dará el CFD.<//></h3>
          <div class="datos tres"><${Dato} k="h reactivos (como entran)" v=${fx(R.h_reactivos_kJ_kg, 0) + ' kJ/kg'} /><${Dato} k="Δh reacción · estequiométrica" v=${fx(R.dhR_MJ_kg) + tx(' MJ/kg')} /><${Dato} k="T cámara (equilibrio HP)" v=${fx(R.Tc, 0) + ' K'} />
            <${Dato} k="cp productos" v=${fx(R.cp, 0) + ' J/kg·K'} /><${Dato} k="γ congelado" v=${fx(R.gamma, 3)} /><${Dato} k="MW productos" v=${fx(R.MW) + tx(' g/mol')} /><${Dato} k="c*" v=${fx(R.cstar, 0) + ' m/s'} />
            <${Dato} k="T salida (ε = 4)" v=${fx(R.Te, 0) + ' K'} /><${Dato} k="Isp a 2000 ft" v=${fx(R.Isp_amb, 0) + ' s'} /><${Dato} k="Isp vacío" v=${fx(R.Isp_vac, 0) + ' s'} /></div>
          <span class="lab" style="font-size:10px">T de cámara contra O/F (equilibrio a la misma Pc)</span>
          ${R.barrido_OF_Tc.map(([of, T]) => { const on = Math.abs(of - R.OF) < 1e-9; return html`<div class=${'hbar' + (on ? ' on' : '')}><span>O/F ${fx(of)}</span><div><i style=${`width:${100 * T / tMax}%`}></i></div><span>${fx(T, 0)} K</span></div>`; })}</section>` : null}
        ${tab === 3 ? html`<section class="tarj"><h3>Productos en la cámara</h3>
          ${R.productos.map(([n, x], i) => html`<div class="hbar"><span style="color:var(--txt)">${sub(n)}</span><div><i style=${`width:${100 * x}%;background:${colorEsp(n, i)}`}></i></div><span>${fx(x, 3)} ${RADIA[n] ? html`<em>radia</em>` : null}</span></div>`)}</section>
          <section class="tarj am"><h3>Radiación del gas · Leckner <${Ayuda}>Usa el diámetro de cámara de entradas.py, no el del modelo importado: con otro motor, ε_g y q_rad cambian.<//></h3>
          <div class="datos tres"><${Dato} k="p_H₂O" v=${fx(R.p_H2O_bar) + tx(' bar')} /><${Dato} k="p_CO₂" v=${fx(R.p_CO2_bar) + tx(' bar')} /><${Dato} k="L_m = 0.9·D cámara" v=${fx(R.L_m_cm) + ' cm'} /><${Dato} k="ε_H₂O" v=${fx(R.eps_H2O, 3)} /><${Dato} k="ε_CO₂" v=${fx(R.eps_CO2, 3)} />
            <${Dato} k="Δε solape" v=${fx(R.solape, 3)} /><${Dato} k="ε_g mezcla" v=${fx(R.eps_g, 3)} /><${Dato} k="q_rad a pared de 600 K" v=${fx(R.q_rad_MW_m2) + tx(' MW/m²')} /></div>
          ${R.fuera_de_rango_rad ? html`<p class="aviso">› T de cámara > 2500 K, fuera del rango de la correlación: ε_g es solo orientativa.</p>` : null}</section>` : null}
      </div>`}</div>
    <footer><span class="mono" style=${`flex:1 1 300px;font-size:12px;line-height:1.5;color:${P.cfd_ok ? 'var(--ok)' : 'var(--aviso)'}`}>${form ? '' : `● ${P.nota_cfd}`}</span>
      <button class="tb" onClick=${cerrar}>Cancelar</button><button class="tb pri" disabled=${!ok || !tauOk || !!form} onClick=${usar}>${P.cfd_ok ? tx('Usar esta reacción') : tx('Usar · solo equilibrio')} ▸</button></footer>
  </div></div>`;
}

// ============================================================================ ventana Ejecutar
// el lado que manda en el paso de tiempo: en una malla adaptativa, el más chico
const hFino = (x) => (x.adaptativa ? x.h_min_mm || x.adaptativa.h_min : x.h_mm || x.h);
const EQ = [[tx('Local'), tx('esta laptop')], ['Colab', tx('GPU de Google')], ['Modal', tx('GPU por segundo')]];
const Orden = ({ t }) => html`<pre class="orden">${t}</pre>`;
export function VentanaEjecutar({ st, act, caso }) {
  const [eq, setEq] = useState(0);
  const [E, setE] = useState(null);
  useEffect(() => { act.equipo().then(setE).catch(() => {}); }, []);
  const [mo, setMo_] = useState({ gpu: null, tope: null, ok: false });
  const setMo = (o) => setMo_((x) => ({ ...x, ...o }));
  const cerrar = () => act.set({ ventana: null });
  const Z = st.resultado || {}, K = CASOS[caso], d3 = caso !== '2d', m = Z[K.malla], R = Z[K.sal];
  const c = act.ajustesCFD(caso), rx = reac(st), I = R && R.info;
  // tiempo = pasos · segundos por paso. Los pasos salen del último Δt y el costo por paso crece con las celdas
  const pasos = I && I.dt_ns && m ? num(c.t_fin_ms, 1) * 1e6 / I.dt_ns * (I.h_mm ? hFino(I) / hFino(m) : 1) : null;
  const local = I && (!I.dispositivo || I.dispositivo === 'cpu');
  const seg = pasos && I.pasos && local ? pasos * (I.s_paso || I.seg / I.pasos) * (I.celdas ? m.fluido / I.celdas : 1) : null;
  const dur = seg === null ? null : seg < 90 ? `~${fx(seg, 0)} s` : seg < 5400 ? `~${fx(seg / 60, 0)} min` : `~${fx(seg / 3600, 1)} h`;
  const mem = d3 && m ? (String(c.precision) === '32' && m.memoria_solver_mb_32) || m.memoria_solver_mb : null;
  return html`<div class="velo" onClick=${(e) => e.target === e.currentTarget && cerrar()}><div class="ventana brk" role="dialog" aria-modal="true" aria-labelledby="run-tit">
    <header><div><span class="lab">Ejecutar · dónde corre el solver</span><h2 id="run-tit">CFD · ${tituloCaso(caso, { corte: m && m.corte, angulo: m && m.angulo })}</h2>
        <p class="mono" style="margin:6px 0 0;font-size:12px;color:var(--txt3)">${m ? tx`${m.fluido.toLocaleString()} celdas · ${m.adaptativa ? tx`de ${m.adaptativa.h_min} a ${m.adaptativa.h_max} mm` : `h ${m.h} mm`} · ` : ''}${c.t_fin_ms} ms · ${rx.P ? rx.P.nombre : rx.clave} a O/F ${rx.of} · float${d3 ? c.precision : 64}</p></div>
      <button class="tb cerrar" onClick=${cerrar} aria-label="Cerrar">×</button></header>
    <div class="cuerpo">
      <div class="equipos" role="tablist">${EQ.map(([n, d], i) => html`<button role="tab" aria-selected=${eq === i} class=${eq === i ? 'on' : ''} onClick=${() => setEq(i)}><b>${n}</b><span>${d}</span></button>`)}</div>
      ${eq === 0 ? html`<section class="tarj"><h3>Equipo local <${Ayuda}>Tarda de 10 a 30 s en arrancar. Puedes seguir usando la computadora mientras corre; si cierras el programa, la corrida se cancela (avisa antes).<//></h3><div class="campos tres">
          <${RO} l="Dispositivo" v=${tx`CPU · ${E ? E.hilos : '…'} hilos`} /><${RO} l="Prioridad" v="Baja (nice 10)" /><${RO} l="Memoria" v=${`${mem ? `≈ ${fx(mem / 1024, 1)} GB` : '≈ 0.6 GB'}${E ? tx` de ${fx(E.libre_mb / 1024, 1)} libres` : ''}`} />
          <${RO} l="Ritmo de la última corrida" v=${I && I.pasos && local ? tx`${fx((I.s_paso || I.seg / I.pasos) * 1000, 1)} ms/paso` : tx('sin corridas')} /><${RO} l="Pasos estimados" v=${pasos ? Math.round(pasos).toLocaleString() : '—'} /><${RO} l="Tiempo estimado" v=${dur || tx('se sabe tras la primera')} /></div>
          ${E && mem && mem > 0.8 * E.libre_mb ? html`<p class="error">No cabe con holgura en la memoria libre: usa un h más grande o cierra otros programas.</p>` : null}</section>` : null}
      ${eq === 1 ? html`<${TabColab} act=${act} caso=${caso} m=${m} mem=${mem} c=${c} />` : null}
      ${eq === 2 ? html`<${TabModal} st=${st} act=${act} caso=${caso} c=${c} m=${m} I=${I} mem=${mem} mo=${mo} setMo=${setMo} />` : null}
    </div>
    <footer><span class="mono" style="flex:1 1 220px;font-size:12px;color:var(--cian2)">${eq === 0 ? (dur ? `${c.t_fin_ms} ms · ${dur}` : `${c.t_fin_ms} ms`) : eq === 1 ? tx('Colab se arranca desde su página.') : mo.ok ? tx`Gasta como mucho ${fx(num(mo.tope, 1), 2)} USD` : tx('Marca la casilla del gasto para lanzar.')}</span>
      <button class="tb" onClick=${cerrar}>Cancelar</button>
      ${eq === 2 ? html`<button class="tb pri" disabled=${!mo.ok || !m || !mo.gpu} onClick=${() => { cerrar(); act.lanzarModal(caso, mo, 0, mo.cont); }}>Lanzar en Modal ▸</button>`
        : eq === 0 ? html`<button class="tb pri" onClick=${() => { cerrar(); act.lanzarCFD(false, caso); }}>Ejecutar aquí ▸</button>` : null}</footer>
  </div></div>`;
}

// ---------------------------------------------------------------------------- pestaña Colab
function TabColab({ act, caso, m, mem, c }) {
  const d3 = caso !== '2d';
  const [C, setC] = useState(null), [err, setErr] = useState(null), [oc, setOc] = useState(false);
  const arma = async () => { setOc(true); setErr(null); try { setC(await act.colab(caso)); } catch (e) { setErr(e.message); } setOc(false); };
  const trae = async (f) => { if (!f) return; setOc(true); setErr(null); try { await act.traerColab(f); } catch (e) { setErr(e.message); } setOc(false); };
  const paso = (n, t, hijo) => html`<div class="paso"><b>${n}</b><div><span>${t}</span>${hijo}</div></div>`;
  return html`<section class="tarj"><h3>Google Colab · gratis, a mano <${Ayuda}>Los cuadros se guardan en tu Drive (motor_cfd/): si la sesión se corta, «Ejecutar todo» sigue desde ahí.<//></h3>
      ${d3 && String(c.precision) === '64' ? html`<p class="aviso">› La T4 de Colab calcula en float64 a 1/32 de su velocidad: con float32 (en Tiempo) rinde mucho más.</p>` : null}
      ${mem && mem > 15000 ? html`<p class="error">✗ La T4 tiene 16 GB y esta malla pide ≈ ${fx(mem / 1024, 1)}: usa un h más grande.</p>` : null}
      ${paso(1, tx('Arma un cuaderno con la malla y el código dentro.'), html`<div class="fila"><button class="tb pri" disabled=${!m || oc} onClick=${arma}>${oc ? tx('Un momento…') : tx('Armar el cuaderno')}</button>${C ? html`<button class="tb" onClick=${() => act.fuera('carpeta')}>Ver la carpeta</button>` : null}</div>${C ? html`<code class="ruta">${C.archivo} · ${C.mb} MB</code>` : null}`)}
      ${paso(2, tx('En Colab: Archivo → Subir cuaderno; Entorno de ejecución → GPU T4; Ejecutar todo.'), html`<div class="fila"><button class="tb" disabled=${!C} onClick=${() => act.fuera('colab')}>Abrir Colab en el navegador</button></div>`)}
      ${paso(3, tx('Al terminar se descarga un .zip: tráelo aquí para verlo.'), html`<div class="fila"><label class=${'tb' + (oc ? ' dis' : '')} style="cursor:pointer">Traer resultados…<input type="file" accept=".zip" style="display:none" onChange=${(e) => { trae(e.target.files[0]); e.target.value = ''; }} /></label></div>`)}
      ${err ? html`<p class="error">✗ ${err}</p>` : null}</section>`;
}

// ---------------------------------------------------------------------------- pestaña Modal
// La adaptativa cuesta más por celda: las vecinas se leen de tablas y los cambios de tamaño se suman aparte (38.4 ms con 1.27 M celdas, 27-12-2026)
const NS_ARBOL = 30;
// Costo = tiempo de contenedor · tarifa. Tiempo = pasos · segundos por paso, y pasos = t / Δt.
const REF = { gpu: 'A100-40GB', ns: 11 };            // 0.024 s por paso con 2.19 M celdas (cfd_3d.py, 25-12-2026): 11 ns por celda y paso
export function costoModal(mo, C, c, m, I, medidas, caso) {
  const G = C && C.gpus.find((g) => g.k === mo.gpu);
  if (!G || !m) return {};
  const d3 = caso !== '2d', pr = d3 ? String(c.precision) : '64';
  const M = medidas.filter((x) => x.gpu === mo.gpu && x.precision === pr && x.dim === CASOS[caso].dim && !x.arbol === !m.adaptativa && !x.simulado === !C.simulado).sort((a, b) => Math.abs(a.celdas - m.fluido) - Math.abs(b.celdas - m.fluido))[0];
  const sp = M ? M.s_paso * m.fluido / M.celdas : d3 && mo.gpu === REF.gpu ? (m.adaptativa ? NS_ARBOL : REF.ns) * 1e-9 * m.fluido : null;
  // Δt de la última corrida, llevado a esta malla (Δt ∝ h); sin corridas, Δt = CFL · h / (|u| + c) con |u| + c ≈ 3500 m/s
  const dt = I && I.dt_ns ? I.dt_ns * (I.h_mm ? hFino(m) / hFino(I) : 1) : num(c.cfl, 0.4) * hFino(m) * 1e-3 / 3500 * 1e9;
  const pasos = num(c.t_fin_ms, 1) * 1e6 / dt, seg = sp ? pasos * sp : null;
  return { G, sp, pasos, seg, usd: seg ? seg / 3600 * G.usd_h : null, medido: !!M };
}
const durTxt = (s) => (s < 90 ? `${fx(s, 0)} s` : s < 5400 ? `${fx(s / 60, 0)} min` : `${fx(s / 3600, 1)} h`);

function TabModal({ st, act, caso, c, m, I, mem, mo, setMo }) {
  const [D, setD] = useState(null), [err, setErr] = useState(null);
  const leer = (refrescar) => { setErr(null); act.modal(refrescar).then((r) => { setD(r); setMo({ gpu: mo.gpu || r.valores.gpu, tope: mo.tope ?? r.valores.tope_usd.toFixed(2) }); }).catch((e) => setErr(e.message)); };
  useEffect(() => leer(false), []);
  if (err) return html`<section class="tarj"><h3>Modal</h3><p class="error">✗ ${err}</p><button class="tb" onClick=${() => leer(true)}>Reintentar</button></section>`;
  if (!D) return html`<section class="tarj"><h3>Modal</h3><p class="nota">Consultando la cuenta y las tarifas (no gasta)…</p></section>`;
  const C = D.cuenta, R = D.corrida;
  if (!C.sesion) return html`<section class="tarj am"><h3>Modal · sin sesión</h3>
      ${!C.instalado ? html`<p class="nota">Falta la biblioteca:</p><${Orden} t=${tx`${C.python || 'python'} -m pip install modal`} />` : html`<p class="nota">Inicia sesión una vez, en una terminal (abre el navegador):</p><${Orden} t=${tx`${C.python || 'python'} -m modal setup`} />${C.error ? html`<p class="aviso">› ${C.error}</p>` : null}`}
      <button class="tb" onClick=${() => leer(true)}>Ya está, volver a mirar</button></section>`;
  const K = costoModal(mo, C, c, m, I, D.medidas, caso), G = K.G, memG = mem ? mem / 1024 : null;
  const lento = caso !== '2d' && G && G.f64 < 0.1 && String(c.precision) === '64';
  const topeSeg = G ? num(mo.tope, 0) / G.usd_h * 3600 : 0, corta = K.usd && K.usd > num(mo.tope, 0);
  return html`<section class="tarj"><h3>GPU <${Ayuda}>Costo = tiempo × tarifa, más cerca de un minuto de arranque. Si el ritmo dice «otro solver» o «sin medir», pulsa «Solo medir la velocidad» para tener el de este motor.<//>${C.simulado ? html` <span class="boceto" style="margin-left:auto">simulada en este equipo</span>` : null}</h3>
      <div class="gpus" role="radiogroup" aria-label="GPU">${C.gpus.map((g) => html`<button role="radio" aria-checked=${mo.gpu === g.k} class=${mo.gpu === g.k ? 'on' : ''} disabled=${memG && memG > g.mem_gb * 0.9} onClick=${() => setMo({ gpu: g.k, ok: false })}><b>${g.n.replace('Nvidia ', '')}</b><span>${fx(g.usd_h, 2)} USD/h</span></button>`)}</div>
      ${lento ? html`<p class="aviso">› ${G.n} calcula en float64 a 1/${Math.round(1 / G.f64)} de su velocidad: con float32 (en Tiempo) rinde mucho más.</p>` : null}
      <div class="campos tres"><${RO} l="Memoria que pide" v=${memG ? `≈ ${fx(memG, 1)} GB${G ? tx` de ${G.mem_gb}` : ''}` : '≈ 1 GB'} />
        <${RO} l=${K.medido ? tx('Ritmo medido') : K.sp ? tx('Ritmo (otro solver)') : tx('Ritmo')} v=${K.sp ? tx`${fx(K.sp * 1000, 1)} ms/paso` : tx('sin medir')} />
        <${RO} l="Tiempo · costo" v=${K.usd ? `~${durTxt(K.seg)} · ${fx(K.usd, 2)} USD` : tx('mide primero')} /></div></section>
    <section class="tarj am"><h3>Gasto <${Ayuda}>Al llegar al tope la corrida se detiene sola y guarda su estado: se puede continuar después. Los cuadros se bajan solos mientras corre. Si cierras el programa, sigue corriendo en Modal; «Cancelar» sí la detiene.<//></h3>
      <div class="campos tres"><${Campo} l="Tope · USD" v=${mo.tope ?? ''} on=${(v) => setMo({ tope: v, ok: false })} /><${RO} l="Equivale a" v=${topeSeg > 0 ? durTxt(topeSeg) : '—'} /><${RO} l="Consumo del mes" v=${C.usado_usd !== null && C.usado_usd !== undefined ? `${fx(C.usado_usd, 2)} USD${C.cobrado_usd === 0 ? tx(' · cubierto') : ''}` : '—'} /></div>
      ${corta ? html`<p class="aviso">› Con este tope la corrida se cortaría antes de terminar.</p>` : null}
      ${I && I.t_ms > 0 ? html`<label class="casilla"><input type="checkbox" checked=${!!mo.cont} onChange=${(e) => setMo({ cont: e.target.checked })} /> Continuar desde t = ${fx(I.t_ms, 3)} ms en vez de empezar de cero</label>` : null}
      <label class="casilla"><input type="checkbox" checked=${mo.ok} onChange=${(e) => setMo({ ok: e.target.checked })} /> Acepto gastar hasta ${fx(num(mo.tope, 0), 2)} USD de mi cuenta de Modal</label>
      <div class="fila"><button class="tb" disabled=${!mo.ok || !m || !mo.gpu} onClick=${() => { act.set({ ventana: null }); act.lanzarModal(caso, mo, D.valores.banco_pasos); }}>Solo medir la velocidad (${D.valores.banco_pasos * 2} pasos)</button></div></section>
    ${R ? html`<section class="tarj"><h3>Última corrida en Modal</h3><div class="kv"><span>Estado</span><span>${({ ok: tx('terminó'), tope: tx('llegó al tope'), corriendo: tx('corriendo'), cancelada: tx('cancelada'), banco: tx('medida'), error: tx('falló') })[R.estado] || R.estado}</span><span>GPU · costo</span><span>${R.gpu} · ${fx(R.usd, 2)} USD</span><span>Cuadros bajados</span><span>${R.bajados}</span></div></section>` : null}`;
}

// ============================================================================ ventana Importar: ya hay un modelo abierto
export function VentanaImportar({ st, act }) {
  const f = st.porImportar, demo = f === 'demo', nom = demo ? tx('Motor de prueba') : f.name.replace(/\.(step|stp)$/i, '');
  const cerrar = () => act.set({ ventana: null, porImportar: null });
  const T = (st.proy.tapas || []).length, Gr = (st.proy.grupos || []).length;
  return html`<div class="velo" onClick=${(e) => e.target === e.currentTarget && cerrar()}><div class="ventana brk" role="dialog" aria-modal="true" aria-labelledby="imp-tit" style="max-width:560px">
    <header><div><span class="lab">Importar</span><h2 id="imp-tit">${nom}</h2></div><button class="tb cerrar" onClick=${cerrar} aria-label="Cerrar">×</button></header>
    <div class="cuerpo"><section class="tarj act"><h3>¿Dónde lo pongo? <${Ayuda}>Un proyecto nuevo es lo normal si es otro motor: «${st.proyecto}» queda como está.<//></h3>
      <button class="tb pri" onClick=${() => (demo ? act.importarDemo(true) : act.traer(f, true))}>En un proyecto nuevo ▸</button></section>
    <section class="tarj am"><h3>O reemplazar el modelo de «${st.proyecto}»</h3>
      <p class="aviso">› Se borran su volumen de gas${T || Gr ? tx`, sus ${T} tapa(s) y sus ${Gr} grupo(s)` : tx(', sus tapas y sus grupos')}. Las mallas y corridas quedan, pero hay que volver a mallar.</p>
      <button class="tb peligro" onClick=${() => (demo ? (cerrar(), act.reemplazarDemo()) : act.traer(f, false))}>Reemplazar</button></section></div>
    <footer><span style="flex:1"></span><button class="tb" onClick=${cerrar}>Cancelar</button></footer>
  </div></div>`;
}
