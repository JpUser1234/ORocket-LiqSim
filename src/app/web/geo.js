// Geometría: lo que se deriva del modelo, el gas y los grupos, y los cuatro pasos del panel derecho.
import { html, tx, txm, nomG, idioma, useState, useEffect, fx, num, nC, COLORES, TIPOS_BC, TBK, Campo, Sel, RO, Ayuda, Seg, Prog, gr } from './util.js';
import { reac } from './ventanas.js';

export const G0 = () => ({ id: 'g0', n: 'pared', t: 'wall', caras: [], c: COLORES[0], p: { term: 0 } });
const PROP = [tx('Oxidante (de la reacción)'), tx('Combustible (de la reacción)'), tx('Mezcla a la O/F de la reacción')];
const DEF = {
  in_m: { prop: 0, fase: 0, m: '0.5', T: '300', rho: '800', dir: 0, alfa: '30', uax: '20', ur: '0', ut: '10', pert: '0', A_or: '', rhol: '', Cd: '', d32: '', cono: '', lam: '' },
  in_p: { prop: 0, fase: 0, p0: '300', T0: '300', dir: 0, alfa: '30', uax: '20', ur: '0', ut: '10', A_or: '', rhol: '', Cd: '', d32: '', cono: '', lam: '' },
  out: { cond: 0, p: '13.66', T: '300' }, wall: { term: 0, Tw: '600', roz: 0, rug: '1.6' }, sym: {},
};
// Pasa caras a un grupo (salen del que tuvieran); con el primero, el de pared, quedan sin asignar.
export const ponerEn = (G, ids, gid) => G.map((g, i) => ({ ...g, caras: [...g.caras.filter((id) => !ids.includes(id)), ...(i > 0 && g.id === gid ? ids : [])] }));
export const esEnt = (g) => g.t === 'in_m' || g.t === 'in_p';
export function grupoNuevo(G, tipo, ids) {
  const base = { in: tx('entrada'), out: tx('salida'), wall: tx('grupo') }[tipo];
  let k = 1; while (G.some((g) => nomG(g.n) === `${base} ${k}`)) k++;
  const c = COLORES.slice(1).find((q) => !G.some((g) => g.c === q)) || COLORES[G.length % COLORES.length];
  // el propelente que todavía no trae ninguna entrada: es solo el valor de partida, se cambia en el grupo
  const p = tipo === 'in' ? { prop: G.some((g) => esEnt(g) && Number(valP(g, 'prop')) === 0) ? 1 : 0 } : {};
  return { id: 'g' + Date.now().toString(36), n: `${base} ${k}`, t: tipo === 'in' ? 'in_p' : tipo, caras: [...ids], c, p };
}
export const valP = (g, k) => (g.p && g.p[k] !== undefined ? g.p[k] : DEF[g.t][k]);

// ============================================================================ entrada líquida
// Las mismas cuentas que hace src/combustion/gotas.py al empezar, para verlas antes de correr.
const PSI = 6894.757293168;
export const esLiq = (g) => esEnt(g) && Number(valP(g, 'fase')) === 1;
export function chorro(g, D) {
  const F = D.liqDe(g), k = D.gotas;
  if (!F || !k) return null;
  if (F.falta) return { falta: F.falta };
  const v = (q, d) => num(valP(g, q), d), m = g.t === 'in_m';
  const T = v(m ? 'T' : 'T0', F.T_K), cara = D.areaDe(D.carasDe(g)), A = (v('A_or', 0) || cara) * 1e-6;
  const x = Math.max(F.Tc - T, 0.5) / (F.Tc - F.T0), rho = v('rhol', 0) || F.rho * x ** 0.22, sig = F.sigma * x ** 1.2, Cd = v('Cd', k.Cd);
  const md = m ? v('m', 0.5) : Cd * A * Math.sqrt(2 * rho * Math.max(v('p0', 300) * PSI - D.pc, 0));
  const V = md / (rho * A), alim = m ? D.pc + (md / (Cd * A)) ** 2 / (2 * rho) : v('p0', 300) * PSI;
  const dmax = Math.min(k.We * sig / (D.rhoGas * Math.max(V, 1) ** 2), Math.sqrt(4 * A / Math.PI)) * 1e6;
  const est = Math.min(Math.max(k.k32 * dmax, k.d32_um[0]), k.d32_um[1]);
  const Tb = F.B / (F.A - Math.log(Math.min(D.pc, 0.98 * F.pc))) - F.C, psat = Math.exp(F.A - F.B / (T + F.C));
  return { F, T, A: A * 1e6, cara, rho, Cd, md, V, alim, est, d32: v('d32', 0) || est, Tb, psat, sobra: F.cl * (T - Tb) / F.L, superc: D.pc > F.pc };
}

// ============================================================================ derivados
export function derivar(st) {
  const { modelo, gas, proy } = st;
  const CF = {};
  const eje = modelo && modelo.eje;
  if (modelo) for (const c of modelo.caras) CF[c.id] = { ...c, tapa: false, eje: !c.rasgo, rc: c.rasgo ? c.rasgo.r : 0, dd: c.rasgo ? c.rasgo.d : 0, thr: c.rasgo ? c.rasgo.th : 0 };
  for (const t of proy.tapas || []) {
    let rc = 0, th = 0, ax = false, s = null;
    if (eje) {
      const d = t.centro.map((x, i) => x - eje.o[i]);
      s = d.reduce((q, x, i) => q + x * eje.a[i], 0);
      const rv = d.map((x, i) => x - s * eje.a[i]);
      rc = Math.hypot(...rv);
      th = (Math.atan2(rv.reduce((q, x, i) => q + x * eje.e2[i], 0), rv.reduce((q, x, i) => q + x * eje.e1[i], 0)) * 180 / Math.PI + 360) % 360;
      ax = rc < 0.05 && Math.abs(t.normal.reduce((q, x, i) => q + x * eje.a[i], 0)) > 0.999;
    }
    CF['tapa:' + t.id] = { id: 'tapa:' + t.id, tipo: tx('Tapa'), nombre: nomG(t.nombre), desc: tx`${t.nombre} · disco Ø${fx(2 * t.radio)} · desde la cara ${t.cara}`,
      area: Math.PI * t.radio * t.radio, perim: 2 * Math.PI * t.radio, tapa: true, axisim: ax, transversal: false, rc, thr: th, dd: 2 * t.radio,
      eje: rc < 0.05, s: [s, s], r: rc < 0.05 ? [0, t.radio] : [rc - t.radio, rc + t.radio], on: t.on !== false };
  }
  const cerrado = !!gas && !st.gasViejo && (gas.estado === 'cerrado' || gas.estado === 'recinto');
  const moj = cerrado ? gas.mojadas : {};
  const boca = cerrado ? gas.boca || null : null;      // tapa abierta al recinto: ya no es un borde del gas
  if (moj.recinto !== undefined) CF.recinto = { id: 'recinto', tipo: tx('Recinto'), nombre: tx('Recinto'), desc: tx('Borde del recinto exterior (campo lejano)'), area: moj.recinto, axisim: true, eje: true };
  const grupos = proy.grupos && proy.grupos.length ? proy.grupos : [G0()];
  const g0 = grupos[0];
  const deCara = {};
  grupos.forEach((g, i) => { if (i > 0) g.caras.forEach((id) => { deCara[id] = g; }); });
  // el borde del recinto lleva la condición de la salida a la que da la boca; sin ella, aire en reposo a p ambiente
  const aire = { id: 'recinto', n: 'recinto (abierto)', t: 'out', caras: [], c: '#4de1ff', p: {}, auto: true };
  const gBoca = boca && deCara[boca];
  const gRec = deCara.recinto || (gBoca && gBoca.t === 'out' ? gBoca : aire);
  const grupoDe = (id) => (id === boca && boca ? gRec : moj[id] === undefined ? null : id === 'recinto' ? gRec : deCara[id] || g0);
  const ids = Object.keys(moj);
  const carasDe = (g) => ids.filter((id) => grupoDe(id) === g);
  const areaDe = (l) => l.reduce((s, id) => s + (moj[id] ?? (CF[id] ? CF[id].area : 0)), 0);
  const nombre = (id) => (CF[id] ? (CF[id].tapa || id === 'recinto' ? CF[id].nombre : tx('Cara ') + id) : id);
  // ---- lo que hace falta para una entrada líquida: el líquido de cada lado de la reacción, y el gas de la cámara contra el que se rompe
  const rx = reac(st), pc = num(rx.pc_psi, 255.46) * PSI, gotas = rx.P && rx.P.gotas;
  const liqDe = (g) => (rx.P && rx.P.liquido ? rx.P.liquido[Number(valP(g, 'prop')) === 1 ? 'combustible' : 'oxidante'] : null);
  const rhoGas = rx.P ? pc * rx.P.MW * 1e-3 / (8.314462618 * rx.P.Tc) : 2;
  const L = { liqDe, gotas, pc, rhoGas, areaDe, carasDe };
  // ---- revisión
  const ent = grupos.filter((g) => esEnt(g) && carasDe(g).length);
  const sal = grupos.filter((g) => g.t === 'out' && carasDe(g).length);
  if (moj.recinto !== undefined && gRec === aire) sal.push(aire);
  const tapasOn = (proy.tapas || []).filter((t) => t.on !== false);
  const libres = cerrado ? tapasOn.filter((t) => 'tapa:' + t.id !== boca && grupoDe('tapa:' + t.id) === g0) : [];
  // entradas o salidas puestas en la pared de la que salió una tapa: casi seguro se quería la tapa
  const pegadas = [];
  grupos.forEach((g, i) => { if (i > 0 && (esEnt(g) || g.t === 'out')) g.caras.forEach((id) => { const t = tapasOn.find((q) => String(q.cara) === id); if (t) pegadas.push({ g, id, t }); }); });
  const probs = [], avisos = [];            // probs impide correr; avisos, no
  if (!cerrado) probs.push(tx('El volumen de gas no está cerrado (paso 2).'));
  else {
    if (!ent.length) probs.push(tx('Falta al menos una entrada.'));
    if (!sal.length) probs.push(tx('Falta una salida.'));
    pegadas.forEach(({ g, id, t }) => avisos.push(tx`«${g.n}» tiene la cara ${id}, que es la pared de metal alrededor de «${t.nombre}»: el gas cruzaría el metal.`));
    libres.forEach((t) => avisos.push(tx`«${t.nombre}» no está en ningún grupo: se comporta como una pared.`));
    grupos.forEach((g, i) => { if (i > 0 && !carasDe(g).length) avisos.push(tx`El grupo «${g.n}» no tiene caras: no hace nada.`); });
    if (gBoca && gBoca.t !== 'out') avisos.push(tx`«${gBoca.n}» tiene la boca abierta al recinto pero no es una salida: el borde del recinto queda como aire en reposo.`);
    ent.filter(esLiq).forEach((g) => {
      const q = chorro(g, L);
      if (Number(valP(g, 'prop')) === 2) probs.push(tx`«${g.n}» es líquida y lleva la mezcla de los dos propelentes: elige oxidante o combustible.`);
      else if (q && q.falta) probs.push(tx`«${g.n}»: ${q.falta}. Ponla como gas.`);
      else if (q && q.T >= 0.97 * q.F.Tc) probs.push(tx`«${g.n}»: a ${fx(q.T, 0)} K no hay ${q.F.nombre} líquido (punto crítico ${fx(q.F.Tc, 0)} K).`);
      else if (q && !(num(valP(g, 'A_or'), 0) > 0) && q.V < 5) avisos.push(tx`«${g.n}»: con el área de sus caras (${fx(q.cara, 1)} mm²) el líquido entra a ${fx(q.V, 1)} m/s. Un orificio de inyector da decenas de m/s: escribe el área de salida del orificio.`);
    });
    if (rx.P && rx.P.criogenico && ent.length && !ent.some(esLiq)) probs.push(tx`${rx.P.nombre} es criogénico: pon en fase líquida al menos una de sus entradas.`);
    const pr = new Set(ent.map((g) => Number(valP(g, 'prop'))));
    if (ent.length && pr.size === 1 && !pr.has(2)) avisos.push(tx`Todas las entradas traen ${pr.has(0) ? 'oxidante' : 'combustible'}: sin el otro propelente no hay combustión.`);
  }
  // ---- modos. Una tapa a ras que es pared no cambia nada para el gas: cuenta como de revolución
  const efAx = (id) => { const c = CF[id]; if (!c) return true; const g = grupoDe(id); return c.axisim || c.transversal || (c.tapa && g && g.t === 'wall'); };
  const rasgos = (gas && cerrado ? gas.rasgos || [] : []).map((r) => ({ r: r.r, th: r.th, d: r.d }));
  ids.forEach((id) => { const g = grupoDe(id), c = CF[id]; if (c && g && g.t !== 'wall' && !efAx(id) && !c.eje) rasgos.push({ r: c.rc, th: c.thr, d: c.dd }); });
  const per = (rs) => {
    if (!rs.length) return null;
    const n = rs.length, dif = (a, b) => { const d = Math.abs(a - b) % 360; return Math.min(d, 360 - d); };
    for (let k = n; k >= 1; k--) {
      if (n % k) continue;
      if (rs.every((f) => rs.some((g) => Math.abs(g.r - f.r) < 0.05 && Math.abs(g.d - f.d) < 0.05 && dif(g.th, f.th + 360 / k) < 0.5))) return k;
    }
    return 1;
  };
  const kP = per(rasgos);
  const aTot = areaDe(ids), aAx = areaDe(ids.filter(efAx));
  const fracAx = aTot ? aAx / aTot : 0;
  const swirl = ent.some((g) => valP(g, 'dir') === 1 || (valP(g, 'dir') === 2 && num(valP(g, 'ut'), 0) !== 0));
  const ax2d = cerrado && !!eje && fracAx > 0.99 && !rasgos.length;
  // tapas fuera del eje con condición: el 2D las reparte en un anillo de la misma área (mallador.py, _anillos)
  const anillo = cerrado && eje ? ids.filter((id) => CF[id] && CF[id].tapa && !CF[id].axisim && grupoDe(id).t !== 'wall') : [];
  // y los conductos que salen de esas tapas: el anillo ya lleva el área con la que llegan a la cámara
  const xy = (r, th) => [r * Math.cos(th * Math.PI / 180), r * Math.sin(th * Math.PI / 180)];
  const suyo = (f) => anillo.some((id) => { const c = CF[id], [x, y] = xy(f.r, f.th), [u, v] = xy(c.rc, c.thr); return Math.hypot(x - u, y - v) < c.dd / 2 + 0.05; });
  const aprox2d = cerrado && !!eje && !ax2d && fracAx > 0.9 && anillo.length > 0 && rasgos.every(suyo);
  const cunaOk = cerrado && !!eje && kP !== 1;
  return { CF, eje, cerrado, moj, grupos, g0, grupoDe, carasDe, areaDe, ids, nombre, ent, sal, probs, avisos, pegadas, libres, tapasOn, boca, gRec, aire, anillo, aprox2d, efAx, rasgos, kP, fracAx, swirl, ax2d, cunaOk, aTot, ...L };
}

// ============================================================================ editor de un grupo
function fichaLiquida(f, g, D, v, P, Pn) {
  const m = g.t === 'in_m', q = chorro(g, D), ok = q && !q.falta;
  f.push(m ? html`<${Campo} l="ṁ (kg/s)" v=${v('m')} on=${P('m')} />` : html`<${Campo} l="p de alimentación (psi)" v=${v('p0')} on=${P('p0')} />`,
    html`<${Campo} l="T del líquido (K)" v=${v(m ? 'T' : 'T0')} on=${P(m ? 'T' : 'T0')} />`,
    html`<${Campo} l="Área de salida del orificio (mm²)" a="La sección por la que sale el chorro. Vacío = el área de las caras del grupo." v=${v('A_or')} on=${P('A_or')} ph=${tx('la de sus caras: ') + fx(D.areaDe(D.carasDe(g)), 1)} />`,
    html`<${Campo} l="Coef. de descarga Cd" a="La parte del caudal ideal que deja pasar el orificio. Vacío = el valor típico que se ve en gris." v=${v('Cd')} on=${P('Cd')} ph=${ok ? String(D.gotas.Cd) : ''} />`,
    html`<${Campo} l="D32 de las gotas (µm)" a="Tamaño medio de gota. Vacío = estimado; si tienes una medida de tu inyector, escríbela." v=${v('d32')} on=${P('d32')} ph=${ok ? tx('estimado: ') + fx(q.est, 0) : ''} />`,
    html`<${Campo} l="Apertura del chorro ± (°)" a="Cuánto se abren las gotas alrededor de la dirección del chorro." v=${v('cono')} on=${P('cono')} ph=${ok ? String(D.gotas.cono_deg) : ''} />`,
    html`<${Campo} l="Grosor de la lámina (mm)" a="Para inyectores con giro: el líquido sale solo por un anillo de este grosor, pegado al borde de la cara. 0 = por toda la cara." v=${v('lam')} on=${P('lam')} ph="0: sale por toda la cara" />`,
    html`<${Campo} l="ρ del líquido (kg/m³)" v=${v('rhol')} on=${P('rhol')} ph=${ok ? tx('de tabla: ') + fx(q.rho, 0) : ''} />`,
    html`<${Sel} l="Dirección" a="Normal: perpendicular a la cara. Cono con swirl: inclinado α y girando alrededor del eje. Componentes: escribes tú las tres velocidades." v=${v('dir')} opts=${[tx('Normal a la cara'), tx('Cono con swirl (α)'), tx('Componentes (axial, radial, tangencial)')]} on=${Pn('dir')} />`);
  if (v('dir') === 1) f.push(html`<${Campo} l="α semiángulo (°)" v=${v('alfa')} on=${P('alfa')} />`);
  if (v('dir') === 2) f.push(html`<${Campo} l="u axial (m/s)" v=${v('uax')} on=${P('uax')} />`, html`<${Campo} l="u radial (m/s)" v=${v('ur')} on=${P('ur')} />`, html`<${Campo} l="u tangencial (m/s)" v=${v('ut')} on=${P('ut')} />`);
  if (!ok) { f.push(html`<div class="campo ancho"><p class="error">✗ ${q ? q.falta : tx('la reacción todavía no se ha leído')}</p></div>`); return; }
  f.push(html`<${RO} l="Velocidad = ṁ / (ρ·A)" v=${fx(q.V, 1) + ' m/s'} />`,
    m ? html`<${RO} l=${tx`Alimentación que pide (cámara a ${fx(D.pc / PSI, 0)} psi)`} v=${fx(q.alim / PSI, 0) + ' psi'} />` : html`<${RO} l=${tx`ṁ con la cámara a ${fx(D.pc / PSI, 0)} psi`} v=${fx(q.md, 4) + ' kg/s'} />`,
    html`<${RO} l="A la presión de la cámara hierve a" v=${q.superc ? tx('supercrítico') : fx(q.Tb, 0) + ' K'} />`,
    html`<${RO} l="Se evapora solo, sin calor del gas" a="La parte que hierve al salir, porque llega más caliente que su punto de ebullición en la cámara." v=${q.sobra > 0 ? fx(100 * Math.min(q.sobra, 1), 0) + ' %' : tx('nada')} />`);
  const notas = [];
  if (q.psat > q.alim) notas.push(html`<p class="aviso">› A ${fx(q.T, 0)} K su presión de vapor es ${fx(q.psat / PSI, 0)} psi, más que la de alimentación: llega hirviendo al orificio, y ${m ? tx('para ese caudal hará falta más presión que la calculada') : tx('pasa menos caudal que el calculado')}.</p>`);
  if (notas.length) f.push(html`<div class="campo ancho">${notas}</div>`);
}
export function EditorGrupo({ g, D, cambiar }) {
  const v = (k) => valP(g, k);
  const P = (k) => (x) => cambiar({ p: { ...g.p, [k]: x } });
  const Pn = (k) => (x) => cambiar({ p: { ...g.p, [k]: Number(x) } });
  const A = D.areaDe(D.carasDe(g));
  const f = [];
  if (esEnt(g)) {
    f.push(html`<${Sel} l="Propelente" v=${v('prop')} opts=${PROP} on=${Pn('prop')} ancho />`,
      html`<${Sel} l="Fase" v=${v('fase')} opts=${[tx('Gas: entra ya como vapor'), tx('Líquido: gotas que se evaporan')]} ancho on=${(x) => {
        const F = D.liqDe(g), k = g.t === 'in_m' ? 'T' : 'T0';
        cambiar({ p: { ...g.p, fase: Number(x), [k]: Number(x) === 1 ? (F && F.T_K ? String(+F.T_K.toFixed(1)) : v(k)) : '300' } });
      }} />`);
  }
  if (esLiq(g)) fichaLiquida(f, g, D, v, P, Pn);
  else if (g.t === 'in_m' || g.t === 'in_p') {
    if (g.t === 'in_m') {
      const Vl = num(v('m'), 0) / (num(v('rho'), 1) * A * 1e-6);
      f.push(html`<${Campo} l="ṁ (kg/s)" v=${v('m')} on=${P('m')} />`, html`<${Campo} l="T (K)" v=${v('T')} on=${P('T')} />`,
        html`<${Campo} l="ρ del líquido (kg/m³)" a="Solo sirve para ver aquí la velocidad que llevaría como líquido. Al CFD entra como vapor." v=${v('rho')} on=${P('rho')} />`, html`<${RO} l="Área de sus caras" v=${fx(A, 1) + ' mm²'} />`,
        html`<${RO} l="V líquido = ṁ / (ρ·A)" v=${fx(Vl, 2) + ' m/s'} />`,
        html`<${Sel} l="Dirección" a="Normal: perpendicular a la cara. Cono con swirl: inclinado α y girando alrededor del eje. Componentes: escribes tú las tres velocidades." v=${v('dir')} opts=${[tx('Normal a la cara'), tx('Cono con swirl (α)'), tx('Componentes (axial, radial, tangencial)')]} on=${Pn('dir')} ancho />`);
      if (v('dir') === 1) {
        const al = num(v('alfa'), 0) * Math.PI / 180;
        f.push(html`<${Campo} l="α semiángulo (°)" v=${v('alfa')} on=${P('alfa')} />`, html`<${RO} l="u axial = V·cos α" v=${fx(Vl * Math.cos(al), 2) + ' m/s'} />`,
          html`<${RO} l="u tangencial = V·sen α" v=${fx(Vl * Math.sin(al), 2) + ' m/s'} />`);
      }
      if (v('dir') === 2) f.push(html`<${Campo} l="u axial (m/s)" v=${v('uax')} on=${P('uax')} />`, html`<${Campo} l="u radial (m/s)" v=${v('ur')} on=${P('ur')} />`, html`<${Campo} l="u tangencial (m/s)" v=${v('ut')} on=${P('ut')} />`);
    } else {
      f.push(html`<${Campo} l="p₀ (psi)" a="La presión con que alimentas la entrada. El caudal sale del cálculo." v=${v('p0')} on=${P('p0')} />`, html`<${Campo} l="T₀ (K)" v=${v('T0')} on=${P('T0')} />`);
    }
  } else if (g.t === 'out') {
    f.push(html`<${Sel} l="Condición" a="Presión estática: lo normal. No reflejante: para el borde de un recinto; deja salir las ondas sin eco. Extrapolación: si el gas sale siempre supersónico." v=${v('cond')} opts=${[tx('Presión estática'), tx('No reflejante'), tx('Extrapolación supersónica')]} on=${Pn('cond')} ancho />`,
      html`<${Campo} l="p ambiente (psi)" a="La del aire de afuera. Donde el gas sale supersónico no influye." v=${v('p')} on=${P('p')} />`, html`<${Campo} l="T si entra flujo (K)" v=${v('T')} on=${P('T')} />`);
  } else if (g.t === 'wall') {
    f.push(html`<${Sel} l="Térmica" a=${html`<p><b>Adiabática:</b> no pierde calor.</p><p><b>Temperatura fija:</b> la que escribas.</p><p><b>La del térmico:</b> la que salga de «Pared del motor». Corre primero con adiabática, calcula el térmico y vuelve a correr con esta.</p>`} v=${v('term')} opts=${[tx('Adiabática'), tx('Temperatura fija'), tx('La del térmico')]} on=${Pn('term')} />`,
      html`<${Sel} l="Rozamiento" v=${v('roz')} opts=${[tx('Sin rozamiento'), tx('Con rozamiento')]} on=${Pn('roz')} />`);
    if (v('term') === 1) f.push(html`<${Campo} l="T pared (K)" v=${v('Tw')} on=${P('Tw')} />`);
  }
  return f.length ? html`<div class="campos">${f}</div>` : null;
}

// ============================================================================ sección meridiana coloreada por grupo
export function Seccion({ gas, D, alto = 200, sel }) {
  const sec = gas && gas.seccion;
  if (!sec || !sec.tramos) return html`<p class="aviso">${sec && sec.error ? tx('El corte falló: ') + sec.error : tx('Sin corte meridiano (el modelo no tiene eje de revolución).')}</p>`;
  if (sec.plano) alto = Math.round(1.6 * alto);              // un corte plano se ve entero, a los dos lados del eje
  const pts = sec.tramos.flatMap((t) => t.sr);
  const s0 = Math.min(...pts.map((p) => p[0])), s1 = Math.max(...pts.map((p) => p[0]));
  const rM = Math.max(...pts.map((p) => p[1])), r0 = sec.plano ? Math.min(...pts.map((p) => p[1])) : 0;
  const W = 1000, m = 16, k = Math.min((W - 2 * m) / (s1 - s0), (alto - 2 * m) / (rM - r0)), yE = alto - m + r0 * k;
  const X = (s) => m + (s1 - s) * k, Y = (r) => yE - r * k;
  const d = (sr) => 'M' + sr.map((p) => `${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join('L');
  return html`<svg viewBox=${`0 0 ${W} ${alto}`} style="width:100%;height:auto;display:block;background:#05080d;border:1px dashed rgba(77,225,255,.18)">
    <line x1=${m} y1=${yE} x2=${W - m} y2=${yE} stroke="#3d5566" stroke-dasharray="6 5" />
    ${sec.perfil ? html`<path d=${d(sec.perfil)} fill="none" stroke="#ffd08a" stroke-width="1" stroke-dasharray="3 3" opacity=".7" />` : null}
    ${sec.tramos.filter((t) => t.id !== 'eje').map((t) => {
      const g = D.grupoDe(t.id);
      const fuerte = g && g !== D.g0;
      const op = sel && g !== sel ? 0.3 : 1;
      return html`<path d=${d(t.sr)} fill="none" stroke-linecap="round" stroke=${g ? g.c : '#3d5566'} stroke-width=${fuerte ? 4.5 : 2} opacity=${op}><title>${D.nombre(t.id)} · ${g ? g.n : '—'}</title></path>`;
    })}
    <text x=${m} y="12" fill="#7f93a3" font-size="11" font-family="JetBrains Mono,monospace">s ${fx(s1, 1)}</text>
    <text x=${W - m} y="12" fill="#7f93a3" font-size="11" text-anchor="end" font-family="JetBrains Mono,monospace">s ${fx(s0, 1)}</text>
  </svg>`;
}

// ============================================================================ eje de revolución
const dirN = (a) => { const i = a.findIndex((x) => Math.abs(Math.abs(x) - 1) < 1e-4); return i >= 0 ? 'XYZ'[i] : `(${a.map((x) => fx(x, 2)).join(', ')})`; };
const mismoEje = (p, q) => {                                 // la misma recta, aunque el punto o el sentido sean otros
  const L = Math.hypot(...q.a), esc = p.a.reduce((s, x, i) => s + x * q.a[i], 0) / (L * Math.hypot(...p.a));
  const d = p.o.map((x, i) => x - q.o[i]), t = d.reduce((s, x, i) => s + x * q.a[i], 0) / L;
  return Math.abs(Math.abs(esc) - 1) < 1e-6 && Math.hypot(...d.map((x, i) => x - t * q.a[i] / L)) < 1e-3;
};
export function TarjetaEje({ st, D, act }) {
  const M = st.modelo, dado = st.proy.eje, e = M && M.eje;
  const [B, setB] = useState(null);                        // { o, a } en texto mientras se escribe a mano
  useEffect(() => setB(null), [dado, st.proyecto]);
  if (!M) return null;
  const C = M.ejes || [], cual = !dado ? 'auto' : (() => { const i = C.findIndex((c) => mismoEje(c, dado)); return i < 0 ? 'mano' : String(i); })();
  const centro = M.bbox ? [0, 1, 2].map((i) => (M.bbox[i] + M.bbox[i + 3]) / 2) : [0, 0, 0];
  const v = B || { o: (e ? e.o : centro).map((x) => fx(x, 3)), a: (e ? e.a : [0, 0, 1]).map((x) => String(+x.toFixed(6))) };
  const pon = (k, i) => (x) => setB({ ...v, [k]: v[k].map((y, j) => (j === i ? x : y)) });
  const s1 = st.seleccion.length === 1 ? D.CF[st.seleccion[0]] : null;
  const tapa = s1 && s1.tapa ? (st.proy.tapas || []).find((t) => 'tapa:' + t.id === s1.id) : null;
  const borde = s1 && !s1.rev && !s1.tapa && (st.bordes || [])[0];
  const deCara = s1 && s1.rev ? [tx`Usar el eje de la cara ${s1.id}`, s1.rev] : tapa ? [tx`Usar la recta que cruza «${tapa.nombre}» por su centro`, { o: tapa.centro, a: tapa.normal }]
    : borde ? [tx`Usar el eje del borde redondo de la cara ${s1.id} (Ø${fx(2 * borde.radio)})`, { o: borde.centro, a: borde.normal }] : null;
  const usar = () => { const q = { o: v.o.map((x) => num(x, NaN)), a: v.a.map((x) => num(x, NaN)) };
    if ([...q.o, ...q.a].some((x) => !isFinite(x))) return act.aviso(tx('El eje necesita tres números para el punto y tres para la dirección.'), true);
    if (Math.hypot(...q.a) < 1e-9) return act.aviso(tx('La dirección no puede ser cero.'), true);
    return act.ponerEje(q); };
  return html`<section class="tarj"><h3>Eje <${Ayuda}>El 2D axisimétrico y la cuña giran alrededor de él; el 3D solo lo usa para medir el empuje y orientar los cortes. Para usar el eje de una pieza, elige en el visor un cilindro, un cono o una tapa y aparecerá un botón.<//><span class="mono" style="margin-left:auto;font-size:11px;letter-spacing:0;color:var(--txt3)">${!e ? tx('sin eje') : `${dado ? tx('elegido por ti') : tx('automático')} · ${dirN(e.a)}`}</span></h3>
    <div class="campos"><${Sel} l="Girar alrededor de" v=${cual} ancho on=${(x) => (x === 'auto' ? act.ponerEje(null) : x === 'mano' ? null : act.ponerEje({ o: C[+x].o, a: C[+x].a }))}
      opts=${[{ v: 'auto', n: C.length ? tx`Automático: el de más área (${dirN(C[0].a)}, ${Math.round(100 * C[0].frac)} %)` : tx('Automático (el modelo no tiene caras de revolución)') },
        ...C.map((c, i) => ({ v: String(i), n: tx`${dirN(c.a)} por (${c.o.map((x) => fx(x, 1)).join(', ')}) · ${fx(100 * c.frac, 1)} % del área · ${nC(c.n)}` })), ...(cual === 'mano' ? [{ v: 'mano', n: tx('Puesto a mano') }] : [])]} /></div>
    ${deCara ? html`<button class="tb" onClick=${() => act.ponerEje(deCara[1])}>${deCara[0]}</button>` : null}
    <details open=${cual === 'mano' || !!B}><summary class="lab" style="cursor:pointer">A mano: un punto y una dirección</summary>
      <div class="campos tres" style="margin-top:8px">${['x', 'y', 'z'].map((n, i) => html`<${Campo} l=${tx`Punto ${n} (mm)`} v=${v.o[i]} on=${pon('o', i)} />`)}${['x', 'y', 'z'].map((n, i) => html`<${Campo} l=${tx`Dirección ${n}`} v=${v.a[i]} on=${pon('a', i)} />`)}</div>
      <div class="fila" style="margin-top:8px">${['X', 'Y', 'Z'].map((n, i) => html`<button class="tb chico" onClick=${() => setB({ ...v, a: [0, 1, 2].map((j) => (j === i ? '1' : '0')) })}>∥ ${n}</button>`)}
        <button class="tb pri chico" style="margin-left:auto" disabled=${!B} onClick=${usar}>Usar este eje</button></div></details>
    ${e ? html`<div class="kv"><span>De revolución respecto a él</span><span>${fx(100 * e.frac, 1)} % del área</span></div>` : null}
  </section>`;
}

// ============================================================================ paso 1 · importar
export function Paso0({ st, D, act }) {
  const M = st.modelo;
  const sel1 = st.seleccion.length === 1 ? D.CF[st.seleccion[0]] : null;
  const [ri, setRi] = useState('0'); const [ro, setRo] = useState('1');
  const plano = sel1 && !sel1.tapa && sel1.tipo === 'Plano';
  return html`
  <section class="tarj act"><h3>Archivo <${Ayuda}>Un .step con el motor, en una pieza o en varias. El programa no adivina qué es cada cara: lo dices tú en Contornos.<//></h3>
    ${M ? html`<div class="kv"><span>Archivo</span><span>${M.archivo}</span><span>Cuerpos</span><span>${M.cuerpos} → ${M.n_solidos} sólido${M.n_solidos > 1 ? 's' : ''}</span>
      <span>Caras · aristas</span><span>${M.n_caras} · ${M.n_aristas}</span><span>Tipos</span><span>${Object.entries(M.tipos).map(([k, v]) => `${txm(k)} ${v}`).join(' · ')}</span>
      <span>Tamaño</span><span>${M.largo ? `${fx(M.largo, 1)} × Ø${fx(M.diam, 1)} mm` : tx`diagonal ${fx(M.diag, 1)} mm`}</span>
      <span>Eje</span><span>${M.eje ? tx`${Math.round(100 * M.eje.frac)} % del área gira en torno a él` : tx('sin eje de revolución: solo 3D, o ponlo a mano')}</span></div>` : html`<p class="nota">Todavía no hay modelo.</p>`}
    <div class="fila"><label class="tb pri" style="cursor:pointer">Importar .step…<input type="file" accept=".step,.stp,.STEP,.STP" style="display:none" onChange=${(e) => e.target.files[0] && act.importar(e.target.files[0])} /></label>
      <button class="tb" onClick=${() => act.importarDemo()}>Motor de prueba</button></div>
    ${M && M.sin_fusionar ? html`<p class="aviso">Los ${M.n_solidos} cuerpos no se pudieron fusionar en el tiempo límite (casi siempre son roscas modeladas). Puedes verlo y girarlo, pero no sacar el gas: exporta el modelo con las roscas lisas (cilindros) y vuelve a importarlo.</p>`
      : M && M.n_solidos > 1 ? html`<p class="aviso">El archivo trae ${M.n_solidos} sólidos que no se tocan: se usa el conjunto, pero revisa que la cavidad sea una sola.</p>` : null}
  </section>
  <${TarjetaEje} st=${st} D=${D} act=${act} />
  ${sel1 ? html`<section class="tarj"><h3>Cara elegida</h3>
    <div class="kv"><span>Cara</span><span>${D.nombre(sel1.id)}</span><span>Tipo</span><span>${sel1.desc}</span>
      <span>s</span><span>${fx(sel1.s && sel1.s[0])} … ${fx(sel1.s && sel1.s[1])}</span><span>r</span><span>${fx(sel1.r && sel1.r[0])} … ${fx(sel1.r && sel1.r[1])}</span>
      <span>Área</span><span>${fx(sel1.area, 2)} mm²</span>${sel1.vecinas ? html`<span>Vecinas</span><span>${sel1.vecinas.join(', ')}</span>` : null}</div>
    ${plano ? html`<div class="campos"><${Campo} l="r interior (mm)" v=${ri} on=${setRi} /><${Campo} l="r exterior (mm)" v=${ro} on=${setRo} /></div>
      <div class="fila" style="flex-wrap:nowrap"><button class="tb" onClick=${() => act.dividir(sel1, num(ri, 0), num(ro, 1))}>Dividir la cara: ${num(ri, 0) > 0 ? tx('anillo') : tx('disco')} centrado ${sel1.transversal && D.eje ? tx('en el eje') : tx('en la cara')}</button><${Ayuda}>Para cuando el CAD no trae los orificios: marca un anillo o un disco en esta cara y lo deja como cara aparte, que puede ser una entrada.<//></div>` : null}
  </section>` : html`<section class="tarj"><h3>Cara elegida</h3><p class="nota">Clic en una cara del visor para ver qué es.</p></section>`}
  ${(st.proy.divisiones || []).length ? html`<section class="tarj"><h3>Caras divididas</h3>
    ${st.proy.divisiones.map((d, i) => html`<div class="fila mono" style="font-size:12px"><span style="flex:1">${d.r_in > 0 ? tx`anillo r ${d.r_in}–${d.r_out}` : tx`disco r ≤ ${d.r_out}`} sobre la cara ${d.cara}</span>
      <button class="tb chico peligro" onClick=${() => act.quitarDivision(i)}>Quitar</button></div>`)}</section>` : null}`;
}

// ============================================================================ paso 2 · volumen de gas
export function Paso1({ st, D, act }) {
  const g = st.gas, P = st.proy;
  const sel1 = st.seleccion.length === 1 ? D.CF[st.seleccion[0]] : null;
  const est = st.calculandoGas ? 'calc' : !g ? 'nada' : st.gasViejo ? 'viejo' : g.estado;
  const RT = {
    cerrado: [tx('✓ CERRADO'), tx('El gas queda encerrado entre paredes y tapas.'), 'var(--ok)'],
    recinto: [tx('✓ CERRADO · CON PLUMA'), tx('El gas sale por la boca al recinto, cuyo borde hace de salida.'), 'var(--ok)'],
    fuga: [tx('✗ FUGA'), tx('Queda una abertura sin tapar: elige la cara que llega a ella y crea una tapa con su borde.'), 'var(--mal)'],
    sin_gas: [tx('✗ SIN GAS'), tx('La semilla no cayó en ningún hueco: elige otra cara de la cavidad.'), 'var(--mal)'],
    viejo: [tx('· POR RECALCULAR'), tx('Cambiaron las tapas, la semilla o el recinto.'), 'var(--aviso)'],
    calc: [tx('· CALCULANDO…'), tx('Separando el gas del metal.'), 'var(--cian)'],
    nada: [tx('· SIN CALCULAR'), tx('Elige la semilla y tapa las aberturas.'), 'var(--aviso)'],
  }[est];
  const sec = g && g.seccion;
  const rec = P.recinto || { on: false, largo: '120', radio: '60', desde: '' };
  const setRec = (o) => act.setProy({ recinto: { ...rec, ...o } });
  return html`
  <section class="tarj vd"><h3>Semilla · dónde está el gas <${Ayuda}>Elige una cara de dentro del motor, una que toque el gas: así el programa sabe qué hueco es el gas.<//></h3>
    <span class="mono" style="font-size:12px">${P.semilla ? `${D.nombre(P.semilla.cara)} · ${D.CF[P.semilla.cara] ? D.CF[P.semilla.cara].desc : ''}` : tx('sin elegir')}</span>
    <button class=${'tb' + (st.picking === 'semilla' ? ' pri' : '')} onClick=${() => act.set(st.picking === 'semilla' ? { picking: null } : { picking: 'semilla', capa: 'solido' })}>${st.picking === 'semilla' ? tx('Cancelar · clic en una cara de la cavidad') : tx('Elegir en el visor')}</button>
  </section>
  <section class="tarj"><h3>Tapas · aberturas cerradas <${Ayuda}>Cierra con una tapa cada abertura: entradas, salidas y tobera. Haz clic en la cara redonda que llega a la abertura y aquí aparecerán sus bordes para crearla. SÍ / NO la enciende o la apaga sin borrarla.<//></h3>
    ${(P.tapas || []).length ? null : html`<p class="nota">Sin tapas todavía. Clic en una cara redonda que llegue a una abertura.</p>`}
    ${(P.tapas || []).map((t) => html`<div class="fila" style="align-items:flex-start;flex-wrap:nowrap">
      <button class=${'tb chico' + (t.on !== false ? ' pri' : ' peligro')} style="width:44px;padding:0" onClick=${() => act.tapa(t.id, { on: t.on === false })} aria-pressed=${t.on !== false}>${t.on !== false ? tx('SÍ') : tx('NO')}</button>
      <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:3px"><input value=${nomG(t.nombre)} onInput=${(e) => act.tapa(t.id, { nombre: e.target.value })} style="height:28px" />
        <span class="mono" style="font-size:11px;color:var(--txt3)">Ø${fx(2 * t.radio)} · s ${fx(t.s)} · desde la cara ${t.cara}</span></div>
      <button class="tb chico" onClick=${() => act.tapa(t.id, null)} aria-label="Borrar tapa">×</button></div>`)}
    ${D.cerrado && D.tapasOn.some((t) => D.moj['tapa:' + t.id] === undefined && 'tapa:' + t.id !== D.boca) ? html`<p class="nota">${D.tapasOn.filter((t) => D.moj['tapa:' + t.id] === undefined && 'tapa:' + t.id !== D.boca).map((t) => `«${t.nombre}»`).join(', ')}: no toca${D.tapasOn.filter((t) => D.moj['tapa:' + t.id] === undefined && 'tapa:' + t.id !== D.boca).length > 1 ? 'n' : ''} este gas: solo sirve para un canal de refrigeración.</p>` : null}
    ${sel1 && !sel1.tapa ? html`<div style="display:flex;flex-direction:column;gap:6px"><span class="lab">Bordes circulares de la cara ${sel1.id}</span>
      ${st.bordes === null ? html`<${Prog} />` : st.bordes.length ? st.bordes.map((b) => html`<button class="tb chico" style="justify-content:flex-start" onClick=${() => act.nuevaTapa(b)}>＋ Tapa Ø${fx(b.d)} en s ${fx(b.s)}</button>`)
        : html`<p class="nota">Esta cara no tiene bordes circulares.</p>`}</div>` : null}
  </section>
  <section class="tarj"><h3>Resultado</h3>
    <div class="res" style=${'border-left-color:' + RT[2]}><b style=${'color:' + RT[2]}>${RT[0]}</b><span class="mono" style="font-size:11px;line-height:1.5;color:var(--txt2)">${RT[1]}</span>
      ${st.calculandoGas ? html`<${Prog} /><button class="tb chico peligro" onClick=${() => act.cortar()}>Cancelar</button>` : null}</div>
    ${D.cerrado ? html`<div class="kv"><span>Volumen</span><span>${fx(g.volumen / 1000, 2)} cm³</span>${g.volumen_recinto ? html`<span>Aire del recinto</span><span>${fx(g.volumen_recinto / 1000, 1)} cm³ (aparte)</span>` : null}<span>Mojado</span><span>${nC(D.ids.length)} · ${fx(D.aTot / 100, 1)} cm²</span>
      <span>De revolución</span><span>${fx(100 * D.fracAx, 1)} %</span><span>Trozos de aire</span><span>${g.n_trozos}</span></div>` : null}
    <button class="tb" disabled=${!P.semilla || st.calculandoGas} onClick=${() => act.calcularGas()}>Recalcular</button>
  </section>
  <section class="tarj"><h3>Recinto exterior · pluma <${Ayuda}>Añade un cilindro de aire detrás de la boca para ver el chorro. Hazlo ancho y largo, para que el chorro no toque el borde de lado, y pon ahí una salida «No reflejante». Para el empuje de una tobera normal no hace falta.<//></h3>
    <${Seg} opts=${[tx('Sin recinto'), tx('Con recinto')]} v=${rec.on ? 1 : 0} on=${(i) => setRec({ on: i === 1, desde: rec.desde || ((P.tapas || [])[0] || {}).id || '' })} />
    ${rec.on ? html`<div class="campos"><${Sel} l="Boca (queda abierta)" v=${rec.desde} opts=${(P.tapas || []).map((t) => ({ v: t.id, n: t.nombre }))} on=${(x) => setRec({ desde: x })} ancho />
      <${Campo} l="Largo (mm)" v=${rec.largo} on=${(x) => setRec({ largo: x })} /><${Campo} l="Radio (mm)" v=${rec.radio} on=${(x) => setRec({ radio: x })} /></div>` : null}
  </section>
  ${sec && (sec.rendijas || []).length + (sec.bolsillos || []).length ? html`<section class="tarj am"><h3>Rendijas y bolsillos</h3>
    ${(sec.rendijas || []).map((r) => html`<div class="res" style="border-left-color:var(--aviso);gap:3px"><span class="lab">Rendija · ${fx(r.ancho)} mm de ancho, ${fx(r.prof, 1)} mm hacia fuera</span>
      <span class="mono" style="font-size:11px;color:var(--txt3)">s ${fx(r.z0)} … ${fx(r.z1)}. El 2D la cierra; la malla 3D la tapa si h pasa de ${fx(r.ancho / 2)} mm.</span></div>`)}
    ${(sec.bolsillos || []).filter((b) => b.espesor >= 0.1).map((b) => html`<div class="res" style="border-left-color:var(--aviso);gap:3px"><span class="lab">Bolsillo · espesor medio ${fx(b.espesor)} mm</span>
      <span class="mono" style="font-size:11px;color:var(--txt3)">s ${fx(b.z0)} … ${fx(b.z1)}, r ${fx(b.r0)} … ${fx(b.r1)}. El 2D lo ignora; la malla 3D lo incluye si h es menor que su espesor.</span></div>`)}
  </section>` : null}`;
}

// ============================================================================ paso 3 · contornos
export function Paso2({ st, D, act }) {
  const G = D.grupos;
  const gA = G.find((g) => g.id === st.gA) || G[1] || G[0];
  const validos = st.seleccion.filter((id) => D.grupoDe(id));
  const ponerG = (lista) => act.setProy({ grupos: lista });
  const crear = (tipo, ids) => {
    if (!ids.length) return act.aviso(tx('Elige primero en el visor las tapas o caras del grupo (clic suma o quita).'));
    const g = grupoNuevo(G, tipo, ids);
    ponerG([...ponerEn(G, ids, null), g]);
    act.set({ gA: g.id, seleccion: [] });
  };
  const asignar = (ids, gid) => {
    if (!ids.length) return act.aviso(tx('No hay caras elegidas que toquen el gas.'));
    ponerG(ponerEn(G, ids, gid)); act.set({ seleccion: [], gA: gid });
  };
  const deTapa = (id, v) => (v === '+in' ? crear('in', [id]) : v === '+out' ? crear('out', [id]) : asignar([id], v));
  const cambiarPorTapas = () => {
    let L = G;
    for (const { g, id, t } of D.pegadas) L = ponerEn(ponerEn(L, [id], null), ['tapa:' + t.id], g.id);
    ponerG(L); act.set({ seleccion: [] });
  };
  const editar = (o) => ponerG(G.map((g) => (g.id === gA.id ? { ...g, ...o } : g)));
  const tang = () => {
    const s = new Set(st.seleccion);
    st.seleccion.forEach((id) => { const c = D.CF[id]; if (c && c.tang) Object.values(D.CF).forEach((o) => { if (o.tang === c.tang && D.grupoDe(o.id)) s.add(o.id); }); });
    act.set({ seleccion: [...s] });
  };
  if (!D.cerrado) return html`<section class="tarj am"><h3>Contornos</h3><p class="aviso">Primero hay que cerrar el volumen de gas (paso 2).</p></section>`;
  const grupoTapa = (id) => (G.slice(1).find((g) => g.caras.includes(id)) || G[0]);
  return html`
  <section class="tarj act"><h3>Tapas · entradas y salidas <${Ayuda}>Di qué es cada tapa. Dos tapas en el mismo grupo comparten la condición.${D.boca ? tx(' La boca está abierta al recinto: su condición se aplica en el borde del recinto.') : ''}<//></h3>
    ${D.tapasOn.length ? D.tapasOn.filter((t) => D.moj['tapa:' + t.id] !== undefined || 'tapa:' + t.id === D.boca).map((t) => { const id = 'tapa:' + t.id, g = grupoTapa(id), libre = g === G[0], ab = id === D.boca, on = st.seleccion.includes(id);
      const col = libre ? (ab ? D.aire.c : 'var(--aviso)') : g.c;
      return html`<div class=${'tapa' + (on ? ' on' : '')} style=${'border-left-color:' + col}>
        <button class="tq" onClick=${() => act.set({ seleccion: on ? [] : [id], ...(libre ? {} : { gA: g.id }) })} title="Resaltar en el modelo"><b>${t.nombre}</b><span>Ø${fx(2 * t.radio)} · ${fx(Math.PI * t.radio * t.radio, 1)} mm²${ab ? tx(' · boca abierta') : ''}</span></button>
        <select aria-label=${tx('Qué es ') + nomG(t.nombre)} value=${libre ? G[0].id : g.id} onChange=${(e) => { const v = e.target.value; e.target.value = libre ? G[0].id : g.id; deTapa(id, v); }}>
          <option value=${G[0].id}>${ab ? tx('Aire en reposo') : tx('Pared (sin asignar)')}</option>
          ${G.slice(1).map((q) => html`<option value=${q.id}>${q.n.toLowerCase().includes(TBK[q.t].e) ? q.n : `${q.n} · ${TBK[q.t].e}`}</option>`)}
          <option value="+in">＋ Nueva entrada</option><option value="+out">＋ Nueva salida</option></select></div>`; })
      : html`<p class="aviso">No hay tapas: créalas en el paso 2, en cada abertura del motor.</p>`}
  </section>
  ${D.probs.length || D.avisos.length ? html`<section class="tarj am"><h3>Revisión</h3>
    ${D.probs.map((p) => html`<p class="error">✗ ${p}</p>`)}${D.avisos.map((p) => html`<p class="aviso">› ${p}</p>`)}
    ${D.pegadas.length ? html`<button class="tb chico" style="align-self:flex-start" onClick=${cambiarPorTapas}>Usar las tapas en lugar de esas paredes</button>` : null}</section>`
    : html`<p class="mono ok" style="margin:0;font-size:12px">✓ Hay entrada y salida, y todas las tapas tienen grupo.</p>`}
  <section class="tarj" style="padding:10px 0 12px"><h3 style="padding:0 14px">Grupos <${Ayuda}>Un grupo son caras con la misma condición. El primero reúne todas las que no están en otro. Clic en uno para editarlo abajo.<//></h3>
    <div>${G.map((g) => html`<button class=${'item' + (g.id === gA.id ? ' on' : '')} style=${'border-left-color:' + (g.id === gA.id ? g.c : 'transparent')} onClick=${() => act.set({ gA: g.id })}>
      <span class="dot" style=${'background:' + g.c}></span><span style="flex:1;min-width:0">${g.n}</span><span style="font-size:11px;color:var(--txt4)">${(g === G[0] ? tx('resto · ') : '') + nC(D.carasDe(g).length)}</span></button>`)}</div>
  </section>
  <section class="tarj act"><h3><span class="dot" style=${'background:' + gA.c}></span>Grupo activo <span class="mono" style="margin-left:auto;font-size:11px;color:var(--txt3);letter-spacing:0">${nC(D.carasDe(gA).length)} · ${fx(D.areaDe(D.carasDe(gA)), 1)} mm²</span></h3>
    <div class="campos"><${Campo} l="Nombre" v=${nomG(gA.n)} on=${(x) => editar({ n: x })} />
      <${Sel} l="Condición" a=${html`<p><b>Caudal másico:</b> si sabes los kg/s.</p><p><b>Presión total:</b> si sabes la presión de alimentación.</p><p><b>Simetría:</b> un plano de espejo; solo vale si la pieza y el flujo son iguales a los dos lados.</p>`} v=${gA.t} opts=${TIPOS_BC.map((t) => ({ v: t.k, n: t.n }))} on=${(x) => editar({ t: x })} /></div>
    <${EditorGrupo} g=${gA} D=${D} cambiar=${editar} />
    ${gA === G[0] ? null : html`<button class="tb chico peligro" style="align-self:flex-start" onClick=${() => { ponerG(G.filter((g) => g.id !== gA.id)); act.set({ gA: 'g0' }); }}>Borrar grupo · sus caras vuelven a pared</button>`}
  </section>
  <section class="tarj"><h3>Selección <${Ayuda}>Clic en el visor suma o quita caras; Esc las suelta. Luego crea un grupo con ellas o pásalas al activo. «+ Tangentes» suma las vecinas que siguen sin quiebre.<//><span class="mono" style="margin-left:auto;font-size:11px;color:var(--cian);letter-spacing:0">${nC(st.seleccion.length)} · ${fx(D.areaDe(st.seleccion), 1)} mm²</span></h3>
    ${st.seleccion.length ? html`<div style="max-height:150px;overflow:auto">${st.seleccion.map((id) => { const g = D.grupoDe(id); return html`<div class="fila mono" style="font-size:11px;min-height:26px;flex-wrap:nowrap;border-bottom:1px solid rgba(77,225,255,.07)">
      <span class="dot" style=${'width:8px;height:8px;background:' + (g ? g.c : '#3d5566')}></span><span style="flex:none;width:110px;color:var(--txt)">${D.nombre(id)}</span>
      <span style="flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--txt3)">${D.CF[id] ? D.CF[id].desc : ''}</span>
      <button class="tb chico" style="min-height:22px;padding:0 6px" onClick=${() => act.set({ seleccion: st.seleccion.filter((x) => x !== id) })}>×</button></div>`; })}</div>
      ${validos.length < st.seleccion.length ? html`<p class="aviso">› ${st.seleccion.length - validos.length} no toca${st.seleccion.length - validos.length > 1 ? 'n' : ''} el gas y no se asigna${st.seleccion.length - validos.length > 1 ? 'n' : ''}.</p>` : null}` : null}
    <div class="fila"><button class="tb chico" onClick=${() => crear('in', validos)}>＋ Entrada</button><button class="tb chico" onClick=${() => crear('out', validos)}>＋ Salida</button>
      <button class="tb chico" onClick=${() => crear('wall', validos)}>＋ Pared</button><button class="tb chico" onClick=${() => asignar(validos, gA.id)}>Pasar a «${gA.n}»</button></div>
    <div class="fila"><button class="tb chico" onClick=${tang}>+ Tangentes</button><button class="tb chico" onClick=${() => act.set({ seleccion: D.carasDe(gA) })}>Caras del grupo</button>
      <button class="tb chico" onClick=${() => act.set({ seleccion: [] })}>Limpiar</button></div>
  </section>`;
}

// ============================================================================ 2D: axisimétrico o un corte plano
const mod180 = (x) => { const y = ((x % 180) + 180) % 180; return y > 179.95 ? 0 : y; };
// el mismo plano en el visor: allí el ángulo gira al revés y va de −90 a 90; al darle media vuelta, la distancia cambia de signo
const enVisor = (k2) => { const t = mod180(num(k2.theta, 0)), g = t > 90 ? 180 - t : -t, d = num(k2.desfase, 0); return { corte: true, angCorte: g, desfCorte: Math.abs(Math.round((num(k2.theta, 0) + g) / 180)) % 2 ? -d : d }; };
// ¿el plano del corte cruza ese círculo? El plano está a «desfase» del eje; un punto en (r, φ) está a r·sen(φ − θ) de él
const cruza = (c, k2) => Math.abs(c.rc * Math.sin((c.thr - k2.theta) * Math.PI / 180) - num(k2.desfase, 0)) < c.dd / 2;
const mismoCorte = (a, b) => (!a && !b) || (!!a && !!b && num(a.theta, 0) === num(b.theta, 0) && num(a.desfase, 0) === num(b.desfase, 0));

const ayuda2D = html`<${Ayuda} de="2D"><p><b>Axisimétrico:</b> gira el corte alrededor del eje. Es el que da la Pc y el empuje si el motor es de revolución.</p><p><b>Plano:</b> corta la pieza por donde digas y enseña por dónde va el gas y cómo se mezcla. Su Pc, su Mach y su empuje no son los del motor redondo.</p><//>`;
function Modo2D({ st, D, act, chk, mEnt }) {
  const k2 = st.proy.corte2d, sec = st.gas && st.gas.seccion, pl = sec && sec.plano;
  const con = D.cerrado ? [...D.ent, ...D.sal].flatMap((g) => D.carasDe(g).filter((id) => D.CF[id] && D.CF[id].tapa).map((id) => ({ g, c: D.CF[id] }))) : [];
  // ángulos que valen la pena: los que pasan por algo que está fuera del eje
  const sitios = [];
  [...D.anillo.map((id) => [D.CF[id].nombre, D.CF[id].thr]), ...D.rasgos.map((r) => ['', r.th])].forEach(([n, th]) => { const t = +mod180(th).toFixed(2); if (!sitios.some((q) => Math.abs(q.t - t) < 0.3 || Math.abs(q.t - t) > 179.7)) sitios.push({ n, t }); });
  const pon = (o) => { const q = { theta: 0, desfase: 0, prof: null, ...(k2 || {}), ...o }; act.setProy({ corte2d: q }); if (st.corte) act.set(enVisor(q)); };
  // una entrada o salida puesta en la pared en vez de en la tapa cuenta como rasgo fuera del eje: decir la causa y no el síntoma
  const mal = D.pegadas.map(({ g, id, t }) => html`<p class="aviso">› «${g.n}» está en la cara ${id}, que es pared, y no en «${t.nombre}». Pásala a la tapa en <a href="#" onClick=${(e) => { e.preventDefault(); act.set({ paso: 2 }); }}>Contornos</a>.</p>`);
  const est = k2 ? [tx('PLANO'), 'var(--ok)'] : D.ax2d ? [D.swirl ? tx('DISPONIBLE · CON GIRO') : tx('DISPONIBLE'), 'var(--ok)'] : D.aprox2d ? [tx('APROXIMADO · ANILLO'), 'var(--aviso)'] : [tx('NO DISPONIBLE'), 'var(--mal)'];
  return html`<section class="tarj"><h3>2D ${ayuda2D}<span style=${'margin-left:auto;color:' + (D.cerrado && D.eje ? est[1] : 'var(--mal)')}>${D.cerrado && D.eje ? est[0] : tx('NO DISPONIBLE')}</span></h3>
    <${Seg} opts=${[tx('Axisimétrico'), tx('Plano (un corte)')]} v=${k2 ? 1 : 0} on=${(i) => (i === (k2 ? 1 : 0) ? null : i ? pon({ theta: sitios.length ? sitios[0].t : 0 }) : act.setProy({ corte2d: null }))} />
    ${chk(D.cerrado, tx('Volumen de gas cerrado'))}${chk(!!D.eje, D.eje ? html`Hay un eje (${dirN(D.eje.a)}${st.proy.eje ? tx(', elegido por ti') : ''}) · <a href="#" onClick=${(e) => { e.preventDefault(); act.set({ paso: 0 }); }}>cambiarlo</a>` : tx('El modelo no tiene eje de revolución: ponlo en el paso 1'))}
    ${k2 ? html`
      ${mal}
      ${con.map(({ g, c }) => { const si = cruza(c, k2); return chk(si, html`<b style=${'color:' + g.c}>${g.n}</b> · ${c.nombre}: el corte ${si ? tx('la cruza') : tx('no pasa por ella, no existirá en esta corrida')}`); })}
      ${sitios.length ? html`<div class="fila"><span class="lab">Pasar por</span>${sitios.slice(0, 6).map((q) => html`<button class=${'tb chico' + (Math.abs(mod180(num(k2.theta, 0)) - q.t) < 0.3 ? ' pri' : '')} onClick=${() => pon({ theta: q.t, desfase: 0 })}>${q.n ? q.n + ' · ' : ''}${gr(q.t)}</button>`)}</div>` : null}
      <div class="fila"><span class="lab">Giro</span><input type="range" min="0" max="175" step="5" value=${mod180(num(k2.theta, 0))} style="flex:1" aria-label="giro del corte" onInput=${(e) => pon({ theta: +e.target.value })} /></div>
      <div class="campos tres"><${Campo} l="θ (°)" v=${k2.theta} on=${(x) => pon({ theta: x })} /><${Campo} l="Distancia al eje (mm)" v=${k2.desfase} on=${(x) => pon({ desfase: x })} />
        <${Campo} l=${tx`Fondo L (mm)${pl ? tx` · auto ${fx(pl.prof_auto, 1)}` : ''}`} a="El grosor que se le da al corte. Vacío = el que conserva el volumen del gas." v=${k2.prof ?? ''} on=${(x) => pon({ prof: x.trim() === '' ? null : x })} /></div>
      <div class="fila"><button class="tb chico" onClick=${() => act.set({ ...enVisor(k2), capa: 'solido' })}>Ver este corte en el visor</button>${st.calculandoGas ? html`<span class="nota">Calculando el corte…</span>` : null}</div>`
    : html`
      ${mal}
      ${chk(D.fracAx > 0.99, fx(100 * D.fracAx, 1) + tx(' % del área mojada es de revolución'))}
      ${chk(!D.rasgos.length, D.rasgos.length ? D.aprox2d ? tx`${D.anillo.length === 1 ? tx('Una tapa') : tx`${D.anillo.length} tapas`} fuera del eje: el 2D reparte su orificio en un anillo de la misma área` : tx`${D.rasgos.length} rasgo(s) fuera del eje que este modo no puede ver` : tx('Ningún rasgo fuera del eje cambia el flujo'))}
      ${chk(true, D.swirl ? tx('Con swirl: el 2D calcula el giro') : tx('Sin swirl'))}
      ${D.rasgos.length && D.cerrado ? html`<p class="aviso">› El axisimétrico gira un solo corte (θ ${gr(+((sec && sec.theta) || 0).toFixed(1) % 360)}) y no ve lo que está fuera de él: usa Plano, la cuña o el 3D.</p>` : null}
      ${mEnt.length ? html`<span class="lab rot">Entradas en 2D <${Ayuda}>Una entrada fuera del eje se convierte en un anillo de la misma área: el caudal es el real, pero el chorro sale como una lámina y se mezcla distinto.<//></span>${mEnt}` : null}`}
  </section>`;
}

// ============================================================================ cuña periódica
// Una cuña de 360°/k vale si el patrón se repite k veces: k tiene que dividir a las que se repite (kP); null = cualquiera
const kDe = (D) => (D.kP === null ? [2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 18, 24, 36] : Array.from({ length: D.kP }, (_, i) => i + 1).filter((d) => d > 1 && D.kP % d === 0));

// ============================================================================ paso 4 · modo y malla
export function Paso3({ st, D, act }) {
  const aj = st.proy.ajustes || {};
  const ma = aj.malla || {};
  const setM = (o) => act.setProy({ ajustes: { ...aj, malla: { ...ma, ...o } } });
  const h2 = ma.h2d ?? '0.5', h3 = ma.h3d ?? '1.0', hc = ma.hcuna ?? '1.0', ht = ma.htet ?? '1.5';
  const ks = D.cunaOk ? kDe(D) : [], k = ks.includes(Number(ma.k)) ? Number(ma.k) : D.kP === null ? 6 : D.kP;
  const vol = st.gas && D.cerrado ? st.gas.volumen + (st.gas.volumen_recinto || 0) : 0;
  const chk = (b, t) => html`<div class="chk"><i style=${'color:' + (b ? 'var(--ok)' : 'var(--mal)')}>${b ? '✓' : '✗'}</i><span>${t}</span></div>`;
  const mEnt = D.ent.map((g) => {
    const ids = D.carasDe(g), A = D.areaDe(ids), exacta = ids.every(D.efAx);
    const rbar = A ? ids.reduce((s, id) => s + D.areaDe([id]) * (D.CF[id] ? (D.CF[id].tapa ? D.CF[id].rc : (D.CF[id].r[0] + D.CF[id].r[1]) / 2) : 0), 0) / A : 0;
    return html`<div class="fila mono" style="font-size:11px;flex-wrap:nowrap;align-items:flex-start"><span class="dot" style=${'width:9px;height:9px;margin-top:3px;background:' + g.c}></span>
      <span><b style="color:var(--txt)">${g.n}</b> · ${exacta ? tx('exacta en 2D') : tx`anillo en r̄ ≈ ${fx(rbar, 1)} mm`}</span></div>`;
  });
  const Rm = st.resultado || {};
  const vieja = (m) => (m && D.cerrado ? mallaVieja(m, st, D) : null);
  const corriendo = (st.trabajos || []).find((t) => t.tipo === 'malla' && t.estado === 'corriendo');
  const uni = !!ma.uni3d, ha = ma.h3a ?? '1.0', fin = Number(ma.finos ?? 2), gru = st.proy.recinto && st.proy.recinto.on ? Number(ma.gruesos ?? 2) : 0;
  const cel3 = vol ? vol / Math.pow(num(h3, 1), 3) : 0, celC = vol && k ? vol / k / Math.pow(num(hc, 1), 3) : 0;
  const sec = st.gas && st.gas.seccion, corteListo = !!sec && !sec.error && !st.calculandoGas && mismoCorte(sec.plano || null, st.proy.corte2d);
  return html`
  <${Modo2D} st=${st} D=${D} act=${act} chk=${chk} mEnt=${mEnt} />
  <section class="tarj"><h3>Cuña periódica <${Ayuda}>Calcula una rebanada y supone que el motor se repite igual alrededor: cuesta varias veces menos que el 3D. Si el flujo puede no repetirse (un remolino que se va para un lado), usa el 3D.<//><span style=${'margin-left:auto;color:' + (D.cunaOk ? 'var(--ok)' : 'var(--mal)')}>${D.cunaOk ? tx('DISPONIBLE') : tx('NO DISPONIBLE')}</span></h3>
    <p class="mono" style="margin:0;font-size:12px;color:var(--cian)">${!D.cerrado ? tx('Falta cerrar el volumen de gas') : !D.eje ? tx('Falta un eje (paso 1)') : D.kP === null ? tx('Cualquier ángulo: lo que ve el gas es de revolución') : D.kP === 1 ? tx('Ninguna: lo que está fuera del eje no se repite')
      : tx`Lo que está fuera del eje se repite ${D.kP} veces por vuelta`}</p>
    ${D.cunaOk ? html`<div class="campos"><${Sel} l="Ángulo de la cuña" v=${k} opts=${ks.map((q) => ({ v: q, n: tx`${gr(360 / q)} · ${q} por vuelta` }))} on=${(x) => setM({ k: Number(x) })} ancho /></div>` : null}
  </section>
  <section class="tarj act"><h3>Mallar <${Ayuda}>h es el lado de la celda. Con la mitad de h, la corrida 2D tarda unas 8 veces más y la 3D unas 16. Cada entrada necesita al menos 2 o 3 celdas a lo ancho: compara en la tabla el área de la malla con la del CAD.<//></h3>
    ${corriendo ? html`<div class="res" style="border-left-color:var(--cian)"><span class="mono" style="font-size:12px">${corriendo.titulo} · ${corriendo.progreso.msg || ''}</span><${Prog} f=${corriendo.progreso.frac ?? null} /></div>` : null}
    <div class="campos"><${Campo} l="h 2D (mm)" v=${h2} on=${(x) => setM({ h2d: x })} /><button class="tb pri" style="align-self:end" disabled=${!D.cerrado || !D.eje || !!corriendo || !corteListo} onClick=${() => act.mallar('2d', num(h2, 0.25))}>Mallar 2D${st.proy.corte2d ? tx(' plano') : ''}</button></div>
    ${vieja(Rm.malla_2d) ? html`<p class="aviso">› ${vieja(Rm.malla_2d)}: vuelve a mallar antes de correr.</p>` : null}
    ${(Rm.malla_2d && Rm.malla_2d.anillos || []).map((q) => (q.motivo ? html`<p class="aviso">› ${q.n}: no entra en el 2D (${q.motivo}).</p>`
      : html`<p class="nota">${q.n}: ${fx(q.area_cad)} mm² → anillo de ${fx(q.w, 3)} mm en r ${fx(q.r, 1)}${q.apertura < 0.999 ? tx`, más fino que las celdas: el caudal es el real y el chorro sale más ancho` : ''}.</p>`))}
    ${(Rm.malla_2d && Rm.malla_2d.fuera || []).map((q) => html`<p class="aviso">› «${q.n}»: ${q.tapa} no pasa por el corte, en esta malla no existe.</p>`)}
    ${Rm.malla_2d ? html`<div class="imgbox">
      <span class="mono" style="font-size:11px;color:var(--txt3)">${Rm.malla_2d.nx} × ${Rm.malla_2d.nr} · ${Rm.malla_2d.fluido.toLocaleString()} celdas de gas · ${Rm.malla_2d.corte ? tx`corte plano a ${gr(Rm.malla_2d.corte.theta)}, fondo ${fx(Rm.malla_2d.prof, 1)} mm · ` : ''}V malla ${fx(Rm.malla_2d.volumen / 1000, 2)} cm³ vs gas ${fx((Rm.malla_2d.volumen_gas || 0) / 1000, 2)} cm³ · ${Rm.malla_2d.t}</span>
      <table class="t"><tr><th>contorno</th><th>condición</th><th>caras</th><th>${Rm.malla_2d.corte ? tx('largo en el corte (mm)') : tx('área (mm²)')}</th></tr>${Rm.malla_2d.contornos.filter((c) => c.t !== 'eje').map((c) => html`<tr><td><span class="dot" style=${'display:inline-block;width:8px;height:8px;margin-right:6px;background:' + c.c}></span>${c.n}</td><td>${TBK[c.t] ? TBK[c.t].e : c.t}</td><td>${c.caras}</td><td>${fx(c.area, 1)}</td></tr>`)}</table></div>` : null}
    <div class="campos"><${Campo} l="h cuña (mm)" v=${hc} on=${(x) => setM({ hcuna: x })} /><button class="tb" style="align-self:end" disabled=${!D.cunaOk || !!corriendo || !!st.calculandoGas} onClick=${() => act.mallar('cuna', num(hc, 1), k)}>Mallar cuña${D.cunaOk ? tx` de ${gr(360 / k)} · ${fx(celC / 1e6, 2)} M` : ''}</button></div>
    ${vieja(Rm.malla_cuna) ? html`<p class="aviso">› ${vieja(Rm.malla_cuna)}: vuelve a mallar antes de correr.</p>` : null}
    ${Rm.malla_cuna ? html`<div class="imgbox">
      <span class="mono" style="font-size:11px;color:var(--txt3)">${gr(Rm.malla_cuna.angulo)} (${Rm.malla_cuna.k} por vuelta) · ${Rm.malla_cuna.n[0]} × ${Rm.malla_cuna.n[1]} × hasta ${Rm.malla_cuna.n[2]} · ${fx(Rm.malla_cuna.fluido / 1e6, 2)} M celdas de gas · V por vuelta ${fx(Rm.malla_cuna.volumen / 1000, 2)} cm³ vs gas ${fx((Rm.malla_cuna.volumen_gas || 0) / 1000, 2)} · el solver pide ~${fx(Rm.malla_cuna.memoria_solver_mb / 1024, 1)} GB · ${Rm.malla_cuna.t}</span>
      <table class="t"><tr><th>contorno</th><th>condición</th><th>área por vuelta (mm²)</th><th>área CAD (mm²)</th></tr>${Rm.malla_cuna.contornos.map((c) => html`<tr><td><span class="dot" style=${'display:inline-block;width:8px;height:8px;margin-right:6px;background:' + c.c}></span>${c.n}</td><td>${TBK[c.t] ? TBK[c.t].e : c.t}</td><td>${fx(c.area_p, 1)}</td><td>${fx(c.area_cad, 1)}</td></tr>`)}</table></div>` : null}
    <div class="fila" style="flex-wrap:nowrap"><div style="flex:1"><${Seg} opts=${[tx('3D adaptativa'), tx('3D uniforme')]} v=${uni ? 1 : 0} on=${(i) => setM({ uni3d: !!i })} /></div><${Ayuda}>Adaptativa: celdas chicas en los conductos y grandes donde sobra espacio; es la recomendada. Uniforme: todas iguales.<//></div>
    ${uni ? html`<div class="campos"><${Campo} l="h 3D (mm)" v=${h3} on=${(x) => setM({ h3d: x })} /><button class="tb" style="align-self:end" disabled=${!D.cerrado || !!corriendo} onClick=${() => act.mallar('3d', num(h3, 1))}>Mallar 3D · ${fx(cel3 / 1e6, 2)} M</button></div>
        ${cel3 > 6e7 ? html`<p class="aviso">› ${fx(cel3 / 1e6, 0)} M celdas no caben: usa la adaptativa, que pone celdas finas solo en los conductos.</p>` : null}`
      : html`<div class="campos"><${Campo} l="h en la cámara (mm)" v=${ha} on=${(x) => setM({ h3a: x })} />
        <${Sel} l="Lo más fino" a="Hasta dónde puede achicar las celdas en los conductos estrechos y la garganta. Cada escalón acorta a la mitad el paso de tiempo." v=${fin} opts=${[0, 1, 2, 3, 4].map((q) => ({ v: q, n: `${+(num(ha, 1) / 2 ** q).toPrecision(3)} mm` }))} on=${(x) => setM({ finos: Number(x) })} />
        ${st.proy.recinto && st.proy.recinto.on ? html`<${Sel} l="Lo más grueso (pluma)" v=${gru} opts=${[0, 1, 2, 3].map((q) => ({ v: q, n: `${+(num(ha, 1) * 2 ** q).toPrecision(3)} mm` }))} on=${(x) => setM({ gruesos: Number(x) })} />` : null}
        <${Campo} l="Celdas a través de cada conducto" a="Cuántas celdas pone a lo ancho de cada paso, hasta llegar a «Lo más fino». Más = más detalle y más lento." v=${ma.celdas_paso ?? '8'} on=${(x) => setM({ celdas_paso: x })} />
        <${Campo} l="Cerrar huecos de menos de (mm)" a="Tapa las holguras entre piezas más angostas que esto, donde iría un sello. Vacío = automático." v=${ma.cerrar ?? ''} ph=${tx`auto: ${+(2 * num(ha, 1) / 2 ** fin).toPrecision(3)}`} on=${(x) => setM({ cerrar: x })} />
        <button class="tb pri" style="align-self:end" disabled=${!D.cerrado || !!corriendo} onClick=${() => act.mallar('3d', num(ha, 1), null, { adaptativa: 1, finos: fin, gruesos: gru, celdas_paso: num(ma.celdas_paso, 8), cerrar: ma.cerrar ? num(ma.cerrar, 0) : '' })}>Mallar 3D adaptativa</button></div>`}
    ${vieja(Rm.malla_3d) ? html`<p class="aviso">› ${vieja(Rm.malla_3d)}: vuelve a mallar antes de correr.</p>` : null}
    ${Rm.malla_3d ? html`<div class="imgbox">
      <span class="mono" style="font-size:11px;color:var(--txt3)">${Rm.malla_3d.adaptativa ? tx`adaptativa, de ${Rm.malla_3d.adaptativa.h_min} a ${Rm.malla_3d.adaptativa.h_max} mm` : Rm.malla_3d.n.join(' × ')} · ${fx(Rm.malla_3d.fluido / 1e6, 2)} M celdas de gas · V ${fx(Rm.malla_3d.volumen / 1000, 2)} cm³ · el solver pide ~${fx(Rm.malla_3d.memoria_solver_mb / 1024, 1)} GB · ${Rm.malla_3d.t}</span>
      <table class="t"><tr><th>contorno</th><th>condición</th><th>área malla (mm²)</th><th>área CAD (mm²)</th></tr>${Rm.malla_3d.contornos.map((c) => html`<tr><td><span class="dot" style=${'display:inline-block;width:8px;height:8px;margin-right:6px;background:' + c.c}></span>${c.n}</td><td>${TBK[c.t] ? TBK[c.t].e : c.t}</td><td>${fx(c.area_p ?? c.area, 1)}</td><td>${c.area_cad === undefined ? '—' : fx(c.area_cad, 1)}</td></tr>`)}</table></div>` : null}
    ${Rm.malla_3d && Rm.malla_3d.garganta ? html`<${Garganta} g=${Rm.malla_3d.garganta} ad=${!!Rm.malla_3d.adaptativa} />` : null}
    ${Rm.malla_3d && Rm.malla_3d.adaptativa ? html`<table class="t"><tr><th>lado (mm)</th><th>celdas</th><th>volumen que cubren (cm³)</th></tr>${Rm.malla_3d.adaptativa.niveles.map((q) => html`<tr><td>${q.h}</td><td>${q.celdas.toLocaleString()}</td><td>${fx(q.volumen / 1000, 2)}</td></tr>`)}</table>
      ${Rm.malla_3d.adaptativa.holguras ? html`<p class="aviso">› Se cerraron ${fx(Rm.malla_3d.adaptativa.holguras.area, 0)} mm² de huecos de ${fx(Rm.malla_3d.adaptativa.holguras.ancho[0], 2)} a ${fx(Rm.malla_3d.adaptativa.holguras.ancho[1], 2)} mm. Si alguno es un paso de verdad, baja «Cerrar huecos» o permite celdas más finas.</p>` : null}` : null}
    <div class="campos"><${Campo} l="h tetra (mm)" a="Para llevarla a otros programas: .msh para OpenFOAM (gmshToFoam) y .vtu para ParaView. Las corridas de aquí no la usan." v=${ht} on=${(x) => setM({ htet: x })} /><button class="tb" style="align-self:end" disabled=${!D.cerrado || !!corriendo || st.proy.recinto?.on} onClick=${() => act.mallar('tetra', num(ht, 1.5))}>Mallar tetra (gmsh)</button></div>
    ${Rm.malla_tetra ? html`<div class="kv"><span>Tetraedros</span><span>${Rm.malla_tetra.tetraedros.toLocaleString()} · ${Rm.malla_tetra.nodos.toLocaleString()} nodos</span><span>Calidad (SICN)</span><span>mín ${Rm.malla_tetra.calidad_min} · media ${Rm.malla_tetra.calidad_media}${Rm.malla_tetra.malos === undefined ? '' : tx` · ${Rm.malla_tetra.malos.toLocaleString()} por debajo de 0.1`}</span>
      <span>Archivos</span><span>malla_tetra.msh${Rm.malla_tetra.vtu ? tx(' · malla_tetra.vtu') : ''} (en la carpeta del proyecto)${Rm.malla_tetra.error_vtu ? tx` · no se pudo escribir el .vtu: ${Rm.malla_tetra.error_vtu}` : ''}</span><span>Grupos físicos</span><span>${Rm.malla_tetra.contornos.map((c) => c.n).join(', ')}</span></div>` : null}
  </section>`;
}

// La sección por la que sale el gas: con el caudal dado, p_c = ṁ·c*/A_t, así que todo el error de A_t pasa a la presión de cámara.
function Garganta({ g, ad }) {
  const e = 100 * (g.area / g.area_cad - 1), mal = Math.abs(e) > 2.5;
  return html`<p class=${mal ? 'aviso' : 'ok'} style="font:12px var(--mono);margin:0">${mal ? '›' : '✓'} Garganta: ${fx(g.area, 1)} mm² en la malla contra ${fx(g.area_cad, 1)} del CAD (${e > 0 ? '+' : ''}${fx(e, 1)} %), con celdas de hasta ${g.h} mm.${mal
    ? tx` La presión de cámara saldrá ~${fx(Math.abs(100 / (1 + e / 100) - 100), 0)} % ${e < 0 ? tx('más alta') : tx('más baja')}. ${ad ? tx('Permite celdas más finas (Lo más fino) y vuelve a mallar.') : tx('Baja h, o usa la adaptativa: afina la garganta sola.')}` : ''}</p>`;
}

// Por qué una malla guardada ya no vale (el servidor hace la misma comprobación antes de correr), o null.
export function mallaVieja(m, st, D) {
  if (!m.asigna) return tx('Malla de una versión anterior del programa');
  if (m.tipo === '2d' && !mismoCorte(m.corte || null, st.proy.corte2d)) return st.proy.corte2d && m.corte ? tx('El corte cambió después de mallar') : tx`La malla es ${m.corte ? tx('de un corte plano') : tx('axisimétrica')} y ahora está elegido el ${m.corte ? tx('axisimétrico') : tx('corte plano')}`;
  if (!st.gas || m.gas !== st.gas.huella) return tx('El volumen de gas cambió después de mallar');
  // la boca del recinto no cuenta: es un paso abierto, no un borde, y su condición la lleva la cara «recinto»
  if (!Object.entries(m.asigna).every(([id, g]) => { const q = D.grupoDe(id); return id === D.boca || (q && q.id === g); })) return tx('Los grupos cambiaron después de mallar');
  const ab = (m.cerradas || []).map((id) => D.grupoDe(id)).find((g) => g && ['in_m', 'in_p', 'out'].includes(g.t));
  return ab ? tx`«${ab.n}» era pared al mallar y ahora es entrada o salida` : null;
}

// ============================================================================ centro del paso 4: corte y mallas en grande
export function CentroMalla({ st, D }) {
  const Rm = st.resultado || {};
  return html`<div class="imgbox"><span class="lab rot">${st.proy.corte2d ? tx`Corte plano del gas a θ ${gr(st.proy.corte2d.theta || 0)}` : tx('Corte meridiano del gas')} · color por grupo <${Ayuda}>Cada tramo es una cara del gas con el color de su grupo: pasa el ratón para ver cuál.<//></span><${Seccion} gas=${st.gas} D=${D} alto=${240} /></div>
    ${Rm.malla_2d ? html`<div class="imgbox"><span class="lab">Malla 2D · ${Rm.malla_2d.t}</span><img src=${'/api/archivo?ruta=malla_2d.png&t=' + Rm.malla_2d.t} alt="Malla 2D" /></div>` : null}
    ${Rm.malla_cuna ? html`<div class="imgbox"><span class="lab">Malla de la cuña · ${Rm.malla_cuna.t}</span><img src=${'/api/archivo?ruta=malla_cuna.png&t=' + Rm.malla_cuna.t} alt="Malla de la cuña" /></div>` : null}
    ${Rm.malla_3d ? html`<div class="imgbox"><span class="lab">Malla 3D · ${Rm.malla_3d.t}</span><img src=${'/api/archivo?ruta=malla_3d.png&t=' + Rm.malla_3d.t} alt="Malla 3D" /></div>` : null}`;
}
