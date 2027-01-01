// El campo de una corrida del CFD en 3D: girar, cortar por donde se quiera y ver pasar los cuadros. Sirve igual para 2D, cuña y 3D.
import { html, tx, useState, useEffect, useRef, api, fx, Ayuda, Seg } from './util.js';
import { VisorCampo } from './visor_campo.js';

const MODOS = [['medio', tx('Mitad')], ['cuarto', tx('Cuarto')], ['traves', tx('A través')], ['nada', tx('Sin corte')]];
const RECUERDA = { modo: 'medio', ang: 0, frac: 0.5, metal: true, vol: true, opaco: 0.5 };             // al volver a la pantalla sigue como se dejó
const lejos = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
// el gas en volumen: una línea JSON con la rejilla y detrás los voxeles
async function volumen(dim, n, campo) {
  const r = await fetch(`/api/gas_volumen?dim=${dim}&n=${n}&campo=${campo}`), b = new Uint8Array(await r.arrayBuffer());
  if (r.status === 404) throw new Error(tx`el servidor no conoce ${'/api/gas_volumen'}: es de otra versión del programa. Ciérralo y vuelve a abrirlo`);
  const k = r.ok ? b.indexOf(10) : b.length, J = JSON.parse(new TextDecoder().decode(b.subarray(0, k)));
  if (!r.ok) throw new Error(J.error);
  return J.n ? { J, b: b.slice(k + 1) } : null;
}
const cargada = (b) => new Promise((ok, mal) => { const im = new Image(); im.onload = () => ok(im); im.onerror = mal; im.src = 'data:image/png;base64,' + b; });

export function Campo3D({ st, caso, dim, n, N, campo, corre, alMostrar }) {
  const caja = useRef(null), V = useRef(null), cola = useRef({ va: false, sig: null });
  const [M, setM] = useState(null), [comp, setComp] = useState(null), [err, setErr] = useState(null), [arma, setArma] = useState(false);
  const [E, setE] = useState(RECUERDA), pon = (o) => setE((x) => Object.assign(RECUERDA, { ...x, ...o }) && { ...x, ...o });
  useEffect(() => { V.current = new VisorCampo(caja.current); window.__visorC = V.current; return () => { V.current.destruir(); V.current = null; }; }, []);
  // qué cuadros tienen el volumen entero; cambia mientras la corrida avanza
  useEffect(() => {
    let vivo = true;
    api(`/api/gas_cuadros?dim=${dim}`).then(async (r) => {
      if (!vivo) return; setComp(r);
      if (r.armar && !corre) { setArma(true); const q = await api('/api/gas_final', { dim }); if (vivo) { setComp(q); } }
    }).catch((e) => vivo && setErr(e.message)).finally(() => vivo && setArma(false));
    return () => { vivo = false; };
  }, [st.proyecto, caso, N, corre]);
  const id = comp ? comp.id : null;
  useEffect(() => {                                              // la escena: una vez por corrida
    if (!id || (!st.modelo && st.ocupado)) return undefined;      // sin STEP se ve solo el gas
    let vivo = true; setM(null); setErr(null);
    api(`/api/gas_vista?dim=${dim}`).then((m) => { if (!vivo || !V.current) return; V.current.setEscena(st.modelo, m); setM({ ...m, id, angs: V.current.angulos(m.dirs) }); }).catch((e) => vivo && setErr(e.message));
    return () => { vivo = false; };
  }, [id, st.modelo, !st.modelo && !!st.ocupado]);
  // en un cuadro que solo guardó cortes, el corte va al guardado más cercano
  const entero = !!(comp && comp.completos[n]) && !(M && M.plano), fijo = !entero, angs = M ? M.angs : [];
  const modo = fijo && (E.modo === 'nada' || E.modo === 'traves') || (M && M.plano) ? 'medio' : E.modo;
  const ang = fijo && angs.length ? angs.reduce((a, b) => (lejos(b, E.ang) < lejos(a, E.ang) ? b : a)) : E.ang;
  const lim = M && V.current && V.current.lim ? V.current.lim : [0, 1], pos = lim[0] + E.frac * (lim[1] - lim[0]);
  const metal = E.metal && !!st.modelo, puede = !!(M && M.vol) && entero && (modo === 'nada' || !!M.vol.boca), vol = puede && E.vol;
  useEffect(() => {
    if (!M || n < 0 || !V.current) return;
    V.current.setCorteCampo({ modo, ang, giro: fijo ? M.giro : 90, pos, metal, vol, opaco: 10 ** (2 * E.opaco - 1) });
    // un pedido a la vez: al arrastrar, los intermedios que no dio tiempo de pedir se saltan
    const pide = async (q) => {
      const c = cola.current; if (c.va) { c.sig = q; return; }
      c.va = true;
      try {
        const [r, v] = await Promise.all([api('/api/gas_cuadro', q.cuerpo), q.vol ? volumen(dim, q.cuerpo.n, q.cuerpo.campo) : null]), im = await Promise.all(r.img.map(cargada));
        if (V.current && V.current.C.modo === q.modo && q.id === M.id) { if (q.vol) V.current.setVolumen(v, M.lut[q.cuerpo.campo]); V.current.setCuadro(im, r.sup, M.lut[q.cuerpo.campo]); setErr(null); }
        if (alMostrar) alMostrar(q.cuerpo.n);
      } catch (e) { setErr(e.message); }
      c.va = false; if (c.sig) { const s = c.sig; c.sig = null; pide(s); }
    };
    pide({ modo, vol, id: M.id, cuerpo: { dim, n, campo, planos: V.current.planosCAD(), superficie: !metal || modo === 'nada', borde: metal, chorro: !vol || modo === 'traves' } });
  }, [M, n, campo, modo, ang, pos, metal, fijo, vol]);
  useEffect(() => { if (M && V.current) V.current.setCorteCampo({ opaco: 10 ** (2 * E.opaco - 1) }); }, [M, E.opaco]);
  const ops = fijo ? MODOS.slice(0, M && M.plano ? 1 : 2) : MODOS;
  return html`<div class="visor brk campo3d" ref=${caja}><div class="vbar">
      <${Seg} opts=${[tx('Iso'), tx('Lado'), tx('Frente'), tx('Atrás')]} v=${-1} on=${(i) => V.current && V.current.vista(['iso', 'lado', 'frente', 'atras'][i])} />
      <${Seg} opts=${ops.map((x) => x[1])} v=${ops.findIndex((x) => x[0] === modo)} on=${(i) => pon({ modo: ops[i][0] })} />
      ${modo === 'nada' || (M && M.plano) ? null : modo === 'traves'
    ? html`<input type="range" min="0" max="1" step="0.005" value=${E.frac} style="width:130px" onInput=${(x) => pon({ frac: +x.target.value })} title="posición del corte a lo largo del eje" />`
    : html`<input type="range" min="-180" max="180" step=${fijo ? 1 : 5} value=${E.ang} style="width:130px" onInput=${(x) => pon({ ang: +x.target.value })} title="giro del plano de corte alrededor del eje" />`}
      <${Seg} opts=${[tx('Metal')]} v=${E.metal ? 0 : -1} on=${() => pon({ metal: !E.metal })} />
      ${puede ? html`<${Seg} opts=${[tx('Volumen')]} v=${E.vol ? 0 : -1} on=${() => pon({ vol: !E.vol })} />` : null}
      ${vol ? html`<input type="range" min="0" max="1" step="0.02" value=${E.opaco} style="width:80px" onInput=${(x) => pon({ opaco: +x.target.value })} title=${tx('cuánto tapa el gas')} />` : null}</div>
    <div class="vpie"><span>${!M && !err ? tx('preparando la vista…') : modo === 'traves' ? tx`corte a ${fx(pos - lim[0], 1)} mm de la entrada` : modo === 'nada' ? '' : `θ ${fx(ang, 0)}°`}</span>
      ${M && !M.plano && fijo ? html`<span class="rot">${arma ? tx('armando el último instante…') : tx('este cuadro solo guardó cortes')}<${Ayuda}>El plano salta entre los cortes guardados. El último instante sí está entero, y las corridas nuevas guardan entero cada cuadro.<//></span>` : null}</div>
    ${err ? html`<div class="vacio"><p class="error">✗ ${err}</p></div>` : null}</div>`;
}
