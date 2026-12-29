// Visor 3D de una corrida del CFD: el metal en gris, abierto por donde se quiera, y el gas pintado en las caras del corte.
// El chorro va en volumen (volumen.js); sin corte, todo el gas.
// Usa la misma cámara y el mismo relleno de cortes que el visor de la geometría (visor.js). Las imágenes de cada cara las calcula el
// servidor (programa/gas_vista.py) para el plano exacto en que está el corte.
import * as THREE from 'three';
import { Visor, dec } from './visor.js';
import { Volumen } from './volumen.js';

const RAD = Math.PI / 180;

export class VisorCampo extends Visor {
  constructor(el) {
    super(el);
    this.plano2 = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
    this.C = { modo: 'medio', ang: 0, giro: 90, pos: 0, metal: true, vol: false, opaco: 1 };
    this.colorDe = () => [0.46, 0.52, 0.58];
    this.caras = [0, 1].map(() => this._cara());
    this.vol = new Volumen(); this.scene.add(this.vol.malla);
    this.setAristas(true);
  }
  _dibujar() { if (this.vol) this.vol.dibujar(this.renderer, this.scene, this.camera); else super._dibujar(); }
  destruir() { this.vol.quitar(); super.destruir(); }

  // Una cara del corte: un rectángulo con la imagen del campo. Va un pelo detrás del relleno del metal, que así tapa lo que el gas pinta de más.
  _cara() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(12), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), 2));
    g.setIndex([0, 2, 1, 1, 2, 3]);
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ transparent: true, alphaTest: 0.5, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 4 }));
    m.visible = false; m.frustumCulled = false; m.renderOrder = 4;
    this.scene.add(m);
    return m;
  }

  // modelo: el STEP del proyecto (el mismo que dibuja el visor de geometría). M: /api/gas_vista.
  setEscena(modelo, M) {
    this.M = M;
    if (modelo && modelo.visor) {
      this.setModelo(modelo);
      const c = this.capas.solido;
      c.tapon2 = this._relleno(c.g, 2, this._rayado('#3b4854', '#7d909f'), this.plano2);
      c.grp.add(c.tapon2.conteo);
    } else this.setEje(null, [-M.lim[2], -M.lim[2], M.lim[0], M.lim[2], M.lim[2], M.lim[1]]);
    // ejes del corte en pantalla: A a lo largo, hacia la salida; E1 hacia arriba; E2 hacia quien mira. La salida queda a la derecha
    const R = this.raiz.matrix, A = new THREE.Vector3(...M.a).transformDirection(R);
    if (A.x < -1e-6) { const g = new THREE.Matrix4().makeRotationY(Math.PI); R.premultiply(g); this.raiz.updateMatrixWorld(true); this.centro.applyMatrix4(g); A.set(...M.a).transformDirection(R); }
    const E1 = new THREE.Vector3(0, 1, 0); if (Math.abs(A.y) > 0.9) E1.set(1, 0, 0);
    E1.addScaledVector(A, -E1.dot(A)).normalize();
    this.B = { O: new THREE.Vector3(...M.o).applyMatrix4(R), A, E1, E2: new THREE.Vector3().crossVectors(A, E1) };
    this.lim = [M.lim[0], M.lim[1]];
    this._piel(M); this.vol.hay = false;
    // la salida del motor, en mm a lo largo del eje: de ahí en adelante es chorro
    const b = M.vol && M.vol.boca; this.boca = b ? new THREE.Vector3(...b[0]).applyMatrix4(R).sub(this.B.O).dot(A) : null;
    this._planoCorte(); this._movida = false; this.vista('iso');
  }
  _piel(M) {
    if (this.term) { this.raiz.remove(this.term.grp); this.term.g.dispose(); this.term.malla.material.dispose(); this.term = null; }
    if (!M.pos) return;
    const g = new THREE.BufferGeometry(), pos = dec(M.pos, Float32Array);
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.length), 3));
    g.setIndex(new THREE.BufferAttribute(dec(M.idx, Uint32Array), 1));
    const malla = new THREE.Mesh(g, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, flatShading: true, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
    const grp = new THREE.Group(); grp.add(malla); grp.visible = false; this.raiz.add(grp);
    this.term = { g, malla, grp, pos, hay: false };
  }

  // semiplano a un ángulo θ del eje, medido en pantalla: 0 = hacia arriba, 90 = hacia quien mira en la vista «Lado»
  _u(th) { return this.B.E1.clone().multiplyScalar(Math.cos(th * RAD)).addScaledVector(this.B.E2, Math.sin(th * RAD)); }
  angulos(dirs) {
    return [...new Set((dirs || []).map((d) => { const v = new THREE.Vector3(...d).transformDirection(this.raiz.matrix); return Math.round(10 * Math.atan2(v.dot(this.B.E2), v.dot(this.B.E1)) / RAD) / 10; }).map((x) => (x <= -179.95 ? 180 : x === 0 ? 0 : x)))].sort((a, b) => a - b);
  }

  setCorteCampo(C) { Object.assign(this.C, C); this._planoCorte(); }

  // Las caras del corte que hay que pintar: punto, las dos direcciones y los límites; en pantalla.
  _planos() {
    const { modo, ang, giro, pos } = this.C, { O, A, E1, E2 } = this.B, [s0, s1] = this.lim, r = this.M.lim[2];
    if (modo === 'medio') return [{ o: O, a: A, u: this._u(ang), lim: [s0, s1, -r, r] }];
    if (modo === 'cuarto') return [ang, ang + giro].map((t) => ({ o: O, a: A, u: this._u(t), lim: [s0, s1, 0, r] }));
    if (modo === 'traves') return [{ o: O.clone().addScaledVector(A, pos), a: E2.clone().negate(), u: E1, lim: [-r, r, -r, r] }];
    return [];
  }
  // las mismas, en coordenadas del CAD: es lo que se le pide al servidor
  planosCAD() {
    const inv = this.raiz.matrix.clone().invert(), v = (q) => [q.x, q.y, q.z];
    return this._planos().map((p) => ({ o: v(p.o.clone().applyMatrix4(inv)), a: v(p.a.clone().transformDirection(inv)), u: v(p.u.clone().transformDirection(inv)), lim: p.lim }));
  }

  _planoCorte() {
    this._sucio = true;
    if (!this.B) return;
    const { modo, ang, giro, pos, metal } = this.C, { O, A, E1, E2 } = this.B, [s0, s1] = this.lim, s = Math.sin, c = Math.cos, L = 8 * (this.diag || 100);
    const nor = (x, y) => E1.clone().multiplyScalar(x).addScaledVector(E2, y);
    // queda lo que está del lado hacia el que apunta la normal; en el cuarto, lo que cumple al menos una de las dos
    if (modo === 'traves') this.plano.setFromNormalAndCoplanarPoint(A.clone().negate(), O.clone().addScaledVector(A, pos));
    else this.plano.setFromNormalAndCoplanarPoint(nor(s(ang * RAD), -c(ang * RAD)), O);
    this.plano2.setFromNormalAndCoplanarPoint(nor(-s((ang + giro) * RAD), c((ang + giro) * RAD)), O);
    const pl = modo === 'nada' ? [] : modo === 'cuarto' ? [this.plano, this.plano2] : [this.plano], corta = pl.length > 0, P = this._planos();
    const recorta = (m) => { m.clippingPlanes = pl; m.clipIntersection = modo === 'cuarto'; m.needsUpdate = true; };
    const S = this.capas.solido;
    if (S) {
      S.grp.visible = metal; S.md.visible = corta;
      for (const m of [S.mf.material, S.md.material, S.lin && S.lin.material]) if (m) recorta(m);
      // sin corte, el metal queda como un fantasma: deja ver el gas de dentro
      S.mf.material.transparent = !corta; S.mf.material.opacity = corta ? 1 : 0.13; S.mf.material.depthWrite = corta;
      if (S.lin) S.lin.material.opacity = corta ? 0.85 : 0.35;
      [S.tapon, S.tapon2].forEach((t, i) => {
        if (!t) return;
        const on = metal && corta && i < P.length; t.conteo.visible = t.hoja.visible = on;
        if (!on) return;
        const p = P[i], media = p.lim[2] === 0;
        t.hoja.matrixAutoUpdate = false;
        t.hoja.matrix.makeBasis(p.a.clone().multiplyScalar(L), p.u.clone().multiplyScalar(L), new THREE.Vector3().crossVectors(p.a, p.u)).setPosition(p.o.clone().addScaledVector(p.u, media ? L / 2 : 0));
        t.hoja.matrixWorldNeedsUpdate = true;
      });
    }
    this.caras.forEach((q, i) => {
      const p = P[i]; q.visible = !!p && !!q.material.map && q.userData.modo === modo;
      if (!p) return;
      const [x0, x1, y0, y1] = p.lim, at = q.geometry.getAttribute('position'), v = new THREE.Vector3();
      [[x0, y1], [x1, y1], [x0, y0], [x1, y0]].forEach(([x, y], k) => { v.copy(p.o).addScaledVector(p.a, x).addScaledVector(p.u, y); at.setXYZ(k, v.x, v.y, v.z); });
      at.needsUpdate = true;
    });
    // en volumen: con el motor abierto, solo el chorro; al cortar de lado a lado, hasta el corte; sin corte, todo
    const V = this.vol, on = this.C.vol && V.hay && !!this.M.vol && (modo === 'nada' || this.boca !== null);
    V.malla.visible = on;
    if (on) { V.tramo(modo === 'nada' ? s0 : this.boca, modo === 'traves' ? pos : s1); V.u.uK.value = this.M.vol.opaco * this.C.opaco; if (modo === 'traves' && pos <= this.boca) V.malla.visible = false; }
    if (this.term) { recorta(this.term.malla.material); this.term.grp.visible = this.term.hay && !(on && modo === 'nada') && (!metal || !corta); }
  }
  setVolumen(v, lut) {
    if (!v) { this.vol.hay = false; return; }
    if (this.vol.de !== lut) { this.vol.de = lut; this.vol.colores(dec(lut, Uint8Array)); }
    this.vol.poner(v.J, v.b, this.raiz.matrix);
  }

  // Un cuadro: las imágenes ya cargadas de cada cara y el color de cada vértice de la superficie (null = ese cuadro no la tiene).
  setCuadro(imgs, sup, lut) {
    this.caras.forEach((q, i) => {
      const im = imgs[i], m = q.material; if (!im) { q.userData.modo = null; return; }
      if (m.map) m.map.dispose();
      const x = new THREE.Texture(im); x.colorSpace = THREE.SRGBColorSpace; x.minFilter = THREE.LinearFilter; x.magFilter = THREE.NearestFilter; x.generateMipmaps = false; x.needsUpdate = true;
      const nuevo = !m.map; m.map = x; if (nuevo) m.needsUpdate = true; q.userData.modo = this.C.modo;
    });
    if (this.term) {
      this.term.hay = !!sup;
      if (sup) { if (this.term.de !== lut) { this.term.de = lut; this.term.lut = dec(lut, Uint8Array); this.term.lin = null; } this.setTemperaturas(sup); }
    }
    this._planoCorte();
  }

  // el chorro también cuenta para encuadrar, hasta una vez y media el largo del motor
  _aEncuadrar() {
    const L = super._aEncuadrar().filter((c) => c && c.grp.visible);
    if (!this.B) return L;
    const inv = this.raiz.matrix.clone().invert(), { O, A } = this.B, q = new THREE.Vector3(), S = this.capas.solido;
    let [s0, s1] = this.lim;
    if (S) { const a = S.g.getAttribute('position').array; let x0 = 1e9, x1 = -1e9; for (let i = 0; i < a.length; i += 3) { const s = q.fromArray(a, i).applyMatrix4(this.raiz.matrix).sub(O).dot(A); x0 = Math.min(x0, s); x1 = Math.max(x1, s); } s1 = Math.min(s1, x1 + 1.5 * (x1 - x0)); s0 = Math.max(s0, x0 - 1.5 * (x1 - x0)); }
    const P = [s0, s1].flatMap((s) => { const v = O.clone().addScaledVector(A, s).applyMatrix4(inv); return [v.x, v.y, v.z]; });
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    return [...L, { grp: { visible: true }, g }];
  }
}
