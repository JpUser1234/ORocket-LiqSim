// Visor 3D del programa (three.js): sólido o gas, caras con color propio, selección con clic, corte por un plano
// que contiene al eje, tapas con su etiqueta y la semilla como una esfera.
// Capas: `solido`; `gas`, el gas del motor cerrado por sus tapas (que son caras suyas); `pluma`, el aire del recinto.
// El modelo se gira para que su eje principal quede horizontal (entrada a la izquierda, salida a la derecha).
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

export const dec = (b64, Tipo) => {
  if (!b64) return new Tipo(0);
  const s = atob(b64); const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Tipo(u.buffer);
};
const hex = (c) => { const k = new THREE.Color(c); return [k.r, k.g, k.b]; };

export class Visor {
  constructor(el, { onPick, onHover } = {}) {
    this.el = el; this.onPick = onPick; this.onHover = onHover;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true, stencil: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.localClippingEnabled = true;
    this.renderer.setClearColor(0x000000, 0);
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.1, 1e5);
    this.camera.up.set(0, 1, 0);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.12; this.controls.screenSpacePanning = true;
    this.scene.add(new THREE.HemisphereLight(0xdfefff, 0x1a2430, 1.1));
    this.luz = new THREE.DirectionalLight(0xffffff, 1.6);
    this.camera.add(this.luz); this.luz.position.set(0.4, 0.6, 1);
    this.scene.add(this.camera);
    this.raiz = new THREE.Group(); this.scene.add(this.raiz);         // aquí va todo en coordenadas del CAD
    this.capas = { solido: null, gas: null, pluma: null, canal: null };
    this.plumaOn = true;
    this.capa = 'solido';
    this.plano = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
    this.corte = false;
    this.tapas = new THREE.Group(); this.raiz.add(this.tapas);        // discos: solo sobre el sólido
    this.anillos = new THREE.Group(); this.raiz.add(this.anillos);    // bordes de las tapas: en las dos vistas
    this.marcas = new THREE.Group(); this.raiz.add(this.marcas);
    this.ray = new THREE.Raycaster();
    this.colorDe = () => [0.62, 0.68, 0.74];
    this.sel = new Set(); this.hover = null;
    this._rotulos(el);
    this._resize = () => this.ajustarTam();
    this.obs = new ResizeObserver(this._resize); this.obs.observe(el);
    this._eventos();
    this.ajustarTam();
    // dibujar solo cuando algo cambió (cámara, colores, cortes…): en reposo no gasta GPU ni batería
    this._sucio = true;
    this.controls.addEventListener('change', () => { this._sucio = true; });
    this.controls.addEventListener('start', () => { this._movida = true; });      // desde aquí la cámara es del usuario
    const loop = () => {
      this._raf = requestAnimationFrame(loop);
      if (this.controls.update()) this._sucio = true;
      if (this._sucio) { this._sucio = false; this._dibujar(); this._ponerRotulos(); }
    };
    loop();
  }

  _dibujar() { this.renderer.render(this.scene, this.camera); }

  ajustarTam() {
    this._sucio = true;
    const w = Math.max(10, this.el.clientWidth), h = Math.max(10, this.el.clientHeight);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = '100%'; this.renderer.domElement.style.height = '100%';
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  // ------------------------------------------------------------------ orientación: eje principal horizontal
  setEje(eje, bbox) {
    this._sucio = true;
    this.eje = eje;
    const m = new THREE.Matrix4();
    if (eje) {
      const a = new THREE.Vector3(...eje.a), e1 = new THREE.Vector3(...eje.e1), e2 = new THREE.Vector3(...eje.e2);
      const src = new THREE.Matrix4().makeBasis(e1, e2, a);
      const dst = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0));
      m.multiplyMatrices(dst, src.clone().transpose());
      const o = new THREE.Vector3(...eje.o);
      m.multiply(new THREE.Matrix4().makeTranslation(-o.x, -o.y, -o.z));
    }
    this.raiz.matrixAutoUpdate = false;
    this.raiz.matrix.copy(m);
    this.raiz.updateMatrixWorld(true);
    // centro de la caja en pantalla
    const c = new THREE.Vector3((bbox[0] + bbox[3]) / 2, (bbox[1] + bbox[4]) / 2, (bbox[2] + bbox[5]) / 2).applyMatrix4(m);
    this.centro = c;
    this.diag = Math.hypot(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]);
    // el eje, que en pantalla es siempre X
    if (this.linEje) { this.linEje.geometry.dispose(); this.linEje.material.dispose(); this.scene.remove(this.linEje); this.linEje = null; }
    if (eje) {
      const L = 0.65 * this.diag;
      const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(c.x - L, 0, 0), new THREE.Vector3(c.x + L, 0, 0)]);
      this.linEje = new THREE.Line(g, new THREE.LineDashedMaterial({ color: 0xffb648, dashSize: this.diag / 40, gapSize: this.diag / 90, depthTest: false, transparent: true, opacity: 0.9 }));
      this.linEje.computeLineDistances(); this.linEje.renderOrder = 11; this.linEje.visible = !!this.ejeOn;
      this.scene.add(this.linEje);
    }
    this._planoCorte();
  }
  setEjeVisible(on) { this.ejeOn = on; if (this.linEje) this.linEje.visible = on; this._sucio = true; }

  // ------------------------------------------------------------------ mallas
  // omitir: cara que cierra el volumen (hace falta para rellenar el corte) pero que no se dibuja
  _malla(p, aristas, { omitir, relleno, orden, pluma } = {}) {
    const pos = dec(p.pos, Float32Array), nor = dec(p.nor, Float32Array), idx = dec(p.idx, Uint32Array);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.length), 3));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    g.computeBoundingSphere();
    // lo que se ve: las mismas caras menos la omitida
    const vis = p.caras.filter((c) => c.id !== omitir);
    let gv = g, triCara = new Int32Array(p.nt);
    p.caras.forEach((c, k) => { triCara.fill(k, c.t0, c.t0 + c.nt); });
    if (vis.length < p.caras.length) {
      gv = new THREE.BufferGeometry();
      for (const a of ['position', 'normal', 'color']) gv.setAttribute(a, g.getAttribute(a));
      const nt = vis.reduce((n, c) => n + c.nt, 0), i2 = new Uint32Array(3 * nt); triCara = new Int32Array(nt);
      let t = 0;
      for (const c of vis) { i2.set(idx.subarray(3 * c.t0, 3 * (c.t0 + c.nt)), 3 * t); triCara.fill(p.caras.indexOf(c), t, t + c.nt); t += c.nt; }
      gv.setIndex(new THREE.BufferAttribute(i2, 1)); gv.boundingSphere = g.boundingSphere;
    }
    const grp = new THREE.Group();
    const frente = new THREE.MeshStandardMaterial(pluma
      ? { vertexColors: true, metalness: 0, roughness: 1, side: THREE.DoubleSide, transparent: true, opacity: 0.13, depthWrite: false }
      : { vertexColors: true, metalness: 0.15, roughness: 0.62, side: THREE.FrontSide, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
    const mf = new THREE.Mesh(gv, frente), md = new THREE.Mesh(gv, new THREE.MeshBasicMaterial({ color: 0x24323e, side: THREE.BackSide, polygonOffset: true, polygonOffsetFactor: 3, polygonOffsetUnits: 3 }));
    md.visible = false;          // solo con corte: en una superficie cerrada el dorso no se ve
    grp.add(md); grp.add(mf);
    let lin = null;
    if (aristas && aristas.length) {
      const seg = [];
      for (const pl of aristas) for (let i = 0; i + 5 < pl.length; i += 3) seg.push(pl[i], pl[i + 1], pl[i + 2], pl[i + 3], pl[i + 4], pl[i + 5]);
      const gl = new THREE.BufferGeometry(); gl.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
      lin = new THREE.LineSegments(gl, new THREE.LineBasicMaterial({ color: pluma ? 0x4a8ea6 : 0x0b1118, transparent: true, opacity: pluma ? 0.6 : 0.85 }));
      grp.add(lin);
    }
    const c = { grp, mf, md, lin, g, gv, caras: p.caras, triCara, porId: Object.fromEntries(p.caras.map((q, k) => [q.id, k])) };
    c.tapon = this._relleno(g, orden || 1, relleno);
    grp.add(c.tapon.conteo);
    return c;
  }

  // Relleno del corte. Un rayo que sale de la cámara y entra en una superficie cerrada tiene que salir de ella; si el
  // plano quitó la entrada, sobra una cara trasera. Se cuentan por píxel en el stencil (+1 trasera, −1 delantera): donde
  // el saldo no es cero, el plano pasa por dentro del material y ahí se pinta.
  _relleno(g, orden, textura, plano = this.plano) {
    const base = { depthWrite: false, depthTest: false, colorWrite: false, stencilWrite: true, stencilFunc: THREE.AlwaysStencilFunc, clippingPlanes: [plano] };
    const conteo = new THREE.Group();
    for (const [side, op] of [[THREE.BackSide, THREE.IncrementWrapStencilOp], [THREE.FrontSide, THREE.DecrementWrapStencilOp]]) {
      const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ ...base, side, stencilFail: op, stencilZFail: op, stencilZPass: op }));
      m.renderOrder = orden; conteo.add(m);
    }
    const hoja = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ ...(textura || { color: 0x33414d }), side: THREE.DoubleSide,
      stencilWrite: true, stencilRef: 0, stencilFunc: THREE.NotEqualStencilFunc, stencilFail: THREE.ReplaceStencilOp, stencilZFail: THREE.ReplaceStencilOp, stencilZPass: THREE.ReplaceStencilOp }));
    hoja.renderOrder = orden + 0.5;
    hoja.onAfterRender = (r) => r.clearStencil();
    this.scene.add(hoja);
    return { conteo, hoja };
  }
  _rayado(fondo, linea) {                      // rayado de sección, como en un plano
    const k = document.createElement('canvas'); k.width = k.height = 32;
    const x = k.getContext('2d'); x.fillStyle = fondo; x.fillRect(0, 0, 32, 32);
    x.strokeStyle = linea; x.lineWidth = 3; x.beginPath();
    for (const d of [-32, 0, 32]) { x.moveTo(d - 4, 36); x.lineTo(d + 36, -4); }
    x.stroke();
    const t = new THREE.CanvasTexture(k); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(160, 160); t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = 4;
    return { map: t };
  }

  setModelo(payload) {
    this._quitar('solido');
    this.setEje(payload.eje, payload.bbox);
    this.capas.solido = this._malla(payload.visor, payload.aristas, { relleno: this._rayado('#3b4854', '#7d909f'), orden: 1 });
    this.raiz.add(this.capas.solido.grp);
    this._mostrar(); this.repintar(); this._planoCorte();
    this._movida = false; this.vista('iso');
  }

  setGas(payload) {
    this._quitar('gas'); this._quitar('pluma');
    if (payload && payload.visor && payload.visor.nt) {
      this.capas.gas = this._malla(payload.visor, payload.aristas, { relleno: { color: 0x1f6d88 }, orden: 2 });
      this.raiz.add(this.capas.gas.grp);
      if (payload.visor_rec && payload.visor_rec.nt) {
        this.capas.pluma = this._malla(payload.visor_rec, payload.aristas_rec, { relleno: { color: 0x10303f }, orden: 3, omitir: payload.boca, pluma: true });
        this.raiz.add(this.capas.pluma.grp);
      }
    }
    this._mostrar(); this.repintar(); this._planoCorte(); this._reencuadrar();
  }

  // el líquido de un canal de refrigeración: otro volumen, con su propia vista
  setCanal(payload, color) {
    this._quitar('canal');
    if (payload && payload.visor && payload.visor.nt) {
      this.capas.canal = this._malla(payload.visor, payload.aristas, { relleno: { color: color || 0x2a5fb0 }, orden: 2 });
      this.raiz.add(this.capas.canal.grp);
    }
    this._mostrar(); this.repintar(); this._planoCorte();
  }

  limpiar() {
    for (const k of Object.keys(this.capas)) this._quitar(k);
    this.setTapas([]); this.setSemilla(null); this.setRotulos([]);
    this._movida = false; this._sucio = true;
  }

  _quitar(k) {
    const c = this.capas[k];
    if (!c) return;
    this.raiz.remove(c.grp);
    c.g.dispose(); c.gv.dispose(); if (c.lin) c.lin.geometry.dispose();
    for (const t of [c.tapon, c.tapon2]) if (t) { this.scene.remove(t.hoja); t.hoja.geometry.dispose(); if (t.hoja.material.map) t.hoja.material.map.dispose(); t.hoja.material.dispose(); }
    this.capas[k] = null;
  }

  // ------------------------------------------------------------------ térmico: la superficie del metal con su temperatura
  // Va en un visor propio. Con corte, la cara del corte es una imagen que calcula el servidor con las temperaturas de dentro.
  setTermico(M, eje) {
    if (this.term) { this.raiz.remove(this.term.grp); this.term.g.dispose(); this.term = null; }
    this._sucio = true;
    if (!M) return;
    this.setEje(eje, M.bbox);
    const g = new THREE.BufferGeometry(), pos = dec(M.pos, Float32Array);
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(pos.length), 3));
    g.setIndex(new THREE.BufferAttribute(dec(M.idx, Uint32Array), 1));
    const mat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, flatShading: true, emissive: 0x000000 });
    const grp = new THREE.Group(), malla = new THREE.Mesh(g, mat);
    const gc = new THREE.BufferGeometry();
    gc.setAttribute('position', new THREE.BufferAttribute(new Float32Array(12), 3));
    gc.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), 2));
    gc.setIndex([0, 2, 1, 1, 2, 3]);
    const cara = new THREE.Mesh(gc, new THREE.MeshBasicMaterial({ transparent: true, alphaTest: 0.5, side: THREE.DoubleSide }));
    cara.visible = false; cara.frustumCulled = false;
    grp.add(malla); grp.add(cara); this.raiz.add(grp);
    this.term = { g, malla, cara, grp, lut: dec(M.lut, Uint8Array), pos };
    this._corteTermico(); if (!this._movida) this.vista('iso');
  }
  setTemperaturas(b64) {
    const t = this.term; if (!t) return;
    const T = dec(b64, Uint8Array), c = t.g.getAttribute('color'), L = t.lut;
    if (!t.lin) { t.lin = new Float32Array(768); const k = new THREE.Color(); for (let i = 0; i < 256; i++) { k.setRGB(L[3 * i] / 255, L[3 * i + 1] / 255, L[3 * i + 2] / 255, THREE.SRGBColorSpace); t.lin[3 * i] = k.r; t.lin[3 * i + 1] = k.g; t.lin[3 * i + 2] = k.b; } }
    for (let i = 0; i < T.length; i++) { const q = 3 * T[i]; c.array[3 * i] = t.lin[q]; c.array[3 * i + 1] = t.lin[q + 1]; c.array[3 * i + 2] = t.lin[q + 2]; }
    c.needsUpdate = true; this._sucio = true;
  }
  // Plano de corte en coordenadas del CAD: punto o, dirección a (horizontal en pantalla) y u (dentro del plano), y sus límites.
  planoCAD() {
    const t = this.term; if (!t) return null;
    const inv = this.raiz.matrix.clone().invert(), th = (this.angCorte || 0) * Math.PI / 180;
    const c = this.eje ? new THREE.Vector3() : this.centro.clone();
    const o = c.applyMatrix4(inv), a = new THREE.Vector3(1, 0, 0).transformDirection(inv), u = new THREE.Vector3(0, Math.cos(th), Math.sin(th)).transformDirection(inv);
    let s0 = 1e9, s1 = -1e9, q1 = 0; const v = new THREE.Vector3();
    for (let i = 0; i < t.pos.length; i += 3) { v.fromArray(t.pos, i).sub(o); const s = v.dot(a), q = v.length(); s0 = Math.min(s0, s); s1 = Math.max(s1, s); q1 = Math.max(q1, Math.sqrt(Math.max(0, q * q - s * s))); }
    return { o, a, u, lim: [s0 - 0.5, s1 + 0.5, -q1 - 0.5, q1 + 0.5] };
  }
  setCorteTermico(on, ang) { this.corte = on; this.angCorte = ang; this._planoCorte(); this._corteTermico(); }
  _corteTermico() {
    const t = this.term; if (!t) return;
    t.malla.material.clippingPlanes = this.corte ? [this.plano] : []; t.malla.material.needsUpdate = true;
    t.cara.visible = this.corte && !!t.cara.material.map;
    if (this.corte) {
      const p = this.planoCAD(), [s0, s1, q0, q1] = p.lim, A = t.cara.geometry.getAttribute('position'), v = new THREE.Vector3();
      [[s0, q1], [s1, q1], [s0, q0], [s1, q0]].forEach(([s, q], i) => { v.copy(p.o).addScaledVector(p.a, s).addScaledVector(p.u, q); A.setXYZ(i, v.x, v.y, v.z); });
      A.needsUpdate = true;
    }
    this._sucio = true;
  }
  setImagenCorte(img) {
    const t = this.term; if (!t) return;
    if (t.cara.material.map) t.cara.material.map.dispose();
    const x = new THREE.Texture(img); x.colorSpace = THREE.SRGBColorSpace; x.minFilter = THREE.LinearFilter; x.magFilter = THREE.NearestFilter; x.generateMipmaps = false; x.needsUpdate = true;
    t.cara.material.map = x; t.cara.material.needsUpdate = true; t.cara.visible = this.corte; this._sucio = true;
  }
  destruir() { cancelAnimationFrame(this._raf); this.obs.disconnect(); this.renderer.dispose(); this.renderer.forceContextLoss(); this.renderer.domElement.remove(); this.rot && this.rot.remove(); }

  setCapa(k) { this.capa = k; this._mostrar(); this.repintar(); this._reencuadrar(); }
  setPluma(on) { this.plumaOn = on; this._mostrar(); this._reencuadrar(); }
  setAristas(on) { this.aristasOn = on; this._mostrar(); }
  _mostrar() {
    this._sucio = true;
    const enGas = this.capa === 'gas' && !!this.capas.gas;
    const enCanal = this.capa === 'canal' && !!this.capas.canal;
    const ve = { solido: !enGas && !enCanal, gas: enGas, pluma: enGas && this.plumaOn, canal: enCanal };
    for (const k of Object.keys(this.capas)) {
      const c = this.capas[k];
      if (!c) continue;
      c.grp.visible = ve[k];
      c.tapon.conteo.visible = c.tapon.hoja.visible = ve[k] && this.corte;
      c.md.visible = this.corte && k !== 'pluma';
      if (c.lin) c.lin.visible = this.aristasOn !== false;
    }
    this.tapas.visible = !enGas && !enCanal;
    this.marcas.visible = !!this.semillaOn;
  }
  activa() { return this.capa === 'canal' && this.capas.canal ? this.capas.canal : this.capa === 'gas' && this.capas.gas ? this.capas.gas : this.capas.solido; }

  // ------------------------------------------------------------------ colores
  setColorDe(fn) { this.colorDe = fn; this.repintar(); }
  setSeleccion(ids) { this.sel = new Set(ids || []); this.repintar(); }

  repintar() {
    this._sucio = true;
    for (const k of Object.keys(this.capas)) {
      const c = this.capas[k];
      if (!c) continue;
      const col = c.g.getAttribute('color');
      const arr = col.array;
      for (const cara of c.caras) {
        let [r, g, b] = this.colorDe(cara.id, k);
        if (this.sel.has(cara.id)) { r = r * 0.35 + 0.30 * 0.65; g = g * 0.35 + 0.88 * 0.65; b = b * 0.35 + 1.0 * 0.65; }
        if (this.hover && this.hover.id === cara.id && this.hover.capa === k) { r = Math.min(1, r * 1.18 + 0.08); g = Math.min(1, g * 1.18 + 0.08); b = Math.min(1, b * 1.18 + 0.08); }
        for (let v = cara.v0; v < cara.v0 + cara.nv; v++) { arr[3 * v] = r; arr[3 * v + 1] = g; arr[3 * v + 2] = b; }
      }
      col.needsUpdate = true;
    }
    this._pintarTapas();
  }

  // ------------------------------------------------------------------ tapas, semilla
  setTapas(lista) { this._tapas = lista || []; this._hacerTapas(); }
  _hacerTapas() {
    this._sucio = true;
    for (const grupo of [this.tapas, this.anillos]) for (const o of [...grupo.children]) { grupo.remove(o); o.geometry.dispose(); o.material.dispose(); }
    for (const t of this._tapas || []) {
      const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), new THREE.Vector3(...t.normal).normalize());
      const on = t.on !== false;
      if (on) {
        const disco = new THREE.Mesh(new THREE.CircleGeometry(t.radio, 64), new THREE.MeshBasicMaterial({ transparent: true, side: THREE.DoubleSide, depthWrite: false }));
        disco.position.set(...t.centro); disco.quaternion.copy(q); disco.userData = { id: 'tapa:' + t.id };
        this.tapas.add(disco);
      }
      const anillo = new THREE.Mesh(new THREE.TorusGeometry(t.radio, Math.max(t.radio * 0.012, (this.diag || 100) / 700), 8, 96), new THREE.MeshBasicMaterial());
      anillo.position.set(...t.centro); anillo.quaternion.copy(q); anillo.userData = { id: 'tapa:' + t.id, on };
      this.anillos.add(anillo);
    }
    this._pintarTapas(); this._planoCorte();
  }
  _pintarTapas() {
    for (const o of [...this.tapas.children, ...this.anillos.children]) {
      const id = o.userData.id, vivo = this.sel.has(id) || (this.hover && this.hover.id === id);
      if (o.userData.on === false) { o.material.color.set(0xff8a5c); continue; }
      o.material.color.setRGB(...this.colorDe(id, 'solido'), THREE.SRGBColorSpace);
      if (o.parent === this.tapas) o.material.opacity = vivo ? 0.9 : 0.62;
      else if (vivo) o.material.color.set(0xffffff);
    }
  }
  setSemillaVisible(on) { this.semillaOn = on; this._mostrar(); }
  setSemilla(p) {
    this._sucio = true;
    for (const o of [...this.marcas.children]) this.marcas.remove(o);
    if (!p) return;
    const r = Math.max(0.4, (this.diag || 100) / 160);
    const s = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), new THREE.MeshBasicMaterial({ color: 0x5cffb0, depthTest: false, transparent: true, opacity: 0.95 }));
    s.renderOrder = 10; s.position.set(...p);
    const halo = new THREE.Mesh(new THREE.SphereGeometry(r * 1.9, 20, 14), new THREE.MeshBasicMaterial({ color: 0x5cffb0, transparent: true, opacity: 0.18, depthTest: false }));
    halo.renderOrder = 9; halo.position.set(...p);
    this.marcas.add(s); this.marcas.add(halo);
  }

  // ------------------------------------------------------------------ corte por un plano que contiene al eje
  // desf: a qué distancia del eje pasa el plano, hacia el lado que queda a la vista
  setCorte(on, ang = 0, desf = 0) { this.corte = on; this.angCorte = ang; this.desfCorte = desf; this._mostrar(); this._planoCorte(); }
  _planoCorte() {
    this._sucio = true;
    // en pantalla el eje es X; el plano contiene a X y gira θ alrededor de él (θ = 0: se ve el interior de frente)
    const th = (this.angCorte || 0) * Math.PI / 180;
    const n = new THREE.Vector3(0, Math.sin(th), -Math.cos(th));
    const c = this.eje ? n.clone().multiplyScalar(this.desfCorte || 0) : (this.centro || new THREE.Vector3());
    this.plano.setFromNormalAndCoplanarPoint(n, c);
    const pl = this.corte ? [this.plano] : [];
    for (const o of [...this.tapas.children, ...this.anillos.children]) o.material.clippingPlanes = pl;
    for (const k of Object.keys(this.capas)) {
      const c2 = this.capas[k];
      if (!c2) continue;
      const h = c2.tapon.hoja, lado = 8 * (this.diag || 100);      // de sobra para cualquier corte, también con pluma
      h.scale.set(lado, lado, 1); h.position.copy(c); h.lookAt(c.clone().add(n));
      c2.mf.material.clippingPlanes = pl; c2.md.material.clippingPlanes = pl;
      if (c2.lin) c2.lin.material.clippingPlanes = pl;
      c2.mf.material.needsUpdate = true; c2.md.material.needsUpdate = true;
    }
  }

  // ------------------------------------------------------------------ cámara
  // Encuadre exacto de lo que se ve. Un punto a la altura y sobre el eje de la cámara y a profundidad z (hacia ella) cabe
  // si y ≤ (d − z)·tan(fov/2): por semejanza de triángulos. Se despeja d para cada vértice y manda el que más pide.
  vista(nombre) {
    this._ult = nombre;
    const dirs = { iso: [0.55, 0.42, 1], lado: [0, 0, 1], frente: [-1, 0, 0.001], atras: [1, 0, 0.001], arriba: [0, 1, 0.001] };
    const v = new THREE.Vector3(...(dirs[nombre] || dirs.iso)).normalize();
    const der = new THREE.Vector3(0, 1, 0).cross(v).normalize(), arr = v.clone().cross(der);
    const P = [], M = this.raiz.matrix, q = new THREE.Vector3(), caja = new THREE.Box3();
    for (const c of this._aEncuadrar()) {
      if (!c || !c.grp.visible) continue;
      const a = c.g.getAttribute('position').array, paso = 3 * Math.max(1, Math.floor(a.length / 3 / 20000));
      for (let i = 0; i + 2 < a.length; i += paso) { q.fromArray(a, i).applyMatrix4(M); caja.expandByPoint(q); P.push(q.x, q.y, q.z); }
    }
    const c = caja.isEmpty() ? (this.centro || new THREE.Vector3()) : caja.getCenter(new THREE.Vector3());
    const ty = Math.tan(this.camera.fov * Math.PI / 360) * 0.80, tx = ty * this.camera.aspect;      // 20 % de margen para rótulos y botones
    let d = P.length ? 0 : (this.diag || 100) / ty;
    for (let i = 0; i < P.length; i += 3) { q.set(P[i], P[i + 1], P[i + 2]).sub(c); d = Math.max(d, q.dot(v) + Math.max(Math.abs(q.dot(der)) / tx, Math.abs(q.dot(arr)) / ty)); }
    this.camera.position.copy(c).addScaledVector(v, d);
    this.camera.near = d / 200; this.camera.far = d * 20; this.camera.updateProjectionMatrix();
    this.controls.target.copy(c); this.controls.update(); this._sucio = true;
  }
  _aEncuadrar() { return [...Object.values(this.capas), this.term]; }
  _reencuadrar() { if (!this._movida && this._ult) this.vista(this._ult); }      // si el usuario ya movió la cámara, no se toca

  // ------------------------------------------------------------------ rótulos (HTML encima del lienzo)
  _rotulos(el) {
    this.rot = document.createElement('div'); this.rot.className = 'rotulos';
    this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); this.rot.appendChild(this.svg);
    el.appendChild(this.rot); this._rot = [];
  }
  // lista: [{ punto (CAD), txt, sub, color }]
  setRotulos(lista) {
    for (const r of this._rot) { r.div.remove(); r.lin.remove(); r.pt.remove(); }
    this._rot = (lista || []).map((o) => {
      const div = document.createElement('div'), b = document.createElement('b'), i = document.createElement('span');
      b.textContent = o.txt; i.textContent = o.sub || ''; div.append(b, i); div.style.borderColor = o.color; i.style.color = o.color;
      const lin = document.createElementNS('http://www.w3.org/2000/svg', 'line'), pt = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      lin.setAttribute('stroke', o.color); pt.setAttribute('fill', o.color); pt.setAttribute('r', 3);
      this.svg.append(lin, pt); this.rot.appendChild(div);
      return { ...o, div, lin, pt, v: new THREE.Vector3(...o.punto) };
    });
    this._sucio = true;
  }
  _ponerRotulos() {
    if (!this._rot.length) return;
    const W = this.el.clientWidth, H = this.el.clientHeight, c = (this.controls.target || new THREE.Vector3()).clone().project(this.camera);
    const cx = (c.x + 1) / 2 * W, cy = (1 - c.y) / 2 * H;
    const R = this._rot.map((r) => {
      const p = r.v.clone().applyMatrix4(this.raiz.matrix).project(this.camera);
      const x = (p.x + 1) / 2 * W, y = (1 - p.y) / 2 * H, w = r.div.offsetWidth, h = r.div.offsetHeight;
      const dx = x - cx, dy = y - cy, l = Math.hypot(dx, dy) || 1, sube = Math.abs(dy) < 30 ? -1 : Math.sign(dy);
      return { r, x, y, w, h, px: x + dx / l * 34 - w / 2, py: y + sube * 46 - h / 2, fuera: p.z > 1 };
    }).sort((a, b) => a.py - b.py);
    for (let k = 0; k < R.length; k++) {
      const a = R[k];
      a.px = Math.min(Math.max(a.px, 8), Math.max(8, W - a.w - 8)); a.py = Math.min(Math.max(a.py, 50), Math.max(50, H - a.h - 34));
      for (let j = 0; j < k; j++) { const b = R[j]; if (a.px < b.px + b.w + 6 && b.px < a.px + a.w + 6 && a.py < b.py + b.h + 5 && b.py < a.py + a.h + 5) a.py = b.py + b.h + 5; }
      const { div, lin, pt } = a.r, ve = a.fuera ? 'none' : '';
      div.style.display = lin.style.display = pt.style.display = ve;
      div.style.transform = `translate(${a.px.toFixed(1)}px,${a.py.toFixed(1)}px)`;
      lin.setAttribute('x1', a.x); lin.setAttribute('y1', a.y);
      lin.setAttribute('x2', Math.min(Math.max(a.x, a.px), a.px + a.w)); lin.setAttribute('y2', a.y < a.py ? a.py : a.py + a.h);
      pt.setAttribute('cx', a.x); pt.setAttribute('cy', a.y);
    }
  }

  // ------------------------------------------------------------------ selección con el ratón
  _hit(ev) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const m = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    this.ray.setFromCamera(m, this.camera);
    const c = this.activa();
    if (!c) return null;
    const enGas = c === this.capas.gas;
    let h = this._cruce(c), capa = enGas ? 'gas' : c === this.capas.canal ? 'canal' : 'solido', de = c;
    if (capa === 'solido') {
      let t = this.ray.intersectObjects(this.tapas.children, false);
      if (this.corte) t = t.filter((q) => this.plano.distanceToPoint(q.point) >= -1e-6);
      if (t.length && (!h || t[0].distance < h.distance)) h = t[0];
    } else if (enGas && !h && this.capas.pluma && this.plumaOn) { de = this.capas.pluma; h = this._cruce(de); capa = 'pluma'; }
    if (!h) return null;
    const p = h.point.clone().applyMatrix4(new THREE.Matrix4().copy(this.raiz.matrixWorld).invert()).toArray();
    if (h.object.userData.id) return { id: h.object.userData.id, punto: p, capa: 'solido' };
    // primera superficie vista por detrás: lo que se ve ahí es el relleno del corte, no una cara
    if (this.corte && h.face.normal.clone().transformDirection(this.raiz.matrixWorld).dot(this.ray.ray.direction) > 0) return null;
    return { id: de.caras[de.triCara[h.faceIndex]].id, punto: p, capa };
  }
  _cruce(c) {                                  // primer cruce del rayo con lo que el corte deja a la vista, por cualquier lado de la cara
    const m = c.mf.material, lado = m.side;
    m.side = THREE.DoubleSide;
    const hs = this.ray.intersectObject(c.mf, false);
    m.side = lado;
    return hs.find((h) => !this.corte || this.plano.distanceToPoint(h.point) >= -1e-6);
  }

  _eventos() {
    const cv = this.renderer.domElement;
    let abajo = null, pend = false, ult = null;
    cv.addEventListener('pointerdown', (e) => { abajo = [e.clientX, e.clientY]; });
    cv.addEventListener('pointerup', (e) => {
      if (!abajo) return;
      const mov = Math.hypot(e.clientX - abajo[0], e.clientY - abajo[1]);
      abajo = null;
      if (mov > 4 || e.button !== 0) return;
      const h = this._hit(e);
      this.onPick && this.onPick(h, e);
    });
    cv.addEventListener('pointermove', (e) => {
      ult = e;
      if (pend) return;
      pend = true;
      requestAnimationFrame(() => {
        pend = false;
        if (abajo) return;
        const h = this._hit(ult);
        const id = h ? h.id : null;
        if ((this.hover && this.hover.id) !== id) { this.hover = h; this.repintar(); }
        this.onHover && this.onHover(h, ult);
      });
    });
    cv.addEventListener('pointerleave', () => { if (this.hover) { this.hover = null; this.repintar(); } this.onHover && this.onHover(null); });
  }

  captura() { return this.renderer.domElement.toDataURL('image/png'); }

  // Punto de pantalla (coordenadas de cliente) donde se ve una cara: sirve para pruebas automáticas y para la ayuda.
  pantalla(id) {
    const c = this.activa();
    if (!c || c.porId[id] === undefined) return null;
    const cara = c.caras[c.porId[id]];
    const pos = c.g.getAttribute('position').array, idx = c.g.index.array;
    const M = this.raiz.matrixWorld, cam = this.camera.position;
    const r = this.renderer.domElement.getBoundingClientRect();
    const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3(), n = new THREE.Vector3(), cc = new THREE.Vector3();
    for (let t = cara.t0; t < cara.t0 + cara.nt; t += Math.max(1, Math.floor(cara.nt / 400))) {
      a.fromArray(pos, 3 * idx[3 * t]).applyMatrix4(M); b.fromArray(pos, 3 * idx[3 * t + 1]).applyMatrix4(M); d.fromArray(pos, 3 * idx[3 * t + 2]).applyMatrix4(M);
      cc.copy(a).add(b).add(d).multiplyScalar(1 / 3);
      if (this.corte && this.plano.distanceToPoint(cc) < 0.2) continue;
      n.subVectors(b, a).cross(d.clone().sub(a)).normalize();
      if (n.dot(cam.clone().sub(cc)) <= 0) continue;
      const p = cc.clone().project(this.camera);
      if (Math.abs(p.x) > 0.95 || Math.abs(p.y) > 0.95) continue;
      const x = r.left + (p.x + 1) / 2 * r.width, y = r.top + (1 - p.y) / 2 * r.height;
      const h = this._hit({ clientX: x, clientY: y });
      if (h && h.id === id) return { x, y };
    }
    return null;
  }
}
