// El gas en volumen: un rayo por píxel atraviesa la rejilla y va sumando el color de lo que encuentra.
//
// Luz que atraviesa el gas. En un tramo ds se pierde una parte proporcional a lo que hay: dI = −κ·I·ds. Separando variables e integrando queda
// I = I₀·e^(−∫κ ds) (Beer–Lambert), así que un tramo de largo ds tapa α = 1 − e^(−κ·ds) de lo que tiene detrás y pone α de su propio color.
// Aquí κ = opaco · v, con v entre 0 y 1: cuánto se ve ese gas (0 = frío, lento o sin reaccionar; lo decide programa/gas_vista.py).
// De delante hacia atrás: C += (1 − A)·α·c y A += (1 − A)·α, hasta que ya casi no pasa luz o el rayo llega a algo sólido.
import * as THREE from 'three';

const VERT = `out vec3 vP; void main(){ vec4 p = modelMatrix * vec4(position, 1.0); vP = p.xyz; gl_Position = projectionMatrix * viewMatrix * p; }`;
const FRAG = `precision highp float; precision highp sampler3D;
in vec3 vP; out vec4 sale;
uniform sampler3D uV; uniform sampler2D uL, uZ; uniform mat4 uInv, uPV; uniform vec2 uPx, uS; uniform float uK, uPaso, uGotas;
float azar(vec2 q){ return fract(52.9829189 * fract(dot(q, vec2(0.06711056, 0.00583715)))); }
void main(){
  // el rayo, en la caja (0 a 1 en cada dirección); t sigue siendo la distancia en mm
  vec3 d = normalize(vP - cameraPosition), o = (uInv * vec4(cameraPosition, 1.0)).xyz, r = (uInv * vec4(d, 0.0)).xyz;
  r = mix(r, vec3(1e-9), lessThan(abs(r), vec3(1e-9)));
  vec3 b0 = vec3(uS.x, 0.0, 0.0), b1 = vec3(uS.y, 1.0, 1.0), p = (b0 - o) / r, q = (b1 - o) / r, m = min(p, q), M = max(p, q);
  float t0 = max(0.0, max(m.x, max(m.y, m.z))), t1 = min(M.x, min(M.y, M.z));
  // lo sólido que haya delante corta el rayo: de la profundidad del píxel se despeja el punto y de ahí su distancia
  vec2 s = gl_FragCoord.xy / uPx; float z = texture(uZ, s).r;
  if (z < 1.0) { vec4 w = uPV * vec4(2.0 * vec3(s, z) - 1.0, 1.0); t1 = min(t1, dot(w.xyz / w.w - cameraPosition, d)); }
  if (t1 <= t0) discard;
  float n = clamp(ceil((t1 - t0) / uPaso), 1.0, 700.0), ds = (t1 - t0) / n, t = t0 + ds * azar(gl_FragCoord.xy); vec4 S = vec4(0.0);
  for (int i = 0; i < 700; i++) {
    if (float(i) >= n || S.a > 0.985) break;
    vec4 v = textureLod(uV, o + r * t, 0.0);
    if (v.g > 0.004) {
      vec3 c = textureLod(uL, vec2((v.r * 255.0 + 0.5) / 256.0, 0.5), 0.0).rgb;
      c = mix(c, vec3(0.87, 0.97, 1.0), v.b * uGotas);
      float a = (1.0 - exp(-uK * v.g * ds)) * (1.0 - S.a);
      S += vec4(c * a, a);
    }
    t += ds;
  }
  if (S.a < 0.004) discard;
  sale = S;
}`;

export class Volumen {
  constructor() {
    this.u = { uV: { value: null }, uL: { value: null }, uZ: { value: null }, uInv: { value: new THREE.Matrix4() }, uPV: { value: new THREE.Matrix4() }, uPx: { value: new THREE.Vector2(1, 1) },
      uS: { value: new THREE.Vector2(0, 1) }, uK: { value: 0.05 }, uPaso: { value: 1 }, uGotas: { value: 0 } };
    const mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERT, fragmentShader: FRAG, uniforms: this.u, side: THREE.BackSide, transparent: true, premultipliedAlpha: true, depthTest: false, depthWrite: false });
    this.malla = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1).translate(0.5, 0.5, 0.5), mat);
    this.malla.matrixAutoUpdate = false; this.malla.frustumCulled = false; this.malla.renderOrder = 8; this.malla.visible = false;
    this.s = [0, 1]; this.hay = false;
  }
  // J: la rejilla en coordenadas del CAD; raiz: matriz que lleva del CAD a la pantalla
  poner(J, bytes, raiz) {
    const [n0, n1, n2] = J.n, f = J.canales === 4 ? THREE.RGBAFormat : THREE.RGFormat, u = this.u; let t = u.uV.value;
    if (t && t.image.width === n0 && t.image.height === n1 && t.image.depth === n2 && t.format === f) t.image.data = bytes;
    else {
      if (t) t.dispose();
      t = u.uV.value = new THREE.Data3DTexture(bytes, n0, n1, n2); t.format = f; t.type = THREE.UnsignedByteType; t.minFilter = t.magFilter = THREE.LinearFilter; t.unpackAlignment = 1;
    }
    t.needsUpdate = true; u.uGotas.value = J.canales === 4 ? 1 : 0;
    const [s0, s1, r] = J.lim, v = (q) => new THREE.Vector3(...q), a = v(J.a), y = v(J.u), z = v(J.w);
    const o = v(J.o).addScaledVector(a, s0).addScaledVector(y, -r).addScaledVector(z, -r);
    this.malla.matrix.makeBasis(a.multiplyScalar(s1 - s0), y.multiplyScalar(2 * r), z.multiplyScalar(2 * r)).setPosition(o).premultiply(raiz);
    this.malla.matrixWorldNeedsUpdate = true; u.uInv.value.copy(this.malla.matrix).invert();
    u.uPaso.value = 0.7 * Math.min((s1 - s0) / n0, 2 * r / n1);
    this.lim = J.lim; this.hay = true; this.tramo(...this.s0s1 || [s0, s1]);
  }
  colores(lut) {
    const n = lut.length / 3, d = new Uint8Array(4 * n); for (let i = 0; i < n; i++) { d.set(lut.subarray(3 * i, 3 * i + 3), 4 * i); d[4 * i + 3] = 255; }
    if (this.u.uL.value) this.u.uL.value.dispose();
    const t = new THREE.DataTexture(d, n, 1); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; this.u.uL.value = t;      // colores tal cual, sin pasar a lineal: como los de las imágenes
  }
  // el trozo que se dibuja, en mm a lo largo del eje
  tramo(a, b) {
    this.s0s1 = [a, b]; if (!this.lim) return;
    const [s0, s1] = this.lim; this.u.uS.value.set(Math.max(0, (a - s0) / (s1 - s0)), Math.min(1, (b - s0) / (s1 - s0)));
  }
  // primero lo sólido, solo por su profundidad; después todo junto
  dibujar(R, escena, cam) {
    const v = this.malla.visible, tam = R.getDrawingBufferSize(this.u.uPx.value);
    if (!v) { R.render(escena, cam); return; }
    if (!this.rt || this.rt.width !== tam.x || this.rt.height !== tam.y) {
      if (this.rt) { this.rt.depthTexture.dispose(); this.rt.dispose(); }
      const z = new THREE.DepthTexture(tam.x, tam.y, THREE.UnsignedInt248Type); z.format = THREE.DepthStencilFormat;
      this.rt = new THREE.WebGLRenderTarget(tam.x, tam.y, { depthTexture: z, stencilBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
      this.u.uZ.value = z;
    }
    this.malla.visible = false; R.setRenderTarget(this.rt); R.clear(); R.render(escena, cam); R.setRenderTarget(null); this.malla.visible = true;
    this.u.uPV.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse).invert();
    R.render(escena, cam);
  }
  quitar() { const u = this.u; for (const k of ['uV', 'uL']) if (u[k].value) u[k].value.dispose(); if (this.rt) { this.rt.depthTexture.dispose(); this.rt.dispose(); } this.malla.geometry.dispose(); this.malla.material.dispose(); }
}
