const THREE=window.THREE,TAU=Math.PI*2,clamp=(x,a,b)=>Math.min(b,Math.max(a,x)),lerp=(a,b,t)=>a+(b-a)*t;
class Batch {
  constructor() { this.p = []; this.n = []; this.u = []; this.c = []; }
  tri(a, b, c, na, nb, nc, ua, ub, uc, ca, cb, cc) {
    if(!(a[0]+a[1]+a[2]+b[0]+b[1]+b[2]+c[0]+c[1]+c[2]<1e9)&&!window.NANKA){window.NANKA=1;console.error(new Error('nan').stack)} this.p.push(...a, ...b, ...c); this.n.push(...na, ...nb, ...nc);
    this.u.push(...ua, ...ub, ...uc); this.c.push(...ca, ...cb, ...cc);
  }
  quad(a, b, c, d, uv, col, col2) { // a,b dole; c,d nahoře
    const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = d[0] - a[0], vy = d[1] - a[1], vz = d[2] - a[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const l = Math.hypot(nx, ny, nz) || 1; const n = [nx / l, ny / l, nz / l], t = col2 || col;
    const [u0, v0, u1, v1] = uv || [0, 0, 1, 1];
    this.tri(a, b, c, n, n, n, [u0, v0], [u1, v0], [u1, v1], col, col, t);
    this.tri(a, c, d, n, n, n, [u0, v0], [u1, v1], [u0, v1], col, t, t);
  }
  geo(g, m, col) { // přidá hotovou geometrii Three.js
    g = g.index ? g.toNonIndexed() : g;
    if (m) { g = g.clone(); g.applyMatrix4(m); }
    const P = g.attributes.position.array, N = g.attributes.normal.array, U = g.attributes.uv && g.attributes.uv.array;
    for (let i = 0; i < P.length; i++) { this.p.push(P[i]); this.n.push(N[i]); }
    for (let i = 0; i < P.length / 3; i++) { this.u.push(U ? U[i * 2] : 0, U ? U[i * 2 + 1] : 0); this.c.push(col[0], col[1], col[2]); }
    return this;
  }
  get n_() { return this.p.length; }
  get empty() { return this.p.length === 0; }
  build() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.n, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.u, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.c, 3));
    g.computeBoundingSphere();
    return g;
  }
}
const _col = new THREE.Color();
const rgb = (hex, k = 1) => { _col.set(hex); return [_col.r * k, _col.g * k, _col.b * k]; };
const mul = (c, k) => [c[0] * k, c[1] * k, c[2] * k];
const mat4 = (x, y, z, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'YXZ')), new THREE.Vector3(sx, sy, sz));
