/* OURS: learned arrival-time spread automaton, browser engine.
   Mirrors src/wildfire/modeling/spread/ca.py `arrival_times` exactly
   (tests/integration/test_ca.py runs both on the same inputs and compares).
   Works in the browser (window.SpreadCAEngine) and in node (require). */
(function (root) {
  "use strict";
  // (drow, dcol) of the SOURCE neighbour relative to the target cell (same order as ca.OFFSETS)
  const OFFSETS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
  const LOGIT_CAP = 9.0;

  function travelUnits(res) {
    return OFFSETS.map(([dr, dc]) => {
      const east = -dc * res, north = dr * res, len = Math.hypot(east, north);
      return { e: east / len, n: north / len, len };
    });
  }

  class SpreadCA {
    /** a: Float32Array per-cell log rate (bias + w.f); se/sn: Float32Array tan(slope) * upslope
     *  unit vector; params: {b_wind_speed, b_wind_align, b_slope, dt_h, n_inner, tau_h}. */
    constructor({ h, w, res, a, se, sn, params, growth = [0, 0] }) {
      // growth: recent growth direction (east, north) in [0, 1] (ours_ca v2; [0, 0] for v1)
      Object.assign(this, { h, w, res, a, se, sn, params, growth });
      this.n = h * w;
      this.units = travelUnits(res);
      this.T = new Float32Array(this.n).fill(Infinity); // ignition time, hours
      this.Tn = new Float32Array(this.n);
      this.travel = OFFSETS.map(() => new Float32Array(this.n));
      this.k = 0; // steps taken
      this.aOffset = 0; // log-rate shift, e.g. a fuel-moisture slider
      this._key = null;
    }

    get t() { return this.k * this.params.dt_h; }

    reset(b0) {
      this.T.fill(Infinity);
      if (b0) for (let i = 0; i < this.n; i++) if (b0[i] >= 0.5) this.T[i] = 0;
      this.k = 0;
    }

    ignite(r0, c0, radiusCells = 1.5) {
      const R = Math.ceil(radiusCells), now = this.t;
      for (let dr = -R; dr <= R; dr++) for (let dc = -R; dc <= R; dc++) {
        const r = r0 + dr, c = c0 + dc;
        if (r < 0 || c < 0 || r >= this.h || c >= this.w || dr * dr + dc * dc > radiusCells * radiusCells) continue;
        const i = r * this.w + c;
        if (this.T[i] > now) this.T[i] = now;
      }
    }

    /** Travel times (h) across one cell for a wind vector; cached while unchanged. */
    setWind(u, v) {
      const key = `${u}|${v}|${this.aOffset}`;
      if (this._key === key) return;
      this._key = key;
      const { b_wind_speed: bws, b_wind_align: bwa, b_slope: bsl } = this.params;
      const speed = Math.hypot(u, v);
      for (let d = 0; d < 8; d++) {
        const { e, n, len } = this.units[d];
        const bgr = this.params.b_growth || 0;
        const c = bws * speed + bwa * (u * e + v * n) + this.aOffset
          + bgr * (this.growth[0] * e + this.growth[1] * n);
        const tr = this.travel[d], a = this.a, se = this.se, sn = this.sn;
        for (let i = 0; i < this.n; i++) {
          tr[i] = len / Math.exp(Math.min(a[i] + c + bsl * (se[i] * e + sn[i] * n), LOGIT_CAP));
        }
      }
    }

    /** One time step of dt_h with n_inner Jacobi passes (same as the Python model). */
    step(u, v) {
      this.setWind(u, v);
      const { h, w, travel } = this;
      const tEnd = (this.k + 1) * this.params.dt_h;
      for (let pass = 0; pass < this.params.n_inner; pass++) {
        const T = this.T, Tn = this.Tn;
        for (let r = 0; r < h; r++) {
          for (let c = 0; c < w; c++) {
            const i = r * w + c;
            if (T[i] !== Infinity) { Tn[i] = T[i]; continue; }
            let cand = Infinity;
            for (let d = 0; d < 8; d++) {
              const rr = r + OFFSETS[d][0], cc = c + OFFSETS[d][1];
              if (rr < 0 || cc < 0 || rr >= h || cc >= w) continue;
              const tj = T[rr * w + cc];
              if (tj === Infinity) continue;
              const x = tj + travel[d][i];
              if (x < cand) cand = x;
            }
            Tn[i] = cand <= tEnd ? cand : Infinity;
          }
        }
        this.T = Tn;
        this.Tn = T;
      }
      this.k++;
    }

    burnedKm2(at = this.t) {
      let k = 0;
      for (let i = 0; i < this.n; i++) if (this.T[i] <= at) k++;
      return (k * this.res * this.res) / 1e6;
    }
  }

  const api = { SpreadCA, OFFSETS, LOGIT_CAP, travelUnits };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.SpreadCAEngine = api;
})(typeof self !== "undefined" ? self : this);
