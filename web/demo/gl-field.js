/* FieldLayer: a MapLibre custom WebGL2 layer that draws one scene's raster fields smoothly.
   Fields (60 m grids) are uploaded as single-channel textures and sampled with a bicubic
   B-spline, so forecast probabilities, observed/current fire and simulated arrival times
   render as smooth, anti-aliased surfaces and contours at any zoom instead of blocky cells.
   Modes: 0 forecast (probability + decision contour), 1 errors (TP/FP/FN computed per pixel),
   2 live simulation (arrival-time field coloured by time since ignition). */
(function (root) {
  "use strict";

  const VS = `#version 300 es
  uniform mat4 u_matrix;
  in vec2 a_pos; in vec2 a_uv;
  out vec2 v_uv;
  void main() { v_uv = a_uv; gl_Position = u_matrix * vec4(a_pos, 0.0, 1.0); }`;

  const FS = `#version 300 es
  precision highp float;
  uniform sampler2D u_field, u_obs, u_cur;
  uniform vec2 u_size;
  uniform int u_mode;
  uniform float u_thr, u_now, u_opacity, u_time, u_showObs, u_showCur, u_iso;
  in vec2 v_uv;
  out vec4 o;

  vec4 cubic(float v) {
    vec4 n = vec4(1.0, 2.0, 3.0, 4.0) - v;
    vec4 s = n * n * n;
    float x = s.x, y = s.y - 4.0 * s.x, z = s.z - 4.0 * s.y + 6.0 * s.x;
    return vec4(x, y, z, 6.0 - x - y - z) * (1.0 / 6.0);
  }
  // bicubic B-spline from 4 bilinear taps (smooth, no overshoot)
  float bicubic(sampler2D t, vec2 uv) {
    vec2 tc = uv * u_size - 0.5;
    vec2 f = fract(tc); tc -= f;
    vec4 xc = cubic(f.x), yc = cubic(f.y);
    vec4 c = tc.xxyy + vec2(-0.5, 1.5).xyxy;
    vec4 s = vec4(xc.xz + xc.yw, yc.xz + yc.yw);
    vec4 off = (c + vec4(xc.yw, yc.yw) / s) / u_size.xxyy;
    float s0 = texture(t, off.xz).r, s1 = texture(t, off.yz).r;
    float s2 = texture(t, off.xw).r, s3 = texture(t, off.yw).r;
    float sx = s.x / (s.x + s.y), sy = s.z / (s.z + s.w);
    return mix(mix(s3, s2, sx), mix(s1, s0, sx), sy);
  }
  vec3 inferno(float t) {
    const vec3 c0 = vec3(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
    const vec3 c1 = vec3(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
    const vec3 c2 = vec3(11.60249308247187, -3.972853965665698, -15.9423941062914);
    const vec3 c3 = vec3(-41.70399613139459, 17.43639888205313, 44.35414519872813);
    const vec3 c4 = vec3(77.162935699427, -33.40235894210092, -81.80730925738993);
    const vec3 c5 = vec3(-71.31942824499214, 32.62606426397723, 73.20951985803202);
    const vec3 c6 = vec3(25.13112622477341, -12.24266895238567, -23.07032500287172);
    return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), 0.0, 1.0);
  }
  float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float line(float v, float level, float width) {
    float w = max(fwidth(v), 1e-5) * width;
    return 1.0 - smoothstep(0.0, w, abs(v - level));
  }
  vec4 over(vec4 top, vec4 bottom) { return top + bottom * (1.0 - top.a); } // premultiplied

  void main() {
    vec4 c = vec4(0.0);
    if (u_mode == 0) {
      float p = clamp(bicubic(u_field, v_uv), 0.0, 1.0);
      float a = smoothstep(0.02, 0.22, p) * (0.22 + 0.36 * p);
      c = vec4(inferno(0.25 + 0.6 * p) * a, a);
      c = over(vec4(vec3(1.0), 1.0) * 0.95 * line(p, u_thr, 1.6), c);
    } else if (u_mode == 1) {
      float p = bicubic(u_field, v_uv), ob = bicubic(u_obs, v_uv);
      float wp = max(fwidth(p), 1e-4), wo = max(fwidth(ob), 1e-4);
      float h = smoothstep(u_thr - wp, u_thr + wp, p), y = smoothstep(0.5 - wo, 0.5 + wo, ob);
      float tp = h * y, fp = h * (1.0 - y), fn = (1.0 - h) * y;
      vec3 col = tp * vec3(1.0, 0.72, 0.01) + fp * vec3(0.30, 0.79, 0.94) + fn * vec3(0.97, 0.15, 0.52);
      float a = (tp + fp + fn) * 0.82;
      c = vec4(col * 0.82, a);
    } else if (u_mode == 2) {
      float T = bicubic(u_field, v_uv);
      float age = u_now - T;
      float wa = max(fwidth(T), 1e-4);
      float burned = smoothstep(-wa, wa, age);
      vec3 hot = vec3(1.0, 0.96, 0.78), flame = vec3(1.0, 0.52, 0.08);
      vec3 ember = vec3(0.78, 0.10, 0.04), charc = vec3(0.10, 0.07, 0.06);
      vec3 col = age < 0.6 ? mix(hot, flame, age / 0.6)
               : age < 4.0 ? mix(flame, ember, (age - 0.6) / 3.4)
               : mix(ember, charc, clamp((age - 4.0) / 14.0, 0.0, 1.0));
      float n = hash(floor(v_uv * u_size * 3.0) + floor(u_time * 7.0));
      col *= 0.82 + 0.36 * n * (1.0 - clamp((age - 2.0) / 14.0, 0.0, 1.0));
      float a = burned * mix(0.95, 0.62, clamp(age / 16.0, 0.0, 1.0));
      c = vec4(col * a, a);
      float glow = (1.0 - burned) * exp(-max(-age, 0.0) / 0.22) * (0.55 + 0.25 * sin(u_time * 9.0 + T * 3.0));
      c = over(vec4(vec3(1.0, 0.45, 0.06) * glow, glow * 0.75), c);
      if (u_iso > 0.5) {
        float iso = line(T / 6.0, floor(T / 6.0 + 0.5), 1.1) * burned * step(1.0, T);
        c = over(vec4(vec3(1.0) * 0.55 * iso, 0.55 * iso), c);
      }
    }
    if (u_showObs > 0.5 && u_mode != 1) {
      float ob = bicubic(u_obs, v_uv);
      float l = line(ob, 0.5, 1.8);
      c = over(vec4(vec3(0.31, 0.91, 1.0) * l, l), c);
    }
    if (u_showCur > 0.5) {
      float cu = bicubic(u_cur, v_uv);
      float pulse = 0.75 + 0.25 * sin(u_time * 3.2);
      float edge = line(cu, 0.5, 2.2) * pulse;
      float fill = smoothstep(0.35, 0.65, cu) * 0.22;
      c = over(vec4(vec3(1.0, 0.92, 0.55) * edge, edge), over(vec4(vec3(1.0, 0.75, 0.2) * fill, fill), c));
    }
    o = c * u_opacity;
  }`;

  class FieldLayer {
    constructor(id = "field") {
      this.id = id;
      this.type = "custom";
      this.renderingMode = "2d";
      this.u = { mode: 0, thr: 0.5, now: 0, opacity: 1, showObs: 1, showCur: 1, iso: 1 };
      this.size = [1, 1];
      this.ready = false;
      this.visible = false;
      this.animate = false;
    }

    onAdd(map, gl) {
      this.map = map;
      this.gl = gl;
      if (!(typeof WebGL2RenderingContext !== "undefined" && gl instanceof WebGL2RenderingContext)) {
        console.error("FieldLayer needs WebGL2");
        return;
      }
      const sh = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
      gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      this.prog = prog;
      this.loc = {};
      for (const n of ["u_matrix", "u_field", "u_obs", "u_cur", "u_size", "u_mode", "u_thr", "u_now",
        "u_opacity", "u_time", "u_showObs", "u_showCur", "u_iso"]) this.loc[n] = gl.getUniformLocation(prog, n);
      this.vao = gl.createVertexArray();
      this.buf = gl.createBuffer();
      gl.bindVertexArray(this.vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
      const aPos = gl.getAttribLocation(prog, "a_pos"), aUv = gl.getAttribLocation(prog, "a_uv");
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
      gl.enableVertexAttribArray(aUv);
      gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 16, 8);
      gl.bindVertexArray(null);
      this.tex = { field: this._newTex(), obs: this._newTex(), cur: this._newTex() };
      this.ready = true;
    }

    _newTex() {
      const gl = this.gl, t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([0]));
      return t;
    }

    /** corners: [TL, TR, BR, BL] as [lon, lat] */
    setQuad(corners) {
      const m = corners.map((c) => maplibregl.MercatorCoordinate.fromLngLat(c));
      const uv = [[0, 0], [1, 0], [1, 1], [0, 1]];
      const v = [];
      for (const k of [0, 1, 2, 0, 2, 3]) v.push(m[k].x, m[k].y, uv[k][0], uv[k][1]);
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    }

    _withUnpack(fn) {
      const gl = this.gl;
      const prev = [gl.getParameter(gl.UNPACK_FLIP_Y_WEBGL), gl.getParameter(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL),
        gl.getParameter(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL), gl.getParameter(gl.UNPACK_ALIGNMENT)];
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      fn();
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, prev[0]);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, prev[1]);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, prev[2]);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, prev[3]);
    }

    /** 8-bit grayscale image (field in [0, 1]) */
    setImage(name, img) {
      const gl = this.gl;
      this._withUnpack(() => {
        gl.bindTexture(gl.TEXTURE_2D, this.tex[name]);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, gl.RED, gl.UNSIGNED_BYTE, img);
      });
      if (name === "field" || name === "obs" || name === "cur") this.size = [img.naturalWidth || img.width, img.naturalHeight || img.height];
      this.map.triggerRepaint();
    }

    clear(name) {
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.tex[name]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([0]));
    }

    /** Float32 field (w x h), e.g. arrival times in hours (half-float texture, filterable) */
    setFloat(name, w, h, data) {
      const gl = this.gl;
      this._withUnpack(() => {
        gl.bindTexture(gl.TEXTURE_2D, this.tex[name]);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R16F, w, h, 0, gl.RED, gl.FLOAT, data);
      });
      this.size = [w, h];
      this.map.triggerRepaint();
    }

    render(gl, matrix) {
      if (!this.ready || !this.visible) return;
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);
      gl.uniformMatrix4fv(this.loc.u_matrix, false, matrix);
      const u = this.u;
      gl.uniform2f(this.loc.u_size, this.size[0], this.size[1]);
      gl.uniform1i(this.loc.u_mode, u.mode);
      gl.uniform1f(this.loc.u_thr, u.thr);
      gl.uniform1f(this.loc.u_now, u.now);
      gl.uniform1f(this.loc.u_opacity, u.opacity);
      gl.uniform1f(this.loc.u_time, performance.now() / 1000);
      gl.uniform1f(this.loc.u_showObs, u.showObs);
      gl.uniform1f(this.loc.u_showCur, u.showCur);
      gl.uniform1f(this.loc.u_iso, u.iso);
      [["field", 0], ["obs", 1], ["cur", 2]].forEach(([n, unit]) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, this.tex[n]);
        gl.uniform1i(this.loc[`u_${n}`], unit);
      });
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.bindVertexArray(null);
      gl.activeTexture(gl.TEXTURE0);
      if (this.animate) this.map.triggerRepaint();
    }
  }

  root.FieldLayer = FieldLayer;
})(typeof self !== "undefined" ? self : this);
