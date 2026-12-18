// ProgramCache — compiles/links GLSL ES 3.00 programs and caches them by a
// feature key. Uniform/attribute locations are looked up lazily and cached
// per program (null results are cached too, so unused-uniform probes are free
// after the first query). No reflection introspection is performed, which
// keeps the renderer compatible with minimal mock GL contexts in tests.

class ProgramRecord {
  constructor(gl, program, key) {
    this.gl = gl;
    this.program = program;
    this.key = key;
    this._uniforms = new Map();
    this._attribs = new Map();
  }

  /** @returns {object|null} WebGLUniformLocation (or a truthy stub in mocks). */
  uniform(name) {
    if (!this._uniforms.has(name)) {
      this._uniforms.set(name, this.gl.getUniformLocation(this.program, name));
    }
    return this._uniforms.get(name);
  }

  /** @returns {number} attribute location, or -1 when absent. */
  attrib(name) {
    if (!this._attribs.has(name)) {
      let loc = -1;
      try {
        loc = this.gl.getAttribLocation(this.program, name);
      } catch (err) {
        loc = -1;
      }
      this._attribs.set(name, typeof loc === 'number' ? loc : -1);
    }
    return this._attribs.get(name);
  }

  dispose() {
    this.gl.deleteProgram(this.program);
    this._uniforms.clear();
    this._attribs.clear();
  }
}

export class ProgramCache {
  constructor(gl) {
    this.gl = gl;
    this._programs = new Map();
  }

  get size() {
    return this._programs.size;
  }

  acquire(key, vertexSource, fragmentSource) {
    const existing = this._programs.get(key);
    if (existing) return existing;

    const gl = this.gl;
    const vs = this._compile(gl.VERTEX_SHADER, vertexSource, key);
    let fs = null;
    try {
      fs = this._compile(gl.FRAGMENT_SHADER, fragmentSource, key);
    } catch (err) {
      gl.deleteShader(vs);
      throw err;
    }

    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);

    const linked = gl.getProgramParameter(program, gl.LINK_STATUS);
    if (!linked) {
      const log = safeCall(() => gl.getProgramInfoLog(program));
      gl.deleteProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      throw new Error('WebGLRenderer: program link failed (' + key + ')\n' + log);
    }

    // Shaders can be released once linked.
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    const record = new ProgramRecord(gl, program, key);
    this._programs.set(key, record);
    return record;
  }

  _compile(type, source, key) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    const ok = gl.getShaderParameter(shader, gl.COMPILE_STATUS);
    if (!ok) {
      const log = safeCall(() => gl.getShaderInfoLog(shader));
      gl.deleteShader(shader);
      throw new Error('WebGLRenderer: shader compile failed (' + key + ')\n' + log);
    }
    return shader;
  }

  dispose() {
    for (const record of this._programs.values()) {
      record.dispose();
    }
    this._programs.clear();
  }
}

function safeCall(fn) {
  try {
    return fn();
  } catch (err) {
    return '';
  }
}