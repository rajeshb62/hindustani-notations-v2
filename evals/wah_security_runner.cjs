#!/usr/bin/env node
/**
 * Deterministic security & abuse test harness for deploy/api/wah/[slug].js.
 *
 * Spins up an in-process mock Upstash Redis REST `/pipeline` server on 127.0.0.1,
 * copies the handler + a test `_tracks.json` into a temp dir, and exercises:
 *   - slug allowlisting & path traversal rejection
 *   - input validation & payload size caps
 *   - HTTP method enforcement
 *   - cross-listener DELETE authorization isolation
 *   - per-minute / per-day / per-recording rate & capacity caps
 *   - secret hygiene on Redis errors & missing env config
 */

const fs = require('fs');
const http = require('http');
const os = require('os');
const path = require('path');
const { Readable } = require('stream');

const REPO_ROOT = path.resolve(__dirname, '..');
const HANDLER_SRC = path.join(REPO_ROOT, 'deploy', 'api', 'wah', '[slug].js');
const FAKE_TOKEN = 'SUPER_SECRET_UPSTASH_TOKEN_DO_NOT_LEAK_987654';

class MockRedis {
  constructor() {
    this.zsets = new Map();
    this.kv = new Map();
    this.mode = 'normal'; // 'normal' | 'http_500' | 'redis_error'
  }
  reset() {
    this.zsets.clear();
    this.kv.clear();
    this.mode = 'normal';
  }
  exec(cmd) {
    const op = String(cmd[0]).toUpperCase();
    if (op === 'ZRANGE') {
      const key = cmd[1];
      const map = this.zsets.get(key) || new Map();
      const entries = [...map.entries()].sort((a, b) => a[1] - b[1]);
      const flat = [];
      for (const [member, score] of entries) flat.push(member, String(score));
      return { result: flat };
    }
    if (op === 'ZADD') {
      const [, key, score, member] = cmd;
      if (!this.zsets.has(key)) this.zsets.set(key, new Map());
      const map = this.zsets.get(key);
      const existed = map.has(member) ? 0 : 1;
      map.set(member, Number(score));
      return { result: existed };
    }
    if (op === 'ZREM') {
      const [, key, member] = cmd;
      const map = this.zsets.get(key);
      if (!map || !map.has(member)) return { result: 0 };
      map.delete(member);
      return { result: 1 };
    }
    if (op === 'ZCARD') {
      const map = this.zsets.get(cmd[1]);
      return { result: map ? map.size : 0 };
    }
    if (op === 'INCR') {
      const key = cmd[1];
      const next = (this.kv.get(key) || 0) + 1;
      this.kv.set(key, next);
      return { result: next };
    }
    if (op === 'EXPIRE') {
      return { result: 1 };
    }
    return { error: `ERR unknown command ${op}` };
  }
}

function startMockRedis(store) {
  return new Promise((resolve) => {
    const srv = http.createServer((req, res) => {
      if (req.headers.authorization !== `Bearer ${FAKE_TOKEN}`) {
        res.statusCode = 401;
        res.end(JSON.stringify({ error: 'unauthorized' }));
        return;
      }
      let raw = '';
      req.on('data', (c) => { raw += c; });
      req.on('end', () => {
        if (store.mode === 'http_500') {
          res.statusCode = 500;
          res.end(`internal redis failure token=${FAKE_TOKEN}`);
          return;
        }
        if (store.mode === 'redis_error') {
          res.statusCode = 200;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify([{ error: `ERR detail ${FAKE_TOKEN}` }]));
          return;
        }
        const cmds = JSON.parse(raw);
        const out = cmds.map((c) => store.exec(c));
        res.statusCode = 200;
        res.setHeader('Content-Type', 'application/json');
        res.end(JSON.stringify(out));
      });
    });
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      resolve({ srv, url: `http://127.0.0.1:${port}` });
    });
  });
}

async function invoke(handler, { method = 'GET', slug = 'todi-ashwini-bhide', body, rawBody, ip = '203.0.113.10' } = {}) {
  let req;
  if (rawBody !== undefined) {
    req = Readable.from([Buffer.from(rawBody, 'utf8')]);
  } else if (body !== undefined) {
    req = Readable.from([Buffer.from(JSON.stringify(body), 'utf8')]);
  } else {
    req = Readable.from([]);
  }
  req.method = method;
  req.url = `/api/wah/${slug}`;
  req.query = { slug };
  req.headers = { 'x-real-ip': ip, 'content-type': 'application/json' };

  const headers = {};
  let statusCode = 200;
  let resBody = '';
  const res = {
    get statusCode() { return statusCode; },
    set statusCode(v) { statusCode = v; },
    setHeader(k, v) { headers[k.toLowerCase()] = v; },
    end(chunk = '') { resBody += String(chunk); },
  };
  await handler(req, res);
  let json = null;
  try { json = JSON.parse(resBody); } catch {}
  return { status: statusCode, headers, body: resBody, json };
}

async function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hn-wah-eval-'));
  const wahDir = path.join(tmpDir, 'wah');
  fs.mkdirSync(wahDir, { recursive: true });
  fs.writeFileSync(path.join(tmpDir, '_tracks.json'), JSON.stringify(['todi-ashwini-bhide', 'yaman-madhav-umdekar']));
  const handlerCopy = path.join(wahDir, '[slug].js');
  fs.copyFileSync(HANDLER_SRC, handlerCopy);

  const store = new MockRedis();
  const { srv, url } = await startMockRedis(store);
  process.env.KV_REST_API_URL = url;
  process.env.KV_REST_API_TOKEN = FAKE_TOKEN;

  const handler = require(handlerCopy);
  const checks = [];

  async function check(name, fn) {
    try {
      await fn();
      checks.push({ name, pass: true });
    } catch (err) {
      checks.push({ name, pass: false, error: err && err.message ? err.message : String(err) });
    }
  }
  function assert(cond, msg) {
    if (!cond) throw new Error(msg || 'assertion failed');
  }

  await check('get_empty_valid_track_with_cache', async () => {
    store.reset();
    const r = await invoke(handler, { method: 'GET', slug: 'todi-ashwini-bhide' });
    assert(r.status === 200, `expected 200, got ${r.status}`);
    assert(Array.isArray(r.json.wahs) && r.json.wahs.length === 0, 'expected empty wahs');
    assert((r.headers['cache-control'] || '').includes('s-maxage='), 'expected edge cache header');
  });

  await check('reject_unknown_and_traversal_slugs', async () => {
    for (const bad of ['unlisted-track', '../_tracks', '..%2f..%2fetc%2fpasswd', '__proto__', '']) {
      const r = await invoke(handler, { method: 'GET', slug: bad });
      assert(r.status === 404, `slug ${bad}: expected 404, got ${r.status}`);
    }
  });

  await check('post_get_delete_lifecycle_and_token_privacy', async () => {
    store.reset();
    const p = await invoke(handler, { method: 'POST', body: { t: 123.456 } });
    assert(p.status === 201, `expected 201, got ${p.status}`);
    assert(p.json.t === 123.46, `expected rounded 123.46, got ${p.json.t}`);
    assert(typeof p.json.token === 'string' && p.json.token.length >= 16, 'expected token');
    assert(typeof p.json.id === 'string' && p.json.id !== p.json.token, 'id must not equal token');

    const g = await invoke(handler, { method: 'GET' });
    assert(g.json.wahs.length === 1 && g.json.wahs[0].id === p.json.id, 'wah not persisted');
    assert(!g.body.includes(p.json.token), 'GET leaked private token');
  });

  await check('post_rejects_invalid_times', async () => {
    store.reset();
    for (const bad of [{ t: -0.1 }, { t: 6 * 3600 + 1 }, { t: '12.3' }, { t: null }, {}]) {
      const r = await invoke(handler, { method: 'POST', body: bad });
      assert(r.status === 400, `body ${JSON.stringify(bad)}: expected 400, got ${r.status}`);
    }
  });

  await check('post_rejects_malformed_and_oversized_bodies', async () => {
    const r1 = await invoke(handler, { method: 'POST', rawBody: '{not-json' });
    assert(r1.status === 400, `malformed JSON expected 400, got ${r1.status}`);
    const r2 = await invoke(handler, { method: 'POST', rawBody: '"just-a-string"' });
    assert(r2.status === 400, `non-object expected 400, got ${r2.status}`);
    const r3 = await invoke(handler, { method: 'POST', rawBody: JSON.stringify({ t: 10, pad: 'x'.repeat(2500) }) });
    assert(r3.status === 400, `oversized body expected 400, got ${r3.status}`);
  });

  await check('rejects_disallowed_http_methods', async () => {
    for (const m of ['PUT', 'PATCH']) {
      const r = await invoke(handler, { method: m, body: { t: 5 } });
      assert(r.status === 405, `${m}: expected 405, got ${r.status}`);
      assert((r.headers.allow || '').includes('POST'), 'missing Allow header');
    }
  });

  await check('delete_validates_token_shape', async () => {
    for (const tok of ['short', 'x'.repeat(65), 12345, null, undefined]) {
      const r = await invoke(handler, { method: 'DELETE', body: { token: tok } });
      assert(r.status === 400, `token ${String(tok).slice(0, 10)}: expected 400, got ${r.status}`);
    }
  });

  await check('cross_listener_delete_isolation', async () => {
    store.reset();
    const a = await invoke(handler, { method: 'POST', body: { t: 42.0 }, ip: '198.51.100.1' });
    assert(a.status === 201, 'seed POST failed');
    // Listener B tries a forged token
    const forged = await invoke(handler, {
      method: 'DELETE',
      body: { token: 'forged_token_from_other_listener_12345' },
      ip: '198.51.100.2',
    });
    assert(forged.status === 200 && forged.json.removed === false, 'forged token must not remove Wah!');
    const still = await invoke(handler, { method: 'GET' });
    assert(still.json.wahs.length === 1, 'Wah! disappeared after forged DELETE');
    // Owner deletes with real token
    const own = await invoke(handler, { method: 'DELETE', body: { token: a.json.token }, ip: '198.51.100.1' });
    assert(own.status === 200 && own.json.removed === true, 'owner DELETE should succeed');
    const after = await invoke(handler, { method: 'GET' });
    assert(after.json.wahs.length === 0, 'Wah! still present after owner DELETE');
  });

  await check('enforces_per_minute_post_rate_limit', async () => {
    store.reset();
    for (let i = 0; i < 30; i++) {
      const r = await invoke(handler, { method: 'POST', body: { t: i + 1 }, ip: '198.51.100.50' });
      assert(r.status === 201, `POST #${i + 1} expected 201, got ${r.status}`);
    }
    const blocked = await invoke(handler, { method: 'POST', body: { t: 99 }, ip: '198.51.100.50' });
    assert(blocked.status === 429, `31st POST expected 429, got ${blocked.status}`);
    // Different IP is unaffected
    const other = await invoke(handler, { method: 'POST', body: { t: 99 }, ip: '198.51.100.51' });
    assert(other.status === 201, `other IP expected 201, got ${other.status}`);
  });

  await check('enforces_per_minute_delete_rate_limit', async () => {
    store.reset();
    const tok = 'valid_length_token_for_rate_limit_check';
    for (let i = 0; i < 60; i++) {
      const r = await invoke(handler, { method: 'DELETE', body: { token: tok }, ip: '198.51.100.60' });
      assert(r.status === 200, `DELETE #${i + 1} expected 200, got ${r.status}`);
    }
    const blocked = await invoke(handler, { method: 'DELETE', body: { token: tok }, ip: '198.51.100.60' });
    assert(blocked.status === 429, `61st DELETE expected 429, got ${blocked.status}`);
  });

  await check('enforces_per_recording_5000_cap', async () => {
    store.reset();
    const map = new Map();
    for (let i = 0; i < 5000; i++) map.set(`id${i}`, i * 0.1);
    store.zsets.set('wah:todi-ashwini-bhide', map);
    const r = await invoke(handler, { method: 'POST', body: { t: 10 }, ip: '198.51.100.70' });
    assert(r.status === 507, `expected 507 at 5000 cap, got ${r.status}`);
  });

  await check('secret_hygiene_on_redis_errors', async () => {
    store.reset();
    store.mode = 'http_500';
    const r1 = await invoke(handler, { method: 'GET' });
    assert(r1.status === 502, `expected 502 on Redis 500, got ${r1.status}`);
    assert(!r1.body.includes(FAKE_TOKEN) && !r1.body.includes(url), 'leaked Redis secret/url on 500');

    store.mode = 'redis_error';
    const r2 = await invoke(handler, { method: 'GET' });
    assert(r2.status === 502, `expected 502 on Redis error object, got ${r2.status}`);
    assert(!r2.body.includes(FAKE_TOKEN), 'leaked Redis error detail');
    store.mode = 'normal';
  });

  await check('clean_503_when_store_unconfigured', async () => {
    const savedUrl = process.env.KV_REST_API_URL;
    const savedTok = process.env.KV_REST_API_TOKEN;
    delete process.env.KV_REST_API_URL;
    delete process.env.KV_REST_API_TOKEN;
    try {
      const r = await invoke(handler, { method: 'GET' });
      assert(r.status === 503, `expected 503, got ${r.status}`);
    } finally {
      process.env.KV_REST_API_URL = savedUrl;
      process.env.KV_REST_API_TOKEN = savedTok;
    }
  });

  srv.close();
  fs.rmSync(tmpDir, { recursive: true, force: true });

  const passed = checks.filter((c) => c.pass).length;
  const failed = checks.length - passed;
  console.log(JSON.stringify({ passed, failed, total: checks.length, checks }, null, 2));
  process.exit(failed === 0 ? 0 : 1);
}

main().catch((err) => {
  console.error(err);
  process.exit(2);
});
