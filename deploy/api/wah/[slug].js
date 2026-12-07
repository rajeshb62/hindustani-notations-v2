// Wah!s on the public site: listeners' appreciation of the artist at a moment in a recording,
// shared with everyone who plays it (see the player's "Wah!" section). Stored in Upstash Redis
// (connected to the Vercel project; it provides KV_REST_API_URL and KV_REST_API_TOKEN).
//
//   GET    /api/wah/<slug>                   -> {wahs: [{id, t}]}       (sorted by t)
//   POST   /api/wah/<slug>  {"t": 123.45}    -> {id, t, token}         (201)
//   DELETE /api/wah/<slug>  {"token": "..."} -> {removed: true|false}
//
// The token goes only to the listener who made the Wah!; its hash is the Wah!'s public id, so
// only they can remove it and nothing else needs storing. Each recording's Wah!s are one sorted
// set, "wah:<slug>", scored by time in seconds. Rate limits are per listener (a hash of the IP
// address) and expire within a day. Only published recordings (_tracks.json, written by
// pipeline/publish.py) are accepted.

const crypto = require('crypto');
const TRACKS = new Set(require('../_tracks.json'));

const MAX_T = 6 * 3600;           // seconds; longer than any recording
const PER_MINUTE = 30;            // new Wah!s per listener per minute
const PER_DAY = 400;              // ... and per day
const REMOVALS_PER_MINUTE = 60;
const PER_RECORDING = 5000;       // a cap on each recording, against floods

const sha = s => crypto.createHash('sha256').update(s).digest('hex');
const idOf = token => sha('wah-id:' + token).slice(0, 16);

async function redis(commands) {
  const url = process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL;
  const token = process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN;
  if (!url || !token) throw Object.assign(new Error('store not configured'), { status: 503 });
  const r = await fetch(url.replace(/\/$/, '') + '/pipeline', {
    method: 'POST',
    headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(commands),
  });
  if (!r.ok) throw Object.assign(new Error(`store error ${r.status}`), { status: 502 });
  const out = await r.json();
  for (const x of out) if (x && x.error) throw Object.assign(new Error('store error'), { status: 502 });
  return out.map(x => x.result);
}

async function readBody(req) {
  if (req.body !== undefined && req.body !== null && req.body !== '') {
    if (typeof req.body === 'string') return JSON.parse(req.body);
    if (Buffer.isBuffer(req.body)) return JSON.parse(req.body.toString('utf8'));
    return req.body;
  }
  let raw = '';
  for await (const chunk of req) { raw += chunk; if (raw.length > 2048) throw new Error('too large'); }
  return raw ? JSON.parse(raw) : {};
}

function listener(req) {
  const h = req.headers || {};
  const ip = (h['x-real-ip'] || String(h['x-forwarded-for'] || '').split(',')[0] || '').trim() || 'unknown';
  return sha('wah-listener:' + ip).slice(0, 20);
}

function send(res, status, body, cache) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', cache || 'no-store');
  res.end(JSON.stringify(body));
}

async function handler(req, res) {
  const slug = String((req.query && req.query.slug) || (req.url || '').split('?')[0].split('/').pop() || '');
  if (!TRACKS.has(slug)) return send(res, 404, { error: 'unknown recording' });
  const key = `wah:${slug}`;
  try {
    if (req.method === 'GET' || req.method === 'HEAD') {
      const [flat] = await redis([['ZRANGE', key, '0', '-1', 'WITHSCORES']]);
      const wahs = [];
      for (let i = 0; i + 1 < flat.length; i += 2) wahs.push({ id: flat[i], t: +(+flat[i + 1]).toFixed(2) });
      // A few seconds at the edge spares the store; a listener's own Wah!s are kept in their browser.
      return send(res, 200, { wahs }, 'public, max-age=0, s-maxage=5, stale-while-revalidate=30');
    }

    let body;
    try { body = await readBody(req); } catch (e) { return send(res, 400, { error: 'bad request' }); }
    if (!body || typeof body !== 'object') return send(res, 400, { error: 'bad request' });
    const who = listener(req);
    const minute = Math.floor(Date.now() / 60000), day = Math.floor(Date.now() / 86400000);

    if (req.method === 'POST') {
      const t = body.t;
      if (typeof t !== 'number' || !Number.isFinite(t) || t < 0 || t > MAX_T) return send(res, 400, { error: 'bad time' });
      const m = `wahrl:m:${who}:${minute}`, d = `wahrl:d:${who}:${day}`;
      const [nm, , nd, , count] = await redis([
        ['INCR', m], ['EXPIRE', m, '90'], ['INCR', d], ['EXPIRE', d, '90000'], ['ZCARD', key],
      ]);
      if (nm > PER_MINUTE || nd > PER_DAY) return send(res, 429, { error: 'too many Wah!s; try again in a minute' });
      if (count >= PER_RECORDING) return send(res, 507, { error: 'this recording is full of Wah!s' });
      const token = crypto.randomBytes(18).toString('base64url');
      const id = idOf(token), tt = +t.toFixed(2);
      await redis([['ZADD', key, String(tt), id]]);
      return send(res, 201, { id, t: tt, token });
    }

    if (req.method === 'DELETE') {
      const token = body.token;
      if (typeof token !== 'string' || token.length < 16 || token.length > 64) return send(res, 400, { error: 'bad token' });
      const r = `wahrl:r:${who}:${minute}`;
      const [nr] = await redis([['INCR', r], ['EXPIRE', r, '90']]);
      if (nr > REMOVALS_PER_MINUTE) return send(res, 429, { error: 'too many requests' });
      const [n] = await redis([['ZREM', key, idOf(token)]]);
      return send(res, 200, { removed: n > 0 });
    }

    res.setHeader('Allow', 'GET, POST, DELETE');
    return send(res, 405, { error: 'method not allowed' });
  } catch (e) {
    return send(res, e.status || 500, { error: e.status ? e.message : 'server error' });
  }
}

module.exports = handler;
