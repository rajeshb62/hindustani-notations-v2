// Fast-start opening audio slice for the public listener site.
//
//   GET  /api/head/<slug>  -> first ~16.4s (262,272 bytes, exact 384-byte CBR MP3 frames)
//   HEAD /api/head/<slug>  -> headers only
//
// Fetches the opening byte range from the recording's direct Internet Archive storage node
// (falling back to secondary mirror / archive.org/download/) and caches it immutably at the
// Vercel Edge CDN (s-maxage=31536000) so subsequent listeners get playable audio over the
// already-open HTTP/2 connection in tens of milliseconds while the rest of the recording
// streams seamlessly from Internet Archive.

const AUDIO = require('../_audio.json');

const FETCH_TIMEOUT_MS = 10000;

function sendError(res, status, message) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.end(JSON.stringify({ error: message }));
}

async function fetchRange(url, headBytes) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), FETCH_TIMEOUT_MS);
  try {
    const r = await fetch(url, {
      headers: {
        Range: `bytes=0-${headBytes - 1}`,
        'User-Agent': 'hindustani-notations-head/1',
      },
      redirect: 'follow',
      signal: ac.signal,
    });
    if (r.status !== 206 && r.status !== 200) return null;
    const ab = await r.arrayBuffer();
    if (!ab || ab.byteLength === 0) return null;
    return Buffer.from(ab.byteLength > headBytes ? ab.slice(0, headBytes) : ab);
  } catch (e) {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

async function handler(req, res) {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.setHeader('Allow', 'GET, HEAD');
    return sendError(res, 405, 'method not allowed');
  }
  const slug = String((req.query && req.query.slug) || (req.url || '').split('?')[0].split('/').pop() || '');
  const entry = Object.prototype.hasOwnProperty.call(AUDIO, slug) ? AUDIO[slug] : null;
  if (!entry || !Array.isArray(entry.urls) || !entry.urls.length) {
    return sendError(res, 404, 'unknown recording');
  }

  const headBytes = Math.max(1, Math.min(Number(entry.headBytes) || 262272, Number(entry.bytes) || 262272));
  const frameBytes = Number(entry.frameBytes) || 0;

  let buf = null;
  for (const url of entry.urls) {
    buf = await fetchRange(url, headBytes);
    if (buf && buf.length > 0) break;
  }
  if (!buf || !buf.length) {
    return sendError(res, 502, 'upstream audio unavailable');
  }

  if (frameBytes > 0 && buf.length >= frameBytes) {
    const aligned = Math.floor(buf.length / frameBytes) * frameBytes;
    if (aligned > 0 && aligned < buf.length) buf = buf.subarray(0, aligned);
  }

  res.statusCode = 200;
  res.setHeader('Content-Type', 'audio/mpeg');
  res.setHeader('Content-Length', String(buf.length));
  res.setHeader('Cache-Control', 'public, max-age=31536000, s-maxage=31536000, immutable');
  res.setHeader('CDN-Cache-Control', 'public, s-maxage=31536000, immutable');
  res.setHeader('Vercel-CDN-Cache-Control', 'public, s-maxage=31536000, immutable');
  res.setHeader('X-Audio-Total-Bytes', String(entry.bytes || 0));
  res.setHeader('X-Audio-Head-Bytes', String(buf.length));
  return res.end(req.method === 'HEAD' ? undefined : buf);
}

module.exports = handler;
