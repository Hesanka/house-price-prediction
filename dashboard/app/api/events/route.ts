// Authenticated event intake: the Streamlit app (and the replayer) POST prediction / feedback /
// request events here; they are validated and persisted to Neon Postgres.
import { timingSafeEqual } from 'node:crypto';
import { z } from 'zod';
import { db } from '@/lib/db';

export const runtime = 'nodejs';

const version = z.string().min(1).max(100);
const source = z.enum(['api', 'ui', 'replay']).default('api');
const event = z.discriminatedUnion('event', [
  z.object({
    event: z.literal('prediction'), request_id: z.string().uuid(), model_version: version,
    source, predicted_price: z.number().positive(), latency_ms: z.number().nonnegative(),
    location_known: z.boolean().default(true),
    features: z.record(z.string(), z.union([z.string(), z.number(), z.boolean()])),
  }),
  z.object({
    event: z.literal('feedback'), request_id: z.string().uuid(),
    actual_price: z.number().positive(),
  }),
  z.object({
    event: z.literal('request'), event_id: z.string().uuid(), model_version: version, source,
    path: z.enum(['/predict', '/feedback']), status: z.number().int().min(100).max(599),
    latency_ms: z.number().nonnegative(),
  }),
]);

function authorized(req: Request) {
  const token = process.env.TELEMETRY_TOKEN;
  if (!token) return false;
  const a = Buffer.from(req.headers.get('authorization') || '');
  const b = Buffer.from(`Bearer ${token}`);
  return a.length === b.length && timingSafeEqual(a, b);
}

export async function POST(req: Request) {
  if (!authorized(req)) return new Response('Unauthorized', { status: 401 });
  const raw = await req.text();
  if (Buffer.byteLength(raw) > 16000) return new Response('Too large', { status: 413 });
  let parsed;
  try { parsed = event.safeParse(JSON.parse(raw)); }
  catch { return new Response('Bad JSON', { status: 400 }); }
  if (!parsed.success) return new Response('Invalid event', { status: 422 });

  const sql = db();
  if (!sql) return new Response('Storage not configured', { status: 503 });
  const e = parsed.data;
  try {
    if (e.event === 'prediction') {
      await sql`INSERT INTO predictions
        (request_id, model_version, source, predicted_price, latency_ms, location_known, features)
        VALUES (${e.request_id}, ${e.model_version}, ${e.source}, ${e.predicted_price},
                ${e.latency_ms}, ${e.location_known}, ${JSON.stringify(e.features)}::jsonb)
        ON CONFLICT (request_id) DO NOTHING`;
    } else if (e.event === 'feedback') {
      // First label wins; identical retries succeed; unknown ids / conflicting labels -> 409.
      const rows = await sql`INSERT INTO feedback (request_id, actual_price)
        SELECT ${e.request_id}, ${e.actual_price} FROM predictions WHERE request_id = ${e.request_id}
        ON CONFLICT (request_id) DO UPDATE SET actual_price = feedback.actual_price
        WHERE feedback.actual_price = excluded.actual_price
        RETURNING request_id`;
      if (!rows.length) return new Response('Unknown or conflicting request_id', { status: 409 });
    } else {
      await sql`INSERT INTO requests (event_id, model_version, path, source, status, latency_ms)
        VALUES (${e.event_id}, ${e.model_version}, ${e.path}, ${e.source}, ${e.status},
                ${e.latency_ms})
        ON CONFLICT (event_id) DO NOTHING`;
    }
    return Response.json({ ok: true });
  } catch {
    return new Response('Storage unavailable', { status: 503 });
  }
}
