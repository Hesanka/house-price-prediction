import { Badge, type Tone } from '@/components/Badge';
import { Columns, HBars } from '@/components/Charts';
import { db } from '@/lib/db';

export const dynamic = 'force-dynamic';

type Json = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any

const pct = (x: unknown, d = 1) => (x == null || Number.isNaN(Number(x)) ? 'N/A' : `${(100 * Number(x)).toFixed(d)}%`);
const num = (x: unknown, d = 3) => (x == null || Number.isNaN(Number(x)) ? 'N/A' : Number(x).toFixed(d));
const mn = (x: unknown) => (x == null ? 'N/A' : `Rs. ${(Number(x) / 1e6).toFixed(2)} Mn`);
const when = (x: unknown) => (x ? new Date(String(x)).toISOString().replace('T', ' ').slice(0, 16) + ' UTC' : 'never');

// Production = the release on `main` of the Hugging Face model repo (the Streamlit app serves it
// and re-checks every 5 minutes). Liveness of the app itself is shown by its latest events.
async function health() {
  const repo = process.env.HF_MODEL_REPO;
  if (!repo) return { tone: 'neutral' as Tone, label: 'HF_MODEL_REPO not configured', version: '', body: {} as Json };
  try {
    const base = `https://huggingface.co/${repo}/resolve/main`;
    const opts = { cache: 'no-store' as const, signal: AbortSignal.timeout(10000) };
    const r = await fetch(`${base}/release.json`, opts);
    if (!r.ok) return { tone: 'critical' as Tone, label: `Model repo HTTP ${r.status}`, version: '', body: {} };
    const release = (await r.json()) as Json;
    const lookup = await fetch(`${base}/location_lookup.json`, opts).then((x) => (x.ok ? x.json() : {})).catch(() => ({}));
    return { tone: 'good' as Tone, label: 'Released', version: String(release.version || ''),
      body: { ...release, lvi_period: (lookup as Json).lvi_latest_period } as Json };
  } catch {
    return { tone: 'warning' as Tone, label: 'Model repo unreachable', version: '', body: {} };
  }
}
async function load(version: string) {
  const sql = db();
  if (!sql) return null;
  const [release] = (await sql`SELECT created_at, model_version, payload FROM snapshots
    WHERE kind = 'release' AND (${version} = '' OR model_version = ${version})
    ORDER BY created_at DESC LIMIT 1`) as Json[];
  const v = version || release?.model_version || '';
  const [monitor] = (await sql`SELECT created_at, payload FROM snapshots
    WHERE kind = 'monitor' AND model_version = ${v} ORDER BY created_at DESC LIMIT 1`) as Json[];
  const [req] = (await sql`SELECT count(*)::int AS total,
      count(*) FILTER (WHERE status = 200)::int AS ok,
      count(*) FILTER (WHERE status = 422)::int AS invalid,
      count(*) FILTER (WHERE status = 401)::int AS unauthorized,
      count(*) FILTER (WHERE status >= 500)::int AS errors,
      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE status = 200) AS p95
    FROM requests WHERE path = '/predict' AND created_at > now() - interval '7 days'`) as Json[];
  const [pred] = (await sql`SELECT count(*)::int AS n,
      count(*) FILTER (WHERE p.created_at > now() - interval '24 hours')::int AS n24,
      count(*) FILTER (WHERE p.source = 'ui')::int AS ui,
      count(*) FILTER (WHERE NOT p.location_known)::int AS unknown_loc,
      count(f.request_id)::int AS labelled,
      avg(abs(p.predicted_price - f.actual_price) / f.actual_price) AS live_mape,
      percentile_cont(0.95) WITHIN GROUP (ORDER BY p.latency_ms) AS p95_model
    FROM predictions p LEFT JOIN feedback f USING (request_id)
    WHERE p.model_version = ${v} AND p.created_at > now() - interval '30 days'`) as Json[];
  const daily = (await sql`SELECT to_char(d, 'MM-DD') AS day, count(p.request_id)::int AS n
    FROM generate_series(date_trunc('day', now()) - interval '13 days', date_trunc('day', now()), interval '1 day') d
    LEFT JOIN predictions p ON date_trunc('day', p.created_at) = d
    GROUP BY d ORDER BY d`) as Json[];
  const recent = (await sql`SELECT p.created_at, p.source, p.predicted_price, f.actual_price, p.features
    FROM predictions p LEFT JOIN feedback f USING (request_id)
    ORDER BY p.created_at DESC LIMIT 12`) as Json[];
  const history = (await sql`SELECT created_at, model_version, payload FROM snapshots
    WHERE kind = 'monitor' ORDER BY created_at DESC LIMIT 10`) as Json[];
  const releases = (await sql`SELECT created_at, model_version, payload FROM snapshots
    WHERE kind = 'release' ORDER BY created_at DESC LIMIT 6`) as Json[];
  return { v, release, monitor, req, pred, daily, recent, history, releases };
}

function Tile({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="card span-3">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      {note && <div className="tile-note">{note}</div>}
    </div>
  );
}

export default async function Page() {
  const h = await health();
  const appUrl = process.env.APP_URL;
  const modelUrl = process.env.HF_MODEL_REPO ? `https://huggingface.co/${process.env.HF_MODEL_REPO}` : '';
  let data: Awaited<ReturnType<typeof load>> = null;
  let dbError = '';
  try { data = await load(h.version); } catch (e) { dbError = String(e).slice(0, 200); }

  const ev: Json = data?.release?.payload || {};
  const mon: Json = data?.monitor?.payload || {};
  const req: Json = data?.req || {};
  const pred: Json = data?.pred || {};
  const lastEvent = data?.recent?.[0]?.created_at;
  const rate = (n: number) => (req.total ? pct(n / req.total) : 'N/A');
  const versionMatch = h.version && data?.release && data.release.model_version === h.version;
  const shapRows = (ev.shap?.features || []).slice(0, 10).map((f: Json) => ({ label: f.label, value: f.mean_abs_shap }));
  const driftTone: Tone = mon.status === 'drift' ? 'critical' : mon.status === 'ok' ? 'good' : 'neutral';
  const gh = process.env.GITHUB_REPO_URL;
  const dh = process.env.DAGSHUB_REPO_URL;

  return (
    <main>
      <h1>Western Province House Price Model · Operations</h1>
      <p className="sub">
        Model health, validation metrics, drift and explainability. CatBoost on ikman.lk listings, served by a Streamlit
        app (model released to a Hugging Face model repo); events stored in Neon Postgres. Refresh to update.
      </p>

      <div className="grid">
        <div className="card span-12" style={{ display: 'flex', gap: 24, flexWrap: 'wrap', alignItems: 'center' }}>
          <div><div className="tile-label">Production model</div><Badge tone={h.tone}>{h.label}</Badge></div>
          <div><div className="tile-label">Version (git SHA)</div><span className="mono">{h.version ? h.version.slice(0, 12) : 'unknown'}</span></div>
          <div><div className="tile-label">Market index</div>{h.body.lvi_period ?? 'N/A'}</div>
          <div><div className="tile-label">Release snapshot</div>
            {versionMatch ? <Badge tone="good">matches production model</Badge>
              : <Badge tone="warning">{data?.release ? 'different version' : 'none'}</Badge>}</div>
          <div><div className="tile-label">Last app event</div>{when(lastEvent)}</div>
          {appUrl && <a href={appUrl}>Open the app ↗</a>}
          {modelUrl && <a href={modelUrl}>Model on Hugging Face ↗</a>}
        </div>
      </div>

      {!data && (
        <div className="card span-12" style={{ marginBottom: 16 }}>
          <Badge tone="warning">Database {dbError ? 'error' : 'not configured'}</Badge>{' '}
          <span className="muted">{dbError || 'Set DATABASE_URL in Vercel project settings.'}</span>
        </div>
      )}

      <div className="grid">
        <Tile label="Predictions (30 d)" value={String(pred.n ?? 'N/A')} note={`${pred.n24 ?? 0} in last 24 h · ${pred.ui ?? 0} from web UI`} />
        <Tile label="Labelled feedback" value={String(pred.labelled ?? 'N/A')} note="actual prices received" />
        <Tile label="Rejected inputs (422)" value={rate(req.invalid || 0)} note={`${req.invalid ?? 0} of ${req.total ?? 0} API calls, 7 d`} />
        <Tile label="API p95 latency" value={req.p95 ? `${Number(req.p95).toFixed(0)} ms` : 'N/A'} note={`5xx: ${req.errors ?? 0} · 401: ${req.unauthorized ?? 0}`} />
      </div>

      <div className="grid">
        <div className="card span-6">
          <h2>Offline validation (release {data?.release ? when(data.release.created_at) : 'N/A'})</h2>
          <table>
            <thead><tr><th>Metric</th><th className="num">Eval 2022-23</th><th className="num">Nov 2025-Jan 2026</th><th className="num">Oct-Dec 2026</th><th className="num">Live (feedback)</th></tr></thead>
            <tbody>
              <tr><td>MAPE</td><td className="num">{pct(ev.eval?.mape)}</td><td className="num">{pct(ev.future?.mape)}</td><td className="num">{pct(ev.recent?.mape)}</td><td className="num">{pct(pred.live_mape)}</td></tr>
              <tr><td>Median APE</td><td className="num">{pct(ev.eval?.median_ape)}</td><td className="num">{pct(ev.future?.median_ape)}</td><td className="num">{pct(ev.recent?.median_ape)}</td><td className="num">{pct(mon.live?.median_ape)}</td></tr>
              <tr><td>Within ±20%</td><td className="num">{pct(ev.eval?.within_20pct)}</td><td className="num">{pct(ev.future?.within_20pct)}</td><td className="num">{pct(ev.recent?.within_20pct)}</td><td className="num">{pct(mon.live?.within_20pct)}</td></tr>
              <tr><td>R² (log price)</td><td className="num">{num(ev.eval?.r2_log)}</td><td className="num">{num(ev.future?.r2_log)}</td><td className="num">{num(ev.recent?.r2_log)}</td><td className="num">{num(mon.live?.r2_log)}</td></tr>
              <tr><td>Rows</td><td className="num">{ev.eval?.n ?? 'N/A'}</td><td className="num">{ev.future?.n ?? 'N/A'}</td><td className="num">{ev.recent?.n ?? 'N/A'}</td><td className="num">{pred.labelled ?? 'N/A'}</td></tr>
            </tbody>
          </table>
          <p className="muted" style={{ marginBottom: 0 }}>
            Quality gate: {ev.gate ? (ev.gate.passed ? <Badge tone="good">passed</Badge> : <Badge tone="critical">failed</Badge>) : 'N/A'}
            {' '}· champion/challenger compared on the same eval split.
          </p>
        </div>

        <div className="card span-6">
          <h2>Error by district (eval)</h2>
          <table>
            <thead><tr><th>District</th><th className="num">MAPE</th><th className="num">Median APE</th><th className="num">R² (log)</th><th className="num">n</th></tr></thead>
            <tbody>
              {Object.entries((ev.by_district || {}) as Json).map(([d, m]) => (
                <tr key={d}><td style={{ textTransform: 'capitalize' }}>{d}</td><td className="num">{pct(m.mape)}</td>
                  <td className="num">{pct(m.median_ape)}</td><td className="num">{num(m.r2_log)}</td><td className="num">{m.n}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid">
        <div className="card span-6">
          <h2>What drives prices? Global SHAP importance (mean |SHAP|, log price)</h2>
          {shapRows.length ? <HBars rows={shapRows} format={(v) => v.toFixed(3)} /> : <p className="muted">No release snapshot yet.</p>}
        </div>
        <div className="card span-6">
          <h2>Data drift vs. training data</h2>
          <p style={{ marginTop: 0 }}>
            <Badge tone={driftTone}>{mon.status ?? 'not measured'}</Badge>{' '}
            drift share {mon.drift_share == null ? 'N/A' : pct(mon.drift_share, 0)} · last check {when(data?.monitor?.created_at)}
            {' '}· retrain: <b>{mon.retrain == null ? 'unknown' : mon.retrain ? 'yes' : 'no'}</b>
          </p>
          <table>
            <thead><tr><th>Feature</th><th>Test</th><th className="num">Statistic</th><th className="num">p-value</th><th>Drift</th></tr></thead>
            <tbody>
              {(mon.features || []).map((f: Json) => (
                <tr key={f.feature}><td>{f.feature}</td><td>{f.test}</td><td className="num">{num(f.statistic)}</td>
                  <td className="num">{Number(f.p_value).toExponential(1)}</td>
                  <td>{f.drifted ? <Badge tone="critical">drift</Badge> : <Badge tone="good">ok</Badge>}</td></tr>
              ))}
            </tbody>
          </table>
          {!mon.features && <p className="muted">Run the Monitor workflow after some traffic (min. 100 predictions).</p>}
        </div>
      </div>

      <div className="grid">
        <div className="card span-6">
          <h2>Predictions per day (last 14 days)</h2>
          {data ? <Columns rows={data.daily.map((d: Json) => ({ label: d.day, value: d.n }))} /> : <p className="muted">N/A</p>}
        </div>
        <div className="card span-6">
          <h2>Recent predictions</h2>
          <table>
            <thead><tr><th>Time</th><th>Location</th><th className="num">sqft</th><th className="num">Predicted</th><th className="num">Actual</th></tr></thead>
            <tbody>
              {(data?.recent || []).map((r: Json, i: number) => (
                <tr key={i}><td>{when(r.created_at).slice(5, 16)}</td>
                  <td>{r.features?.sub_location}, {r.features?.district}</td>
                  <td className="num">{Math.round(r.features?.house_sqft)}</td>
                  <td className="num">{mn(r.predicted_price)}</td><td className="num">{r.actual_price ? mn(r.actual_price) : '–'}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid">
        <div className="card span-6">
          <h2>Lineage (serving release)</h2>
          <table><tbody>
            <tr><td>Git SHA</td><td className="mono">{data?.release?.model_version ?? 'N/A'}</td></tr>
            <tr><td>MLflow run</td><td className="mono">{ev.run_info?.run_id ?? 'N/A'}</td></tr>
            <tr><td>Model SHA-256</td><td className="mono">{ev.model_sha256 ?? 'N/A'}</td></tr>
            <tr><td>dvc.lock SHA-256</td><td className="mono">{ev.dvc_lock_sha256 ?? 'N/A'}</td></tr>
            <tr><td>Training rows</td><td>{ev.run_info?.n_train ?? 'N/A'}</td></tr>
            <tr><td>Links</td><td>
              {ev.workflow_url && <a href={ev.workflow_url}>release workflow</a>}{' '}
              {mon.workflow_url && <a href={mon.workflow_url}>monitor workflow</a>}{' '}
              {gh && <a href={gh}>GitHub</a>}{' '}{dh && <a href={dh}>DagsHub (data + MLflow)</a>}
            </td></tr>
          </tbody></table>
        </div>
        <div className="card span-6">
          <h2>Release & monitoring history</h2>
          <table>
            <thead><tr><th>Time</th><th>Kind</th><th>Version</th><th className="num">MAPE</th><th className="num">Drift</th></tr></thead>
            <tbody>
              {[...(data?.releases || []).map((r: Json) => ({ ...r, kind: 'release' }) as Json),
                ...(data?.history || []).map((r: Json) => ({ ...r, kind: 'monitor' }) as Json)]
                .sort((a, b) => +new Date(b.created_at) - +new Date(a.created_at)).slice(0, 10)
                .map((r: Json, i: number) => (
                  <tr key={i}><td>{when(r.created_at).slice(0, 16)}</td><td>{r.kind}</td>
                    <td className="mono">{String(r.model_version).slice(0, 8)}</td>
                    <td className="num">{pct(r.kind === 'release' ? r.payload.mape : r.payload.live?.mape)}</td>
                    <td className="num">{r.kind === 'monitor' ? pct(r.payload.drift_share, 0) : '–'}</td></tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="muted">Aggregates only; no personal data is stored. Listing prices are asking prices, not transaction prices.</p>
    </main>
  );
}
