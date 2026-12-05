// Minimal, dependency-free single-series charts. Hover tooltips via native <title>/title.

export function HBars({ rows, format }: {
  rows: { label: string; value: number }[]; format: (v: number) => string;
}) {
  const max = Math.max(...rows.map((r) => r.value), 1e-9);
  return (
    <div role="list">
      {rows.map((r) => (
        <div className="bar-row" role="listitem" key={r.label} title={`${r.label}: ${format(r.value)}`}>
          <span>{r.label}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(100 * r.value) / max}%` }} />
          </div>
          <span className="num muted" style={{ textAlign: 'right' }}>{format(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

export function Columns({ rows }: { rows: { label: string; value: number; note?: string }[] }) {
  const max = Math.max(...rows.map((r) => r.value), 1);
  return (
    <div>
      <div className="cols">
        {rows.map((r) => (
          <div className="col" key={r.label} title={`${r.label}: ${r.value}${r.note ? ` (${r.note})` : ''}`}>
            <div className="col-fill" style={{ height: `${(100 * r.value) / max}%` }} />
          </div>
        ))}
      </div>
      <div className="col-labels">
        {rows.map((r, i) => <span key={r.label}>{i % 2 === 0 ? r.label : ''}</span>)}
      </div>
    </div>
  );
}
