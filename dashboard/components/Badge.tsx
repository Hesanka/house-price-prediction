const ICON = { good: '✓', warning: '!', critical: '✕', neutral: '–' } as const;
export type Tone = keyof typeof ICON;

export function Badge({ tone, children }: { tone: Tone; children: React.ReactNode }) {
  return <span className={`badge ${tone}`}><span aria-hidden>{ICON[tone]}</span>{children}</span>;
}
