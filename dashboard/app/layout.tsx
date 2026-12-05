import './globals.css';
import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'House Price Model | Operations',
  description: 'Health, validation, drift and explainability for the Western Province house price model',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
