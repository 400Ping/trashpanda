import React, {useEffect, useState, type ReactNode} from 'react';
import Head from '@docusaurus/Head';
import {BrandContext} from '../brand';
import {brandFor, brands, defaultBrand, deployment, enableBrandSwitcher, type BrandId} from '../../site';

const key = `${deployment.baseUrl}display-brand`;

export default function Root({children}: {children: ReactNode}) {
  const [id, setId] = useState<BrandId>(defaultBrand);
  // Hydrate the static default first. Storage may be blocked in private browsing.
  useEffect(() => {
    if (!enableBrandSwitcher) return;
    try {
      const saved = localStorage.getItem(key);
      if (saved && Object.hasOwn(brands, saved)) setId(saved as BrandId);
    } catch { /* keep the configured default */ }
  }, []);
  function select(next: BrandId) {
    setId(next);
    try { localStorage.setItem(key, next); } catch { /* session only */ }
  }
  const brand = brandFor(id);
  return (
    <BrandContext.Provider value={{...brand, select}}>
      <Head>
        <link rel="icon" href={brand.logo} />
      </Head>
      <style>{`:root {--brand-light:${brand.primary};--brand-dark:${brand.dark}}`}</style>
      {children}
    </BrandContext.Provider>
  );
}
