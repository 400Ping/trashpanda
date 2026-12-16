import React from 'react';
import Link from '@docusaurus/Link';
import {useBrand} from '../../../brand';
import {brands, enableBrandSwitcher, type BrandId} from '../../../../site';

export default function Logo() {
  const brand = useBrand();
  return (
    <>
      <Link className="navbar__brand" to="/" aria-label={`${brand.name} home`}>
        <img className="navbar__logo" src={brand.logo} alt="" width="34" height="34" />
        <b className="navbar__title">{brand.name}</b>
      </Link>
      {enableBrandSwitcher && (
        <select aria-label="Display brand" className="brand-select" value={brand.id}
          onChange={event => brand.select(event.target.value as BrandId)}>
          {Object.entries(brands).map(([id, {name}]) => <option key={id} value={id}>{name}</option>)}
        </select>
      )}
    </>
  );
}
