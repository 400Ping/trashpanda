import {createContext, useContext} from 'react';
import {brandFor, defaultBrand, type BrandId} from '../site';

export const BrandContext = createContext({
  ...brandFor(defaultBrand),
  select: (_id: BrandId) => {},
});
export const useBrand = () => useContext(BrandContext);
