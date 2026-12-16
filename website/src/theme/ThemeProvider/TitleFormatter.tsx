import React, {type ReactNode} from 'react';
import {TitleFormatterProvider} from '@docusaurus/theme-common/internal';
import {useBrand} from '../../brand';

export default function TitleFormatter({children}: {children: ReactNode}) {
  const {name} = useBrand();
  return (
    <TitleFormatterProvider formatter={({defaultFormatter, ...args}) =>
      defaultFormatter({...args, siteTitle: name})}>
      {children}
    </TitleFormatterProvider>
  );
}
