import React from 'react';
import {useBrand} from '../../../brand';
import {organization} from '../../../../site';

export default function Copyright() {
  return <div className="footer__copyright">{useBrand().name} {organization.legalNotice}</div>;
}
