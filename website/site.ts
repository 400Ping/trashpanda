// Hosting and repository identity do not change when previewing a name.
export const deployment = {
  url: 'https://ata-systems.github.io',
  baseUrl: '/trashpanda/',
  repository: 'https://github.com/AtA-Systems/trashpanda',
};
export const brands = {
  trashpanda: {name: 'Trashpanda', primary: '#087568', dark: '#51daca'},
  frontrange: {name: 'Frontrange', primary: '#315d91', dark: '#90c6ff'},
};
export type BrandId = keyof typeof brands;
export const defaultBrand: BrandId = 'trashpanda';
export const enableBrandSwitcher = true;

export const organization = {
  announcement: '',
  legalNotice: '',
  links: [] as {label: string; href: string}[],
};

export function brandFor(id: BrandId) {
  const path = `${deployment.baseUrl}img/${id}`;
  return {...brands[id], id, logo: `${path}/logo.svg`, hero: `${path}/hero.svg`};
}
