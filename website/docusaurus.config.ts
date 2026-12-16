import type {Config} from '@docusaurus/types';
import type {Options, ThemeConfig} from '@docusaurus/preset-classic';
import {brandFor, defaultBrand, deployment, organization} from './site';
import repoLinks from './repoLinks';

const {url, baseUrl, repository} = deployment;
const brand = brandFor(defaultBrand);

export default {
  title: brand.name,
  tagline: 'Open-weight models with an accountable supply chain',
  url, baseUrl,
  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',
  markdown: {format: 'detect', mermaid: true, hooks: {onBrokenMarkdownLinks: 'throw'}},
  presets: [['classic', {
    blog: false,
    docs: {
      path: '../docs',
      sidebarPath: './sidebars.ts',
      editUrl: ({docPath}) => `${repository}/edit/main/docs/${docPath}`,
      beforeDefaultRemarkPlugins: [repoLinks],
    },
    theme: {customCss: './src/css/custom.css'},
  } satisfies Options]],
  themes: [
    '@docusaurus/theme-mermaid',
    ['@easyops-cn/docusaurus-search-local', {hashed: true, docsDir: '../docs', indexBlog: false}],
  ],
  themeConfig: {
    colorMode: {respectPrefersColorScheme: true},
    ...(organization.announcement && {announcementBar: {
      id: 'project-status', content: organization.announcement,
    }}),
    navbar: {items: [
      {to: '/docs/', label: 'Docs', position: 'left'},
      {to: '/docs/roadmap/', label: 'Roadmap', position: 'left'},
      {href: `${repository}/wiki`, label: 'Research', position: 'left'},
      {href: repository, label: 'GitHub', position: 'right'},
    ]},
    footer: {
      links: [
        {label: 'Documentation', to: '/docs/'},
        {label: 'Contributing', href: `${repository}/blob/main/CONTRIBUTING.md`},
        {label: 'Discussions', href: `${repository}/discussions`},
        {label: 'Apache-2.0 license', href: `${repository}/blob/main/LICENSE`},
        ...organization.links,
      ],
      copyright: brand.name,
    },
  } satisfies ThemeConfig,
} satisfies Config;
