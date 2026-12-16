# Project website

Docusaurus reads [../docs](../docs/) directly. Edit those Markdown files, not a
copy. Keep relative `.md` links and GitHub-compatible Mermaid fences. For files
outside `docs/`, `repoLinks.ts` checks the target and links to the corresponding
GitHub file or directory on `main`. Add new top-level guides to `sidebars.ts`;
implementation and roadmap entries are generated from their directories.

## Preview from a clean checkout

From the repository root, using Node as pinned in `.node-version`:

```sh
cd website
fnm install
fnm use
npm ci
npm start
```

Run `npm run typecheck && npm run build` before submitting. The build checks
links and anchors and generates the local search index. Run `npm run serve`
for the production preview, including search. No Python setup or search account
is needed. Restart after changing configuration.

## Identity

In `site.ts`, set `defaultBrand` to `trashpanda` or `frontrange`. It determines
the static HTML and sharing title. Set `enableBrandSwitcher` to `false` to hide
the selector and ignore saved browser preferences. The selector changes display
branding, never technical docs, commands or repository URLs.

Each key in `brands` has its own `static/img/<key>/` directory. Replace `logo.svg`
(square, also used for the favicon) and `hero.svg` (4:3) without renaming them.
Use transparent artwork without lettering; check both themes and mobile widths.
The initial geometric SVGs were created for this project under the repository
license. Include provenance and any required notices with replacement art.

Use `organization` for approved status announcements, legal text and footer
links. No foundation affiliation is implied by the brand preview.

## Publishing

The website workflow builds PRs without deployment permissions. To publish,
select **Settings → Pages → GitHub Actions**, then set the repository Actions
variable `PUBLISH_PAGES` to `true`. Push to `main` or run **Website** manually
on `main`. The default target is `https://ata-systems.github.io/trashpanda/`.

To move hosts, change `deployment.url` (origin), `baseUrl` (path with leading
and trailing slashes) and `repository` in `site.ts`, then rebuild and serve the
contents of `build/` at that path. Leave publishing disabled on other hosts.
