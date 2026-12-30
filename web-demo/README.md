# UA-AI Interactive Investigation Studio

A browser-only replay studio for recorded investigations produced by Uncertainty-Aware Agentic AI v0.1.0. It uses local JSON fixtures and performs no inference, retrieval, API calls, authentication, or backend work.

The Pages workflow template uses Node.js 22. Vite 8 requires Node.js 20.19+ or 22.12+; use Node.js 22.12 or later on the 22.x line for deployment builds. This distribution's clean install and builds were validated here with Node.js 26.0.0 and npm 11.16.0. The lockfile uses npm's v3 format; install its pinned dependency graph with `npm ci`.

## Run locally

```bash
npm ci
npm run dev
```

Open the URL printed by Vite, normally <http://127.0.0.1:5173/>. For a production build and local production preview:

```bash
npm run typecheck
npm run lint
npm test
npm run build
npm run preview
```

The preview URL is normally <http://127.0.0.1:4173/>. Build output is written to `dist/` and is ignored by Git.

## Recorded fixtures

`src/data/` contains the curated Veyra comparison, W-3 insufficient-evidence run, and Veyra requirement-guided diagnostic. `provenance.json` records the downloaded export filenames, original byte counts, source SHA-256 digests, schema versions and preparation date. The preparation script validates expected export structure, scenario count, strategy set, evidence presence, and diagnostic requirement count before writing browser fixtures.

Rebuild these fixtures from the preserved Studio exports with:

```bash
python3 scripts/prepare_fixtures.py \
  --downloads ~/Downloads \
  --output src/data
```

The script accepts the documented numbered download names and the same filenames without their numeric suffix when a browser download did not add one. It never modifies source exports. It removes endpoint and local runtime metadata plus content hash fields, and retains the recorded investigation result, trace ordering, evidence text and identity, acquisition/visibility fields, requirement assessments, resource measurements, and fictional raw model responses. It does not fill missing values or run inference.

## Replay limits

Controls replay events already present in the fixtures. Replay pacing is only a short presentation animation; historical elapsed time and token totals remain recorded measurements. Scenario and strategy selectors only choose an existing recorded result. W-3 has an initial-only record. Requirement coverage is an assessment, not answer confidence. The demonstration's three-strategy comparison is one fictional investigation and is not a benchmark.

The static browser demo is separate from the real Python API, CLI and Streamlit Investigation Studio. The underlying Python application needs its configured reader and corpus to perform new investigations; this browser demo needs neither.

## GitHub Pages preparation

The Vite config targets `/uncertainty-aware-agentic-ai/` when `GITHUB_PAGES=true`. Local development and preview use the site root. Hash navigation supports direct refresh without server rewrites.

A prepared workflow template lives at `deployment/github-pages.yml.disabled`. It is deliberately outside `.github/workflows/`; it cannot run or publish a site. After publication is separately authorised, copy it to `.github/workflows/pages.yml` (the workflow's own path filter names this file), review its permissions and Pages settings, then enable Pages deployment. The template remains inactive in this distribution.
