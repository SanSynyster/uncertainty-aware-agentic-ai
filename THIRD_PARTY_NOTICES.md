# Third-party material and data boundaries

Apache-2.0 applies to original project code and documentation, not to every
third-party component that may be installed or acquired by a user.

## Material included in this repository

- `packages/agent_core/data/snowball_english_stop.txt` is the Snowball English
  stop-word list. The associated copyright notice and BSD-style redistribution
  terms are preserved verbatim in
  `packages/agent_core/data/SNOWBALL_STOPWORDS_LICENSE.txt`.
- The fictional JSON corpora in `examples/` were authored for functional
  demonstrations and contain no benchmark dataset material.
- The core package declares no mandatory third-party Python runtime
  dependencies. The current direct optional dependencies and their installed
  distribution license metadata are:

  | Group | Direct packages | Reported license metadata |
  | --- | --- | --- |
  | `demo` | Streamlit | Apache-2.0 |
  | `dev` | pytest, Ruff, mypy, jsonschema | MIT |
  | `dev` | coverage | Apache-2.0 |
  | `audit` | pandas, pandas-stubs | BSD-3-Clause |
  | `baseline` | NLTK, PyArrow | Apache-2.0 |
  | `baseline` | scikit-learn | BSD-3-Clause |

  Versions are constrained in `pyproject.toml` and resolved in `uv.lock`.
  Package-provided license metadata can change with a dependency update; this
  direct-dependency summary is not an exhaustive inventory of transitive
  dependencies. The setuptools build backend is also a separate build-time
  dependency.

## External datasets not included

- **HotpotQA:** the dataset authors state that the dataset is distributed under
  CC BY-SA 4.0. The project does not redistribute HotpotQA data or its supplied
  Wikipedia passages. Users who acquire it must follow the dataset attribution
  and ShareAlike terms. See the [official HotpotQA repository](https://github.com/hotpotqa/hotpot)
  and [project site](https://hotpotqa.github.io/).
- **FEVER:** the claims derive from Wikipedia sentences. The dataset's license
  notice requires compliance with the applicable Wikipedia article terms or,
  where those terms are unavailable, CC BY-SA 3.0. FEVER data and its processed
  Wikipedia pages are not included. Review the [official dataset page](https://fever.ai/dataset/fever.html)
  and [license notice](https://fever.ai/download/fever/license.html) before
  acquiring or redistributing them.
- **Elliptic:** the source register records the Kaggle v1 and v2 datasets under
  CC BY-NC-ND 4.0. They are not included. Review the current [Kaggle dataset
  page](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and its
  terms before acquisition; the project does not provide a mirror.
- Other benchmark files and source corpora used in historical experiments are
  omitted unless explicitly identified as fictional or redistributable.

## Inference software and model weights

Ollama is an external provider application and is not bundled or relicensed by
this project; its upstream source repository reports MIT terms in its
[license file](https://github.com/ollama/ollama/blob/main/LICENSE). The Qwen3
8B model card reports Apache-2.0 for that model
([model card](https://huggingface.co/Qwen/Qwen3-8B)), but no model weights or
quantized artifacts are included here. Users are responsible for checking the
terms of the exact model artifact and provider they acquire. The project's
Apache-2.0 license does not grant rights to external datasets, software or
weights.


## Static browser demonstration

The optional `web-demo/` frontend uses React and React DOM (MIT), Vite and Vitest (MIT), Tailwind CSS (MIT), Lucide React (ISC), TypeScript (Apache-2.0), ESLint (MIT), and the Testing Library packages (MIT). Their complete pinned dependency graph and integrity metadata are recorded in `web-demo/package-lock.json`; npm packages retain their own notices and licenses.
