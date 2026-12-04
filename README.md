# whl

A static [PEP 503](https://peps.python.org/pep-0503/) simple index for custom-built Python wheels stored in Hugging Face dataset repositories.

| Index | URL | Wheel repository |
| --- | --- | --- |
| Staging | `https://minhnguyent546.github.io/whl/staging/simple/` | [`minhnguyent546/wheelhouse-staging`](https://huggingface.co/datasets/minhnguyent546/wheelhouse-staging) |

## Install wheels with uv

Add the index, and map each package that comes from it:

```toml
[project]
dependencies = ["flash-attn==2.8.3+cu128torch2.9"]

[[tool.uv.index]]
name = "minhnguyent546-whl"
url = "https://minhnguyent546.github.io/whl/staging/simple/"
explicit = true

[tool.uv.sources]
flash-attn = { index = "minhnguyent546-whl" }
```
