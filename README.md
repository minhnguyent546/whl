# whl

A static [PEP 503](https://peps.python.org/pep-0503/) simple index for custom-built Python wheels stored in Hugging Face dataset repositories.

| Index | URL |
| --- | --- |
| Staging | `https://minhnguyent546.github.io/whl/staging/simple/` |

## Install wheels with uv

Add the index, and map each package that comes from it:

```toml
[project]
dependencies = ["flash-attn==2.8.3+cu128torch2.9"]

[[tool.uv.index]]
name = "custom-wheels"
url = "https://minhnguyent546.github.io/whl/staging/simple/"
explicit = true

[tool.uv.sources]
flash-attn = { index = "custom-wheels" }
```
