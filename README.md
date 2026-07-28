# MinimumESMFold2

A minimal, self-contained implementation of the released
`biohub/ESMFold2-Fast` single-sequence path.

ESMC is implemented directly in this package using ordinary PyTorch layers,
rotary embeddings, SwiGLU feed-forward blocks, and PyTorch scaled dot-product
attention. The `esm` submodule is retained only as source reference material;
the package and Docker image do not import, install, or copy it.

See [minimum_esmfold2/README.md](minimum_esmfold2/README.md) for usage and scope.
