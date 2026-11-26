# Isolated VIRGIL runtime

`virgil_runtime/` contains the unmodified PyPI `virgil-astro==0.4.1` wheel and
missing runtime dependencies, installed locally with `--no-deps`. This avoids
upgrading the existing JAX/dLux environment. Exact additions are listed in
`virgil-requirements.txt`; upstream licenses and metadata remain in that folder.

Recreate using the existing vampires environment:

    python -m pip install --target vendor/virgil_runtime --no-deps -r vendor/virgil-requirements.txt

The simulator prepends this folder when importing VIRGIL benchmark models.
VIRGIL documentation: https://benjaminpope.github.io/virgil/
