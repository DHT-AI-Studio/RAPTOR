# Vendored API docs assets

The gateway serves Swagger UI and ReDoc from these files, not from a CDN, so `/docs` and
`/redoc` work offline and always run the pinned code below. They are copied unmodified from the
npm packages; do not edit them by hand.

| Package | Version | Licence | Source |
|---------|---------|---------|--------|
| `swagger-ui-dist` | 5.35.1 | Apache-2.0 (`LICENSE.swagger-ui`, `swagger-ui-bundle.js.LICENSE.txt`) | https://registry.npmjs.org/swagger-ui-dist/-/swagger-ui-dist-5.35.1.tgz (`package/`) |
| `redoc` | 2.5.4 | MIT (`LICENSE.redoc`, `redoc.standalone.js.LICENSE.txt`) | https://registry.npmjs.org/redoc/-/redoc-2.5.4.tgz (`package/bundles/`) |

`favicon.svg` is this repository's own icon.

## SHA-256

`tests/unit/test_docs_self_hosted.py` checks the files against this table.

| File | SHA-256 |
|------|---------|
| `swagger-ui-bundle.js` | `d0e0bee93732408c91fbad05cb0c2812e9ad37e94d12799c5503a9fe7afa2b82` |
| `swagger-ui.css` | `5ed08757e53da3e026d6cbecc61fe5d43585c9560b302d534ad56692519a273d` |
| `redoc.standalone.js` | `dcaf76612bc4a3fbcc923a8966dee2f6146a5f32e5ce1b6f02dd60cbbf89500b` |

## Known external reference

`redoc.standalone.js` contains one optional image, the "Redocly" logo in its footer
(`https://cdn.redoc.ly/redoc/logo-mini.svg`). It is an `<img>` that hides itself when it cannot load,
so an offline deployment shows no logo and nothing breaks. It is a passive image request, not code.

## Upgrading

1. `npm pack swagger-ui-dist@<version> redoc@<version>` and unpack the two tarballs.
2. Copy `swagger-ui-bundle.js`, `swagger-ui.css` and their licence files from the first, and
   `bundles/redoc.standalone.js` and its licence file from the second, over the files here.
3. Update the versions and hashes in this file (`sha256sum <file>`) and run the gateway unit tests.
