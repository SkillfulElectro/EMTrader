## How It Works

1. Upload one or more `.patch` files into `patches/` (use numeric prefixes to control order):
   - `patches/0001-fix-provider-header.patch`
   - `patches/0002-add-custom-flag.patch`
2. All patches are applied strictly in lexicographical filename order (`0001-...`, `0002-...`). If any patch fails to apply cleanly, the workflow stops before publishing broken binaries.
