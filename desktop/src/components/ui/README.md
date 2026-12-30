<!-- SPDX-License-Identifier: Apache-2.0 -->
# Official shadcn/ui Primitives

Installed directly from the official shadcn/ui registry (`shadcn@4.24.1`,
`style: new-york`, `baseColor: neutral`, `iconLibrary: lucide`, `cn@0.5.2`)
via:

```powershell
npx --yes shadcn@latest add button badge card input label select separator alert alert-dialog tabs table progress tooltip breadcrumb empty field sidebar skeleton sonner checkbox --yes --overwrite
```

Generated files under `src/components/ui/`:

- `alert-dialog.tsx`, `alert.tsx`, `badge.tsx`, `breadcrumb.tsx`,
  `button.tsx`, `card.tsx`, `checkbox.tsx`, `empty.tsx`, `field.tsx`,
  `input.tsx`, `label.tsx`, `progress.tsx`, `select.tsx`, `separator.tsx`,
  `sheet.tsx`, `sidebar.tsx`, `skeleton.tsx`, `sonner.tsx`, `table.tsx`,
  `tabs.tsx`, `tooltip.tsx` (plus `src/hooks/use-mobile.ts`).

Zero handcrafted lookalike primitives exist in this directory. Do not edit
generated files manually unless documenting a required Vite compatibility fix.
