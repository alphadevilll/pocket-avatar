import { defineConfig } from 'vite';
import { common } from './vite.shared.ts';
// The example app: everything darlow.me/avatar can do, as a website of your own. BASE is the folder it is served from.
export default defineConfig({
  ...common,
  root: 'app',
  envDir: '..',
  base: process.env.BASE ?? './',
  build: { outDir: '../app-dist', emptyOutDir: true, assetsInlineLimit: 0, target: 'es2022' },
  server: { fs: { allow: ['..'] } },
  define: { __BUILD__: JSON.stringify(process.env.npm_package_version ?? '1') },
});
