# AutoSplit AI

Mobile-first, browser-based video splitter for Android. Video files are processed locally in the browser with FFmpeg.wasm; source videos are not uploaded to an application server.

## Current MVP
- Select multiple local video files.
- Read source duration and file size.
- Split each video by custom clip duration or requested clip count.
- Export sequential MP4 clips named `<source>_Part_01.mp4`.
- Process source files and clips sequentially to reduce peak memory use.
- PWA manifest and basic app-shell service worker.

## Run locally
```bash
npm install
npm run dev
```

Build:
```bash
npm run build
npm run preview
```

## GitHub Pages
The repository includes a GitHub Actions workflow that builds and deploys the Vite app to GitHub Pages. In repository Settings → Pages, select **GitHub Actions** as the build and deployment source if it is not already selected.

## Local processing notes
- The FFmpeg WebAssembly core is fetched from jsDelivr the first time the user starts a split. It runs in the browser; video files remain local.
- A network connection is required for the initial engine download. Offline use of the full editor requires caching/vendor-hosting the FFmpeg core and model assets first.
- H.264/AAC encoding is CPU intensive. Long/high-resolution videos may exceed available Android memory or processing limits. Process smaller batches and keep other apps closed.
- The app currently exports one downloadable MP4 per segment. Browser download behavior may require the user to approve multiple downloads.

## Roadmap
- Whisper-based Bahasa Indonesia transcription running locally.
- Animated subtitle templates and subtitle burn-in.
- Smart 9:16 crop with subject tracking.
- Auto-highlight detection and batch export controls.
- Better memory management and Android device compatibility testing.

## Privacy
The app does not upload selected videos to a backend. The FFmpeg runtime is downloaded from a public CDN; this is separate from the user's video content.
