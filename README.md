# Cordlumen

Check tennis net height from a single photo, in the browser.

Pick a photo that shows the whole net, down to the base of both posts. Cordlumen finds the white band and the two posts, works out the height at the centre strap, and overlays the regulation band: green within ±1 cm of 91.4 cm, red otherwise.

**https://lumetriq-labs.github.io/cordlumen/**

## How it works

1. **Posts** — a small keypoint model (MobileNetV3-small with a heatmap head, trained on real photos and Blender renders) gives the top and base of each post from the photo letterboxed to 512×384. A second model then refines each point from a full-resolution crop around it (half the post length square, resized to 192×192).
2. **Net centre** — a third model of the same kind (trained on Blender renders only) finds the point where the top edge of the white band meets the centre strap. It looks twice: a wide crop around where the centre should be from the post points, then a closer one around its first answer.
3. **Height** — the post tops (cord at 1.07 m) and bases (0 m), 12.80 m apart, define a homography of the net plane (ITF Rules of Tennis, Rule 1). The centre point's height on that plane is the result.

Everything runs on the device with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on plain WebAssembly. The three models (about 4 MB, 1 MB and 1 MB) are served with the app. Photos are not sent anywhere.

The earlier SlimSAM version is kept at the `slimsam` tag.

How the post models' training data is built (real photos, Blender scenes, and known gaps against real photos) is described in [docs/training-data.md](docs/training-data.md).

## Development

```sh
npm install
npm run dev          # local server
npm test             # geometry unit tests
npm run build        # type-check and build to dist/
```

`?src=<image URL>` analyzes that image on load, e.g. `http://localhost:5173/?src=samples/photo.jpeg` with photos in the git-ignored `samples/`.

## License

[MIT](LICENSE)
