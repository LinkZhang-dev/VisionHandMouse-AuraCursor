[AuraCursor_README.md](https://github.com/user-attachments/files/37011080/AuraCursor_README.md)
# AuraCursor

macOS native hand-tracking mouse control app built with Xcode. Runs 100% locally via webcam.

## Features
- Local Vision hand-tracking with a 16:9 preview window (also shown during calibration).
- 5-step fullscreen calibration.
- Global shortcuts: double `Esc` to toggle, triple `Esc` to recenter.
- Adjustable smoothing, scroll speed, and scroll direction.

## Gestures
- **Index + Thumb**: tap left click · double tap right click · hold to drag
- **Middle + Thumb**: pinch to scroll vertically / horizontally
- **Both Index Fingers**: pinch apart to zoom in / together to zoom out

## Setup
1. Download `AuraCursor.zip` from **Releases**, unzip, and move `AuraCursor.app` to **Applications**.
2. Grant **Camera** and **Accessibility** permissions in **System Settings → Privacy & Security**.
3. Keep the screen around **90°** and hold your hand ~40–60 cm in front of the camera for calibration.

If macOS blocks the app as damaged/unverified:
```bash
xattr -cr /Applications/AuraCursor.app
```

## Build from Source
```bash
git clone https://github.com/LinkZhang-dev/VisionHandMouse-AuraCursor.git
```
Open in Xcode, keep Camera usage description and Hardened Runtime (Camera) enabled, then run (`Cmd + R`) or archive.

## License
[MIT](LICENSE)
