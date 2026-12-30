[![English](https://img.shields.io/badge/lang-English-lightgrey?style=for-the-badge)](README.md) [![中文](https://img.shields.io/badge/lang-%E4%B8%AD%E6%96%87-blue?style=for-the-badge)](README.zh-CN.md)

# AuraCursor

macOS native hand-tracking mouse control app built with Xcode. Runs 100% locally via webcam.

## Features
- Local Vision hand-tracking with a preview window (also shown during calibration).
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

使用 Xcode 开发的 macOS 原生手势控鼠应用，通过摄像头 100% 本地运行。

## 功能
- 基于 Vision 的本地手势追踪，内置预览窗（校准时也会在顶部显示）。
- 5 步全屏校准。
- 全局快捷键：双击 `Esc` 开关、三击 `Esc` 重置居中。
- 支持调节移动平滑、滑动速度与滑动方向。

## 手势
- **食指 + 拇指**：轻碰左键 · 双碰右键 · 长按拖拽
- **中指 + 拇指**：捏住后上下 / 左右滑页
- **双手食指**：捏合拉远放大 / 聚拢缩小

## 安装与使用
1. 从 **Releases** 下载 `AuraCursor.zip`，解压后将 `AuraCursor.app` 拖入 **应用程序**。
2. 在 **系统设置 → 隐私与安全性** 中开启 **相机** 与 **辅助功能**。
3. 建议屏幕约 **90°**，手部距离摄像头约 40–60 cm 完成校准。

若提示已损坏或无法验证开发者：
```bash
xattr -cr /Applications/AuraCursor.app
```

## 从源码构建
```bash
git clone https://github.com/LinkZhang-dev/VisionHandMouse-AuraCursor.git
```
在 Xcode 中打开，保留相机用途说明与 Hardened Runtime（Camera），直接运行（`Cmd + R`）或归档导出。



## 开源协议
[MIT](LICENSE)
