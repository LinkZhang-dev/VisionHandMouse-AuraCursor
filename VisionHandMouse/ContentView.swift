import SwiftUI
import AppKit
import Vision

private final class KeyableOverlayWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

@MainActor
private final class FullscreenCalibrationController {
    private var window: KeyableOverlayWindow?
    
    func show(engine: VisionHandMouseEngine) {
        guard window == nil, let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let win = KeyableOverlayWindow(contentRect: screen.frame, styleMask: [.borderless, .fullSizeContentView], backing: .buffered, defer: false)
        win.level = .screenSaver
        win.isOpaque = false
        win.backgroundColor = .clear
        win.hasShadow = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        win.contentView = NSHostingView(rootView: FullscreenCalibrationView(engine: engine))
        win.setFrame(screen.frame, display: true)
        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        window = win
    }
    
    func hide() { window?.orderOut(nil); window = nil }
}

@MainActor
private final class HandPreviewWindowController: NSObject, NSWindowDelegate {
    private var window: NSWindow?
    private weak var boundEngine: VisionHandMouseEngine?
    private var isProgrammaticClose = false
    
    func update(shouldShow: Bool, engine: VisionHandMouseEngine) {
        shouldShow ? show(engine: engine) : hide()
    }
    
    func show(engine: VisionHandMouseEngine) {
        boundEngine = engine
        if let existing = window { existing.orderFront(nil); return }
        let size = NSSize(width: 400, height: 225)
        let win = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        win.title = "AuraCursor · 手势预览"
        win.minSize = NSSize(width: 240, height: 135)
        win.level = .floating
        win.isReleasedWhenClosed = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        win.delegate = self
        win.contentView = NSHostingView(rootView: HandCameraPreviewView(engine: engine))
        
        let frameSize = win.frame.size
        if let mainWin = NSApp.mainWindow ?? NSApp.keyWindow, let sf = (mainWin.screen ?? NSScreen.main)?.visibleFrame {
            var x = mainWin.frame.maxX + 14
            if x + frameSize.width > sf.maxX { x = max(sf.minX, mainWin.frame.minX - frameSize.width - 14) }
            let y = min(max(mainWin.frame.maxY - frameSize.height, sf.minY), sf.maxY - frameSize.height)
            win.setFrameOrigin(NSPoint(x: x, y: y))
        } else {
            win.center()
        }
        win.orderFront(nil)
        window = win
    }
    
    func hide() {
        guard let win = window else { return }
        isProgrammaticClose = true
        win.close()
        isProgrammaticClose = false
        window = nil
    }
    
    func windowWillClose(_ notification: Notification) {
        guard !isProgrammaticClose else { return }
        window = nil
        if boundEngine?.showHandCameraPreview == true { boundEngine?.showHandCameraPreview = false }
    }
}

private struct HandCameraPreviewView: View {
    @ObservedObject var engine: VisionHandMouseEngine
    
    private let bones: [(VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName)] = [
        (.wrist, .thumbCMC), (.thumbCMC, .thumbMP), (.thumbMP, .thumbIP), (.thumbIP, .thumbTip),
        (.wrist, .indexMCP), (.indexMCP, .indexPIP), (.indexPIP, .indexDIP), (.indexDIP, .indexTip),
        (.wrist, .middleMCP), (.middleMCP, .middlePIP), (.middlePIP, .middleDIP), (.middleDIP, .middleTip),
        (.wrist, .ringMCP), (.ringMCP, .ringPIP), (.ringPIP, .ringDIP), (.ringDIP, .ringTip),
        (.wrist, .littleMCP), (.littleMCP, .littlePIP), (.littlePIP, .littleDIP), (.littleDIP, .littleTip),
        (.indexMCP, .middleMCP), (.middleMCP, .ringMCP), (.ringMCP, .littleMCP)
    ]
    
    var body: some View {
        ZStack(alignment: .bottom) {
            Color.black
            if let image = engine.handPreviewImage {
                ZStack {
                    Image(decorative: image, scale: 1.0).resizable().scaledToFit()
                    Canvas { ctx, size in
                        func pt(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * size.width, y: p.y * size.height) }
                        if engine.handCalibrationPreviewCorners.count == 4 {
                            var path = Path()
                            path.move(to: pt(engine.handCalibrationPreviewCorners[0]))
                            for i in 1...3 { path.addLine(to: pt(engine.handCalibrationPreviewCorners[i])) }
                            path.closeSubpath()
                            ctx.fill(path, with: .color(.green.opacity(0.08)))
                            ctx.stroke(path, with: .color(.green.opacity(0.7)), style: StrokeStyle(lineWidth: 1.5, dash: [5, 3]))
                        } else {
                            let guide = CGRect(x: size.width * 0.22, y: size.height * 0.20, width: size.width * 0.56, height: size.height * 0.60)
                            let path = Path(roundedRect: guide, cornerRadius: 12)
                            ctx.fill(path, with: .color(.white.opacity(0.05)))
                            ctx.stroke(path, with: .color(.green.opacity(0.75)), style: StrokeStyle(lineWidth: 1.8, dash: [5, 3]))
                        }
                        if !engine.handPreviewPrimaryJoints.isEmpty {
                            var p = Path()
                            for (a, b) in bones {
                                if let pa = engine.handPreviewPrimaryJoints[a], let pb = engine.handPreviewPrimaryJoints[b] {
                                    p.move(to: pt(pa)); p.addLine(to: pt(pb))
                                }
                            }
                            ctx.stroke(p, with: .color(.cyan), lineWidth: 2.0)
                        }
                        if let palm = engine.handPreviewPalm {
                            let c = pt(palm)
                            ctx.stroke(Path(ellipseIn: CGRect(x: c.x - 6, y: c.y - 6, width: 12, height: 12)), with: .color(.yellow), lineWidth: 1.8)
                        }
                    }
                }
            } else {
                ProgressView().controlSize(.small)
            }
            
            Text(statusText)
                .font(.caption2.weight(.medium))
                .foregroundStyle(.white)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
                .background(.black.opacity(0.65), in: Capsule())
                .padding(.bottom, 6)
        }
    }
    
    private var statusText: String {
        guard engine.isHandDetected else {
            return "请把手放在镜头绿框内"
        }
        if engine.isCalibrating {
            return "已识别手掌"
        }
        let badge = engine.handGestureBadge.trimmingCharacters(in: .whitespacesAndNewlines)
        if badge.isEmpty || badge.contains("未检测") {
            return "绿框内 · 已识别手掌"
        }
        return "绿框内 · \(badge)"
    }
}

private struct FullscreenCalibrationView: View {
    @ObservedObject var engine: VisionHandMouseEngine
    @State private var pulse = false
    
    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width, h = geo.size.height
            let inset: CGFloat = 56
            
            ZStack {
                Color.black.opacity(0.72).ignoresSafeArea()
                
                // 校准期间顶部居中显示实时摄像头与手势骨架预览
                VStack {
                    HandCameraPreviewView(engine: engine)
                        .frame(width: 280, height: 158)
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(engine.isHandDetected ? Color.green.opacity(0.85) : Color.white.opacity(0.25), lineWidth: 2)
                        )
                        .shadow(color: .black.opacity(0.45), radius: 14, y: 6)
                        .padding(.top, 48)
                    Spacer()
                }
                
                ForEach(CalibrationCorner.allCases, id: \.rawValue) { corner in
                    if case .corner(let current) = engine.calibrationStage, corner == current {
                        let px = corner.screenUV.x == 0 ? inset : (w - inset)
                        let py = corner.screenUV.y == 0 ? inset : (h - inset)
                        ZStack {
                            Circle().stroke(Color.cyan.opacity(pulse ? 0.2 : 0.8), lineWidth: 3)
                                .frame(width: pulse ? 72 : 46, height: pulse ? 72 : 46)
                            Circle().fill(Color.accentColor).frame(width: 34, height: 34)
                            Circle().fill(Color.white).frame(width: 8, height: 8)
                        }
                        .position(x: px, y: py)
                    }
                }
                
                if case .centerReady = engine.calibrationStage {
                    Circle().stroke(Color.green.opacity(pulse ? 0.2 : 0.8), lineWidth: 3)
                        .frame(width: pulse ? 76 : 50, height: pulse ? 76 : 50)
                        .position(x: w / 2, y: h / 2)
                    Circle().fill(Color.green).frame(width: 34, height: 34).position(x: w / 2, y: h / 2)
                } else if case .centerSampling(let p) = engine.calibrationStage {
                    Circle().trim(from: 0, to: CGFloat(p)).stroke(Color.green, style: StrokeStyle(lineWidth: 5, lineCap: .round))
                        .frame(width: 78, height: 78).rotationEffect(.degrees(-90)).position(x: w / 2, y: h / 2)
                }
                
                VStack(spacing: 12) {
                    if let stage = engine.calibrationStage {
                        Text("校准 \(stage.stepIndex) / 5")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.white.opacity(0.8))
                            .padding(.horizontal, 12).padding(.vertical, 4)
                            .background(.white.opacity(0.14), in: Capsule())
                        
                        Text(headline(for: stage))
                            .font(.system(size: 26, weight: .bold))
                            .foregroundStyle(.white)
                        
                        Text(engine.isHandDetected ? "已看到手掌，摆好位置按「空格键」" : "⚠️ 没看到手掌，请把手举到摄像头正前方约 40–60 厘米")
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(engine.isHandDetected ? .green : .orange)
                    }
                    
                    Button("按 Esc 取消") { engine.cancelCalibration() }
                        .buttonStyle(.plain)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.65))
                        .padding(.top, 8)
                }
                .position(x: w / 2, y: isCenterStage ? (h / 2 + 128) : (h / 2))
            }
            .onAppear {
                withAnimation(.easeInOut(duration: 0.9).repeatForever(autoreverses: true)) { pulse = true }
            }
        }
        .ignoresSafeArea()
    }
    
    private var isCenterStage: Bool {
        if case .centerReady = engine.calibrationStage { return true }
        if case .centerSampling = engine.calibrationStage { return true }
        return false
    }
    
    private func headline(for stage: CalibrationStage) -> String {
        switch stage {
        case .corner(let c): return "把手舒适移到【\(c.title)】方向"
        case .centerReady: return "把手自然停在胸前正中，按「空格键」"
        case .centerSampling(let p): return "保持手掌不动… \(Int(p * 100))%"
        }
    }
}

struct ContentView: View {
    @StateObject private var engine = VisionHandMouseEngine()
    @State private var overlayController = FullscreenCalibrationController()
    @State private var previewController = HandPreviewWindowController()
    @State private var previewWasEnabledBeforeCalibration = false
    @State private var isCalibrationOverlayVisible = false
    
    var body: some View {
        VStack(spacing: 14) {
            // 1. 顶部状态栏
            HStack(spacing: 10) {
                Circle()
                    .fill(engine.isCameraRunning ? (engine.isHandDetected ? Color.green : Color.accentColor) : Color.orange)
                    .frame(width: 10, height: 10)
                VStack(alignment: .leading, spacing: 2) {
                    Text(engine.isHandDetected ? "已识别手掌" : (engine.isCameraRunning ? "请把手放在镜头前" : engine.cameraStatusText))
                        .font(.system(size: 14, weight: .semibold))
                    Text(engine.lastActionText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                if !engine.hasAccessibilityPermission {
                    Button("开启权限") { engine.requestAccessibilityPermission() }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.small)
                }
            }
            
            // 2. 主按钮区
            HStack(spacing: 8) {
                Button {
                    engine.toggleControl(fromShortcut: false)
                } label: {
                    Label(
                        engine.isControlEnabled ? "停止控制 (双击 Esc)" : (engine.isHandCalibrated ? "启动手势控制" : "开始校准 (5步)"),
                        systemImage: engine.isControlEnabled ? "pause.fill" : (engine.isHandCalibrated ? "play.fill" : "viewfinder")
                    )
                    .fontWeight(.semibold)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(engine.isControlEnabled ? .red : .accentColor)
                .controlSize(.large)
                .disabled(!engine.isCameraRunning || engine.isCalibrating)
                
                if engine.isHandCalibrated && !engine.isCalibrating {
                    Button("重校") { engine.startFourCornerCalibration() }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                }
            }
            
            // 3. 手势速查卡片
            VStack(alignment: .leading, spacing: 8) {
                gestureRow(icon: "hand.point.up.left", title: "食指 + 拇指", desc: "轻碰左键 · 双碰右键 · 长按拖拽")
                gestureRow(icon: "arrow.up.and.down.and.arrow.left.and.right", title: "中指 + 拇指", desc: "捏住后上下 / 左右移动滑页")
                gestureRow(icon: "arrow.up.left.and.arrow.down.right", title: "双手食指", desc: "同时捏合拉远放大 / 聚拢缩小")
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            
            // 4. 常用设置
            VStack(spacing: 10) {
                Toggle("显示手势位置预览窗", isOn: $engine.showHandCameraPreview)
                    .font(.caption.weight(.medium))
                
                HStack {
                    Text("移动平滑")
                        .font(.caption).foregroundStyle(.secondary).frame(width: 56, alignment: .leading)
                    Slider(value: $engine.smoothness, in: 0.15...0.95)
                    Text("\(Int(engine.smoothness * 100))%")
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 34, alignment: .trailing)
                }
                
                HStack {
                    Text("滑动速度")
                        .font(.caption).foregroundStyle(.secondary).frame(width: 56, alignment: .leading)
                    Slider(value: $engine.scrollSpeed, in: 0.4...2.5)
                    Text(String(format: "%.1fx", engine.scrollSpeed))
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 34, alignment: .trailing)
                }
                
                Toggle("反转滑动方向", isOn: $engine.invertScroll)
                    .font(.caption)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(12)
            .background(Color(nsColor: .controlBackgroundColor), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(Color.primary.opacity(0.08), lineWidth: 1))
            
            VStack(spacing: 3) {
                Text("双击 Esc 开关 · 三击 Esc 重置居中")
                Text("建议屏幕保持约 90°，便于摄像头捕捉手部")
            }
            .font(.caption2)
            .foregroundStyle(.secondary)
            .multilineTextAlignment(.center)
        }
        .padding(16)
        .frame(width: 360)
        .fixedSize(horizontal: true, vertical: true)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear {
            engine.start()
            previewController.update(shouldShow: engine.showHandCameraPreview, engine: engine)
        }
        .onDisappear {
            overlayController.hide()
            previewController.hide()
            if isCalibrationOverlayVisible {
                isCalibrationOverlayVisible = false
                engine.showHandCameraPreview = previewWasEnabledBeforeCalibration
            }
            engine.stop()
        }
        .onChange(of: engine.showFullscreenCalibration) { _, show in
            if show {
                guard !isCalibrationOverlayVisible else { return }
                isCalibrationOverlayVisible = true
                previewWasEnabledBeforeCalibration = engine.showHandCameraPreview
                if !engine.showHandCameraPreview {
                    engine.showHandCameraPreview = true
                }
                previewController.hide()
                overlayController.show(engine: engine)
            } else {
                guard isCalibrationOverlayVisible else { return }
                isCalibrationOverlayVisible = false
                overlayController.hide()
                if engine.showHandCameraPreview != previewWasEnabledBeforeCalibration {
                    engine.showHandCameraPreview = previewWasEnabledBeforeCalibration
                }
                previewController.update(shouldShow: engine.showHandCameraPreview, engine: engine)
            }
        }
        .onChange(of: engine.showHandCameraPreview) { _, show in
            guard !isCalibrationOverlayVisible else { return }
            previewController.update(shouldShow: show, engine: engine)
        }
    }
    
    private func gestureRow(icon: String, title: String, desc: String) -> some View {
        HStack(spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(Color.accentColor)
                .frame(width: 22)
            Text(title)
                .font(.caption.weight(.semibold))
                .frame(width: 74, alignment: .leading)
            Text(desc)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

#Preview {
    ContentView()
}

