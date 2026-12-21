import SwiftUI
import AppKit
import Vision

// MARK: - 全屏手势校准引导窗口管理器
private final class KeyableOverlayWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

@MainActor
private final class FullscreenCalibrationController {
    private var window: KeyableOverlayWindow?
    
    func show(engine: VisionHandMouseEngine) {
        guard window == nil else { return }
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        
        let overlayWin = KeyableOverlayWindow(
            contentRect: screen.frame,
            styleMask: [.borderless, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        overlayWin.level = .screenSaver
        overlayWin.isOpaque = false
        overlayWin.backgroundColor = .clear
        overlayWin.hasShadow = false
        overlayWin.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        overlayWin.contentView = NSHostingView(rootView: FullscreenCalibrationView(engine: engine))
        overlayWin.setFrame(screen.frame, display: true)
        overlayWin.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        window = overlayWin
    }
    
    func hide() {
        window?.orderOut(nil)
        window = nil
    }
}

// MARK: - 独立实时骨骼监控窗口管理器
@MainActor
private final class HandPreviewWindowController: NSObject, NSWindowDelegate {
    private var window: NSWindow?
    private weak var boundEngine: VisionHandMouseEngine?
    private var isProgrammaticClose = false
    
    func update(shouldShow: Bool, engine: VisionHandMouseEngine) {
        if shouldShow {
            show(engine: engine)
        } else {
            hide()
        }
    }
    
    func show(engine: VisionHandMouseEngine) {
        boundEngine = engine
        if let existing = window {
            existing.orderFront(nil)
            return
        }
        
        let defaultSize = NSSize(width: 480, height: 312)
        let previewWin = NSWindow(
            contentRect: NSRect(origin: .zero, size: defaultSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        previewWin.title = "Vision 手势 · 实时骨骼监控"
        previewWin.minSize = NSSize(width: 340, height: 230)
        previewWin.level = .floating
        previewWin.isReleasedWhenClosed = false
        previewWin.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        previewWin.delegate = self
        
        let rootView = HandCameraPreviewWindowView(engine: engine) { [weak previewWin] isPinned in
            previewWin?.level = isPinned ? .floating : .normal
        }
        previewWin.contentView = NSHostingView(rootView: rootView)
        
        if let mainWin = NSApp.mainWindow ?? NSApp.keyWindow,
           let screenFrame = (mainWin.screen ?? NSScreen.main)?.visibleFrame {
            let gap: CGFloat = 14
            var originX = mainWin.frame.maxX + gap
            if originX + defaultSize.width > screenFrame.maxX {
                originX = max(screenFrame.minX, mainWin.frame.minX - defaultSize.width - gap)
            }
            let originY = min(
                max(mainWin.frame.maxY - defaultSize.height, screenFrame.minY),
                screenFrame.maxY - defaultSize.height
            )
            previewWin.setFrameOrigin(NSPoint(x: originX, y: originY))
        } else {
            previewWin.center()
        }
        
        previewWin.orderFront(nil)
        window = previewWin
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
        if boundEngine?.showHandCameraPreview == true {
            boundEngine?.showHandCameraPreview = false
        }
    }
}

// MARK: - 独立窗口内的实时手部摄像头与骨骼监控视图
private struct HandCameraPreviewWindowView: View {
    @ObservedObject var engine: VisionHandMouseEngine
    let onTogglePin: (Bool) -> Void
    @State private var isPinned = true
    
    private let bones: [(VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName)] = [
        (.wrist, .thumbCMC), (.thumbCMC, .thumbMP), (.thumbMP, .thumbIP), (.thumbIP, .thumbTip),
        (.wrist, .indexMCP), (.indexMCP, .indexPIP), (.indexPIP, .indexDIP), (.indexDIP, .indexTip),
        (.wrist, .middleMCP), (.middleMCP, .middlePIP), (.middlePIP, .middleDIP), (.middleDIP, .middleTip),
        (.wrist, .ringMCP), (.ringMCP, .ringPIP), (.ringPIP, .ringDIP), (.ringDIP, .ringTip),
        (.wrist, .littleMCP), (.littleMCP, .littlePIP), (.littlePIP, .littleDIP), (.littleDIP, .littleTip),
        (.indexMCP, .middleMCP), (.middleMCP, .ringMCP), (.ringMCP, .littleMCP)
    ]
    
    private var videoAspectRatio: CGFloat {
        guard let image = engine.handPreviewImage, image.height > 0 else { return 16.0 / 9.0 }
        return CGFloat(image.width) / CGFloat(image.height)
    }
    
    var body: some View {
        let isIndexPinching = engine.isIndexPinchingNow
        let isMiddlePinching = engine.isMiddlePinchingNow
        
        VStack(spacing: 0) {
            ZStack {
                Color.black
                
                if let image = engine.handPreviewImage {
                    ZStack {
                        Image(decorative: image, scale: 1.0)
                            .resizable()
                            .scaledToFit()
                        
                        Canvas { context, size in
                            func toPt(_ p: CGPoint) -> CGPoint {
                                CGPoint(x: p.x * size.width, y: p.y * size.height)
                            }
                            
                            if engine.handCalibrationPreviewCorners.count == 4 {
                                var zonePath = Path()
                                zonePath.move(to: toPt(engine.handCalibrationPreviewCorners[0]))
                                zonePath.addLine(to: toPt(engine.handCalibrationPreviewCorners[1]))
                                zonePath.addLine(to: toPt(engine.handCalibrationPreviewCorners[2]))
                                zonePath.addLine(to: toPt(engine.handCalibrationPreviewCorners[3]))
                                zonePath.closeSubpath()
                                context.fill(zonePath, with: .color(.green.opacity(0.08)))
                                context.stroke(
                                    zonePath,
                                    with: .color(.green.opacity(0.65)),
                                    style: StrokeStyle(lineWidth: 1.4, dash: [5, 3])
                                )
                            }
                            
                            if !engine.handPreviewSecondaryJoints.isEmpty {
                                var secPath = Path()
                                for (a, b) in bones {
                                    if let pa = engine.handPreviewSecondaryJoints[a],
                                       let pb = engine.handPreviewSecondaryJoints[b] {
                                        secPath.move(to: toPt(pa))
                                        secPath.addLine(to: toPt(pb))
                                    }
                                }
                                context.stroke(secPath, with: .color(.mint.opacity(0.75)), lineWidth: 2.0)
                                for (_, p) in engine.handPreviewSecondaryJoints {
                                    let sp = toPt(p)
                                    context.fill(
                                        Path(ellipseIn: CGRect(x: sp.x - 2.5, y: sp.y - 2.5, width: 5, height: 5)),
                                        with: .color(.mint)
                                    )
                                }
                            }
                            
                            if !engine.handPreviewPrimaryJoints.isEmpty {
                                var mainPath = Path()
                                for (a, b) in bones {
                                    if let pa = engine.handPreviewPrimaryJoints[a],
                                       let pb = engine.handPreviewPrimaryJoints[b] {
                                        mainPath.move(to: toPt(pa))
                                        mainPath.addLine(to: toPt(pb))
                                    }
                                }
                                context.stroke(mainPath, with: .color(.cyan.opacity(0.92)), lineWidth: 2.2)
                                
                                if let thumb = engine.handPreviewPrimaryJoints[.thumbTip] {
                                    if isIndexPinching, let idx = engine.handPreviewPrimaryJoints[.indexTip] {
                                        var p = Path()
                                        p.move(to: toPt(thumb))
                                        p.addLine(to: toPt(idx))
                                        context.stroke(p, with: .color(.orange), lineWidth: 3.4)
                                    }
                                    if isMiddlePinching, let mid = engine.handPreviewPrimaryJoints[.middleTip] {
                                        var p = Path()
                                        p.move(to: toPt(thumb))
                                        p.addLine(to: toPt(mid))
                                        context.stroke(p, with: .color(.orange), lineWidth: 3.4)
                                    }
                                }
                                
                                for (name, p) in engine.handPreviewPrimaryJoints {
                                    let sp = toPt(p)
                                    let isTip = (name == .thumbTip || name == .indexTip || name == .middleTip)
                                    let color: Color
                                    if (name == .indexTip || name == .thumbTip) && isIndexPinching {
                                        color = .orange
                                    } else if (name == .middleTip || name == .thumbTip) && isMiddlePinching {
                                        color = .orange
                                    } else if isTip {
                                        color = .green
                                    } else {
                                        color = .white
                                    }
                                    let r: CGFloat = isTip ? 5.0 : 3.0
                                    context.fill(
                                        Path(ellipseIn: CGRect(x: sp.x - r, y: sp.y - r, width: r * 2, height: r * 2)),
                                        with: .color(color)
                                    )
                                }
                            }
                            
                            if let palmCenter = engine.handPreviewPalm {
                                let sp = toPt(palmCenter)
                                let ring = Path(ellipseIn: CGRect(x: sp.x - 7, y: sp.y - 7, width: 14, height: 14))
                                context.stroke(ring, with: .color(.yellow), lineWidth: 2.0)
                                context.fill(
                                    Path(ellipseIn: CGRect(x: sp.x - 2.5, y: sp.y - 2.5, width: 5, height: 5)),
                                    with: .color(.yellow)
                                )
                            }
                        }
                    }
                    .aspectRatio(videoAspectRatio, contentMode: .fit)
                } else {
                    VStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                        Text("正在启动摄像头画面…")
                            .font(.caption)
                            .foregroundStyle(Color.white.opacity(0.75))
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            
            HStack(spacing: 10) {
                HStack(spacing: 5) {
                    Circle()
                        .fill(engine.isHandDetected ? Color.green : Color.orange)
                        .frame(width: 7, height: 7)
                    Text(engine.isHandDetected ? "绿框=校准区 · \(engine.handCameraFPS)fps→120Hz" : "未检测到手掌，请把手举入镜头")
                        .font(.caption2)
                        .foregroundStyle(Color.secondary)
                        .lineLimit(1)
                }
                
                Spacer()
                
                Text(engine.handGestureBadge)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle((isIndexPinching || isMiddlePinching) ? Color.orange : Color.secondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.06), in: Capsule())
                
                Button {
                    isPinned.toggle()
                    onTogglePin(isPinned)
                } label: {
                    Label(isPinned ? "已置顶" : "置顶", systemImage: isPinned ? "pin.fill" : "pin")
                        .font(.caption2)
                }
                .buttonStyle(.bordered)
                .tint(isPinned ? .accentColor : .secondary)
                .controlSize(.mini)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color(nsColor: .windowBackgroundColor))
        }
    }
}

// MARK: - 全屏 5 步手势四角圆点 + 居中防抖采样视图
private struct FullscreenCalibrationView: View {
    @ObservedObject var engine: VisionHandMouseEngine
    @State private var pulse = false
    
    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let insetX: CGFloat = 46
            let insetY: CGFloat = 46
            
            ZStack {
                Color.black.opacity(0.68)
                    .ignoresSafeArea()
                
                ForEach(CalibrationCorner.allCases, id: \.rawValue) { corner in
                    if isCornerVisible(corner) {
                        let isActive = isCornerActive(corner)
                        let px = corner.screenUV.x == 0 ? insetX : (w - insetX)
                        let py = corner.screenUV.y == 0 ? insetY : (h - insetY)
                        
                        cornerDotView(number: corner.rawValue + 1, isActive: isActive)
                            .position(x: px, y: py)
                            .transition(.scale(scale: 0.1).combined(with: .opacity))
                    }
                }
                
                if case .centerReady = engine.calibrationStage {
                    centerTargetView(progress: nil, accent: .green)
                        .position(x: w / 2, y: h / 2)
                        .transition(.scale.combined(with: .opacity))
                } else if case .centerSampling(let progress) = engine.calibrationStage {
                    centerTargetView(progress: progress, accent: .green)
                        .position(x: w / 2, y: h / 2)
                }
                
                VStack(spacing: 12) {
                    if let stage = engine.calibrationStage {
                        HStack(spacing: 8) {
                            Text("步骤 \(stage.stepIndex) / \(engine.totalCalibrationSteps)")
                                .font(.system(size: 13, weight: .semibold, design: .rounded))
                                .foregroundStyle(Color.white.opacity(0.75))
                                .padding(.horizontal, 12)
                                .padding(.vertical, 4)
                                .background(Color.white.opacity(0.12), in: Capsule())
                            
                            HStack(spacing: 5) {
                                Circle()
                                    .fill(engine.isHandDetected ? Color.green : Color.orange)
                                    .frame(width: 7, height: 7)
                                Text(engine.isHandDetected ? "已识别手掌" : "请把手举到镜头前")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(engine.isHandDetected ? Color.green : Color.orange)
                            }
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Color.white.opacity(0.10), in: Capsule())
                        }
                        
                        Text(headlineText(for: stage))
                            .font(.system(size: 26, weight: .bold, design: .rounded))
                            .foregroundStyle(Color.white)
                        
                        Text(detailText(for: stage))
                            .font(.system(size: 15, weight: .medium))
                            .foregroundStyle(Color.white.opacity(0.78))
                            .multilineTextAlignment(.center)
                    }
                    
                    HStack(spacing: 16) {
                        Label("空格键确认", systemImage: "space")
                        Text("·")
                        Label("平时连按 3 下 Esc 随时居中", systemImage: "scope")
                        Text("·")
                        Button("取消 (Esc)") {
                            engine.cancelCalibration()
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(Color.orange)
                    }
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.72))
                    .padding(.horizontal, 18)
                    .padding(.vertical, 9)
                    .background(Color.white.opacity(0.10), in: Capsule())
                    .padding(.top, 8)
                }
                .position(x: w / 2, y: isCenterStage ? (h / 2 + 138) : (h / 2))
            }
            .animation(.spring(response: 0.32, dampingFraction: 0.8), value: engine.calibrationStage)
            .onAppear {
                withAnimation(.easeInOut(duration: 0.95).repeatForever(autoreverses: true)) {
                    pulse = true
                }
            }
        }
        .ignoresSafeArea()
    }
    
    private var isCenterStage: Bool {
        if case .centerReady = engine.calibrationStage { return true }
        if case .centerSampling = engine.calibrationStage { return true }
        return false
    }
    
    private func isCornerVisible(_ corner: CalibrationCorner) -> Bool {
        guard case .corner(let current) = engine.calibrationStage else { return false }
        return corner.rawValue >= current.rawValue
    }
    
    private func isCornerActive(_ corner: CalibrationCorner) -> Bool {
        guard case .corner(let current) = engine.calibrationStage else { return false }
        return corner == current
    }
    
    private func cornerDotView(number: Int, isActive: Bool) -> some View {
        ZStack {
            if isActive {
                Circle()
                    .stroke(Color.cyan.opacity(pulse ? 0.15 : 0.75), lineWidth: 3)
                    .frame(width: pulse ? 68 : 44, height: pulse ? 68 : 44)
                
                Circle()
                    .fill(Color.accentColor)
                    .frame(width: 34, height: 34)
                    .shadow(color: Color.cyan.opacity(0.75), radius: 14)
                
                Circle()
                    .fill(Color.white)
                    .frame(width: 8, height: 8)
            } else {
                Circle()
                    .fill(Color.white.opacity(0.24))
                    .frame(width: 18, height: 18)
                Text("\(number)")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(Color.white.opacity(0.75))
            }
        }
    }
    
    private func centerTargetView(progress: Double?, accent: Color) -> some View {
        ZStack {
            if let progress {
                Circle()
                    .stroke(Color.white.opacity(0.20), lineWidth: 5)
                    .frame(width: 82, height: 82)
                
                Circle()
                    .trim(from: 0, to: CGFloat(progress))
                    .stroke(accent, style: StrokeStyle(lineWidth: 5, lineCap: .round))
                    .frame(width: 82, height: 82)
                    .rotationEffect(.degrees(-90))
                    .animation(.linear(duration: 0.04), value: progress)
            } else {
                Circle()
                    .stroke(accent.opacity(pulse ? 0.15 : 0.75), lineWidth: 3)
                    .frame(width: pulse ? 76 : 50, height: pulse ? 76 : 50)
            }
            
            Circle()
                .fill(accent)
                .frame(width: 36, height: 36)
                .shadow(color: accent.opacity(0.65), radius: 14)
            
            Circle()
                .fill(Color.white)
                .frame(width: 8, height: 8)
        }
    }
    
    private func headlineText(for stage: CalibrationStage) -> String {
        switch stage {
        case .corner(let c):
            return "请将手掌舒适移至【\(c.title)】区域"
        case .centerReady:
            return "请将手掌自然张开停在舒适中心"
        case .centerSampling:
            return "请保持手掌自然张开静止…"
        }
    }
    
    private func detailText(for stage: CalibrationStage) -> String {
        switch stage {
        case .corner:
            return "手肘可搭在桌面，无需大幅举手；摆到最舒服的对应角后按「空格键」，圆点消失"
        case .centerReady:
            return "按「空格键」静止采样 1.2 秒，自动建立中心对齐与手部防抖抵消基线"
        case .centerSampling(let p):
            return String(format: "正在采集手部静止微颤基线（%d%%）", Int(p * 100))
        }
    }
}

// MARK: - 主控制面板（原生简洁风格，自动跟随系统浅色/深色）
private enum SettingsTab: String, CaseIterable, Identifiable {
    case control = "移动与点击"
    case scroll = "滚动"
    case assist = "精瞄与防抖"
    var id: String { rawValue }
}

private struct CleanCard: ViewModifier {
    var highlightColor: Color? = nil
    
    func body(content: Content) -> some View {
        content
            .padding(14)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(Color(nsColor: .controlBackgroundColor))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(
                        highlightColor?.opacity(0.65) ?? Color.primary.opacity(0.08),
                        lineWidth: highlightColor == nil ? 1 : 1.5
                    )
            )
    }
}

private extension View {
    func cleanCard(highlight: Color? = nil) -> some View {
        modifier(CleanCard(highlightColor: highlight))
    }
}

struct ContentView: View {
    @StateObject private var engine = VisionHandMouseEngine()
    @State private var overlayController = FullscreenCalibrationController()
    @State private var handPreviewController = HandPreviewWindowController()
    @State private var selectedTab: SettingsTab = .control
    @State private var isHoveringCrosshair = false
    @State private var testBoxClicks = 0
    @State private var testBoxStatus = "测试区：食指单击左 / 双点右 / 长按拖"
    
    private var headerIconColor: Color {
        if !engine.isCameraRunning { return .orange }
        return engine.isHandDetected ? .green : .accentColor
    }
    
    private var headerTitle: String {
        if !engine.isCameraRunning { return engine.cameraStatusText }
        let fpsTag = engine.handCameraFPS > 0 ? " · \(engine.handCameraFPS)fps→120Hz" : ""
        if engine.isTwoHandsDetected { return "Vision 手势 (双手\(fpsTag))" }
        return engine.isHandDetected ? "Vision 手势 (已识别手掌\(fpsTag))" : "Vision 手势 (等待手掌入镜)"
    }
    
    var body: some View {
        VStack(spacing: 12) {
            headerSection
            actionSection
            previewSection
            settingsSection
            testSection
        }
        .padding(16)
        .frame(width: 456)
        .fixedSize(horizontal: true, vertical: true)
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear {
            engine.start()
            handPreviewController.update(shouldShow: engine.showHandCameraPreview, engine: engine)
        }
        .onDisappear {
            overlayController.hide()
            handPreviewController.hide()
            engine.stop()
        }
        .onReceive(engine.$showFullscreenCalibration) { shouldShow in
            if shouldShow {
                overlayController.show(engine: engine)
            } else {
                overlayController.hide()
            }
        }
        .onChange(of: engine.showHandCameraPreview) { _, shouldShow in
            handPreviewController.update(shouldShow: shouldShow, engine: engine)
        }
    }
    
    // MARK: - 1. 顶部状态卡片
    private var headerSection: some View {
        VStack(spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: "hand.tap.fill")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(headerIconColor)
                    .frame(width: 32, height: 32)
                    .background(Circle().fill(headerIconColor.opacity(0.14)))
                
                VStack(alignment: .leading, spacing: 2) {
                    Text(headerTitle)
                        .font(.system(size: 14, weight: .semibold))
                        .lineLimit(1)
                    Text(engine.isGlobalEscReady ? "2×Esc 开关 · 3×Esc 居中" : "请先开启「辅助功能」权限")
                        .font(.caption)
                        .foregroundStyle(engine.isGlobalEscReady ? Color.secondary : Color.orange)
                }
                
                Spacer()
                
                if engine.hasAccessibilityPermission {
                    Label("已授权", systemImage: "checkmark.circle.fill")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(Color.green)
                } else {
                    Button("开启权限") {
                        engine.requestAccessibilityPermission()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)
                    .controlSize(.small)
                }
            }
            
            Text("食指单击左 / 双点右 / 长按拖拽 · 中指上下滑动页面")
                .font(.caption)
                .foregroundStyle(Color.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .cleanCard()
    }
    
    // MARK: - 2. 主操作按钮区
    private var actionSection: some View {
        HStack(spacing: 8) {
            Button {
                engine.toggleControl(fromShortcut: false)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: engine.isControlEnabled ? "pause.fill" : (engine.isHandCalibrated ? "play.fill" : "viewfinder"))
                    Text(primaryButtonTitle)
                        .fontWeight(.semibold)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
            }
            .buttonStyle(.borderedProminent)
            .tint(engine.isControlEnabled ? .red : (engine.isCalibrating ? .orange : .accentColor))
            .controlSize(.large)
            .disabled(!engine.isCameraRunning || engine.isCalibrating)
            
            if engine.isCalibrating {
                Button("取消") {
                    engine.cancelCalibration()
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
            } else if engine.isHandCalibrated {
                Button("重校") {
                    engine.startFourCornerCalibration()
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
                .disabled(!engine.isCameraRunning)
                
                Button("居中") {
                    engine.recenterToScreenMiddle(fromShortcut: false)
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
                .disabled(!engine.isCameraRunning)
                .help("将鼠标与当前手位重置到中心十字（也可点击下方十字或连按 3 下 Esc）")
            }
        }
    }
    
    private var primaryButtonTitle: String {
        if let stage = engine.calibrationStage {
            switch stage {
            case .corner: return "四角校准中（按空格记录）"
            case .centerReady: return "居中按空格测防抖"
            case .centerSampling(let p): return "静止防抖采样中 \(Int(p * 100))%"
            }
        }
        if engine.isControlEnabled { return "停止控制（2×Esc）" }
        if !engine.isHandCalibrated { return "开始全屏手势校准" }
        return "启动鼠标控制"
    }
    
    // MARK: - 3. 实时预览与状态条
    private var previewSection: some View {
        VStack(spacing: 10) {
            HStack {
                Text(engine.lastActionText)
                    .font(.caption.weight(.medium))
                    .lineLimit(1)
                Spacer()
                if let stage = engine.calibrationStage {
                    switch stage {
                    case .corner(let c):
                        Button("记录\(c.title) (空格)") {
                            engine.handleCalibrationSpacePress()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.orange)
                        .controlSize(.mini)
                    case .centerReady:
                        Button("居中并测防抖 (空格)") {
                            engine.handleCalibrationSpacePress()
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.green)
                        .controlSize(.mini)
                    case .centerSampling(let p):
                        Text("采样 \(Int(p * 100))%")
                            .font(.caption.bold().monospacedDigit())
                            .foregroundStyle(Color.green)
                    }
                } else if engine.isTwoHandZooming {
                    Text("双手缩放中")
                        .font(.caption.bold())
                        .foregroundStyle(Color.mint)
                } else if engine.isHandDragging {
                    Text("长按拖拽中")
                        .font(.caption.bold())
                        .foregroundStyle(Color.orange)
                } else if engine.isHandScrolling {
                    Text(engine.scrollDirectionLabel)
                        .font(.caption.bold())
                        .foregroundStyle(Color.accentColor)
                } else if engine.isSniperActive {
                    Text("精瞄 \(Int(engine.sniperScale * 100))%")
                        .font(.caption.bold())
                        .foregroundStyle(Color.purple)
                }
            }
            
            GeometryReader { geo in
                let w = geo.size.width
                let h = geo.size.height
                let pad: CGFloat = 12
                let canRecenter = engine.isCameraRunning && engine.isHandCalibrated && !engine.isCalibrating
                
                ZStack {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.primary.opacity(0.05))
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .strokeBorder(Color.primary.opacity(0.10), lineWidth: 1)
                        )
                    
                    Button {
                        engine.recenterToScreenMiddle(fromShortcut: false)
                    } label: {
                        ZStack {
                            Circle()
                                .fill(Color.accentColor.opacity(isHoveringCrosshair && canRecenter ? 0.16 : 0.001))
                                .frame(width: 30, height: 30)
                            
                            Path { p in
                                p.move(to: CGPoint(x: 7, y: 15))
                                p.addLine(to: CGPoint(x: 23, y: 15))
                                p.move(to: CGPoint(x: 15, y: 7))
                                p.addLine(to: CGPoint(x: 15, y: 23))
                            }
                            .stroke(
                                (isHoveringCrosshair && canRecenter) ? Color.accentColor : Color.secondary.opacity(0.42),
                                lineWidth: (isHoveringCrosshair && canRecenter) ? 1.8 : 1.1
                            )
                            .frame(width: 30, height: 30)
                        }
                    }
                    .buttonStyle(.plain)
                    .disabled(!canRecenter)
                    .onHover { hovering in
                        isHoveringCrosshair = hovering
                    }
                    .help("点击十字将鼠标重置居中（也可全局连按 3 下 Esc）")
                    .position(x: w / 2, y: h / 2)
                    
                    ForEach(CalibrationCorner.allCases, id: \.rawValue) { corner in
                        let px = pad + CGFloat(corner.screenUV.x) * (w - pad * 2)
                        let py = pad + CGFloat(corner.screenUV.y) * (h - pad * 2)
                        let isCurrent = engine.calibrationStage == .corner(corner)
                        let isDone = isCornerCompleted(corner)
                        
                        Circle()
                            .fill(isCurrent ? Color.orange : (isDone ? Color.green : Color.secondary.opacity(0.25)))
                            .frame(width: isCurrent ? 16 : 10, height: isCurrent ? 16 : 10)
                            .overlay(
                                Text("\(corner.rawValue + 1)")
                                    .font(.system(size: 8, weight: .bold))
                                    .foregroundStyle(Color.white)
                            )
                            .position(x: px, y: py)
                    }
                    
                    if case .centerReady = engine.calibrationStage {
                        Circle()
                            .fill(Color.green)
                            .frame(width: 16, height: 16)
                            .position(x: w / 2, y: h / 2)
                    } else if case .centerSampling(let p) = engine.calibrationStage {
                        ZStack {
                            Circle()
                                .trim(from: 0, to: CGFloat(p))
                                .stroke(Color.green, lineWidth: 3)
                                .frame(width: 28, height: 28)
                                .rotationEffect(.degrees(-90))
                            Circle()
                                .fill(Color.green)
                                .frame(width: 12, height: 12)
                        }
                        .position(x: w / 2, y: h / 2)
                    }
                    
                    if engine.isHandCalibrated && !engine.isCalibrating {
                        let rx = pad + engine.previewUV.x * (w - pad * 2)
                        let ry = pad + engine.previewUV.y * (h - pad * 2)
                        let dotColor: Color = engine.isHandDragging
                            ? .orange
                            : (engine.isTwoHandZooming ? .mint : (engine.isSniperActive ? .purple : (engine.isScrollingNow ? .cyan : .accentColor)))
                        Circle()
                            .fill(dotColor)
                            .frame(width: 11, height: 11)
                            .overlay(Circle().strokeBorder(Color(nsColor: .controlBackgroundColor), lineWidth: 2))
                            .position(x: rx, y: ry)
                            .allowsHitTesting(false)
                    }
                }
            }
            .frame(height: 80)
            
            HStack(spacing: 8) {
                Label("食指单左/双右/长按拖 · 中指滑页", systemImage: "hand.pinch")
                    .font(.caption2)
                    .foregroundStyle(Color.secondary)
                Spacer()
                Text(engine.handGestureBadge)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(engine.isHandDragging ? Color.orange : (engine.isHandScrolling ? Color.accentColor : Color.secondary))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 2)
                    .background(Color.primary.opacity(0.06), in: Capsule())
            }
        }
        .cleanCard(
            highlight: engine.isHandDragging
                ? .orange
                : (engine.isCalibrating ? .orange : (engine.isTwoHandZooming ? .mint : (engine.isSniperActive ? .purple : (engine.isScrollingNow ? .accentColor : nil))))
        )
    }
    
    private func isCornerCompleted(_ corner: CalibrationCorner) -> Bool {
        guard let stage = engine.calibrationStage else {
            return engine.isHandCalibrated
        }
        switch stage {
        case .corner(let current): return corner.rawValue < current.rawValue
        case .centerReady, .centerSampling: return true
        }
    }
    
    // MARK: - 4. 简洁设置区
    private var settingsSection: some View {
        VStack(spacing: 12) {
            Picker("设置分组", selection: $selectedTab) {
                ForEach(SettingsTab.allCases) { tab in
                    Text(tab.rawValue).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            
            Group {
                switch selectedTab {
                case .control: visionHandControlSettings
                case .scroll:  visionHandScrollSettings
                case .assist:  assistSettings
                }
            }
            .frame(minHeight: 186, alignment: .top)
        }
        .cleanCard()
    }
    
    private var visionHandControlSettings: some View {
        VStack(spacing: 11) {
            HStack {
                Text("Vision Pro 触碰监视")
                    .font(.caption.weight(.medium))
                Spacer()
                if engine.isCameraRunning {
                    Toggle("独立骨骼窗口", isOn: $engine.showHandCameraPreview)
                        .toggleStyle(.switch)
                        .controlSize(.mini)
                        .font(.caption2)
                } else {
                    Button(engine.cameraStatusText) {
                        engine.requestCameraPermissionOrOpenSettings()
                    }
                    .buttonStyle(.bordered)
                    .tint(.orange)
                    .controlSize(.mini)
                }
            }
            
            HStack(spacing: 10) {
                pinchMeterBar(
                    title: "食指 → 左/右击/长按拖",
                    closeness: engine.indexPinchCloseness,
                    trigger: engine.liveIndexTriggerCloseness,
                    isActive: engine.isIndexPinchingNow,
                    activeLabel: engine.isHandDragging ? "拖拽中" : "已触碰"
                )
                pinchMeterBar(
                    title: "中指 → 上下滑动页面",
                    closeness: engine.middlePinchCloseness,
                    trigger: engine.liveMiddleTriggerCloseness,
                    isActive: engine.isMiddlePinchingNow,
                    activeLabel: engine.isHandScrolling ? "滑动中" : "已触碰"
                )
            }
            
            sliderRow(
                title: "食指双点间隔",
                valueText: String(format: "%.2fs", engine.handDoublePinchWindow),
                value: $engine.handDoublePinchWindow,
                range: 0.20...0.55
            )
            
            sliderRow(
                title: "光标防抖平滑",
                valueText: "\(Int(engine.smoothness * 100))%",
                value: $engine.smoothness,
                range: 0.10...0.95
            )
            
            HStack(spacing: 14) {
                Toggle("双手食指缩放 (⌘±)", isOn: $engine.handTwoHandZoomEnabled)
                Toggle("防抖抵消", isOn: $engine.antiJitterEnabled)
                Spacer(minLength: 0)
            }
            .font(.caption)
        }
    }
    
    private func pinchMeterBar(
        title: String,
        closeness: Double,
        trigger: Double,
        isActive: Bool,
        activeLabel: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(isActive ? Color.orange : Color.secondary)
                Spacer()
                Text(isActive ? activeLabel : "\(Int(closeness * 100))%")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(isActive ? Color.orange : Color.secondary)
            }
            
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color.primary.opacity(0.08))
                    Capsule()
                        .fill(isActive ? Color.orange : Color.accentColor)
                        .frame(width: geo.size.width * min(max(closeness, 0), 1))
                        .animation(.linear(duration: 0.03), value: closeness)
                    Rectangle()
                        .fill(Color.red)
                        .frame(width: 2)
                        .offset(x: geo.size.width * min(max(trigger, 0), 1))
                }
            }
            .frame(height: 7)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(isActive ? Color.orange.opacity(0.10) : Color.primary.opacity(0.04))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(isActive ? Color.orange.opacity(0.7) : Color.primary.opacity(0.08), lineWidth: 1)
        )
    }
    
    private var visionHandScrollSettings: some View {
        VStack(spacing: 14) {
            HStack {
                Toggle("启用中指上下滑动页面", isOn: $engine.scrollEnabled)
                    .font(.caption.weight(.medium))
                Spacer()
                Toggle("反转方向", isOn: $engine.invertScroll)
                    .font(.caption)
                    .disabled(!engine.scrollEnabled)
            }
            
            sliderRow(
                title: "滑动页面速度",
                valueText: String(format: "%.1fx", engine.scrollSpeed),
                value: $engine.scrollSpeed,
                range: 0.3...2.5
            )
            .disabled(!engine.scrollEnabled)
            
            Text("中指与拇指触碰并上下移动即可滑动页面（120Hz 平滑插值，期间光标随手掌同步移动，松手不闪跳）；食指单击左键、快速双点右键、长按移动拖拽。")
                .font(.caption)
                .foregroundStyle(Color.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
    
    private var assistSettings: some View {
        VStack(spacing: 10) {
            HStack {
                Toggle("校准数据自动抵消抖动", isOn: $engine.antiJitterEnabled)
                    .font(.caption)
                Spacer()
                if engine.currentJitterBaselinePx > 0 {
                    Text(String(format: "实测基线 %.1fpx", engine.currentJitterBaselinePx))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(Color.secondary)
                }
            }
            
            HStack {
                Toggle("触碰防偏时光倒流", isOn: $engine.timeTravelEnabled)
                    .font(.caption)
                Slider(value: $engine.timeTravelMs, in: 40...160, step: 5)
                    .disabled(!engine.timeTravelEnabled)
                Text("\(Int(engine.timeTravelMs))ms")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(Color.secondary)
                    .frame(width: 38, alignment: .trailing)
            }
            
            Divider()
            
            VStack(spacing: 8) {
                HStack {
                    Toggle("按住按键降速精瞄", isOn: $engine.sniperEnabled)
                        .font(.caption.weight(.medium))
                    Spacer()
                    Text(engine.isSniperActive ? "精瞄中" : "速度 \(Int(engine.sniperScale * 100))%")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(engine.isSniperActive ? Color.purple : Color.secondary)
                }
                
                HStack(spacing: 8) {
                    Text("触发按键")
                        .font(.caption)
                        .foregroundStyle(Color.secondary)
                    Spacer()
                    ForEach(SniperKey.allCases) { key in
                        let selected = engine.sniperKey == key
                        Button(key.rawValue) {
                            engine.sniperKey = key
                        }
                        .buttonStyle(.bordered)
                        .tint(selected ? .purple : .secondary)
                        .controlSize(.small)
                        .disabled(!engine.sniperEnabled)
                    }
                }
                
                sliderRow(
                    title: "精瞄速度比",
                    valueText: "\(Int(engine.sniperScale * 100))%",
                    value: $engine.sniperScale,
                    range: 0.10...0.45
                )
                .disabled(!engine.sniperEnabled)
            }
        }
    }
    
    private func sliderRow(
        title: String,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double? = nil
    ) -> some View {
        HStack(spacing: 10) {
            Text(title)
                .font(.caption)
                .foregroundStyle(Color.secondary)
                .frame(width: 78, alignment: .leading)
            if let step {
                Slider(value: value, in: range, step: step)
            } else {
                Slider(value: value, in: range)
            }
            Text(valueText)
                .font(.caption.monospacedDigit())
                .foregroundStyle(Color.secondary)
                .frame(width: 46, alignment: .trailing)
        }
    }
    
    // MARK: - 5. 测试区
    private var testSection: some View {
        HStack(spacing: 10) {
            VStack(spacing: 4) {
                Text(testBoxStatus)
                    .font(.caption.weight(.medium))
                    .multilineTextAlignment(.center)
                Text("左键 \(engine.leftClickCount) · 右键 \(engine.rightClickCount)")
                    .font(.caption2)
                    .foregroundStyle(Color.secondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(8)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(Color.primary.opacity(0.04))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.14), style: StrokeStyle(lineWidth: 1, dash: [4]))
            )
            .onTapGesture {
                testBoxClicks += 1
                testBoxStatus = "收到左键点击（\(testBoxClicks)）"
            }
            .contextMenu {
                Button("成功触发右键菜单") { testBoxStatus = "已触发右键菜单" }
                Button("清零") { testBoxClicks = 0 }
            }
            
            ScrollView {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(1...24, id: \.self) { idx in
                        Text("滚动测试行 #\(idx)")
                            .font(.caption2)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(
                                RoundedRectangle(cornerRadius: 6, style: .continuous)
                                    .fill(Color.primary.opacity(0.05))
                            )
                    }
                }
                .padding(6)
            }
            .frame(width: 156)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(Color.primary.opacity(0.04))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(Color.primary.opacity(0.08), lineWidth: 1)
            )
        }
        .frame(height: 86)
        .cleanCard()
    }
}

#Preview {
    ContentView()
}

