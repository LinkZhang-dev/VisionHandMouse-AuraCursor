import Foundation
import CoreGraphics
import CoreVideo
import CoreImage
import CoreMedia
import AppKit
import ApplicationServices
import AVFoundation
import Vision
import Combine
import simd

/// 四角校准顺序：左上 -> 左下 -> 右下 -> 右上
enum CalibrationCorner: Int, CaseIterable {
    case topLeft = 0
    case bottomLeft = 1
    case bottomRight = 2
    case topRight = 3
    
    var title: String {
        switch self {
        case .topLeft: return "左上角"
        case .bottomLeft: return "左下角"
        case .bottomRight: return "右下角"
        case .topRight: return "右上角"
        }
    }
    
    var screenUV: simd_double2 {
        switch self {
        case .topLeft:     return simd_double2(0, 0)
        case .bottomLeft:  return simd_double2(0, 1)
        case .bottomRight: return simd_double2(1, 1)
        case .topRight:    return simd_double2(1, 0)
        }
    }
}

/// 校准阶段：四角依次标定 -> 中心居中就绪 -> 1.2秒静止防抖采样
enum CalibrationStage: Equatable {
    case corner(CalibrationCorner)
    case centerReady
    case centerSampling(Double)
    
    var stepIndex: Int {
        switch self {
        case .corner(let c): return c.rawValue + 1
        case .centerReady, .centerSampling: return 5
        }
    }
}

/// 狙击精瞄辅助按键选项
enum SniperKey: String, CaseIterable, Identifiable {
    case option = "Option ⌥"
    case shift = "Shift ⇧"
    case fn = "Fn"
    
    var id: String { rawValue }
    
    func isPressed(in flags: CGEventFlags) -> Bool {
        switch self {
        case .option: return flags.contains(.maskAlternate)
        case .shift:  return flags.contains(.maskShift)
        case .fn:     return flags.contains(.maskSecondaryFn)
        }
    }
}

/// 2D 透视投影矩阵求解器
private enum HomographySolver {
    static func solve(src: [simd_double2], dst: [simd_double2]) -> simd_double3x3? {
        guard src.count == 4, dst.count == 4 else { return nil }
        var a = Array(repeating: Array(repeating: 0.0, count: 9), count: 8)
        for i in 0..<4 {
            let x = src[i].x, y = src[i].y
            let u = dst[i].x, v = dst[i].y
            let r1 = i * 2
            let r2 = r1 + 1
            a[r1] = [x, y, 1, 0, 0, 0, -x * u, -y * u, u]
            a[r2] = [0, 0, 0, x, y, 1, -x * v, -y * v, v]
        }
        
        for col in 0..<8 {
            var pivot = col
            for row in (col + 1)..<8 {
                if abs(a[row][col]) > abs(a[pivot][col]) { pivot = row }
            }
            guard abs(a[pivot][col]) > 1e-9 else { return nil }
            if pivot != col { a.swapAt(col, pivot) }
            
            let div = a[col][col]
            for j in col..<9 { a[col][j] /= div }
            
            for row in 0..<8 where row != col {
                let factor = a[row][col]
                if abs(factor) > 1e-12 {
                    for j in col..<9 { a[row][j] -= factor * a[col][j] }
                }
            }
        }
        
        let h = (0..<8).map { a[$0][8] }
        return simd_double3x3(rows: [
            simd_double3(h[0], h[1], h[2]),
            simd_double3(h[3], h[4], h[5]),
            simd_double3(h[6], h[7], 1.0)
        ])
    }
}

// MARK: - 后台手部骨骼视觉采集（显式 nonisolated，兼容默认 MainActor 隔离）

nonisolated private struct HandSample: Sendable {
    let hasPrimaryHand: Bool
    let isBridged: Bool
    let primaryPalm: simd_double2
    let primaryIndexRatio: Double
    let primaryMiddleRatio: Double
    let palmTiltCompression: Double
    let hasSecondaryHand: Bool
    let secondaryPalm: simd_double2
    let secondaryIndexRatio: Double
    let timestamp: Date
}

nonisolated struct CameraPreviewFrame: @unchecked Sendable {
    let image: CGImage
    let primaryJoints: [VNHumanHandPoseObservation.JointName: CGPoint]
    let secondaryJoints: [VNHumanHandPoseObservation.JointName: CGPoint]
    let primaryPalm: CGPoint?
}

nonisolated private struct ParsedHand {
    let palm: simd_double2
    let scale: Double
    let tiltCompression: Double
    let indexRatio: Double?
    let middleRatio: Double?
    let coreJoints: [VNHumanHandPoseObservation.JointName: (pos: simd_double2, conf: Double)]
    let joints: [VNHumanHandPoseObservation.JointName: CGPoint]
}

/// 高帧率手部摄像头视觉服务：解锁高帧率 + 复用 Vision 请求 + 抗倾角透视补偿 + 关节遮挡防断触
nonisolated private final class HandCameraService: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.visionhandmouse.camera.session")
    private let visionQueue = DispatchQueue(label: "com.visionhandmouse.camera.vision", qos: .userInteractive)
    private let ciContext = CIContext(options: nil)
    
    private let handPoseRequest = VNDetectHumanHandPoseRequest()
    
    private let stateLock = NSLock()
    private var _previewEnabled: Bool = false
    private var _maxHandCount: Int = 2
    
    // 以下追踪状态仅在 visionQueue 串行访问
    private var lastPrimaryPalm: simd_double2?
    private var runningHandScale: Double?
    private var lastCoreOffsets: [VNHumanHandPoseObservation.JointName: simd_double2] = [:]
    private var lastValidIndexRatio: Double = 0.65
    private var lastValidMiddleRatio: Double = 0.65
    private var lastValidTilt: Double = 1.0
    private var lastValidIndexTime: Date = .distantPast
    private var lastValidMiddleTime: Date = .distantPast
    private var lastHandDetectedTime: Date = .distantPast
    private var pendingJumpCandidate: simd_double2?
    private var lastPreviewEmitTime: CFAbsoluteTime = 0
    
    private var isConfigured = false
    private var isConnectionMirrored = false
    
    var onHandSample: (@Sendable (HandSample) -> Void)?
    var onPreviewFrame: (@Sendable (CameraPreviewFrame) -> Void)?
    var onStatusChange: (@Sendable (String, Bool) -> Void)?
    
    func setPreviewEnabled(_ enabled: Bool) {
        stateLock.lock()
        _previewEnabled = enabled
        stateLock.unlock()
    }
    
    func setMaxHandCount(_ count: Int) {
        stateLock.lock()
        _maxHandCount = max(1, min(count, 2))
        stateLock.unlock()
    }
    
    private func isPreviewEnabled() -> Bool {
        stateLock.lock()
        let p = _previewEnabled
        stateLock.unlock()
        return p
    }
    
    private func currentMaxHandCount() -> Int {
        stateLock.lock()
        let c = _maxHandCount
        stateLock.unlock()
        return c
    }
    
    func start() {
        let desc = Bundle.main.object(forInfoDictionaryKey: "NSCameraUsageDescription") as? String
        guard let desc, !desc.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            onStatusChange?("请在 Xcode Info 填写摄像头权限说明", false)
            return
        }
        
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            startSessionOnQueue()
        case .notDetermined:
            onStatusChange?("等待摄像头授权…", false)
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                if granted {
                    self.startSessionOnQueue()
                } else {
                    self.onStatusChange?("未授予摄像头权限", false)
                }
            }
        case .denied, .restricted:
            onStatusChange?("请在系统设置开启摄像头权限", false)
        @unknown default:
            onStatusChange?("摄像头不可用", false)
        }
    }
    
    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
            self.onStatusChange?("摄像头已暂停", false)
        }
    }
    
    private func startSessionOnQueue() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if !self.isConfigured {
                guard self.configureSession() else { return }
                self.isConfigured = true
            }
            if !self.session.isRunning {
                self.session.startRunning()
            }
            self.onStatusChange?("摄像头追踪中", true)
        }
    }
    
    private func configureSession() -> Bool {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        
        guard let device = AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            onStatusChange?("未找到可用摄像头", false)
            return false
        }
        session.addInput(input)
        
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: visionQueue)
        
        guard session.canAddOutput(output) else {
            onStatusChange?("无法启动视频输出", false)
            return false
        }
        session.addOutput(output)
        
        if let connection = output.connection(with: .video) {
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = true
                isConnectionMirrored = true
            } else {
                isConnectionMirrored = false
            }
        }
        
        if !configureHighFPSFormat(for: device) {
            if session.canSetSessionPreset(.vga640x480) {
                session.sessionPreset = .vga640x480
            } else {
                session.sessionPreset = .medium
            }
        }
        return true
    }
    
    private func configureHighFPSFormat(for device: AVCaptureDevice) -> Bool {
        var bestFormat: AVCaptureDevice.Format?
        var bestRange: AVFrameRateRange?
        var bestScore: Double = -1.0
        
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            let w = Int(dims.width)
            let h = Int(dims.height)
            guard w >= 480 && w <= 1280 && h >= 360 else { continue }
            
            for range in format.videoSupportedFrameRateRanges {
                let fps = min(range.maxFrameRate, 60.0)
                var score = fps * 100.0
                if w >= 640 && w <= 960 {
                    score += 25.0
                } else if w == 1280 {
                    score += 10.0
                }
                if score > bestScore {
                    bestScore = score
                    bestFormat = format
                    bestRange = range
                }
            }
        }
        
        guard let bestFormat, let bestRange else { return false }
        do {
            try device.lockForConfiguration()
            device.activeFormat = bestFormat
            let cap60 = CMTime(value: 1, timescale: 60)
            let clampedMin = CMTimeMaximum(cap60, bestRange.minFrameDuration)
            let safeDuration = CMTimeMinimum(clampedMin, bestRange.maxFrameDuration)
            device.activeVideoMinFrameDuration = safeDuration
            device.activeVideoMaxFrameDuration = safeDuration
            device.unlockForConfiguration()
            return true
        } catch {
            return false
        }
    }
    
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        runHandPoseDetection(pixelBuffer: pixelBuffer)
    }
    
    private func runHandPoseDetection(pixelBuffer: CVPixelBuffer) {
        handPoseRequest.maximumHandCount = currentMaxHandCount()
        
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([handPoseRequest])
        } catch {
            return
        }
        
        let now = Date()
        let observations = handPoseRequest.results ?? []
        let coreNames: [VNHumanHandPoseObservation.JointName] = [
            .wrist, .thumbCMC, .indexMCP, .middleMCP, .ringMCP, .littleMCP
        ]
        var parsed: [ParsedHand] = []
        
        for obs in observations {
            guard let pts = try? obs.recognizedPoints(.all) else { continue }
            
            func ptWithConf(_ name: VNHumanHandPoseObservation.JointName, minConf: Float = 0.12) -> (pos: simd_double2, conf: Double)? {
                guard let p = pts[name], p.confidence >= minConf else { return nil }
                let x = isConnectionMirrored ? Double(p.location.x) : (1.0 - Double(p.location.x))
                let y = 1.0 - Double(p.location.y)
                return (simd_double2(x, y), Double(p.confidence))
            }
            
            func pt(_ name: VNHumanHandPoseObservation.JointName, minConf: Float = 0.12) -> simd_double2? {
                ptWithConf(name, minConf: minConf)?.pos
            }
            
            var coreMap: [VNHumanHandPoseObservation.JointName: (pos: simd_double2, conf: Double)] = [:]
            for name in coreNames {
                if let jc = ptWithConf(name, minConf: 0.12) {
                    coreMap[name] = jc
                }
            }
            
            let palm: simd_double2
            if coreMap.count >= 2 {
                var wSum = 0.0
                var pSum = simd_double2(0, 0)
                for (_, jc) in coreMap {
                    let w = max(jc.conf, 0.12)
                    pSum += jc.pos * w
                    wSum += w
                }
                palm = pSum / max(wSum, 1e-6)
            } else {
                var wSum = 0.0
                var pSum = simd_double2(0, 0)
                var count = 0
                for (_, p) in pts where p.confidence >= 0.14 {
                    let x = isConnectionMirrored ? Double(p.location.x) : (1.0 - Double(p.location.x))
                    let y = 1.0 - Double(p.location.y)
                    let w = Double(p.confidence)
                    pSum += simd_double2(x, y) * w
                    wSum += w
                    count += 1
                }
                guard count >= 2 else { continue }
                palm = pSum / max(wSum, 1e-6)
            }
            
            var scaleCues: [Double] = []
            var palmLenCue: Double?
            var palmWidthCue: Double?
            
            if let w = pt(.wrist), let m = pt(.middleMCP) {
                let d = simd_length(m - w)
                scaleCues.append(d)
                palmLenCue = d
            }
            if let w = pt(.wrist), let idx = pt(.indexMCP) {
                let d = simd_length(idx - w) * 1.04
                scaleCues.append(d)
                if palmLenCue == nil { palmLenCue = d }
            }
            if let idx = pt(.indexMCP), let lit = pt(.littleMCP) {
                let d = simd_length(lit - idx) * 1.38
                scaleCues.append(d)
                palmWidthCue = d
            }
            if let idx = pt(.indexMCP), let rng = pt(.ringMCP) {
                let d = simd_length(rng - idx) * 1.92
                scaleCues.append(d)
                if palmWidthCue == nil { palmWidthCue = d }
            }
            if let idx = pt(.indexMCP), let pip = pt(.indexPIP) {
                scaleCues.append(simd_length(pip - idx) * 2.25)
            }
            if let mid = pt(.middleMCP), let pip = pt(.middlePIP) {
                scaleCues.append(simd_length(pip - mid) * 2.10)
            }
            if let th0 = pt(.thumbCMC), let th1 = pt(.thumbMP) {
                scaleCues.append(simd_length(th1 - th0) * 2.35)
            }
            
            let rawScale = max(scaleCues.max() ?? 0.14, 0.045)
            let tiltCompression: Double
            if let l = palmLenCue, let w = palmWidthCue, max(l, w) > 0.02 {
                tiltCompression = min(max(min(l, w) / max(l, w), 0.35), 1.0)
            } else {
                tiltCompression = 0.72
            }
            
            let thumbPoint: (pos: simd_double2, factor: Double)? = {
                if let t = pt(.thumbTip, minConf: 0.13) { return (t, 1.0) }
                if let ip = pt(.thumbIP, minConf: 0.15) { return (ip, 0.84) }
                return nil
            }()
            let indexPoint: (pos: simd_double2, factor: Double)? = {
                if let i = pt(.indexTip, minConf: 0.13) { return (i, 1.0) }
                if let dip = pt(.indexDIP, minConf: 0.15) { return (dip, 0.86) }
                return nil
            }()
            let middlePoint: (pos: simd_double2, factor: Double)? = {
                if let m = pt(.middleTip, minConf: 0.13) { return (m, 1.0) }
                if let dip = pt(.middleDIP, minConf: 0.15) { return (dip, 0.86) }
                return nil
            }()
            
            let effectiveScale = runningHandScale.map { max(rawScale, $0 * 0.80) } ?? rawScale
            
            let idxRatio: Double? = {
                guard let t = thumbPoint, let i = indexPoint else { return nil }
                return (simd_length(t.pos - i.pos) * t.factor * i.factor) / effectiveScale
            }()
            let midRatio: Double? = {
                guard let t = thumbPoint, let m = middlePoint else { return nil }
                return (simd_length(t.pos - m.pos) * t.factor * m.factor) / effectiveScale
            }()
            
            var jointMap: [VNHumanHandPoseObservation.JointName: CGPoint] = [:]
            if isPreviewEnabled() {
                for (name, p) in pts where p.confidence >= 0.16 {
                    let x = isConnectionMirrored ? Double(p.location.x) : (1.0 - Double(p.location.x))
                    let y = 1.0 - Double(p.location.y)
                    jointMap[name] = CGPoint(x: x, y: y)
                }
            }
            
            parsed.append(ParsedHand(
                palm: palm,
                scale: rawScale,
                tiltCompression: tiltCompression,
                indexRatio: idxRatio,
                middleRatio: midRatio,
                coreJoints: coreMap,
                joints: jointMap
            ))
        }
        
        guard !parsed.isEmpty else {
            if let lastPalm = lastPrimaryPalm, now.timeIntervalSince(lastHandDetectedTime) <= 0.22 {
                onHandSample?(HandSample(
                    hasPrimaryHand: true,
                    isBridged: true,
                    primaryPalm: lastPalm,
                    primaryIndexRatio: lastValidIndexRatio,
                    primaryMiddleRatio: lastValidMiddleRatio,
                    palmTiltCompression: lastValidTilt,
                    hasSecondaryHand: false,
                    secondaryPalm: .zero,
                    secondaryIndexRatio: 1.0,
                    timestamp: now
                ))
            } else {
                onHandSample?(HandSample(
                    hasPrimaryHand: false,
                    isBridged: false,
                    primaryPalm: .zero,
                    primaryIndexRatio: 1.0,
                    primaryMiddleRatio: 1.0,
                    palmTiltCompression: 1.0,
                    hasSecondaryHand: false,
                    secondaryPalm: .zero,
                    secondaryIndexRatio: 1.0,
                    timestamp: now
                ))
                if now.timeIntervalSince(lastHandDetectedTime) > 0.65 {
                    lastPrimaryPalm = nil
                    lastCoreOffsets.removeAll()
                }
            }
            emitPreviewIfNeeded(pixelBuffer: pixelBuffer, primary: nil, secondary: nil, stabilizedPalm: lastPrimaryPalm)
            return
        }
        
        let primaryIndex: Int
        if parsed.count == 1 {
            primaryIndex = 0
        } else if let prev = lastPrimaryPalm {
            let d0 = simd_length(parsed[0].palm - prev)
            let d1 = simd_length(parsed[1].palm - prev)
            primaryIndex = (d0 <= d1) ? 0 : 1
        } else {
            primaryIndex = parsed[0].scale >= parsed[1].scale ? 0 : 1
        }
        
        let primary = parsed[primaryIndex]
        let secondary: ParsedHand? = parsed.count > 1 ? parsed[1 - primaryIndex] : nil
        
        var stablePalm = primary.palm
        if primary.coreJoints.count >= 2 && !lastCoreOffsets.isEmpty {
            var estSum = simd_double2(0, 0)
            var wSum = 0.0
            for (name, jc) in primary.coreJoints {
                if let knownOffset = lastCoreOffsets[name] {
                    let w = max(jc.conf, 0.15)
                    estSum += (jc.pos - knownOffset) * w
                    wSum += w
                }
            }
            if wSum > 0.2 {
                let offsetEst = estSum / wSum
                let compWeight = primary.coreJoints.count >= 5 ? 0.25 : 0.72
                stablePalm = primary.palm * (1.0 - compWeight) + offsetEst * compWeight
            }
        }
        
        if let prev = lastPrimaryPalm, now.timeIntervalSince(lastHandDetectedTime) < 0.20 {
            let jumpDist = simd_length(stablePalm - prev)
            if jumpDist > 0.24 {
                if let cand = pendingJumpCandidate, simd_length(stablePalm - cand) < 0.10 {
                    pendingJumpCandidate = nil
                } else {
                    pendingJumpCandidate = stablePalm
                    stablePalm = prev
                }
            } else {
                pendingJumpCandidate = nil
            }
        }
        
        if primary.coreJoints.count >= 4 {
            for (name, jc) in primary.coreJoints {
                let curOffset = jc.pos - stablePalm
                if let old = lastCoreOffsets[name] {
                    lastCoreOffsets[name] = old * 0.82 + curOffset * 0.18
                } else {
                    lastCoreOffsets[name] = curOffset
                }
            }
        }
        
        if let prevScale = runningHandScale {
            let alpha = primary.scale >= prevScale ? 0.22 : 0.06
            runningHandScale = prevScale * (1.0 - alpha) + primary.scale * alpha
        } else {
            runningHandScale = primary.scale
        }
        
        let resolvedIdxRatio: Double
        if let r = primary.indexRatio {
            resolvedIdxRatio = r
            lastValidIndexRatio = r
            lastValidIndexTime = now
        } else if now.timeIntervalSince(lastValidIndexTime) <= 0.19 {
            resolvedIdxRatio = lastValidIndexRatio
        } else {
            resolvedIdxRatio = 0.85
        }
        
        let resolvedMidRatio: Double
        if let r = primary.middleRatio {
            resolvedMidRatio = r
            lastValidMiddleRatio = r
            lastValidMiddleTime = now
        } else if now.timeIntervalSince(lastValidMiddleTime) <= 0.19 {
            resolvedMidRatio = lastValidMiddleRatio
        } else {
            resolvedMidRatio = 0.85
        }
        
        lastPrimaryPalm = stablePalm
        lastValidTilt = primary.tiltCompression
        lastHandDetectedTime = now
        
        onHandSample?(HandSample(
            hasPrimaryHand: true,
            isBridged: false,
            primaryPalm: stablePalm,
            primaryIndexRatio: resolvedIdxRatio,
            primaryMiddleRatio: resolvedMidRatio,
            palmTiltCompression: primary.tiltCompression,
            hasSecondaryHand: secondary != nil,
            secondaryPalm: secondary?.palm ?? .zero,
            secondaryIndexRatio: secondary?.indexRatio ?? 1.0,
            timestamp: now
        ))
        
        emitPreviewIfNeeded(pixelBuffer: pixelBuffer, primary: primary, secondary: secondary, stabilizedPalm: stablePalm)
    }
    
    private func emitPreviewIfNeeded(
        pixelBuffer: CVPixelBuffer,
        primary: ParsedHand?,
        secondary: ParsedHand?,
        stabilizedPalm: simd_double2?
    ) {
        guard isPreviewEnabled(), let onPreviewFrame else { return }
        let nowSec = CFAbsoluteTimeGetCurrent()
        guard nowSec - lastPreviewEmitTime >= 0.05 else { return }
        lastPreviewEmitTime = nowSec
        
        guard let cgImage = makePreviewCGImage(from: pixelBuffer, needsMirror: !isConnectionMirrored) else { return }
        let palmPt = stabilizedPalm.map { CGPoint(x: $0.x, y: $0.y) }
        onPreviewFrame(CameraPreviewFrame(
            image: cgImage,
            primaryJoints: primary?.joints ?? [:],
            secondaryJoints: secondary?.joints ?? [:],
            primaryPalm: palmPt
        ))
    }
    
    private func makePreviewCGImage(from pixelBuffer: CVPixelBuffer, needsMirror: Bool) -> CGImage? {
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = ciImage.extent
        guard extent.width > 0, extent.height > 0 else { return nil }
        let targetWidth: CGFloat = 480
        let scale = min(targetWidth / extent.width, 1.0)
        var transformed = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        if needsMirror {
            transformed = transformed.transformed(by: CGAffineTransform(scaleX: -1, y: 1))
        }
        return ciContext.createCGImage(transformed, from: transformed.extent)
    }
}

/// 本地持久化配置模型
private struct SavedHandSettings: Codable {
    var scrollEnabled: Bool?
    var scrollSpeed: Double?
    var invertScroll: Bool?
    
    var timeTravelEnabled: Bool?
    var timeTravelMs: Double?
    var sniperEnabled: Bool?
    var sniperKeyRaw: String?
    var sniperScale: Double?
    var antiJitterEnabled: Bool?
    var smoothness: Double?
    
    var handCalibrationPoints: [[Double]]?
    var handCenterPoint: [Double]?
    var handJitterPx: Double?
    var handDoublePinchWindow: Double?
    var handTwoHandZoomEnabled: Bool?
    var showHandCameraPreview: Bool?
}

/// 1-Euro 自适应低通滤波器：慢动极稳、快动跟手
private struct OneEuroFilter {
    var minCutoff: Double
    var beta: Double
    var dCutoff: Double = 1.0
    
    private var prevX: Double?
    private var prevDx: Double = 0.0
    
    mutating func reset(to value: Double? = nil) {
        prevX = value
        prevDx = 0.0
    }
    
    mutating func filter(_ x: Double, dt: Double) -> Double {
        let safeDt = max(dt, 0.001)
        guard let lastX = prevX else {
            prevX = x
            prevDx = 0.0
            return x
        }
        
        let dx = (x - lastX) / safeDt
        let edX = lowPass(dx, prev: prevDx, alpha: alpha(cutoff: dCutoff, dt: safeDt))
        prevDx = edX
        
        let cutoff = minCutoff + beta * abs(edX)
        let filtered = lowPass(x, prev: lastX, alpha: alpha(cutoff: cutoff, dt: safeDt))
        prevX = filtered
        return filtered
    }
    
    private func alpha(cutoff: Double, dt: Double) -> Double {
        let r = 2.0 * .pi * cutoff * dt
        return r / (r + 1.0)
    }
    
    private func lowPass(_ value: Double, prev: Double, alpha: Double) -> Double {
        alpha * value + (1.0 - alpha) * prev
    }
}

/// Vision 手势模式 2D 空间活动区透视标定 + 防抖基线
private struct HandCalibration {
    let homography: simd_double3x3
    let baseOffsetUV: simd_double2
    let measuredJitterPx: Double
    
    func mapRawUV(_ palm: simd_double2) -> simd_double2? {
        let p = homography * simd_double3(palm.x, palm.y, 1.0)
        guard abs(p.z) > 1e-5 else { return nil }
        return simd_double2(p.x / p.z, p.y / p.z)
    }
    
    func mapToScreenUV(_ palm: simd_double2, extraOffsetUV: simd_double2) -> simd_double2? {
        guard let raw = mapRawUV(palm) else { return nil }
        return raw + extraOffsetUV
    }
    
    func withCenterAndJitter(measuredCenter: simd_double2, jitterPx: Double) -> HandCalibration {
        let mapped = mapRawUV(measuredCenter) ?? simd_double2(0.5, 0.5)
        let offset = simd_double2(0.5, 0.5) - mapped
        return HandCalibration(
            homography: homography,
            baseOffsetUV: offset,
            measuredJitterPx: min(max(jitterPx, 1.5), 22.0)
        )
    }
    
    static func build(
        from corners: [simd_double2],
        measuredCenter: simd_double2? = nil,
        jitterPx: Double = 4.5
    ) -> HandCalibration? {
        guard corners.count == 4 else { return nil }
        
        let horizSpan = 0.5 * (simd_length(corners[3] - corners[0]) + simd_length(corners[2] - corners[1]))
        let vertSpan  = 0.5 * (simd_length(corners[1] - corners[0]) + simd_length(corners[2] - corners[3]))
        guard horizSpan > 0.045, vertSpan > 0.045 else { return nil }
        
        let dst = CalibrationCorner.allCases.map { $0.screenUV }
        guard let H = HomographySolver.solve(src: corners, dst: dst) else { return nil }
        
        let base = HandCalibration(
            homography: H,
            baseOffsetUV: .zero,
            measuredJitterPx: min(max(jitterPx, 1.5), 22.0)
        )
        if let center = measuredCenter {
            return base.withCenterAndJitter(measuredCenter: center, jitterPx: jitterPx)
        }
        return base
    }
}

/// Vision Pro 隔空手势状态机（食指单击左键 / 双点右键 / 长按拖拽 · 中指上下滑动页面[光标跟随] · 双手缩放）
private enum HandGestureState {
    case idle
    case indexPending(start: Date, lockedPoint: CGPoint?, startScreenPt: CGPoint)
    case indexDragging
    case waitIndexRelease
    case middleScrolling(lastHandY: Double)
    case twoHandZooming(anchorDist: Double)
    case cooldown(until: Date)
}

@MainActor
final class VisionHandMouseEngine: NSObject, ObservableObject {
    // MARK: - 系统与摄像头状态
    @Published var isControlEnabled = false
    @Published var hasAccessibilityPermission = false
    @Published var isGlobalEscReady = false
    @Published var cameraStatusText = "未开启"
    @Published var isCameraRunning = false
    
    // MARK: - 校准状态
    @Published var calibrationStage: CalibrationStage? = nil
    @Published var showFullscreenCalibration = false
    @Published var isHandCalibrated = false
    @Published var currentJitterBaselinePx: Double = 0.0
    
    // MARK: - 实时姿态与手势反馈
    @Published var previewUV: CGPoint = CGPoint(x: 0.5, y: 0.5)
    @Published var isScrollingNow = false
    @Published var scrollDirectionLabel = "居中"
    @Published var isSniperActive = false
    
    @Published var isHandDetected = false
    @Published var isTwoHandsDetected = false
    @Published var handCameraFPS: Int = 0
    @Published var indexPinchCloseness: Double = 0.0
    @Published var middlePinchCloseness: Double = 0.0
    @Published var isIndexPinchingNow = false
    @Published var isMiddlePinchingNow = false
    @Published var liveIndexTriggerCloseness: Double = 0.80
    @Published var liveMiddleTriggerCloseness: Double = 0.80
    
    @Published var isHandDragging = false
    @Published var isHandScrolling = false
    @Published var isTwoHandZooming = false
    @Published var handGestureBadge = "等待手势"
    @Published var handCalibrationPreviewCorners: [CGPoint] = []
    
    @Published var showHandCameraPreview: Bool = false {
        didSet {
            syncHandPreviewState()
            saveSettings()
        }
    }
    @Published var handPreviewImage: CGImage? = nil
    @Published var handPreviewPrimaryJoints: [VNHumanHandPoseObservation.JointName: CGPoint] = [:]
    @Published var handPreviewSecondaryJoints: [VNHumanHandPoseObservation.JointName: CGPoint] = [:]
    @Published var handPreviewPalm: CGPoint? = nil
    
    @Published var lastActionText = "双击 Esc 开关 · 三击 Esc 居中"
    @Published var leftClickCount = 0
    @Published var rightClickCount = 0
    
    // MARK: - Vision 手势配置（捏合灵敏度固定默认 0% = 0.16）
    let handPinchThreshold: Double = 0.16
    @Published var handDoublePinchWindow: Double = 0.36 { didSet { saveSettings() } }
    @Published var handTwoHandZoomEnabled: Bool = true {
        didSet {
            handCamera.setMaxHandCount(handTwoHandZoomEnabled ? 2 : 1)
            saveSettings()
        }
    }
    
    // MARK: - 滚动参数
    @Published var scrollEnabled: Bool = true { didSet { saveSettings() } }
    @Published var scrollSpeed: Double = 1.0 { didSet { saveSettings() } }
    @Published var invertScroll: Bool = false { didSet { saveSettings() } }
    
    // MARK: - 精瞄与防抖参数
    @Published var antiJitterEnabled: Bool = true { didSet { saveSettings() } }
    @Published var timeTravelEnabled: Bool = true { didSet { saveSettings() } }
    @Published var timeTravelMs: Double = 85.0 { didSet { saveSettings() } }
    @Published var sniperEnabled: Bool = true { didSet { saveSettings() } }
    @Published var sniperKey: SniperKey = .option { didSet { saveSettings() } }
    @Published var sniperScale: Double = 0.22 { didSet { saveSettings() } }
    @Published var smoothness: Double = 0.55 { didSet { saveSettings() } }
    
    var isCalibrating: Bool { calibrationStage != nil }
    var totalCalibrationSteps: Int { 5 }
    
    private static func closeness(fromRatio ratio: Double) -> Double {
        let maxOpen = 0.80
        return min(max(1.0 - (ratio / maxOpen), 0.0), 1.0)
    }
    
    // MARK: - 持久化存储
    private let settingsKey = "visionhand.savedSettings.v1"
    private var isSettingsLoaded = false
    private var savedHandCorners: [simd_double2] = []
    private var savedHandCenter: simd_double2?
    
    // MARK: - 内部视觉与插值状态
    private let handCamera = HandCameraService()
    private var hasStartedEngine = false
    
    private var handRenderTimer: DispatchSourceTimer?
    private var handTargetPoint: CGPoint?
    private var handRenderedPoint: CGPoint?
    private var isHandCursorFrozen = false
    private var handScrollPendingPixels: Double = 0.0
    private var handScrollRemainder: Double = 0.0
    private var fpsWindowStart: CFAbsoluteTime = 0
    private var fpsFrameCount: Int = 0
    
    private var handCalibration: HandCalibration?
    private var pendingHandCalibration: HandCalibration?
    private var handExtraOffsetUV = simd_double2(0, 0)
    private var recentHandPoints: [simd_double2] = []
    private var capturedHandCorners: [simd_double2] = []
    private var centerHandSamples: [simd_double2] = []
    private var centerSamplingStart: Date?
    private let centerSamplingDuration: TimeInterval = 1.2
    
    private var lastHandTimestamp: Date?
    private var lastHandSeenAt: Date = .distantPast
    private var smoothedIndexRatio: Double?
    private var smoothedMiddleRatio: Double?
    private var smoothedSecondaryIndexRatio: Double?
    private var indexPinchActive = false
    private var middlePinchActive = false
    private var secondaryPinchActive = false
    private var handGestureState: HandGestureState = .idle
    
    private var awaitingSecondIndexPinch = false
    private var pendingFirstPinchPoint: CGPoint?
    private var pendingHandLeftClickTask: Task<Void, Never>?
    
    private var filterX = OneEuroFilter(minCutoff: 1.4, beta: 0.016)
    private var filterY = OneEuroFilter(minCutoff: 1.4, beta: 0.016)
    
    private var stabilizedPoint: CGPoint?
    private var prevFilteredForSpeed: CGPoint?
    private var smoothedSpeedPxPerSec: Double = 0.0
    
    private struct CursorSample {
        let time: Date
        let point: CGPoint
    }
    private var cursorHistory: [CursorSample] = []
    
    private var lastFilteredPoint: CGPoint?
    private var prevRawScreenPoint: CGPoint?
    private var sniperAnchorRaw: CGPoint?
    private var sniperAnchorScreen: CGPoint?
    private var sniperExitOffset: CGPoint = .zero
    
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var localKeyMonitor: Any?
    private var escPressCount = 0
    private var escActionTask: Task<Void, Never>?
    private let escMultiPressWindow: TimeInterval = 0.48
    private var permissionTimer: Timer?
    
    override init() {
        super.init()
        loadSettings()
        isSettingsLoaded = true
        syncCalibrationState()
        configureCameraCallbacks()
        refreshAccessibilityStatus()
    }
    
    private func configureCameraCallbacks() {
        handCamera.onStatusChange = { [weak self] text, running in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.cameraStatusText = text
                self.isCameraRunning = running
                if !running {
                    self.isHandDetected = false
                    self.isTwoHandsDetected = false
                    self.handCameraFPS = 0
                    self.clearHandPreviewBuffer()
                    self.releaseHandHoldIfNeeded()
                }
            }
        }
        
        handCamera.onHandSample = { [weak self] sample in
            Task { @MainActor [weak self] in
                self?.processHandSample(sample)
            }
        }
        
        handCamera.onPreviewFrame = { [weak self] frame in
            Task { @MainActor [weak self] in
                guard let self, self.showHandCameraPreview else { return }
                self.handPreviewImage = frame.image
                self.handPreviewPrimaryJoints = frame.primaryJoints
                self.handPreviewSecondaryJoints = frame.secondaryJoints
                self.handPreviewPalm = frame.primaryPalm
            }
        }
    }
    
    // MARK: - 120Hz 高频光标与滚轮插值循环
    private func updateHandRenderLoopState() {
        let shouldRun = hasStartedEngine && isControlEnabled && isHandCalibrated
        if shouldRun {
            startHandRenderLoopIfNeeded()
        } else {
            stopHandRenderLoop()
        }
    }
    
    private func startHandRenderLoopIfNeeded() {
        guard handRenderTimer == nil else { return }
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now(), repeating: .nanoseconds(8_333_333), leeway: .milliseconds(1))
        timer.setEventHandler { [weak self] in
            MainActor.assumeIsolated {
                self?.tickHighRateHandLoop()
            }
        }
        timer.resume()
        handRenderTimer = timer
    }
    
    private func stopHandRenderLoop() {
        handRenderTimer?.cancel()
        handRenderTimer = nil
        handScrollPendingPixels = 0
        handScrollRemainder = 0
    }
    
    private func tickHighRateHandLoop() {
        guard isControlEnabled, hasAccessibilityPermission else { return }
        
        if isHandScrolling && abs(handScrollPendingPixels) > 0.05 {
            let chunk: Double
            if abs(handScrollPendingPixels) < 0.8 {
                chunk = handScrollPendingPixels
            } else {
                chunk = handScrollPendingPixels * 0.38
            }
            handScrollPendingPixels -= chunk
            handScrollRemainder += chunk
            let deltaInt = Int32(handScrollRemainder.rounded(.towardZero))
            if deltaInt != 0 {
                handScrollRemainder -= Double(deltaInt)
                performSmoothScroll(pixelDeltaY: deltaInt)
                scrollDirectionLabel = deltaInt < 0 ? "中指向下滑" : "中指向上滑"
            }
        }
        
        guard !isHandCursorFrozen, let target = handTargetPoint else { return }
        
        guard let current = handRenderedPoint else {
            handRenderedPoint = target
            lastFilteredPoint = target
            moveCursorAbsolute(to: target)
            return
        }
        
        let dx = target.x - current.x
        let dy = target.y - current.y
        let dist = hypot(dx, dy)
        guard dist > 0.2 else { return }
        
        let nextPt: CGPoint
        if dist < 0.7 {
            nextPt = target
        } else {
            let dt = 1.0 / 120.0
            let speedGain = 44.0 - smoothness * 16.0
            let alpha = 1.0 - exp(-speedGain * dt)
            nextPt = CGPoint(
                x: current.x + dx * alpha,
                y: current.y + dy * alpha
            )
        }
        
        handRenderedPoint = nextPt
        lastFilteredPoint = nextPt
        moveCursorAbsolute(to: nextPt)
    }
    
    private func syncHandPreviewState() {
        handCamera.setPreviewEnabled(showHandCameraPreview)
        if !showHandCameraPreview {
            clearHandPreviewBuffer()
        }
    }
    
    private func clearHandPreviewBuffer() {
        handPreviewImage = nil
        handPreviewPrimaryJoints = [:]
        handPreviewSecondaryJoints = [:]
        handPreviewPalm = nil
    }
    
    func requestCameraPermissionOrOpenSettings() {
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        if status == .denied || status == .restricted {
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                NSWorkspace.shared.open(url)
            }
        } else {
            handCamera.start()
        }
    }
    
    private func syncCalibrationState() {
        if let cal = handCalibration {
            handExtraOffsetUV = cal.baseOffsetUV
            currentJitterBaselinePx = cal.measuredJitterPx
        } else {
            handExtraOffsetUV = .zero
            currentJitterBaselinePx = 0
        }
        handCalibrationPreviewCorners = savedHandCorners.map { CGPoint(x: $0.x, y: $0.y) }
    }
    
    // MARK: - 读取与保存设置
    private func loadSettings() {
        guard let data = UserDefaults.standard.data(forKey: settingsKey),
              let saved = try? JSONDecoder().decode(SavedHandSettings.self, from: data) else {
            return
        }
        
        if let v = saved.scrollEnabled { scrollEnabled = v }
        if let v = saved.scrollSpeed { scrollSpeed = v }
        if let v = saved.invertScroll { invertScroll = v }
        
        if let v = saved.antiJitterEnabled { antiJitterEnabled = v }
        if let v = saved.timeTravelEnabled { timeTravelEnabled = v }
        if let v = saved.timeTravelMs { timeTravelMs = v }
        if let v = saved.sniperEnabled { sniperEnabled = v }
        if let rawKey = saved.sniperKeyRaw, let key = SniperKey(rawValue: rawKey) { sniperKey = key }
        if let v = saved.sniperScale { sniperScale = v }
        if let v = saved.smoothness { smoothness = v }
        
        if let v = saved.handDoublePinchWindow {
            handDoublePinchWindow = min(max(v, 0.20), 0.55)
        }
        if let v = saved.handTwoHandZoomEnabled { handTwoHandZoomEnabled = v }
        if let v = saved.showHandCameraPreview { showHandCameraPreview = v }
        
        if let rawHand = saved.handCalibrationPoints, rawHand.count == 4 {
            let pts = rawHand.compactMap(decodePoint2D)
            let centerPt = saved.handCenterPoint.flatMap(decodePoint2D)
            if pts.count == 4, let built = HandCalibration.build(
                from: pts,
                measuredCenter: centerPt,
                jitterPx: saved.handJitterPx ?? 4.5
            ) {
                savedHandCorners = pts
                savedHandCenter = centerPt
                handCalibration = built
                isHandCalibrated = true
                handCalibrationPreviewCorners = pts.map { CGPoint(x: $0.x, y: $0.y) }
                lastActionText = "已恢复上次设置与校准 · 3×Esc 居中 · 2×启动"
            }
        }
    }
    
    private func decodePoint2D(_ arr: [Double]) -> simd_double2? {
        guard arr.count == 2 else { return nil }
        return simd_double2(arr[0], arr[1])
    }
    
    private func encodePoint2D(_ p: simd_double2) -> [Double] {
        [p.x, p.y]
    }
    
    private func saveSettings() {
        guard isSettingsLoaded else { return }
        
        let payload = SavedHandSettings(
            scrollEnabled: scrollEnabled,
            scrollSpeed: scrollSpeed,
            invertScroll: invertScroll,
            timeTravelEnabled: timeTravelEnabled,
            timeTravelMs: timeTravelMs,
            sniperEnabled: sniperEnabled,
            sniperKeyRaw: sniperKey.rawValue,
            sniperScale: sniperScale,
            antiJitterEnabled: antiJitterEnabled,
            smoothness: smoothness,
            handCalibrationPoints: savedHandCorners.count == 4 ? savedHandCorners.map(encodePoint2D) : nil,
            handCenterPoint: savedHandCenter.map(encodePoint2D),
            handJitterPx: handCalibration?.measuredJitterPx,
            handDoublePinchWindow: handDoublePinchWindow,
            handTwoHandZoomEnabled: handTwoHandZoomEnabled,
            showHandCameraPreview: showHandCameraPreview
        )
        
        if let data = try? JSONEncoder().encode(payload) {
            UserDefaults.standard.set(data, forKey: settingsKey)
        }
    }
    
    func start() {
        hasStartedEngine = true
        refreshAccessibilityStatus()
        installLocalFallbackMonitor()
        installGlobalEventTapIfPossible()
        
        handCamera.setMaxHandCount(handTwoHandZoomEnabled ? 2 : 1)
        syncHandPreviewState()
        handCamera.start()
        updateHandRenderLoopState()
        
        permissionTimer?.invalidate()
        permissionTimer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            Task { @MainActor in
                self.refreshAccessibilityStatus()
                if self.hasAccessibilityPermission && self.eventTap == nil {
                    self.installGlobalEventTapIfPossible()
                }
            }
        }
    }
    
    func stop() {
        hasStartedEngine = false
        stopHandRenderLoop()
        releaseHandHoldIfNeeded()
        handCamera.setPreviewEnabled(false)
        handCamera.stop()
        showFullscreenCalibration = false
        pendingHandLeftClickTask?.cancel()
        escActionTask?.cancel()
        permissionTimer?.invalidate()
        tearDownEventTap()
        if let localKeyMonitor {
            NSEvent.removeMonitor(localKeyMonitor)
            self.localKeyMonitor = nil
        }
    }
    
    // MARK: - Vision 手势样本处理（食指单击左 / 双点右 / 长按拖拽 · 中指上下滑页 · 120Hz 插值）
    private func processHandSample(_ sample: HandSample) {
        let now = sample.timestamp
        
        let nowSec = CFAbsoluteTimeGetCurrent()
        if fpsWindowStart == 0 {
            fpsWindowStart = nowSec
            fpsFrameCount = 1
        } else {
            fpsFrameCount += 1
            let elapsed = nowSec - fpsWindowStart
            if elapsed >= 0.75 {
                handCameraFPS = Int((Double(fpsFrameCount) / elapsed).rounded())
                fpsWindowStart = nowSec
                fpsFrameCount = 0
            }
        }
        
        let dt: Double
        if let last = lastHandTimestamp {
            dt = min(max(now.timeIntervalSince(last), 0.008), 0.08)
        } else {
            dt = 0.033
        }
        lastHandTimestamp = now
        
        guard sample.hasPrimaryHand else {
            isHandDetected = false
            isTwoHandsDetected = false
            indexPinchCloseness = 0
            middlePinchCloseness = 0
            isIndexPinchingNow = false
            isMiddlePinchingNow = false
            liveIndexTriggerCloseness = Self.closeness(fromRatio: handPinchThreshold)
            liveMiddleTriggerCloseness = Self.closeness(fromRatio: handPinchThreshold)
            if now.timeIntervalSince(lastHandSeenAt) > 0.35 {
                releaseHandHoldIfNeeded()
                handGestureState = .idle
                handGestureBadge = "未检测到手掌"
            }
            return
        }
        
        isHandDetected = true
        isTwoHandsDetected = sample.hasSecondaryHand
        lastHandSeenAt = now
        
        if !sample.isBridged {
            recentHandPoints.append(sample.primaryPalm)
            if recentHandPoints.count > 8 { recentHandPoints.removeFirst() }
        }
        
        let ratioAlpha = 0.62
        let smoothIdx = smoothedIndexRatio.map { $0 * (1 - ratioAlpha) + sample.primaryIndexRatio * ratioAlpha } ?? sample.primaryIndexRatio
        let smoothMid = smoothedMiddleRatio.map { $0 * (1 - ratioAlpha) + sample.primaryMiddleRatio * ratioAlpha } ?? sample.primaryMiddleRatio
        smoothedIndexRatio = smoothIdx
        smoothedMiddleRatio = smoothMid
        
        indexPinchCloseness = Self.closeness(fromRatio: smoothIdx)
        middlePinchCloseness = Self.closeness(fromRatio: smoothMid)
        
        let smoothSecIdx: Double
        if sample.hasSecondaryHand {
            smoothSecIdx = smoothedSecondaryIndexRatio.map { $0 * (1 - ratioAlpha) + sample.secondaryIndexRatio * ratioAlpha } ?? sample.secondaryIndexRatio
            smoothedSecondaryIndexRatio = smoothSecIdx
        } else {
            smoothedSecondaryIndexRatio = nil
            smoothSecIdx = 1.0
        }
        
        let tiltSlack = max(0.0, (0.88 - sample.palmTiltCompression)) * 0.12
        let baseCloseThresh = min(handPinchThreshold + min(tiltSlack, 0.055), 0.24)
        let indexCloseThresh = awaitingSecondIndexPinch ? (baseCloseThresh + 0.045) : baseCloseThresh
        let indexReleaseThresh = min(baseCloseThresh + 0.055, 0.34)
        let middleReleaseThresh = min(baseCloseThresh + 0.075, 0.38)
        
        if indexPinchActive {
            if smoothIdx >= indexReleaseThresh { indexPinchActive = false }
        } else {
            if smoothIdx <= indexCloseThresh { indexPinchActive = true }
        }
        
        if middlePinchActive {
            if smoothMid >= middleReleaseThresh { middlePinchActive = false }
        } else {
            if smoothMid <= baseCloseThresh { middlePinchActive = true }
        }
        
        if sample.hasSecondaryHand {
            if secondaryPinchActive {
                if smoothSecIdx >= middleReleaseThresh { secondaryPinchActive = false }
            } else {
                if smoothSecIdx <= baseCloseThresh { secondaryPinchActive = true }
            }
        } else {
            secondaryPinchActive = false
        }
        
        isIndexPinchingNow = indexPinchActive
        isMiddlePinchingNow = middlePinchActive
        liveIndexTriggerCloseness = Self.closeness(fromRatio: indexPinchActive ? indexReleaseThresh : indexCloseThresh)
        liveMiddleTriggerCloseness = Self.closeness(fromRatio: middlePinchActive ? middleReleaseThresh : baseCloseThresh)
        
        if let stage = calibrationStage {
            if case .centerSampling = stage, let start = centerSamplingStart {
                if !sample.isBridged {
                    centerHandSamples.append(sample.primaryPalm)
                }
                let elapsed = Date().timeIntervalSince(start)
                let progress = min(max(elapsed / centerSamplingDuration, 0.0), 1.0)
                calibrationStage = .centerSampling(progress)
                if elapsed >= centerSamplingDuration {
                    finishHandCenterAndJitterSampling()
                }
            }
            return
        }
        
        guard let cal = handCalibration,
              let mappedUV = cal.mapToScreenUV(sample.primaryPalm, extraOffsetUV: handExtraOffsetUV) else {
            return
        }
        
        let clampedU = min(max(mappedUV.x, 0.0), 1.0)
        let clampedV = min(max(mappedUV.y, 0.0), 1.0)
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let rawScreen = CGPoint(
            x: bounds.minX + clampedU * (bounds.width - 1),
            y: bounds.minY + clampedV * (bounds.height - 1)
        )
        
        let finalPt = applyCursorStabilization(
            rawScreen: rawScreen,
            bounds: bounds,
            dt: dt,
            measuredJitterPx: cal.measuredJitterPx
        )
        
        let normU = min(max((finalPt.x - bounds.minX) / max(bounds.width - 1, 1), 0.0), 1.0)
        let normV = min(max((finalPt.y - bounds.minY) / max(bounds.height - 1, 1), 0.0), 1.0)
        previewUV = CGPoint(x: normU, y: normV)
        
        guard isControlEnabled, hasAccessibilityPermission else {
            releaseHandHoldIfNeeded()
            handGestureState = .idle
            handGestureBadge = indexPinchActive ? "食指已触碰（未启动）" : (middlePinchActive ? "中指已触碰（未启动）" : "手掌追踪中")
            return
        }
        
        let freezeCursor = updateHandGestureStateMachine(
            now: now,
            sample: sample,
            currentScreenPt: finalPt,
            idxRatio: smoothIdx,
            midRatio: smoothMid
        )
        
        isHandCursorFrozen = freezeCursor
        if !freezeCursor {
            handTargetPoint = finalPt
            if handRenderedPoint == nil {
                handRenderedPoint = finalPt
                lastFilteredPoint = finalPt
                moveCursorAbsolute(to: finalPt)
            }
            
            cursorHistory.append(CursorSample(time: now, point: finalPt))
            let cutoffTime = now.addingTimeInterval(-0.35)
            while let first = cursorHistory.first, first.time < cutoffTime {
                cursorHistory.removeFirst()
            }
        }
    }
    
    private func updateHandGestureStateMachine(
        now: Date,
        sample: HandSample,
        currentScreenPt: CGPoint,
        idxRatio: Double,
        midRatio: Double
    ) -> Bool {
        let dragPromoteDelay: TimeInterval = 0.24
        let dragMoveMinDelay: TimeInterval = 0.14
        let dragMoveThresholdPx: Double = 32.0
        let cooldownSec: TimeInterval = 0.12
        
        if handTwoHandZoomEnabled && sample.hasSecondaryHand && indexPinchActive && secondaryPinchActive {
            cancelPendingHandLeftClick()
            let handDist = simd_length(sample.primaryPalm - sample.secondaryPalm)
            switch handGestureState {
            case .twoHandZooming(let anchorDist):
                let delta = handDist - anchorDist
                let zoomStep = 0.055
                if abs(delta) >= zoomStep {
                    let zoomIn = delta > 0
                    performZoomShortcut(zoomIn: zoomIn)
                    lastActionText = zoomIn ? "双手食指拉远 → 放大视图 (⌘+)" : "双手食指聚拢 → 缩小视图 (⌘-)"
                    handGestureState = .twoHandZooming(anchorDist: handDist)
                }
            default:
                releaseHandHoldIfNeeded()
                isTwoHandZooming = true
                handGestureBadge = "双手缩放中"
                handGestureState = .twoHandZooming(anchorDist: handDist)
                lastActionText = "双手食指触碰 → 拉远放大 / 聚拢缩小"
            }
            return true
        } else if case .twoHandZooming = handGestureState {
            isTwoHandZooming = false
            handGestureBadge = "就绪"
            handGestureState = .cooldown(until: now.addingTimeInterval(0.20))
            return false
        }
        
        switch handGestureState {
        case .cooldown(let until):
            handGestureBadge = "就绪"
            if now >= until && !indexPinchActive && !middlePinchActive {
                handGestureState = .idle
            }
            return false
            
        case .waitIndexRelease:
            if !indexPinchActive {
                handGestureBadge = "就绪"
                handGestureState = .cooldown(until: now.addingTimeInterval(cooldownSec))
            }
            return true
            
        case .idle:
            if !awaitingSecondIndexPinch {
                handGestureBadge = "指向中"
            }
            
            let wantsIndex = indexPinchActive && (awaitingSecondIndexPinch || !middlePinchActive || idxRatio <= midRatio)
            let wantsMiddle = middlePinchActive && !indexPinchActive && !awaitingSecondIndexPinch && scrollEnabled
            
            if wantsIndex {
                if awaitingSecondIndexPinch {
                    let rightPt = pendingFirstPinchPoint ?? resolveTimeTravelPoint(at: now)
                    cancelPendingHandLeftClick()
                    fireHandClick(right: true, at: rightPt)
                    handGestureBadge = "右键单击"
                    handGestureState = .waitIndexRelease
                    return true
                }
                
                let locked = resolveTimeTravelPoint(at: now)
                handGestureState = .indexPending(
                    start: now,
                    lockedPoint: locked,
                    startScreenPt: currentScreenPt
                )
                handGestureBadge = "食指触碰"
                return true
            } else if wantsMiddle {
                cancelPendingHandLeftClick()
                isHandScrolling = true
                isScrollingNow = true
                handScrollPendingPixels = 0
                handScrollRemainder = 0
                handGestureBadge = "中指滑动中"
                handGestureState = .middleScrolling(lastHandY: sample.primaryPalm.y)
                lastActionText = "中指触碰 → 上下滑动页面（光标跟随移动）"
                return false
            }
            return false
            
        case .indexPending(let start, let lockedPt, let startScr):
            let elapsed = now.timeIntervalSince(start)
            let movedPx = hypot(currentScreenPt.x - startScr.x, currentScreenPt.y - startScr.y)
            
            if !indexPinchActive {
                schedulePendingHandLeftClick(at: lockedPt)
                handGestureState = .idle
                return false
            }
            
            let shouldPromoteToDrag = (elapsed >= dragPromoteDelay)
                || (elapsed >= dragMoveMinDelay && movedPx >= dragMoveThresholdPx)
            
            if shouldPromoteToDrag {
                cancelPendingHandLeftClick()
                isHandDragging = true
                handGestureBadge = "长按拖拽中"
                handGestureState = .indexDragging
                leftClickCount += 1
                let downPt = lockedPt ?? currentScreenPt
                moveCursorRaw(to: downPt, draggingLeft: false)
                lastFilteredPoint = downPt
                stabilizedPoint = downPt
                handTargetPoint = downPt
                handRenderedPoint = downPt
                filterX.reset(to: downPt.x)
                filterY.reset(to: downPt.y)
                postMouseButton(right: false, down: true, at: downPt, clickState: 1)
                lastActionText = "食指长按 → 拖拽滑动中（松开即放下）"
                return false
            }
            return true
            
        case .indexDragging:
            if !indexPinchActive {
                isHandDragging = false
                handGestureBadge = "就绪"
                postMouseButton(right: false, down: false, at: lastFilteredPoint, clickState: 1)
                lastActionText = "食指松开 → 拖拽放下"
                handGestureState = .cooldown(until: now.addingTimeInterval(cooldownSec))
            }
            return false
            
        case .middleScrolling(let lastHandY):
            if !middlePinchActive {
                isHandScrolling = false
                isScrollingNow = false
                scrollDirectionLabel = "居中"
                handScrollPendingPixels = 0
                handScrollRemainder = 0
                handGestureBadge = "就绪"
                lastActionText = "中指松开 → 结束滑动"
                handGestureState = .cooldown(until: now.addingTimeInterval(cooldownSec))
                return false
            }
            
            let dy = sample.primaryPalm.y - lastHandY
            if abs(dy) > 0.0014 {
                let sign: Double = invertScroll ? -1.0 : 1.0
                let speedBoost = 1.0 + min(abs(dy) * 16.0, 1.5)
                let pixels = dy * 1500.0 * speedBoost * scrollSpeed * sign
                handScrollPendingPixels += pixels
            }
            handGestureState = .middleScrolling(lastHandY: sample.primaryPalm.y)
            return false
            
        case .twoHandZooming:
            return true
        }
    }
    
    private func schedulePendingHandLeftClick(at lockedPt: CGPoint?) {
        pendingHandLeftClickTask?.cancel()
        awaitingSecondIndexPinch = true
        pendingFirstPinchPoint = lockedPt
        handGestureBadge = "再触一下右键…"
        lastActionText = "食指第 1 触（再触右键，停顿左键）"
        
        let waitNs = UInt64(handDoublePinchWindow * 1_000_000_000)
        pendingHandLeftClickTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: waitNs)
            guard let self, !Task.isCancelled else { return }
            let clickPt = self.pendingFirstPinchPoint
            self.awaitingSecondIndexPinch = false
            self.pendingFirstPinchPoint = nil
            if self.isControlEnabled {
                self.fireHandClick(right: false, at: clickPt)
                self.handGestureBadge = "左键单击"
            }
        }
    }
    
    private func cancelPendingHandLeftClick() {
        pendingHandLeftClickTask?.cancel()
        pendingHandLeftClickTask = nil
        awaitingSecondIndexPinch = false
        pendingFirstPinchPoint = nil
    }
    
    private func fireHandClick(right: Bool, at point: CGPoint?) {
        let loc = point ?? lastFilteredPoint ?? CGEvent(source: nil)?.location
        if let pt = loc {
            moveCursorRaw(to: pt, draggingLeft: false)
            handTargetPoint = pt
            handRenderedPoint = pt
            lastFilteredPoint = pt
        }
        if right {
            rightClickCount += 1
            lastActionText = "食指双点 → 右键单击"
            postMouseButton(right: true, down: true, at: loc, clickState: 1)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.025) { [weak self] in
                self?.postMouseButton(right: true, down: false, at: loc, clickState: 1)
            }
        } else {
            leftClickCount += 1
            lastActionText = "食指轻触 → 左键单击"
            postMouseButton(right: false, down: true, at: loc, clickState: 1)
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.025) { [weak self] in
                self?.postMouseButton(right: false, down: false, at: loc, clickState: 1)
            }
        }
    }
    
    private func performZoomShortcut(zoomIn: Bool) {
        guard hasAccessibilityPermission else { return }
        let keyCode: CGKeyCode = zoomIn ? 24 : 27
        if let down = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: true) {
            down.flags = .maskCommand
            down.post(tap: .cghidEventTap)
        }
        if let up = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: false) {
            up.flags = .maskCommand
            up.post(tap: .cghidEventTap)
        }
    }
    
    private func releaseHandHoldIfNeeded() {
        cancelPendingHandLeftClick()
        if isHandDragging {
            isHandDragging = false
            if hasAccessibilityPermission {
                postMouseButton(right: false, down: false, at: lastFilteredPoint, clickState: 1)
            }
        }
        if isHandScrolling {
            isHandScrolling = false
            isScrollingNow = false
            scrollDirectionLabel = "居中"
            handScrollPendingPixels = 0
            handScrollRemainder = 0
        }
        isTwoHandZooming = false
        isHandCursorFrozen = false
    }
    
    // MARK: - 开关控制、全屏 5 步手势校准、三击 Esc / 点击十字重置居中
    func toggleControl(fromShortcut: Bool = false) {
        if isControlEnabled {
            releaseHandHoldIfNeeded()
            handGestureState = .idle
            isControlEnabled = false
            updateHandRenderLoopState()
            isScrollingNow = false
            resetPrecisionState()
            lastActionText = fromShortcut ? "双击 Esc：已暂停控制" : "已暂停鼠标控制"
            if fromShortcut { NSSound(named: NSSound.Name("Pop"))?.play() }
            return
        }
        
        guard hasAccessibilityPermission else {
            if !fromShortcut { requestAccessibilityPermission() }
            lastActionText = "请先在系统设置开启「辅助功能」权限"
            if fromShortcut { NSSound.beep() }
            return
        }
        guard isCameraRunning else {
            lastActionText = "请先开启摄像头权限"
            if fromShortcut { NSSound.beep() }
            return
        }
        guard isHandCalibrated else {
            if !fromShortcut { startFourCornerCalibration() }
            lastActionText = "请先完成一次「四角校准」后再启动"
            if fromShortcut { NSSound.beep() }
            return
        }
        
        resetPrecisionState()
        handGestureState = .idle
        isControlEnabled = true
        updateHandRenderLoopState()
        lastActionText = "已启动 · 食指单左/双右/长按拖 · 中指上下滑页"
        if fromShortcut { NSSound(named: NSSound.Name("Glass"))?.play() }
    }
    
    func startFourCornerCalibration() {
        releaseHandHoldIfNeeded()
        handGestureState = .idle
        isControlEnabled = false
        stopHandRenderLoop()
        isScrollingNow = false
        resetPrecisionState()
        capturedHandCorners = []
        pendingHandCalibration = nil
        centerHandSamples = []
        centerSamplingStart = nil
        
        calibrationStage = .corner(.topLeft)
        showFullscreenCalibration = true
        handExtraOffsetUV = .zero
        lastActionText = "第 1/5 步：手掌舒适移至【左上角】按「空格键」"
    }
    
    func cancelCalibration() {
        calibrationStage = nil
        showFullscreenCalibration = false
        capturedHandCorners = []
        pendingHandCalibration = nil
        centerHandSamples = []
        centerSamplingStart = nil
        syncCalibrationState()
        lastActionText = isHandCalibrated ? "已取消重新校准，保留上次标定" : "已取消校准"
    }
    
    func handleCalibrationSpacePress() {
        guard let stage = calibrationStage else { return }
        switch stage {
        case .corner(let corner):
            guard isHandDetected, let stablePalm = averageRecentHandPoints() else {
                lastActionText = "未检测到手掌，请把手举到摄像头画面内"
                NSSound.beep()
                return
            }
            capturedHandCorners.append(stablePalm)
            NSSound(named: NSSound.Name("Tink"))?.play()
            
            if let next = CalibrationCorner(rawValue: corner.rawValue + 1) {
                calibrationStage = .corner(next)
                lastActionText = "第 \(next.rawValue + 1)/5 步：手掌移至【\(next.title)】按「空格键」"
            } else {
                if let built = HandCalibration.build(from: capturedHandCorners) {
                    pendingHandCalibration = built
                    calibrationStage = .centerReady
                    lastActionText = "第 5/5 步：手掌自然张开悬停中心，按「空格键」居中测防抖"
                } else {
                    NSSound.beep()
                    capturedHandCorners = []
                    calibrationStage = .corner(.topLeft)
                    lastActionText = "手部移动范围太小，请稍微拉开四个角的距离重试"
                }
            }
            
        case .centerReady:
            guard isHandDetected else {
                lastActionText = "未检测到手掌，请把手停在画面中央"
                NSSound.beep()
                return
            }
            centerHandSamples = []
            centerSamplingStart = Date()
            calibrationStage = .centerSampling(0.0)
            NSSound(named: NSSound.Name("Tink"))?.play()
            lastActionText = "请保持手掌自然张开静止 1.2 秒，正在测算防抖基线…"
            
        case .centerSampling:
            break
        }
    }
    
    private func finishHandCenterAndJitterSampling() {
        guard let baseCal = pendingHandCalibration else {
            cancelCalibration()
            return
        }
        
        let samples = centerHandSamples.isEmpty ? recentHandPoints : centerHandSamples
        guard let centerPalm = averagePoints2D(samples) else {
            cancelCalibration()
            return
        }
        
        let mappedCenter = baseCal.mapRawUV(centerPalm) ?? simd_double2(0.5, 0.5)
        let offset = simd_double2(0.5, 0.5) - mappedCenter
        let bounds = CGDisplayBounds(CGMainDisplayID())
        var points: [CGPoint] = []
        points.reserveCapacity(samples.count)
        
        for p in samples {
            if let uv = baseCal.mapToScreenUV(p, extraOffsetUV: offset) {
                let px = bounds.minX + min(max(uv.x, 0), 1) * (bounds.width - 1)
                let py = bounds.minY + min(max(uv.y, 0), 1) * (bounds.height - 1)
                points.append(CGPoint(x: px, y: py))
            }
        }
        
        var measuredJitterPx = 4.5
        if points.count >= 5 {
            let meanX = points.reduce(0.0) { $0 + $1.x } / Double(points.count)
            let meanY = points.reduce(0.0) { $0 + $1.y } / Double(points.count)
            let radialDists = points.map { hypot($0.x - meanX, $0.y - meanY) }.sorted()
            let idx90 = min(Int(Double(radialDists.count - 1) * 0.90), radialDists.count - 1)
            measuredJitterPx = radialDists[idx90]
        }
        
        let finalCal = baseCal.withCenterAndJitter(measuredCenter: centerPalm, jitterPx: measuredJitterPx)
        handCalibration = finalCal
        savedHandCorners = capturedHandCorners
        savedHandCenter = centerPalm
        isHandCalibrated = true
        handExtraOffsetUV = finalCal.baseOffsetUV
        currentJitterBaselinePx = finalCal.measuredJitterPx
        handCalibrationPreviewCorners = capturedHandCorners.map { CGPoint(x: $0.x, y: $0.y) }
        
        calibrationStage = nil
        showFullscreenCalibration = false
        pendingHandCalibration = nil
        centerHandSamples = []
        centerSamplingStart = nil
        resetPrecisionState()
        snapCursorAndPreviewToCenter()
        saveSettings()
        
        NSSound(named: NSSound.Name("Glass"))?.play()
        lastActionText = String(format: "手势校准完成 · 防抖 %.1fpx · 2×Esc 启动", finalCal.measuredJitterPx)
    }
    
    func recenterToScreenMiddle(fromShortcut: Bool = false) {
        guard let cal = handCalibration,
              let currentPalm = averagePoints2D(Array(recentHandPoints.suffix(4))),
              let rawUV = cal.mapRawUV(currentPalm) else {
            lastActionText = "请把手放在摄像头画面内并完成校准后再居中"
            if fromShortcut { NSSound.beep() }
            return
        }
        handExtraOffsetUV = simd_double2(0.5, 0.5) - rawUV
        resetPrecisionState()
        snapCursorAndPreviewToCenter()
        lastActionText = fromShortcut ? "三击 Esc：已将当前手位重置到十字中心" : "已将当前手位重置到屏幕中心"
        NSSound(named: NSSound.Name("Ping"))?.play()
    }
    
    private func snapCursorAndPreviewToCenter() {
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let centerPt = CGPoint(x: bounds.midX, y: bounds.midY)
        
        previewUV = CGPoint(x: 0.5, y: 0.5)
        lastFilteredPoint = centerPt
        stabilizedPoint = centerPt
        handTargetPoint = centerPt
        handRenderedPoint = centerPt
        filterX.reset(to: centerPt.x)
        filterY.reset(to: centerPt.y)
        
        if hasAccessibilityPermission {
            moveCursorAbsolute(to: centerPt)
        }
    }
    
    private func resetPrecisionState() {
        filterX.reset()
        filterY.reset()
        stabilizedPoint = nil
        handTargetPoint = nil
        handRenderedPoint = nil
        isHandCursorFrozen = false
        handScrollPendingPixels = 0
        handScrollRemainder = 0
        prevFilteredForSpeed = nil
        smoothedSpeedPxPerSec = 0
        cursorHistory.removeAll()
        sniperAnchorRaw = nil
        sniperAnchorScreen = nil
        sniperExitOffset = .zero
        prevRawScreenPoint = nil
    }
    
    func refreshAccessibilityStatus() {
        hasAccessibilityPermission = AXIsProcessTrusted()
    }
    
    func requestAccessibilityPermission() {
        let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
        _ = AXIsProcessTrustedWithOptions(options)
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
        refreshAccessibilityStatus()
    }
    
    // MARK: - 光标平滑与自适应防抖死区（摄像头高响应曲线）
    private func applyCursorStabilization(
        rawScreen: CGPoint,
        bounds: CGRect,
        dt: Double,
        measuredJitterPx: Double
    ) -> CGPoint {
        let desiredPoint: CGPoint
        if sniperEnabled && isSniperActive {
            if sniperAnchorRaw == nil {
                sniperAnchorRaw = rawScreen
                sniperAnchorScreen = stabilizedPoint ?? lastFilteredPoint ?? CGEvent(source: nil)?.location ?? rawScreen
            }
            let anchorRaw = sniperAnchorRaw!
            let anchorScr = sniperAnchorScreen!
            let sx = min(max(anchorScr.x + (rawScreen.x - anchorRaw.x) * sniperScale, bounds.minX), bounds.maxX - 1)
            let sy = min(max(anchorScr.y + (rawScreen.y - anchorRaw.y) * sniperScale, bounds.minY), bounds.maxY - 1)
            desiredPoint = CGPoint(x: sx, y: sy)
            sniperExitOffset = CGPoint(x: sx - rawScreen.x, y: sy - rawScreen.y)
        } else {
            if sniperAnchorRaw != nil {
                sniperAnchorRaw = nil
                sniperAnchorScreen = nil
            }
            if abs(sniperExitOffset.x) > 0.4 || abs(sniperExitOffset.y) > 0.4 {
                if let prevRaw = prevRawScreenPoint {
                    let moveDist = hypot(rawScreen.x - prevRaw.x, rawScreen.y - prevRaw.y)
                    if moveDist > 1.2 {
                        let decay = exp(-moveDist * 0.016)
                        sniperExitOffset.x *= decay
                        sniperExitOffset.y *= decay
                    }
                }
            } else {
                sniperExitOffset = .zero
            }
            desiredPoint = CGPoint(
                x: min(max(rawScreen.x + sniperExitOffset.x, bounds.minX), bounds.maxX - 1),
                y: min(max(rawScreen.y + sniperExitOffset.y, bounds.minY), bounds.maxY - 1)
            )
        }
        prevRawScreenPoint = rawScreen
        
        let jitterBoost = antiJitterEnabled ? min(measuredJitterPx / 35.0, 0.18) : 0.0
        let baseSmooth = min(smoothness + jitterBoost, 0.94)
        let effectiveSmoothness = (sniperEnabled && isSniperActive) ? min(max(baseSmooth + 0.20, 0.80), 0.96) : baseSmooth
        
        let minCutoff = max(0.75, 3.6 - effectiveSmoothness * 2.75)
        let beta = (sniperEnabled && isSniperActive) ? 0.004 : (0.036 - smoothness * 0.020)
        filterX.minCutoff = minCutoff
        filterX.beta = beta
        filterY.minCutoff = minCutoff
        filterY.beta = beta
        
        let fx = filterX.filter(desiredPoint.x, dt: dt)
        let fy = filterY.filter(desiredPoint.y, dt: dt)
        let filteredPt = CGPoint(x: fx, y: fy)
        
        let finalPt: CGPoint
        if antiJitterEnabled {
            if let prevF = prevFilteredForSpeed {
                let instSpeed = hypot(filteredPt.x - prevF.x, filteredPt.y - prevF.y) / dt
                smoothedSpeedPxPerSec = smoothedSpeedPxPerSec * 0.72 + instSpeed * 0.28
            }
            prevFilteredForSpeed = filteredPt
            
            let rawDeadzone = min(max(measuredJitterPx * 1.25, 1.8), 18.0)
            let speedFactor = 1.0 / (1.0 + smoothedSpeedPxPerSec / 280.0)
            let effectiveDeadzone = (sniperEnabled && isSniperActive)
                ? rawDeadzone * 0.45 * speedFactor
                : rawDeadzone * speedFactor
            
            if let anchor = stabilizedPoint {
                let dx = filteredPt.x - anchor.x
                let dy = filteredPt.y - anchor.y
                let dist = hypot(dx, dy)
                if dist <= effectiveDeadzone {
                    finalPt = anchor
                } else {
                    let pull = dist - effectiveDeadzone
                    finalPt = CGPoint(
                        x: anchor.x + (dx / dist) * pull,
                        y: anchor.y + (dy / dist) * pull
                    )
                }
            } else {
                finalPt = filteredPt
            }
            stabilizedPoint = finalPt
        } else {
            finalPt = filteredPt
            stabilizedPoint = filteredPt
        }
        return finalPt
    }
    
    private func resolveTimeTravelPoint(at now: Date) -> CGPoint? {
        guard timeTravelEnabled, !cursorHistory.isEmpty else {
            return lastFilteredPoint ?? CGEvent(source: nil)?.location
        }
        let targetTime = now.addingTimeInterval(-timeTravelMs / 1000.0)
        var best = cursorHistory[0]
        var minDiff = abs(best.time.timeIntervalSince(targetTime))
        for sample in cursorHistory {
            let diff = abs(sample.time.timeIntervalSince(targetTime))
            if diff < minDiff {
                minDiff = diff
                best = sample
            }
        }
        return best.point
    }
    
    private func averageRecentHandPoints() -> simd_double2? {
        averagePoints2D(recentHandPoints)
    }
    
    private func averagePoints2D(_ pts: [simd_double2]) -> simd_double2? {
        guard !pts.isEmpty else { return nil }
        var sum = simd_double2(0, 0)
        for p in pts { sum += p }
        return sum / Double(pts.count)
    }
    
    // MARK: - macOS 系统级光标、点击、拖拽与平滑滚轮
    private func moveCursorAbsolute(to target: CGPoint) {
        moveCursorRaw(to: target, draggingLeft: isHandDragging)
    }
    
    private func moveCursorRaw(to target: CGPoint, draggingLeft: Bool) {
        let moveType: CGEventType = draggingLeft ? .leftMouseDragged : .mouseMoved
        if let move = CGEvent(
            mouseEventSource: nil,
            mouseType: moveType,
            mouseCursorPosition: target,
            mouseButton: .left
        ) {
            if draggingLeft { move.flags = [] }
            move.post(tap: .cghidEventTap)
        }
    }
    
    private func performSmoothScroll(pixelDeltaY: Int32) {
        guard let event = CGEvent(
            scrollWheelEvent2Source: nil,
            units: .pixel,
            wheelCount: 1,
            wheel1: pixelDeltaY,
            wheel2: 0,
            wheel3: 0
        ) else { return }
        event.post(tap: .cghidEventTap)
    }
    
    private func postMouseButton(
        right: Bool,
        down: Bool,
        at overridePoint: CGPoint? = nil,
        clickState: Int64 = 1
    ) {
        guard hasAccessibilityPermission else { return }
        guard let loc = overridePoint ?? lastFilteredPoint ?? CGEvent(source: nil)?.location else { return }
        
        let type: CGEventType
        if right {
            type = down ? .rightMouseDown : .rightMouseUp
        } else {
            type = down ? .leftMouseDown : .leftMouseUp
        }
        let button: CGMouseButton = right ? .right : .left
        
        if let ev = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: loc, mouseButton: button) {
            ev.setIntegerValueField(.mouseEventClickState, value: clickState)
            ev.flags = []
            ev.post(tap: .cghidEventTap)
        }
    }
    
    // MARK: - 全局双击/三击 Esc 与狙击精瞄键监听
    private func installGlobalEventTapIfPossible() {
        guard eventTap == nil, hasAccessibilityPermission else { return }
        
        let mask = CGEventMask(1 << CGEventType.keyDown.rawValue)
            | CGEventMask(1 << CGEventType.flagsChanged.rawValue)
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: mask,
            callback: { _, type, event, userInfo in
                guard let userInfo else { return Unmanaged.passUnretained(event) }
                let engine = Unmanaged<VisionHandMouseEngine>.fromOpaque(userInfo).takeUnretainedValue()
                
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    Task { @MainActor in engine.reenableEventTap() }
                    return Unmanaged.passUnretained(event)
                }
                
                if type == .flagsChanged {
                    let rawFlags = event.flags.rawValue
                    Task { @MainActor in
                        engine.handleModifierFlags(CGEventFlags(rawValue: rawFlags))
                    }
                } else if type == .keyDown {
                    let keyCode = event.getIntegerValueField(.keyboardEventKeycode)
                    let isRepeat = event.getIntegerValueField(.keyboardEventAutorepeat) != 0
                    if !isRepeat && (keyCode == 53 || keyCode == 49) {
                        Task { @MainActor in
                            engine.handleKeyCode(Int(keyCode))
                        }
                    }
                }
                return Unmanaged.passUnretained(event)
            },
            userInfo: refcon
        ) else {
            isGlobalEscReady = false
            return
        }
        
        eventTap = tap
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        runLoopSource = source
        if let source {
            CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        }
        CGEvent.tapEnable(tap: tap, enable: true)
        isGlobalEscReady = true
    }
    
    private func reenableEventTap() {
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: true)
        }
    }
    
    private func tearDownEventTap() {
        if let source = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
            runLoopSource = nil
        }
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            CFMachPortInvalidate(tap)
            eventTap = nil
        }
        isGlobalEscReady = false
    }
    
    private func installLocalFallbackMonitor() {
        localKeyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged]) { [weak self] event in
            guard let self else { return event }
            var handledLocally = false
            MainActor.assumeIsolated {
                if self.eventTap != nil {
                    if event.type == .keyDown && event.keyCode == 49 && self.isCalibrating {
                        handledLocally = true
                    }
                    return
                }
                if event.type == .flagsChanged {
                    if let cgFlags = event.cgEvent?.flags {
                        self.handleModifierFlags(cgFlags)
                    }
                } else if event.type == .keyDown && !event.isARepeat && (event.keyCode == 53 || event.keyCode == 49) {
                    self.handleKeyCode(Int(event.keyCode))
                    if event.keyCode == 49 && self.isCalibrating {
                        handledLocally = true
                    }
                }
            }
            return handledLocally ? nil : event
        }
    }
    
    private func handleModifierFlags(_ flags: CGEventFlags) {
        let shouldSnipe = sniperEnabled && sniperKey.isPressed(in: flags)
        if shouldSnipe != isSniperActive {
            isSniperActive = shouldSnipe
        }
    }
    
    private func handleKeyCode(_ keyCode: Int) {
        if keyCode == 49 {
            if isCalibrating {
                handleCalibrationSpacePress()
            }
            return
        }
        
        if keyCode == 53 {
            if isCalibrating {
                cancelCalibration()
                escActionTask?.cancel()
                escPressCount = 0
                return
            }
            
            escActionTask?.cancel()
            escPressCount += 1
            
            if escPressCount >= 3 {
                escPressCount = 0
                recenterToScreenMiddle(fromShortcut: true)
                return
            }
            
            let currentCount = escPressCount
            let waitNs = UInt64(escMultiPressWindow * 1_000_000_000)
            escActionTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: waitNs)
                guard let self, !Task.isCancelled else { return }
                self.escPressCount = 0
                if currentCount == 2 {
                    self.toggleControl(fromShortcut: true)
                }
            }
        }
    }
}

