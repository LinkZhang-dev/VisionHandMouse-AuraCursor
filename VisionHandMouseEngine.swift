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

/// 校准阶段：四角依次标定 -> 中心居中静止采样 1.2 秒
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

// MARK: - 后台手部视觉采集

nonisolated private struct HandSample: Sendable {
    let hasPrimaryHand: Bool
    let isBridged: Bool
    let primaryPalm: simd_double2
    let primaryIndexRatio: Double
    let primaryMiddleRatio: Double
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
    let indexRatio: Double?
    let middleRatio: Double?
    let coreJoints: [VNHumanHandPoseObservation.JointName: (pos: simd_double2, conf: Double)]
    let joints: [VNHumanHandPoseObservation.JointName: CGPoint]
}

nonisolated private final class HandCameraService: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.visionhandmouse.camera.session")
    private let visionQueue = DispatchQueue(label: "com.visionhandmouse.camera.vision", qos: .userInteractive)
    private let ciContext = CIContext(options: nil)
    private let handPoseRequest = VNDetectHumanHandPoseRequest()
    
    private let stateLock = NSLock()
    private var _previewEnabled: Bool = false
    private var _maxHandCount: Int = 2
    
    private var lastPrimaryPalm: simd_double2?
    private var runningHandScale: Double?
    private var lastCoreOffsets: [VNHumanHandPoseObservation.JointName: simd_double2] = [:]
    private var lastValidIndexRatio: Double = 0.65
    private var lastValidMiddleRatio: Double = 0.65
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
            onStatusChange?("缺少摄像头权限说明", false)
            return
        }
        
        let status = AVCaptureDevice.authorizationStatus(for: .video)
        switch status {
        case .authorized:
            startSessionOnQueue()
        case .notDetermined:
            onStatusChange?("等待授权摄像头…", false)
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                guard let self else { return }
                if granted {
                    self.startSessionOnQueue()
                } else {
                    self.onStatusChange?("未授予摄像头权限", false)
                }
            }
        case .denied, .restricted:
            onStatusChange?("请在系统设置开启摄像头", false)
        @unknown default:
            onStatusChange?("摄像头不可用", false)
        }
    }
    
    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning { self.session.stopRunning() }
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
            if !self.session.isRunning { self.session.startRunning() }
            self.onStatusChange?("摄像头就绪", true)
        }
    }
    
    private func configureSession() -> Bool {
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        
        guard let device = AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            onStatusChange?("未找到摄像头", false)
            return false
        }
        session.addInput(input)
        
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: visionQueue)
        
        guard session.canAddOutput(output) else {
            onStatusChange?("视频输出失败", false)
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
                if w >= 640 && w <= 960 { score += 25.0 }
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
            let safeDuration = CMTimeMinimum(CMTimeMaximum(cap60, bestRange.minFrameDuration), bestRange.maxFrameDuration)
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
        do { try handler.perform([handPoseRequest]) } catch { return }
        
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
                if let jc = ptWithConf(name, minConf: 0.12) { coreMap[name] = jc }
            }
            
            let palm: simd_double2
            if coreMap.count >= 2 {
                var wSum = 0.0, pSum = simd_double2(0, 0)
                for (_, jc) in coreMap {
                    let w = max(jc.conf, 0.12)
                    pSum += jc.pos * w
                    wSum += w
                }
                palm = pSum / max(wSum, 1e-6)
            } else {
                var wSum = 0.0, pSum = simd_double2(0, 0), count = 0
                for (_, p) in pts where p.confidence >= 0.14 {
                    let x = isConnectionMirrored ? Double(p.location.x) : (1.0 - Double(p.location.x))
                    let y = 1.0 - Double(p.location.y)
                    pSum += simd_double2(x, y) * Double(p.confidence)
                    wSum += Double(p.confidence)
                    count += 1
                }
                guard count >= 2 else { continue }
                palm = pSum / max(wSum, 1e-6)
            }
            
            var scaleCues: [Double] = []
            if let w = pt(.wrist), let m = pt(.middleMCP) { scaleCues.append(simd_length(m - w)) }
            if let w = pt(.wrist), let idx = pt(.indexMCP) { scaleCues.append(simd_length(idx - w) * 1.04) }
            if let idx = pt(.indexMCP), let lit = pt(.littleMCP) { scaleCues.append(simd_length(lit - idx) * 1.38) }
            if let idx = pt(.indexMCP), let pip = pt(.indexPIP) { scaleCues.append(simd_length(pip - idx) * 2.25) }
            if let mid = pt(.middleMCP), let pip = pt(.middlePIP) { scaleCues.append(simd_length(pip - mid) * 2.10) }
            
            let rawScale = max(scaleCues.max() ?? 0.14, 0.045)
            let thumbPt = pt(.thumbTip, minConf: 0.13)
            let indexPt = pt(.indexTip, minConf: 0.13)
            let middlePt = pt(.middleTip, minConf: 0.13)
            let effectiveScale = runningHandScale.map { max(rawScale, $0 * 0.80) } ?? rawScale
            
            let idxRatio: Double? = (thumbPt != nil && indexPt != nil) ? (simd_length(thumbPt! - indexPt!) / effectiveScale) : nil
            let midRatio: Double? = (thumbPt != nil && middlePt != nil) ? (simd_length(thumbPt! - middlePt!) / effectiveScale) : nil
            
            var jointMap: [VNHumanHandPoseObservation.JointName: CGPoint] = [:]
            if isPreviewEnabled() {
                for (name, p) in pts where p.confidence >= 0.16 {
                    let x = isConnectionMirrored ? Double(p.location.x) : (1.0 - Double(p.location.x))
                    let y = 1.0 - Double(p.location.y)
                    jointMap[name] = CGPoint(x: x, y: y)
                }
            }
            
            parsed.append(ParsedHand(palm: palm, scale: rawScale, indexRatio: idxRatio, middleRatio: midRatio, coreJoints: coreMap, joints: jointMap))
        }
        
        guard !parsed.isEmpty else {
            if let lastPalm = lastPrimaryPalm, now.timeIntervalSince(lastHandDetectedTime) <= 0.22 {
                onHandSample?(HandSample(
                    hasPrimaryHand: true, isBridged: true, primaryPalm: lastPalm,
                    primaryIndexRatio: lastValidIndexRatio, primaryMiddleRatio: lastValidMiddleRatio,
                    hasSecondaryHand: false, secondaryPalm: .zero, secondaryIndexRatio: 1.0, timestamp: now
                ))
            } else {
                onHandSample?(HandSample(
                    hasPrimaryHand: false, isBridged: false, primaryPalm: .zero,
                    primaryIndexRatio: 1.0, primaryMiddleRatio: 1.0,
                    hasSecondaryHand: false, secondaryPalm: .zero, secondaryIndexRatio: 1.0, timestamp: now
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
            primaryIndex = simd_length(parsed[0].palm - prev) <= simd_length(parsed[1].palm - prev) ? 0 : 1
        } else {
            primaryIndex = parsed[0].scale >= parsed[1].scale ? 0 : 1
        }
        
        let primary = parsed[primaryIndex]
        let secondary: ParsedHand? = parsed.count > 1 ? parsed[1 - primaryIndex] : nil
        
        var stablePalm = primary.palm
        if primary.coreJoints.count >= 2 && !lastCoreOffsets.isEmpty {
            var estSum = simd_double2(0, 0), wSum = 0.0
            for (name, jc) in primary.coreJoints {
                if let known = lastCoreOffsets[name] {
                    let w = max(jc.conf, 0.15)
                    estSum += (jc.pos - known) * w
                    wSum += w
                }
            }
            if wSum > 0.2 {
                let compWeight = primary.coreJoints.count >= 5 ? 0.25 : 0.72
                stablePalm = primary.palm * (1.0 - compWeight) + (estSum / wSum) * compWeight
            }
        }
        
        if let prev = lastPrimaryPalm, now.timeIntervalSince(lastHandDetectedTime) < 0.20, simd_length(stablePalm - prev) > 0.24 {
            if let cand = pendingJumpCandidate, simd_length(stablePalm - cand) < 0.10 {
                pendingJumpCandidate = nil
            } else {
                pendingJumpCandidate = stablePalm
                stablePalm = prev
            }
        } else {
            pendingJumpCandidate = nil
        }
        
        if primary.coreJoints.count >= 4 {
            for (name, jc) in primary.coreJoints {
                let cur = jc.pos - stablePalm
                lastCoreOffsets[name] = lastCoreOffsets[name].map { $0 * 0.82 + cur * 0.18 } ?? cur
            }
        }
        
        if let prevScale = runningHandScale {
            let alpha = primary.scale >= prevScale ? 0.22 : 0.06
            runningHandScale = prevScale * (1.0 - alpha) + primary.scale * alpha
        } else {
            runningHandScale = primary.scale
        }
        
        let resolvedIdx: Double
        if let r = primary.indexRatio { resolvedIdx = r; lastValidIndexRatio = r; lastValidIndexTime = now }
        else if now.timeIntervalSince(lastValidIndexTime) <= 0.19 { resolvedIdx = lastValidIndexRatio }
        else { resolvedIdx = 0.85 }
        
        let resolvedMid: Double
        if let r = primary.middleRatio { resolvedMid = r; lastValidMiddleRatio = r; lastValidMiddleTime = now }
        else if now.timeIntervalSince(lastValidMiddleTime) <= 0.19 { resolvedMid = lastValidMiddleRatio }
        else { resolvedMid = 0.85 }
        
        lastPrimaryPalm = stablePalm
        lastHandDetectedTime = now
        
        onHandSample?(HandSample(
            hasPrimaryHand: true, isBridged: false, primaryPalm: stablePalm,
            primaryIndexRatio: resolvedIdx, primaryMiddleRatio: resolvedMid,
            hasSecondaryHand: secondary != nil, secondaryPalm: secondary?.palm ?? .zero,
            secondaryIndexRatio: secondary?.indexRatio ?? 1.0, timestamp: now
        ))
        
        emitPreviewIfNeeded(pixelBuffer: pixelBuffer, primary: primary, secondary: secondary, stabilizedPalm: stablePalm)
    }
    
    private func emitPreviewIfNeeded(pixelBuffer: CVPixelBuffer, primary: ParsedHand?, secondary: ParsedHand?, stabilizedPalm: simd_double2?) {
        guard isPreviewEnabled(), let onPreviewFrame else { return }
        let nowSec = CFAbsoluteTimeGetCurrent()
        guard nowSec - lastPreviewEmitTime >= 0.05 else { return }
        lastPreviewEmitTime = nowSec
        
        let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = ciImage.extent
        guard extent.width > 0, extent.height > 0 else { return }
        let scale = min(480.0 / extent.width, 1.0)
        var transformed = ciImage.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        if !isConnectionMirrored {
            transformed = transformed.transformed(by: CGAffineTransform(scaleX: -1, y: 1))
        }
        guard let cgImage = ciContext.createCGImage(transformed, from: transformed.extent) else { return }
        
        onPreviewFrame(CameraPreviewFrame(
            image: cgImage,
            primaryJoints: primary?.joints ?? [:],
            secondaryJoints: secondary?.joints ?? [:],
            primaryPalm: stabilizedPalm.map { CGPoint(x: $0.x, y: $0.y) }
        ))
    }
}

private struct SavedHandSettings: Codable {
    var scrollSpeed: Double?
    var invertScroll: Bool?
    var smoothness: Double?
    var showHandCameraPreview: Bool?
    var handCalibrationPoints: [[Double]]?
    var handCenterPoint: [Double]?
    var handJitterPx: Double?
}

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
        guard let lastX = prevX else { prevX = x; prevDx = 0.0; return x }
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
        return HandCalibration(
            homography: homography,
            baseOffsetUV: simd_double2(0.5, 0.5) - mapped,
            measuredJitterPx: min(max(jitterPx, 1.5), 22.0)
        )
    }
    
    static func build(from corners: [simd_double2], measuredCenter: simd_double2? = nil, jitterPx: Double = 4.5) -> HandCalibration? {
        guard corners.count == 4 else { return nil }
        let horizSpan = 0.5 * (simd_length(corners[3] - corners[0]) + simd_length(corners[2] - corners[1]))
        let vertSpan  = 0.5 * (simd_length(corners[1] - corners[0]) + simd_length(corners[2] - corners[3]))
        guard horizSpan > 0.045, vertSpan > 0.045 else { return nil }
        guard let H = HomographySolver.solve(src: corners, dst: CalibrationCorner.allCases.map { $0.screenUV }) else { return nil }
        let base = HandCalibration(homography: H, baseOffsetUV: .zero, measuredJitterPx: min(max(jitterPx, 1.5), 22.0))
        return measuredCenter.map { base.withCenterAndJitter(measuredCenter: $0, jitterPx: jitterPx) } ?? base
    }
}

private enum HandGestureState {
    case idle
    case indexPending(start: Date, lockedPoint: CGPoint?, startScreenPt: CGPoint)
    case indexDragging
    case waitIndexRelease
    case middleScrolling
    case twoHandZooming(anchorDist: Double)
    case cooldown(until: Date)
}

@MainActor
final class VisionHandMouseEngine: NSObject, ObservableObject {
    @Published var isControlEnabled = false
    @Published var hasAccessibilityPermission = false
    @Published var isCameraRunning = false
    @Published var cameraStatusText = "未开启"
    
    @Published var calibrationStage: CalibrationStage? = nil
    @Published var showFullscreenCalibration = false
    @Published var isHandCalibrated = false
    
    @Published var previewUV: CGPoint = CGPoint(x: 0.5, y: 0.5)
    @Published var isHandDetected = false
    @Published var isHandDragging = false
    @Published var isHandScrolling = false
    @Published var isTwoHandZooming = false
    @Published var handGestureBadge = "等待手掌入镜"
    @Published var lastActionText = "先将手放在镜头前完成一次校准"
    @Published var handCalibrationPreviewCorners: [CGPoint] = []
    
    @Published var showHandCameraPreview: Bool = true {
        didSet {
            handCamera.setPreviewEnabled(showHandCameraPreview)
            if !showHandCameraPreview {
                handPreviewImage = nil
                handPreviewPrimaryJoints = [:]
                handPreviewSecondaryJoints = [:]
                handPreviewPalm = nil
            }
            saveSettings()
        }
    }
    @Published var handPreviewImage: CGImage? = nil
    @Published var handPreviewPrimaryJoints: [VNHumanHandPoseObservation.JointName: CGPoint] = [:]
    @Published var handPreviewSecondaryJoints: [VNHumanHandPoseObservation.JointName: CGPoint] = [:]
    @Published var handPreviewPalm: CGPoint? = nil
    
    // 核心设置
    @Published var smoothness: Double = 0.55 { didSet { saveSettings() } }
    @Published var scrollSpeed: Double = 1.0 { didSet { saveSettings() } }
    @Published var invertScroll: Bool = false { didSet { saveSettings() } }
    
    // 捏合阈值：真正碰到一起触发，拿开即松开
    let handPinchThreshold: Double = 0.11
    
    var isCalibrating: Bool { calibrationStage != nil }
    var totalCalibrationSteps: Int { 5 }
    
    private let settingsKey = "visionhand.clean.v1"
    private var isSettingsLoaded = false
    private var savedHandCorners: [simd_double2] = []
    private var savedHandCenter: simd_double2?
    
    private let handCamera = HandCameraService()
    private var hasStartedEngine = false
    
    private var handRenderTimer: DispatchSourceTimer?
    private var handTargetPoint: CGPoint?
    private var handRenderedPoint: CGPoint?
    private var isHandCursorFrozen = false
    
    // 触控板级 120Hz 连续滑动状态（位移平滑跟随 + 原生阶段标记 + 惯性滑行）
    private var scrollSmoothedPalm: simd_double2?
    private var scrollRemainingY: Double = 0.0
    private var scrollRemainingX: Double = 0.0
    private var scrollFracY: Double = 0.0
    private var scrollFracX: Double = 0.0
    private var scrollReleaseVelY: Double = 0.0
    private var scrollReleaseVelX: Double = 0.0
    private var hasSentScrollBegan = false
    private var isScrollMomentumActive = false
    private var hasSentMomentumBegin = false
    private var lastScrollTickTime: CFAbsoluteTime = 0
    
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
    private var lastFilteredPoint: CGPoint?
    
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var localKeyMonitor: Any?
    private var escPressCount = 0
    private var escActionTask: Task<Void, Never>?
    private var permissionTimer: Timer?
    
    override init() {
        super.init()
        loadSettings()
        isSettingsLoaded = true
        if let cal = handCalibration { handExtraOffsetUV = cal.baseOffsetUV }
        handCalibrationPreviewCorners = savedHandCorners.map { CGPoint(x: $0.x, y: $0.y) }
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
    
    private func loadSettings() {
        guard let data = UserDefaults.standard.data(forKey: settingsKey),
              let saved = try? JSONDecoder().decode(SavedHandSettings.self, from: data) else { return }
        if let v = saved.scrollSpeed { scrollSpeed = v }
        if let v = saved.invertScroll { invertScroll = v }
        if let v = saved.smoothness { smoothness = v }
        if let v = saved.showHandCameraPreview { showHandCameraPreview = v }
        if let raw = saved.handCalibrationPoints, raw.count == 4 {
            let pts = raw.compactMap { $0.count == 2 ? simd_double2($0[0], $0[1]) : nil }
            let center = saved.handCenterPoint.flatMap { $0.count == 2 ? simd_double2($0[0], $0[1]) : nil }
            if pts.count == 4, let built = HandCalibration.build(from: pts, measuredCenter: center, jitterPx: saved.handJitterPx ?? 4.5) {
                savedHandCorners = pts
                savedHandCenter = center
                handCalibration = built
                isHandCalibrated = true
                lastActionText = "已加载上次校准 · 按「启动控制」或双击 Esc"
            }
        }
    }
    
    private func saveSettings() {
        guard isSettingsLoaded else { return }
        let payload = SavedHandSettings(
            scrollSpeed: scrollSpeed,
            invertScroll: invertScroll,
            smoothness: smoothness,
            showHandCameraPreview: showHandCameraPreview,
            handCalibrationPoints: savedHandCorners.count == 4 ? savedHandCorners.map { [$0.x, $0.y] } : nil,
            handCenterPoint: savedHandCenter.map { [$0.x, $0.y] },
            handJitterPx: handCalibration?.measuredJitterPx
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
        handCamera.setMaxHandCount(2)
        handCamera.setPreviewEnabled(showHandCameraPreview)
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
        if let localKeyMonitor { NSEvent.removeMonitor(localKeyMonitor); self.localKeyMonitor = nil }
    }
    
    private func updateHandRenderLoopState() {
        if hasStartedEngine && isControlEnabled && isHandCalibrated {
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
            MainActor.assumeIsolated { self?.tickHighRateHandLoop() }
        }
        timer.resume()
        handRenderTimer = timer
    }
    
    private func stopHandRenderLoop() {
        handRenderTimer?.cancel()
        handRenderTimer = nil
        resetScrollState(sendEndIfNeeded: false)
    }
    
    private func resetScrollState(sendEndIfNeeded: Bool) {
        if sendEndIfNeeded && hasSentScrollBegan {
            postTrackpadScroll(pixelDeltaY: 0, pixelDeltaX: 0, scrollPhase: 4, momentumPhase: 0)
        }
        if sendEndIfNeeded && hasSentMomentumBegin {
            postTrackpadScroll(pixelDeltaY: 0, pixelDeltaX: 0, scrollPhase: 0, momentumPhase: 3)
        }
        scrollSmoothedPalm = nil
        scrollRemainingY = 0; scrollRemainingX = 0
        scrollFracY = 0; scrollFracX = 0
        scrollReleaseVelY = 0; scrollReleaseVelX = 0
        hasSentScrollBegan = false
        isScrollMomentumActive = false
        hasSentMomentumBegin = false
        lastScrollTickTime = 0
    }
    
    private func stopScrollMomentumIfNeeded() {
        if hasSentMomentumBegin {
            postTrackpadScroll(pixelDeltaY: 0, pixelDeltaX: 0, scrollPhase: 0, momentumPhase: 3)
            hasSentMomentumBegin = false
        }
        isScrollMomentumActive = false
        scrollReleaseVelY = 0; scrollReleaseVelX = 0
        scrollFracY = 0; scrollFracX = 0
    }
    
    private func tickHighRateHandLoop() {
        guard isControlEnabled, hasAccessibilityPermission else { return }
        
        let nowSec = CFAbsoluteTimeGetCurrent()
        let tickDt = lastScrollTickTime > 0 ? min(max(nowSec - lastScrollTickTime, 0.002), 0.03) : (1.0 / 120.0)
        lastScrollTickTime = nowSec
        
        // 120Hz 触控板级连续滑动：位移平滑追赶 + 松手惯性
        if isHandScrolling {
            let followAlpha = 1.0 - exp(-18.0 * tickDt)
            let stepY = scrollRemainingY * followAlpha
            let stepX = scrollRemainingX * followAlpha
            scrollRemainingY -= stepY
            scrollRemainingX -= stepX
            
            scrollFracY += stepY
            scrollFracX += stepX
            let dyInt = Int32(scrollFracY.rounded(.towardZero))
            let dxInt = Int32(scrollFracX.rounded(.towardZero))
            if dyInt != 0 || dxInt != 0 {
                scrollFracY -= Double(dyInt)
                scrollFracX -= Double(dxInt)
                if !hasSentScrollBegan {
                    postTrackpadScroll(pixelDeltaY: 0, pixelDeltaX: 0, scrollPhase: 1, momentumPhase: 0)
                    hasSentScrollBegan = true
                }
                postTrackpadScroll(pixelDeltaY: dyInt, pixelDeltaX: dxInt, scrollPhase: 2, momentumPhase: 0)
            }
        } else if isScrollMomentumActive {
            if hypot(scrollReleaseVelY, scrollReleaseVelX) > 25.0 {
                scrollFracY += scrollReleaseVelY * tickDt
                scrollFracX += scrollReleaseVelX * tickDt
                let dyInt = Int32(scrollFracY.rounded(.towardZero))
                let dxInt = Int32(scrollFracX.rounded(.towardZero))
                if dyInt != 0 || dxInt != 0 {
                    scrollFracY -= Double(dyInt)
                    scrollFracX -= Double(dxInt)
                    let mPhase: Int64 = hasSentMomentumBegin ? 2 : 1
                    hasSentMomentumBegin = true
                    postTrackpadScroll(pixelDeltaY: dyInt, pixelDeltaX: dxInt, scrollPhase: 0, momentumPhase: mPhase)
                }
                let decay = exp(-4.2 * tickDt)
                scrollReleaseVelY *= decay
                scrollReleaseVelX *= decay
            } else {
                stopScrollMomentumIfNeeded()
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
            let alpha = 1.0 - exp(-(44.0 - smoothness * 16.0) / 120.0)
            nextPt = CGPoint(x: current.x + dx * alpha, y: current.y + dy * alpha)
        }
        handRenderedPoint = nextPt
        lastFilteredPoint = nextPt
        moveCursorAbsolute(to: nextPt)
    }
    
    private func processHandSample(_ sample: HandSample) {
        let now = sample.timestamp
        let dt = lastHandTimestamp.map { min(max(now.timeIntervalSince($0), 0.008), 0.08) } ?? 0.033
        lastHandTimestamp = now
        
        guard sample.hasPrimaryHand else {
            isHandDetected = false
            if now.timeIntervalSince(lastHandSeenAt) > 0.35 {
                releaseHandHoldIfNeeded()
                handGestureState = .idle
                handGestureBadge = "未检测到手掌"
            }
            return
        }
        
        isHandDetected = true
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
        
        let smoothSecIdx: Double
        if sample.hasSecondaryHand {
            smoothSecIdx = smoothedSecondaryIndexRatio.map { $0 * (1 - ratioAlpha) + sample.secondaryIndexRatio * ratioAlpha } ?? sample.secondaryIndexRatio
            smoothedSecondaryIndexRatio = smoothSecIdx
        } else {
            smoothedSecondaryIndexRatio = nil
            smoothSecIdx = 1.0
        }
        
        // 碰到即触发，拿开即松开
        let baseCloseThresh = handPinchThreshold
        let indexCloseThresh = awaitingSecondIndexPinch ? (baseCloseThresh + 0.02) : baseCloseThresh
        let indexReleaseThresh = baseCloseThresh + 0.03
        let middleReleaseThresh = baseCloseThresh + 0.035
        
        indexPinchActive = indexPinchActive ? (smoothIdx < indexReleaseThresh) : (smoothIdx <= indexCloseThresh)
        middlePinchActive = middlePinchActive ? (smoothMid < middleReleaseThresh) : (smoothMid <= baseCloseThresh)
        secondaryPinchActive = sample.hasSecondaryHand
            ? (secondaryPinchActive ? (smoothSecIdx < middleReleaseThresh) : (smoothSecIdx <= baseCloseThresh))
            : false
        
        if let stage = calibrationStage {
            if case .centerSampling = stage, let start = centerSamplingStart {
                if !sample.isBridged { centerHandSamples.append(sample.primaryPalm) }
                let elapsed = Date().timeIntervalSince(start)
                calibrationStage = .centerSampling(min(max(elapsed / centerSamplingDuration, 0), 1))
                if elapsed >= centerSamplingDuration { finishHandCenterAndJitterSampling() }
            }
            return
        }
        
        guard let cal = handCalibration,
              let mappedUV = cal.mapToScreenUV(sample.primaryPalm, extraOffsetUV: handExtraOffsetUV) else { return }
        
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let rawScreen = CGPoint(
            x: bounds.minX + min(max(mappedUV.x, 0), 1) * (bounds.width - 1),
            y: bounds.minY + min(max(mappedUV.y, 0), 1) * (bounds.height - 1)
        )
        
        let finalPt = applyCursorStabilization(rawScreen: rawScreen, dt: dt, measuredJitterPx: cal.measuredJitterPx)
        previewUV = CGPoint(
            x: min(max((finalPt.x - bounds.minX) / max(bounds.width - 1, 1), 0), 1),
            y: min(max((finalPt.y - bounds.minY) / max(bounds.height - 1, 1), 0), 1)
        )
        
        guard isControlEnabled, hasAccessibilityPermission else {
            releaseHandHoldIfNeeded()
            handGestureState = .idle
            handGestureBadge = indexPinchActive ? "食指已捏合" : (middlePinchActive ? "中指已捏合" : "已识别手掌")
            return
        }
        
        let freezeCursor = updateHandGestureStateMachine(now: now, dt: dt, sample: sample, currentScreenPt: finalPt, idxRatio: smoothIdx, midRatio: smoothMid)
        isHandCursorFrozen = freezeCursor
        if !freezeCursor {
            handTargetPoint = finalPt
            if handRenderedPoint == nil {
                handRenderedPoint = finalPt
                lastFilteredPoint = finalPt
                moveCursorAbsolute(to: finalPt)
            }
        }
    }
    
    private func updateHandGestureStateMachine(now: Date, dt: Double, sample: HandSample, currentScreenPt: CGPoint, idxRatio: Double, midRatio: Double) -> Bool {
        if sample.hasSecondaryHand && indexPinchActive && secondaryPinchActive {
            cancelPendingHandLeftClick()
            let handDist = simd_length(sample.primaryPalm - sample.secondaryPalm)
            if case .twoHandZooming(let anchorDist) = handGestureState {
                let delta = handDist - anchorDist
                if abs(delta) >= 0.055 {
                    performZoomShortcut(zoomIn: delta > 0)
                    lastActionText = delta > 0 ? "双手拉远 → 放大" : "双手聚拢 → 缩小"
                    handGestureState = .twoHandZooming(anchorDist: handDist)
                }
            } else {
                releaseHandHoldIfNeeded()
                isTwoHandZooming = true
                handGestureBadge = "双手缩放中"
                handGestureState = .twoHandZooming(anchorDist: handDist)
            }
            return true
        } else if case .twoHandZooming = handGestureState {
            isTwoHandZooming = false
            handGestureBadge = "就绪"
            handGestureState = .cooldown(until: now.addingTimeInterval(0.18))
            return false
        }
        
        switch handGestureState {
        case .cooldown(let until):
            if now >= until && !indexPinchActive && !middlePinchActive { handGestureState = .idle }
            return false
            
        case .waitIndexRelease:
            if !indexPinchActive { handGestureState = .cooldown(until: now.addingTimeInterval(0.10)) }
            return true
            
        case .idle:
            if !awaitingSecondIndexPinch { handGestureBadge = "移动光标" }
            let wantsIndex = indexPinchActive && (awaitingSecondIndexPinch || !middlePinchActive || idxRatio <= midRatio)
            let wantsMiddle = middlePinchActive && !indexPinchActive && !awaitingSecondIndexPinch
            
            if wantsIndex {
                stopScrollMomentumIfNeeded()
                if awaitingSecondIndexPinch {
                    let pt = pendingFirstPinchPoint ?? lastFilteredPoint
                    cancelPendingHandLeftClick()
                    fireHandClick(right: true, at: pt)
                    handGestureBadge = "右键点击"
                    handGestureState = .waitIndexRelease
                    return true
                }
                handGestureState = .indexPending(start: now, lockedPoint: lastFilteredPoint, startScreenPt: currentScreenPt)
                handGestureBadge = "食指按下"
                return true
            } else if wantsMiddle {
                cancelPendingHandLeftClick()
                stopScrollMomentumIfNeeded()
                isHandScrolling = true
                scrollSmoothedPalm = sample.primaryPalm
                scrollRemainingY = 0; scrollRemainingX = 0
                scrollFracY = 0; scrollFracX = 0
                scrollReleaseVelY = 0; scrollReleaseVelX = 0
                hasSentScrollBegan = false
                handGestureBadge = "中指滑动中（上下/左右）"
                handGestureState = .middleScrolling
                lastActionText = "中指捏住移动即可上下、左右滑动页面"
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
            if elapsed >= 0.24 || (elapsed >= 0.14 && movedPx >= 32.0) {
                cancelPendingHandLeftClick()
                isHandDragging = true
                handGestureBadge = "拖拽中"
                handGestureState = .indexDragging
                let downPt = lockedPt ?? currentScreenPt
                moveCursorRaw(to: downPt, draggingLeft: false)
                lastFilteredPoint = downPt; stabilizedPoint = downPt
                handTargetPoint = downPt; handRenderedPoint = downPt
                filterX.reset(to: downPt.x); filterY.reset(to: downPt.y)
                postMouseButton(right: false, down: true, at: downPt)
                lastActionText = "长按拖拽中，松开手指放下"
                return false
            }
            return true
            
        case .indexDragging:
            if !indexPinchActive {
                isHandDragging = false
                handGestureBadge = "就绪"
                postMouseButton(right: false, down: false, at: lastFilteredPoint)
                lastActionText = "已放下"
                handGestureState = .cooldown(until: now.addingTimeInterval(0.10))
            }
            return false
            
        case .middleScrolling:
            if !middlePinchActive {
                isHandScrolling = false
                scrollSmoothedPalm = nil
                if hasSentScrollBegan {
                    postTrackpadScroll(pixelDeltaY: 0, pixelDeltaX: 0, scrollPhase: 4, momentumPhase: 0)
                    hasSentScrollBegan = false
                }
                if hypot(scrollReleaseVelY, scrollReleaseVelX) > 140.0 {
                    isScrollMomentumActive = true
                    hasSentMomentumBegin = false
                } else {
                    scrollReleaseVelY = 0; scrollReleaseVelX = 0
                    scrollRemainingY = 0; scrollRemainingX = 0
                }
                handGestureBadge = "就绪"
                lastActionText = "结束滑动"
                handGestureState = .cooldown(until: now.addingTimeInterval(0.10))
                return false
            }
            
            let prev = scrollSmoothedPalm ?? sample.primaryPalm
            let palmAlpha = 0.55
            let filteredPalm = prev * (1.0 - palmAlpha) + sample.primaryPalm * palmAlpha
            scrollSmoothedPalm = filteredPalm
            
            var dy = filteredPalm.y - prev.y
            var dx = filteredPalm.x - prev.x
            
            // 软主轴防抖：竖滑时压掉轻微横晃，横滑时压掉轻微竖晃
            let absY = abs(dy), absX = abs(dx)
            if absY > absX * 2.8 { dx = 0 }
            else if absX > absY * 2.8 { dy = 0 }
            
            let sign: Double = invertScroll ? -1.0 : 1.0
            let gain = 1850.0 * scrollSpeed * sign
            let deltaPxY = dy * gain
            let deltaPxX = dx * gain
            
            scrollRemainingY += deltaPxY
            scrollRemainingX += deltaPxX
            
            let safeDt = max(dt, 0.012)
            let instVelY = max(-3200.0, min(3200.0, deltaPxY / safeDt))
            let instVelX = max(-3200.0, min(3200.0, deltaPxX / safeDt))
            scrollReleaseVelY = scrollReleaseVelY * 0.65 + instVelY * 0.35
            scrollReleaseVelX = scrollReleaseVelX * 0.65 + instVelX * 0.35
            
            return false
        case .twoHandZooming:
            return true
        }
    }
    
    private func schedulePendingHandLeftClick(at lockedPt: CGPoint?) {
        pendingHandLeftClickTask?.cancel()
        awaitingSecondIndexPinch = true
        pendingFirstPinchPoint = lockedPt
        handGestureBadge = "再捏一次右键"
        pendingHandLeftClickTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 340_000_000)
            guard let self, !Task.isCancelled else { return }
            let pt = self.pendingFirstPinchPoint
            self.awaitingSecondIndexPinch = false
            self.pendingFirstPinchPoint = nil
            if self.isControlEnabled {
                self.fireHandClick(right: false, at: pt)
                self.handGestureBadge = "左键点击"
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
            handTargetPoint = pt; handRenderedPoint = pt; lastFilteredPoint = pt
        }
        lastActionText = right ? "已触发右键点击" : "已触发左键点击"
        postMouseButton(right: right, down: true, at: loc)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.025) { [weak self] in
            self?.postMouseButton(right: right, down: false, at: loc)
        }
    }
    
    private func performZoomShortcut(zoomIn: Bool) {
        guard hasAccessibilityPermission else { return }
        let keyCode: CGKeyCode = zoomIn ? 24 : 27
        if let down = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: true) {
            down.flags = .maskCommand; down.post(tap: .cghidEventTap)
        }
        if let up = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: false) {
            up.flags = .maskCommand; up.post(tap: .cghidEventTap)
        }
    }
    
    private func releaseHandHoldIfNeeded() {
        cancelPendingHandLeftClick()
        if isHandDragging {
            isHandDragging = false
            if hasAccessibilityPermission { postMouseButton(right: false, down: false, at: lastFilteredPoint) }
        }
        isHandScrolling = false
        resetScrollState(sendEndIfNeeded: true)
        isTwoHandZooming = false
        isHandCursorFrozen = false
    }
    
    // MARK: - 开关、5 步校准与重置居中
    func toggleControl(fromShortcut: Bool = false) {
        if isControlEnabled {
            releaseHandHoldIfNeeded()
            handGestureState = .idle
            isControlEnabled = false
            updateHandRenderLoopState()
            resetPrecisionState()
            lastActionText = "已暂停控制（双击 Esc 可重新启动）"
            if fromShortcut { NSSound(named: NSSound.Name("Pop"))?.play() }
            return
        }
        guard hasAccessibilityPermission else {
            if !fromShortcut { requestAccessibilityPermission() }
            lastActionText = "请先点击右上角「开启权限」"
            if fromShortcut { NSSound.beep() }
            return
        }
        guard isCameraRunning else {
            lastActionText = "请先开启摄像头权限"
            return
        }
        guard isHandCalibrated else {
            if !fromShortcut { startFourCornerCalibration() }
            return
        }
        resetPrecisionState()
        handGestureState = .idle
        isControlEnabled = true
        updateHandRenderLoopState()
        lastActionText = "控制中 · 双击 Esc 暂停 · 三击 Esc 居中"
        if fromShortcut { NSSound(named: NSSound.Name("Glass"))?.play() }
    }
    
    func startFourCornerCalibration() {
        releaseHandHoldIfNeeded()
        handGestureState = .idle
        isControlEnabled = false
        stopHandRenderLoop()
        resetPrecisionState()
        capturedHandCorners = []
        pendingHandCalibration = nil
        centerHandSamples = []
        centerSamplingStart = nil
        calibrationStage = .corner(.topLeft)
        showFullscreenCalibration = true
        handExtraOffsetUV = .zero
        lastActionText = "校准第 1/5 步：手掌移到画面左上角，按空格键"
    }
    
    func cancelCalibration() {
        calibrationStage = nil
        showFullscreenCalibration = false
        capturedHandCorners = []
        pendingHandCalibration = nil
        centerHandSamples = []
        centerSamplingStart = nil
        if let cal = handCalibration { handExtraOffsetUV = cal.baseOffsetUV }
        lastActionText = isHandCalibrated ? "已取消校准" : "请完成一次校准后再启动"
    }
    
    func handleCalibrationSpacePress() {
        guard let stage = calibrationStage else { return }
        switch stage {
        case .corner(let corner):
            guard isHandDetected, !recentHandPoints.isEmpty else {
                lastActionText = "没看到手，请把手举到摄像头前"
                NSSound.beep()
                return
            }
            let sum = recentHandPoints.reduce(simd_double2(0, 0), +)
            capturedHandCorners.append(sum / Double(recentHandPoints.count))
            NSSound(named: NSSound.Name("Tink"))?.play()
            if let next = CalibrationCorner(rawValue: corner.rawValue + 1) {
                calibrationStage = .corner(next)
            } else if let built = HandCalibration.build(from: capturedHandCorners) {
                pendingHandCalibration = built
                calibrationStage = .centerReady
            } else {
                NSSound.beep()
                capturedHandCorners = []
                calibrationStage = .corner(.topLeft)
                lastActionText = "四个角距离太近了，请稍微拉大移动范围重试"
            }
        case .centerReady:
            guard isHandDetected else { NSSound.beep(); return }
            centerHandSamples = []
            centerSamplingStart = Date()
            calibrationStage = .centerSampling(0)
            NSSound(named: NSSound.Name("Tink"))?.play()
        case .centerSampling:
            break
        }
    }
    
    private func finishHandCenterAndJitterSampling() {
        guard let baseCal = pendingHandCalibration else { cancelCalibration(); return }
        let samples = centerHandSamples.isEmpty ? recentHandPoints : centerHandSamples
        guard !samples.isEmpty else { cancelCalibration(); return }
        let centerPalm = samples.reduce(simd_double2(0, 0), +) / Double(samples.count)
        let mappedCenter = baseCal.mapRawUV(centerPalm) ?? simd_double2(0.5, 0.5)
        let offset = simd_double2(0.5, 0.5) - mappedCenter
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let pts = samples.compactMap { p -> CGPoint? in
            guard let uv = baseCal.mapToScreenUV(p, extraOffsetUV: offset) else { return nil }
            return CGPoint(x: bounds.minX + min(max(uv.x, 0), 1) * (bounds.width - 1),
                           y: bounds.minY + min(max(uv.y, 0), 1) * (bounds.height - 1))
        }
        var jitter = 4.5
        if pts.count >= 5 {
            let mx = pts.reduce(0) { $0 + $1.x } / Double(pts.count)
            let my = pts.reduce(0) { $0 + $1.y } / Double(pts.count)
            let d = pts.map { hypot($0.x - mx, $0.y - my) }.sorted()
            jitter = d[min(Int(Double(d.count - 1) * 0.90), d.count - 1)]
        }
        let finalCal = baseCal.withCenterAndJitter(measuredCenter: centerPalm, jitterPx: jitter)
        handCalibration = finalCal
        savedHandCorners = capturedHandCorners
        savedHandCenter = centerPalm
        isHandCalibrated = true
        handExtraOffsetUV = finalCal.baseOffsetUV
        handCalibrationPreviewCorners = capturedHandCorners.map { CGPoint(x: $0.x, y: $0.y) }
        calibrationStage = nil
        showFullscreenCalibration = false
        pendingHandCalibration = nil
        resetPrecisionState()
        snapCursorToCenter()
        saveSettings()
        NSSound(named: NSSound.Name("Glass"))?.play()
        lastActionText = "校准完成，点击「启动控制」或双击 Esc 开始"
    }
    
    func recenterToScreenMiddle(fromShortcut: Bool = false) {
        guard let cal = handCalibration, !recentHandPoints.isEmpty else {
            if fromShortcut { NSSound.beep() }
            return
        }
        let tail = Array(recentHandPoints.suffix(4))
        let currentPalm = tail.reduce(simd_double2(0, 0), +) / Double(tail.count)
        guard let rawUV = cal.mapRawUV(currentPalm) else { return }
        handExtraOffsetUV = simd_double2(0.5, 0.5) - rawUV
        resetPrecisionState()
        snapCursorToCenter()
        lastActionText = "已重置到屏幕中心"
        NSSound(named: NSSound.Name("Ping"))?.play()
    }
    
    private func snapCursorToCenter() {
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let c = CGPoint(x: bounds.midX, y: bounds.midY)
        previewUV = CGPoint(x: 0.5, y: 0.5)
        lastFilteredPoint = c; stabilizedPoint = c
        handTargetPoint = c; handRenderedPoint = c
        filterX.reset(to: c.x); filterY.reset(to: c.y)
        if hasAccessibilityPermission { moveCursorAbsolute(to: c) }
    }
    
    private func resetPrecisionState() {
        filterX.reset(); filterY.reset()
        stabilizedPoint = nil; handTargetPoint = nil; handRenderedPoint = nil
        isHandCursorFrozen = false; prevFilteredForSpeed = nil; smoothedSpeedPxPerSec = 0
        resetScrollState(sendEndIfNeeded: false)
    }
    
    func refreshAccessibilityStatus() { hasAccessibilityPermission = AXIsProcessTrusted() }
    
    func requestAccessibilityPermission() {
        _ = AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary)
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility") {
            NSWorkspace.shared.open(url)
        }
        refreshAccessibilityStatus()
    }
    
    private func applyCursorStabilization(rawScreen: CGPoint, dt: Double, measuredJitterPx: Double) -> CGPoint {
        let baseSmooth = min(smoothness + min(measuredJitterPx / 35.0, 0.18), 0.94)
        filterX.minCutoff = max(0.75, 3.6 - baseSmooth * 2.75)
        filterX.beta = 0.036 - smoothness * 0.020
        filterY.minCutoff = filterX.minCutoff
        filterY.beta = filterX.beta
        
        let filteredPt = CGPoint(x: filterX.filter(rawScreen.x, dt: dt), y: filterY.filter(rawScreen.y, dt: dt))
        if let prevF = prevFilteredForSpeed {
            let speed = hypot(filteredPt.x - prevF.x, filteredPt.y - prevF.y) / dt
            smoothedSpeedPxPerSec = smoothedSpeedPxPerSec * 0.72 + speed * 0.28
        }
        prevFilteredForSpeed = filteredPt
        
        let deadzone = min(max(measuredJitterPx * 1.25, 1.8), 18.0) / (1.0 + smoothedSpeedPxPerSec / 280.0)
        if let anchor = stabilizedPoint {
            let dx = filteredPt.x - anchor.x, dy = filteredPt.y - anchor.y
            let dist = hypot(dx, dy)
            if dist <= deadzone { return anchor }
            let pull = dist - deadzone
            let out = CGPoint(x: anchor.x + (dx / dist) * pull, y: anchor.y + (dy / dist) * pull)
            stabilizedPoint = out
            return out
        }
        stabilizedPoint = filteredPt
        return filteredPt
    }
    
    private func moveCursorAbsolute(to target: CGPoint) { moveCursorRaw(to: target, draggingLeft: isHandDragging) }
    
    private func moveCursorRaw(to target: CGPoint, draggingLeft: Bool) {
        if let ev = CGEvent(mouseEventSource: nil, mouseType: draggingLeft ? .leftMouseDragged : .mouseMoved, mouseCursorPosition: target, mouseButton: .left) {
            if draggingLeft { ev.flags = [] }
            ev.post(tap: .cghidEventTap)
        }
    }
    
    private func postTrackpadScroll(pixelDeltaY: Int32, pixelDeltaX: Int32, scrollPhase: Int64, momentumPhase: Int64) {
        guard hasAccessibilityPermission,
              let event = CGEvent(
                scrollWheelEvent2Source: nil,
                units: .pixel,
                wheelCount: 2,
                wheel1: pixelDeltaY,
                wheel2: pixelDeltaX,
                wheel3: 0
              ) else { return }
        event.setIntegerValueField(.scrollWheelEventIsContinuous, value: 1)
        if let phaseField = CGEventField(rawValue: 99) {
            event.setIntegerValueField(phaseField, value: scrollPhase)
        }
        if let momentumField = CGEventField(rawValue: 123) {
            event.setIntegerValueField(momentumField, value: momentumPhase)
        }
        event.post(tap: .cghidEventTap)
    }
    
    private func postMouseButton(right: Bool, down: Bool, at overridePoint: CGPoint? = nil) {
        guard hasAccessibilityPermission, let loc = overridePoint ?? lastFilteredPoint ?? CGEvent(source: nil)?.location else { return }
        let type: CGEventType = right ? (down ? .rightMouseDown : .rightMouseUp) : (down ? .leftMouseDown : .leftMouseUp)
        if let ev = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: loc, mouseButton: right ? .right : .left) {
            ev.setIntegerValueField(.mouseEventClickState, value: 1)
            ev.flags = []
            ev.post(tap: .cghidEventTap)
        }
    }
    
    private func installGlobalEventTapIfPossible() {
        guard eventTap == nil, hasAccessibilityPermission else { return }
        let mask = CGEventMask(1 << CGEventType.keyDown.rawValue)
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap, place: .headInsertEventTap, options: .defaultTap, eventsOfInterest: mask,
            callback: { _, type, event, userInfo in
                guard let userInfo else { return Unmanaged.passUnretained(event) }
                let engine = Unmanaged<VisionHandMouseEngine>.fromOpaque(userInfo).takeUnretainedValue()
                if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                    Task { @MainActor in engine.reenableEventTap() }
                    return Unmanaged.passUnretained(event)
                }
                let code = event.getIntegerValueField(.keyboardEventKeycode)
                if event.getIntegerValueField(.keyboardEventAutorepeat) == 0 && (code == 53 || code == 49) {
                    Task { @MainActor in engine.handleKeyCode(Int(code)) }
                }
                return Unmanaged.passUnretained(event)
            }, userInfo: refcon
        ) else { return }
        eventTap = tap
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        runLoopSource = source
        if let source { CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes) }
        CGEvent.tapEnable(tap: tap, enable: true)
    }
    
    private func reenableEventTap() { if let tap = eventTap { CGEvent.tapEnable(tap: tap, enable: true) } }
    
    private func tearDownEventTap() {
        if let source = runLoopSource { CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes); runLoopSource = nil }
        if let tap = eventTap { CGEvent.tapEnable(tap: tap, enable: false); CFMachPortInvalidate(tap); eventTap = nil }
    }
    
    private func installLocalFallbackMonitor() {
        localKeyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            var handled = false
            MainActor.assumeIsolated {
                if self.eventTap == nil && !event.isARepeat && (event.keyCode == 53 || event.keyCode == 49) {
                    self.handleKeyCode(Int(event.keyCode))
                }
                if event.keyCode == 49 && self.isCalibrating { handled = true }
            }
            return handled ? nil : event
        }
    }
    
    private func handleKeyCode(_ keyCode: Int) {
        if keyCode == 49 && isCalibrating { handleCalibrationSpacePress(); return }
        guard keyCode == 53 else { return }
        if isCalibrating { cancelCalibration(); escActionTask?.cancel(); escPressCount = 0; return }
        escActionTask?.cancel()
        escPressCount += 1
        if escPressCount >= 3 { escPressCount = 0; recenterToScreenMiddle(fromShortcut: true); return }
        let count = escPressCount
        escActionTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 480_000_000)
            guard let self, !Task.isCancelled else { return }
            self.escPressCount = 0
            if count == 2 { self.toggleControl(fromShortcut: true) }
        }
    }
}

