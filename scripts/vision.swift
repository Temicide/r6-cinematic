// Optional local measurements. A 3D estimate is a drawing aid, never proof of visibility.
import Foundation
import Vision
import ImageIO

struct Estimate: Codable {
    var space: [String:[Double]] = [:]   // actor's right, forward, up, relative to hips
    var screen: [String:[Double]] = [:]  // normalized from top left
}

struct Reading: Codable {
    let frame: Int
    var people: [[String:[Double]]] = []
    var depth: Estimate? = nil
    var warning: String? = nil
}

typealias Joint = VNHumanBodyPoseObservation.JointName
let joints: [(String,Joint)] = [
    ("nose",.nose), ("neck",.neck), ("hip",.root),
    ("right_shoulder",.rightShoulder), ("right_elbow",.rightElbow), ("right_wrist",.rightWrist),
    ("left_shoulder",.leftShoulder), ("left_elbow",.leftElbow), ("left_wrist",.leftWrist),
    ("right_hip",.rightHip), ("right_knee",.rightKnee), ("right_ankle",.rightAnkle),
    ("left_hip",.leftHip), ("left_knee",.leftKnee), ("left_ankle",.leftAnkle)
]

@available(macOS 14.0, *)
func estimate(_ handler: VNImageRequestHandler) throws -> Estimate? {
    let names: [(String, VNHumanBodyPose3DObservation.JointName)] = [
        ("hip",.root), ("neck",.centerShoulder), ("head",.centerHead), ("crown",.topHead),
        ("right_shoulder",.rightShoulder), ("right_elbow",.rightElbow), ("right_wrist",.rightWrist),
        ("left_shoulder",.leftShoulder), ("left_elbow",.leftElbow), ("left_wrist",.leftWrist),
        ("right_hip",.rightHip), ("right_knee",.rightKnee), ("right_ankle",.rightAnkle),
        ("left_hip",.leftHip), ("left_knee",.leftKnee), ("left_ankle",.leftAnkle)
    ]
    let request = VNDetectHumanBodyPose3DRequest()
    try handler.perform([request])
    guard let person = request.results?.first else { return nil }
    func local(_ p: SIMD4<Float>) -> [Double] { [-Double(p.x),Double(p.z),Double(p.y)] }
    var result = Estimate()
    for (key, joint) in names {
        let p = try person.recognizedPoint(joint)
        let uv = try person.pointInImage(joint)
        let xyz = local(p.position.columns.3)
        if uv.x.isFinite && uv.y.isFinite && xyz.allSatisfy({ $0.isFinite }) {
            result.space[key] = xyz
            result.screen[key] = [uv.x,1.0-uv.y]
        }
    }
    return result
}

let explicit = CommandLine.arguments[1] == "--files"
let names: [URL]
if explicit {
    // Only read the selected, oriented frames and panels supplied by the caller.
    let json = FileHandle.standardInput.readDataToEndOfFile()
    names = try JSONDecoder().decode([String].self, from: json).map { URL(fileURLWithPath: $0) }
} else {
    let dir = URL(fileURLWithPath: CommandLine.arguments[1])
    names = try FileManager.default.contentsOfDirectory(at:dir,includingPropertiesForKeys:nil)
        .filter { ["jpg","png"].contains($0.pathExtension.lowercased()) }
        .sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
}
let every = explicit ? 1 : max(1, Int(CommandLine.arguments[2]) ?? 1)
var readings: [Reading] = []
for (i,url) in names.enumerated() where i % every == 0 || i == names.count-1 {
    autoreleasepool {
        let handler = VNImageRequestHandler(url:url,orientation:.up,options:[:])
        var sample = Reading(frame:i+1)
        do {
            let request = VNDetectHumanBodyPoseRequest()
            try handler.perform([request])
            for obs in request.results ?? [] {
                let points = try obs.recognizedPoints(.all)
                var p: [String:[Double]] = [:]
                for (label,joint) in joints {
                    if let v = points[joint], v.confidence >= (explicit ? 0.12 : 0.35) {
                        p[label] = [Double(v.location.x),1.0-Double(v.location.y),Double(v.confidence)]
                    }
                }
                if p.count >= 5 { sample.people.append(p) }
            }
            if explicit, #available(macOS 14.0, *) { sample.depth = try estimate(handler) }
        } catch { sample.warning = error.localizedDescription }
        readings.append(sample)
    }
}
FileHandle.standardOutput.write(try JSONEncoder().encode(readings))
