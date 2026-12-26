-- Studio only. Reuse the original matching V2.22 model and its real six joints.
local provider = game:GetService("AnimationClipProvider")
local Rig = {}
local parts = { "Torso", "Head", "Right Arm", "Left Arm", "Right Leg", "Left Leg" }
local names = { "RootJoint", "Neck", "Right Shoulder", "Left Shoulder", "Right Hip", "Left Hip" }
local function cf(v)
	return CFrame.new(table.unpack(v, 1, 12))
end

local pool = script.Parent:WaitForChild("Stock")

function Rig.reserve(name, holder)
	local model = pool:FindFirstChildWhichIsA("Model")
	assert(model, "The local review is missing its stock R6 rig")
	local humanoid = model:FindFirstChildOfClass("Humanoid")
	assert(humanoid and humanoid.RigType == Enum.HumanoidRigType.R6, "Use the existing R6 review cast")
	humanoid.RequiresNeck = false
	humanoid.AutoRotate = false
	humanoid.EvaluateStateMachine = false
	humanoid.DisplayDistanceType = Enum.HumanoidDisplayDistanceType.None
	local bases = {}
	for _, part in model:GetChildren() do
		if part:IsA("BasePart") then
			part.Anchored = true
			part.CanCollide = false
			part.CanTouch = false
			part.CanQuery = false
			part.LocalTransparencyModifier = 0
			bases[part.Name] = part
		end
	end
	bases.HumanoidRootPart.Transparency = 1
	model.Name = name
	model.Parent = holder
	return { bases = bases, extras = {} }
end

function Rig.release(holder)
	for _, model in holder:GetChildren() do
		if model:IsA("Model") and model:FindFirstChildOfClass("Humanoid") then
			model.Name = "Stock" .. (#pool:GetChildren() + 1)
			model.Parent = pool
		end
	end
end

function Rig.new(basis, clip, record, rig)
	local joints = {}
	local function same(a, b)
		return (a.Position - b.Position).Magnitude < 0.0001
			and a.LookVector:Dot(b.LookVector) > 0.99999
			and a.UpVector:Dot(b.UpVector) > 0.99999
	end
	for i, label in parts do
		local j = rig:FindFirstChild(names[i], true)
		assert(
			j and j.Part1 == rig[label] and j.Part0 == (if i == 1 then rig.HumanoidRootPart else rig.Torso),
			"Check R6 joint " .. label
		)
		assert(
			same(j.C0, cf(basis[label][1])) and same(j.C1, cf(basis[label][2])),
			"Mismatched R6 rest frame " .. label
		)
		j.Transform = CFrame.identity
		joints[label] = j
	end
	local animator = rig:FindFirstChildOfClass("Humanoid"):FindFirstChildOfClass("Animator")
	local animation = Instance.new("Animation")
	animation.AnimationId = provider:RegisterAnimationClip(clip)
	local track = animator:LoadAnimation(animation)
	local roots = {}
	for i, v in record.roots do
		roots[i] = cf(v)
	end
	local function cue(seconds)
		if track.Length <= 0 then
			return nil
		end
		if not track.IsPlaying then
			track:Play(0, 1, 0)
		end
		track.TimePosition = math.clamp(seconds + 1e-7, 0, track.Length - 1e-6)
		return true
	end
	local function read(seconds, fps)
		local time = seconds * fps
		local i = math.min(math.floor(time) + 1, #roots)
		local origin = roots[i]:Lerp(roots[i + 1] or roots[i], math.clamp(time - i + 1, 0, 1))
		local row = {}
		for _, label in parts do
			local j = joints[label]
			row[label] = (if label == "Torso" then origin else row.Torso) * j.C0 * j.Transform * j.C1:Inverse()
		end
		return row
	end
	return {
		model = rig,
		track = track,
		joints = joints,
		cue = cue,
		read = read,
		animator = animator,
		destroy = function()
			track:Stop(0)
			track:Destroy()
			animation:Destroy()
			for _, j in joints do
				j.Transform = CFrame.identity
			end
		end,
	}
end

return Rig
