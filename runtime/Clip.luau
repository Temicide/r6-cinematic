-- Gameplay. The controller remains responsible for displacement, hits and other game rules.
local RunService = game:GetService("RunService")
local definition = game:GetService("HttpService"):JSONDecode(require(script.Parent:WaitForChild("Motion")))
local registered = {}
local Clip = { fps = definition.fps, frames = definition.frames, duration = definition.frames / definition.fps }
local function find(role)
	return assert(definition.actors[role], "Unknown R6 role " .. tostring(role))
end
function Clip.info(role)
	local a = find(role)
	return {
		speed = a.speed,
		loop = definition.loop,
		priority = definition.priority,
		mask = table.clone(a.mask),
		events = table.clone(a.events),
	}
end
-- Return an offset relative to the character's starting root, including the end of a cycle.
-- Sample one traversal. Accumulate the controller's actual movement separately.
function Clip.path(role, seconds)
	local a = find(role)
	if not a.path then
		return CFrame.identity
	end
	local f = math.clamp(seconds * definition.fps, 0, definition.frames)
	local i = math.floor(f) + 1
	local x = a.path[i]
	local y = a.path[i + 1] or x
	return CFrame.new(table.unpack(x)):Lerp(CFrame.new(table.unpack(y)), f - i + 1)
end

-- Named, stock R6 part and prop centre relative to it. No ownership or weld changes.
function Clip.grip(role, prop, seconds)
	local a = find(role)
	local held = a.grips and a.grips[prop]
	if not held then
		return nil
	end
	local tick = math.max(0, seconds * definition.fps)
	if math.abs(tick - math.round(tick)) < 1e-6 then
		tick = math.round(tick)
	end
	if definition.loop then
		tick = tick % definition.frames
	end
	if tick >= definition.frames then
		return nil
	end
	local i = math.floor(tick) + 1
	local left = held[tostring(i)]
	if not left then
		return nil
	end
	local u = tick - i + 1
	local localFrame = CFrame.new(table.unpack(left[2]))
	if u == 0 or i == definition.frames and not definition.loop or left[3] == "hold" then
		return left[1], localFrame
	end
	if left[3] == "free" then
		return nil
	end
	local right = held[tostring(i % definition.frames + 1)]
	if not right or left[1] ~= right[1] then
		return nil
	end
	return left[1], localFrame:Lerp(CFrame.new(table.unpack(right[2])), u)
end

local function resolve(role, id)
	if id ~= nil then
		local value = tostring(id):gsub("^rbxassetid://", "")
		assert(value:match("^%d+$") and tonumber(value) > 0, "Use an authorized animation asset ID")
		return "rbxassetid://" .. value
	end
	assert(RunService:IsStudio(), "Provide the animation assetId for this experience")
	if not registered[role] then
		local clip = script.Parent:WaitForChild("Clips"):WaitForChild(role, 5)
		assert(clip and clip:IsA("KeyframeSequence"), "Missing Studio sequence for " .. role)
		registered[role] = game:GetService("AnimationClipProvider"):RegisterAnimationClip(clip)
	end
	return registered[role]
end

function Clip.play(animator, role, options)
	local a = find(role)
	assert(
		animator and animator:IsA("Animator") and animator:IsDescendantOf(workspace),
		"Use the in-world character's Animator"
	)
	local owner = animator.Parent
	if owner:IsA("Humanoid") then
		assert(owner.RigType == Enum.HumanoidRigType.R6, "Use a stock R6 rig")
	end
	local opt = options or {}
	local speed = opt.speed or 1
	local fadeIn = opt.fadeIn or 0.06
	local weight = opt.weight or 1
	assert(
		speed > 0 and speed < math.huge and fadeIn >= 0 and weight > 0 and weight <= 1,
		"Check fade, weight and playback speed"
	)
	local asset = resolve(role, opt.assetId)
	local anim = Instance.new("Animation")
	anim.Name = definition.name .. "_" .. role
	anim.AnimationId = asset
	local ok, track = pcall(function()
		return animator:LoadAnimation(anim)
	end)
	if not ok then
		anim:Destroy()
		error(track, 2)
	end
	track.Priority = Enum.AnimationPriority[definition.priority]
	track.Looped = definition.loop
	local connections = {}
	local closed = false
	local ending = nil
	local h = { track = track }
	local function close(reason)
		if closed then
			return
		end
		closed = true
		for _, c in connections do
			c:Disconnect()
		end
		track:Destroy()
		anim:Destroy()
		if opt.onDone then
			local success, why = pcall(opt.onDone, reason)
			if not success then
				warn(why)
			end
		end
	end
	local function listen(signal, fn)
		table.insert(connections, signal:Connect(fn))
	end
	if opt.onEvent then
		local names = {}
		for _, event in a.events do
			local name = event[2]
			if names[name] then
				continue
			end
			names[name] = true
			listen(track:GetMarkerReachedSignal(name), function(payload)
				if not closed and not ending then
					opt.onEvent(name, payload, role)
				end
			end)
		end
	end
	listen(track.Ended, function()
		close(ending or "ended")
	end)
	listen(animator.AncestryChanged, function()
		if not animator:IsDescendantOf(workspace) then
			close("removed")
		end
	end)
	function h.stop(fadeOut)
		if closed or ending then
			return
		end
		ending = "cancelled"
		if track.Length == 0 then
			track:Stop(0)
			close(ending)
		else
			track:Stop(fadeOut or 0.08)
		end
	end
	function h.setSpeed(studsPerSecond)
		assert(a.speed and studsPerSecond >= 0, "Use this on a stride with a nonnegative controller speed")
		if not closed then
			track:AdjustSpeed(studsPerSecond / a.speed)
		end
	end
	local started, why = pcall(function()
		track:Play(fadeIn, weight, speed)
	end)
	if not started then
		close("error")
		error(why, 2)
	end
	task.delay(opt.loadTimeout or 12, function()
		if not closed and track.Length <= 0 then
			warn("Animation did not load. Check permission and ownership of the asset for " .. role)
			close("unavailable")
		end
	end)
	return h
end

return Clip
