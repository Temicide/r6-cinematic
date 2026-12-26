-- R6 scene playback. The module only creates clones and temporary props, never drives live motors.
local HttpService = game:GetService("HttpService")
local RunService = game:GetService("RunService")
local Workspace = game:GetService("Workspace")
local Player = {}
local parts = { "Torso", "Head", "Right Arm", "Left Arm", "Right Leg", "Left Leg" }

local function transform(v)
	return CFrame.new(table.unpack(v, 1, 12))
end

function Player.decode(source)
	if type(source) == "table" and source.decoded then
		return source
	end
	assert(type(source) == "string", "Use the result of require(folder.Take)")
	local d = HttpService:JSONDecode(source)
	assert(d.version == 1 and d.frames > 1 and d.fps > 0, "Unsupported R6 scene")
	d.duration = d.frames / d.fps
	d.cut = {}
	for _, f in d.cuts do
		d.cut[f] = true
	end
	for _, a in d.actors do
		if a.roots then
			a.drive = {}
			for i, v in a.roots do
				a.drive[i] = transform(v)
			end
		end
		if d.loop and a.roots and a.roots[d.frames + 1] then
			a.cycle = transform(a.roots[d.frames + 1]) * transform(a.roots[1]):Inverse()
		end
		if a.curve then
			for _, pass in a.curve do
				for _, samples in pass do
					for q, raw in samples do
						samples[q] = transform(raw)
					end
				end
			end
		end
		for _, label in parts do
			if a.stride then
				for i, v in a.stride[label] do
					a.stride[label][i] = transform(v)
				end
			end
			local track = a.parts[label]
			assert(#track == d.frames, "Missing track for " .. label)
			for i, v in track do
				track[i] = transform(v)
			end
		end
	end
	for _, p in d.props do
		for i, v in p.poses do
			p.poses[i] = transform(v)
		end
		for _, hold in p.mount do
			hold[3] = transform(hold[3])
		end
	end
	for i, v in d.lens do
		d.lens[i] = { transform(v), v[13] }
	end
	if d.optics then
		for _, samples in d.optics do
			for i, value in samples do
				samples[i] = { transform(value), value[13] }
			end
		end
	end
	d.decoded = true
	return d
end

-- Absolute time. The optional output table is reused by the player.
function Player.sample(d, seconds, out)
	assert(d.decoded, "Call Player.decode first")
	local tick = math.max(0, seconds * d.fps)
	if d.loop then
		tick = tick % d.frames
	end
	if math.abs(tick - math.round(tick)) < 1e-6 then
		tick = math.round(tick)
	end
	if d.loop and tick >= d.frames then
		tick = 0
	end
	tick = math.min(tick, d.frames)
	local i = math.min(d.frames, math.floor(tick) + 1)
	local j = if i == d.frames then (if d.loop then 1 else i) else i + 1
	local alpha = math.clamp(tick - (i - 1), 0, 1)
	out = out or { actors = {}, props = {} }
	out.frame = i
	for name, a in d.actors do
		local row = out.actors[name] or {}
		out.actors[name] = row
		local k = if a.step[i] then 0 else alpha
		local advance = nil
		if a.step[i] and a.drive and a.drive[i + 1] and alpha > 0 then
			advance = a.drive[i]:Lerp(a.drive[i + 1], alpha) * a.drive[i]:Inverse()
		end
		local curve = a.curve and a.curve[tostring(i)]
		for _, p in parts do
			local track = a.parts[p]
			local target = if j == 1 and a.cycle then a.cycle * track[j] else track[j]
			local sample = if a.stride then a.stride[p] else curve and curve[p]
			if sample and k > 0 then
				local q = math.min(3, math.floor(k * 4))
				local first = if a.stride then (i - 1) * 3 else 0
				local left = if q == 0 then track[i] else sample[first + q]
				local right = if q == 3 then target else sample[first + q + 1]
				row[p] = left:Lerp(right, k * 4 - q)
			else
				row[p] = if advance then advance * track[i] elseif k == 0 then track[i] else track[i]:Lerp(target, k)
			end
		end
	end
	for name, p in d.props do
		local owner = p.mount[tostring(i)]
		local nextOwner = p.mount[tostring(j)]
		local lift = p.air and p.air[tostring(i)]
		if lift then
			out.props[name] = p.poses[i]:Lerp(p.poses[j], alpha) + Vector3.new(0, lift * alpha * (1 - alpha), 0)
		elseif owner and nextOwner and owner[1] == nextOwner[1] and owner[2] == nextOwner[2] then
			local k = if d.actors[owner[1]].step[i] then 0 else alpha
			out.props[name] = out.actors[owner[1]][owner[2]] * owner[3]:Lerp(nextOwner[3], k)
		elseif owner and d.actors[owner[1]].step[i] then
			out.props[name] = out.actors[owner[1]][owner[2]] * owner[3]
		else
			out.props[name] = p.poses[i]:Lerp(p.poses[j], alpha)
		end
	end
	local k = if d.cut[j] then 0 else alpha
	local left, right = d.lens[i], d.lens[j]
	local samples = d.optics and d.optics[tostring(i)]
	if samples and k > 0 then
		local q = math.min(3, math.floor(k * 4))
		if q > 0 then
			left = samples[q]
		end
		if q < 3 then
			right = samples[q + 1]
		end
		k = k * 4 - q
	end
	out.camera = left[1]:Lerp(right[1], k)
	out.fov = left[2] + (right[2] - left[2]) * k
	return out
end

-- Events are [frame, name, value, role]. Advancing over a tick emits once. Seeking is silent.
function Player.crossed(d, previous, now, dispatch)
	if not dispatch or previous >= now then
		return
	end
	local start = if d.loop then math.max(0, math.floor(previous / d.duration)) else 0
	local last = if d.loop then math.floor((now + 1e-8) / d.duration) else 0
	-- Never replay a backlog from a suspended window.
	start = math.max(start, last - 1)
	for cycle = start, last do
		for _, e in d.events do
			local t = cycle * d.duration + (e[1] - 1) / d.fps
			if previous + 1e-8 < t and t <= now + 1e-8 then
				dispatch(e[2], e[3], e[4], e[1])
			end
		end
	end
end

local function frozen(part)
	part.Anchored = true
	part.CanCollide = false
	part.CanTouch = false
	part.CanQuery = false
	part.CastShadow = true
end

-- The game supplies its existing prop. The lab uses a viewport guide.
local function prop(name, info, source, folder, anchor)
	if source then
		assert(
			source.Archivable and (source:IsA("BasePart") or source:IsA("Model")),
			"Supply a cloneable prop for " .. name
		)
		local copy = source:Clone()
		copy.Name = name
		copy.Parent = folder
		if copy:IsA("BasePart") then
			frozen(copy)
		end
		for _, obj in copy:GetDescendants() do
			if obj:IsA("BasePart") then
				frozen(obj)
			elseif
				obj:IsA("LuaSourceContainer")
				or obj:IsA("Sound")
				or obj:IsA("JointInstance")
				or obj:IsA("Constraint")
				or obj:IsA("WeldConstraint")
				or obj:IsA("BodyMover")
				or obj:IsA("ProximityPrompt")
				or obj:IsA("ClickDetector")
			then
				obj:Destroy()
			end
		end
		return function(cf)
			copy:PivotTo(cf)
		end
	end
	assert(anchor and RunService:IsStudio(), "Supply an existing prop in options.props for " .. name)
	local size = info.size
	local marker
	local offset = CFrame.identity
	if info.shape == "sphere" then
		marker = Instance.new("SphereHandleAdornment")
		marker.Radius = size[1] / 2
	elseif info.shape == "cylinder" then
		marker = Instance.new("CylinderHandleAdornment")
		marker.Radius = size[1] / 2
		marker.Height = size[3]
		offset = CFrame.Angles(math.pi / 2, 0, 0)
	else
		marker = Instance.new("BoxHandleAdornment")
		marker.Size = Vector3.new(size[1], size[3], size[2])
	end
	marker.Name = name
	marker.Adornee = anchor
	marker.Color3 = Color3.fromHex(info.color)
	marker.Parent = folder
	return function(cf)
		marker.CFrame = anchor.CFrame:ToObjectSpace(cf * offset)
	end
end

local function actor(name, model, parent)
	local cast
	local bases = {}
	local extras = {}
	do
		assert(model and model:IsA("Model") and model.Archivable, "Supply a cloneable R6 Model for " .. name)
		cast = model:Clone()
		cast.Parent = parent
		local mannequin = cast:FindFirstChildOfClass("Humanoid")
		if mannequin then
			assert(mannequin.RigType == Enum.HumanoidRigType.R6, "Expected R6 for " .. name)
			mannequin.RequiresNeck = false
			mannequin.BreakJointsOnDeath = false
			mannequin.EvaluateStateMachine = false
			mannequin.AutoRotate = false
			mannequin.DisplayDistanceType = Enum.HumanoidDisplayDistanceType.None
		end
		-- Retain clothing support. Detach scripts and joints before parenting the holder to Workspace.
		for _, o in cast:GetDescendants() do
			if
				o:IsA("LuaSourceContainer")
				or o:IsA("Animator")
				or o:IsA("AnimationController")
				or o:IsA("JointInstance")
				or o:IsA("Constraint")
				or o:IsA("WeldConstraint")
				or o:IsA("BodyColors")
				or o:IsA("Tool")
				or o:IsA("Sound")
				or o:IsA("BodyMover")
				or o:IsA("ProximityPrompt")
				or o:IsA("ClickDetector")
			then
				o:Destroy()
			end
		end
		for _, label in parts do
			local part = cast:FindFirstChild(label)
			assert(part and part:IsA("BasePart"), "Missing R6 part " .. name .. "." .. label)
			part.Color = model[label].Color
			bases[label] = part
		end
		for _, o in cast:GetDescendants() do
			if o:IsA("BasePart") then
				frozen(o)
				o.LocalTransparencyModifier = 0
				if o.Name == "HumanoidRootPart" then
					o.Transparency = 1
				end
				if bases[o.Name] ~= o then
					local bind = "Torso"
					if o:FindFirstAncestorWhichIsA("Accessory") then
						bind = "Head"
						for _, child in o:GetChildren() do
							if child:IsA("Attachment") then
								for label, base in bases do
									if base:FindFirstChild(child.Name) then
										bind = label
										break
									end
								end
							end
						end
					end
					table.insert(extras, { o, bind, bases[bind].CFrame:ToObjectSpace(o.CFrame) })
				end
			end
		end
	end
	cast.Name = name
	return { bases = bases, extras = extras }
end

-- A detached, disposable stage for a custom clock or a Studio review.
function Player.view(d, options)
	local opt = options or {}
	assert(d.decoded, "Call Player.decode first")
	local origin = opt.origin or CFrame.identity
	local holder = Instance.new("Folder")
	holder.Name = d.name .. "_Preview"
	local cast, props = {}, {}
	local function prepare()
		local anchor
		for r in d.actors do
			if opt.reviewRig then
				assert(RunService:IsStudio(), "The rig pool is for Studio review")
				cast[r] = opt.reviewRig(r, holder)
				anchor = anchor or cast[r].bases.Torso
			else
				cast[r] = actor(r, opt.cast and opt.cast[r], holder)
			end
		end
		for name, p in d.props do
			props[name] = prop(name, p, opt.props and opt.props[name], holder, anchor)
		end
	end
	local ok, message = pcall(prepare)
	if not ok then
		holder:Destroy()
		error(message, 2)
	end
	local function place(state)
		for role, row in state.actors do
			local rig = cast[role]
			for label, cf in row do
				rig.bases[label].CFrame = origin * cf
			end
			for _, x in rig.extras do
				x[1].CFrame = origin * row[x[2]] * x[3]
			end
		end
		for name, cf in state.props do
			props[name](origin * cf)
		end
	end
	return { folder = holder, place = place }
end

-- Client presentation only. Gameplay stays on the Animator with server-owned outcomes.
function Player.play(source, options)
	assert(RunService:IsClient(), "Scene playback belongs on the client")
	local opt = options or {}
	local d = Player.decode(source)
	local origin = opt.origin or CFrame.identity
	local view = Player.view(d, opt)
	local holder = view.folder
	local state
	local previous = -1
	local connection, lens, old, lock
	local closed, live = false, false
	local handle = { duration = d.duration }
	local started = opt.startsAt
	local function stop(reason)
		if closed then
			return
		end
		closed = true
		if connection then
			connection:Disconnect()
		end
		holder:Destroy()
		if lock then
			local restore = lock.Parent == lens and lens.Parent and old
			lock:Destroy()
			if restore then
				lens.FieldOfViewMode = old.mode
				lens.FieldOfView = old.fov
				lens.CFrame = old.at
				lens.Focus = old.focus
				lens.CameraType = old.kind
			end
		end
		if opt.onDone then
			local ok, msg = pcall(opt.onDone, reason)
			if not ok then
				warn(msg)
			end
		end
	end
	function handle.stop()
		stop("cancelled")
	end
	local function draw(seconds)
		state = Player.sample(d, seconds, state)
		view.place(state)
		if lens then
			lens.CFrame = origin * state.camera
			lens.Focus = lens.CFrame * CFrame.new(0, 0, -10)
			local size = lens.ViewportSize
			local factor = if opt.contain == false or size.X < 2 then 1 else math.max(1, d.aspect * size.Y / size.X)
			lens.FieldOfView = math.clamp(math.deg(2 * math.atan(math.tan(math.rad(state.fov * 0.5)) * factor)), 1, 120)
		end
	end
	local function begin(now)
		if opt.camera ~= false then
			lens = assert(Workspace.CurrentCamera, "Wait for the client camera")
			assert(not lens:FindFirstChild("_R6CinematicOwner"), "Stop the previous scene before taking this camera")
			old = {
				kind = lens.CameraType,
				at = lens.CFrame,
				focus = lens.Focus,
				mode = lens.FieldOfViewMode,
				fov = lens.FieldOfView,
			}
			lock = Instance.new("Folder")
			lock.Name = "_R6CinematicOwner"
			lock.Parent = lens
			lens.CameraType = Enum.CameraType.Scriptable
			lens.FieldOfViewMode = Enum.FieldOfViewMode.Vertical
		end
		if now > 1 / d.fps then
			previous = now - 1e-6
		end
		draw(now)
		holder.Parent = Workspace
		live = true
	end
	local function update()
		if closed then
			return
		end
		local now = Workspace:GetServerTimeNow() - started
		if now < 0 then
			return
		end
		if not live then
			if not d.loop and now >= d.duration then
				stop("expired")
				return
			end
			begin(now)
		elseif holder.Parent ~= Workspace or (lens and (Workspace.CurrentCamera ~= lens or lock.Parent ~= lens)) then
			stop("interrupted")
			return
		else
			draw(now)
		end
		local last = previous
		previous = now
		Player.crossed(d, last, now, opt.onEvent)
		if not d.loop and now >= d.duration then
			stop("completed")
		end
	end
	local function start()
		started = started or Workspace:GetServerTimeNow()
		update()
		if closed then
			return
		end
		connection = RunService.PreRender:Connect(function()
			local ok, err = pcall(update)
			if not ok then
				stop("error")
				warn(err)
			end
		end)
	end
	local ok, err = pcall(start)
	if not ok then
		stop("error")
		error(err, 2)
	end
	return handle
end
return Player
