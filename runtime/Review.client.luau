-- Disposable Studio review. The game export has no dependency on this UI or this set.
local RunService = game:GetService("RunService")
if not RunService:IsStudio() then
	return
end
local Http = game:GetService("HttpService")
local Input = game:GetService("UserInputService")
local user = game:GetService("Players").LocalPlayer
local storage = game:GetService("ReplicatedStorage"):WaitForChild("R6Review")
local Player = require(storage:WaitForChild("Player"))
local Rig = require(storage:WaitForChild("Rig"))
local catalog = Http:JSONDecode(require(storage:WaitForChild("Catalog")))
local lighting = game:GetService("Lighting")
local camera = workspace.CurrentCamera
while not camera do
	task.wait()
	camera = workspace.CurrentCamera
end

local function new(parent, kind, details)
	local o = Instance.new(kind)
	for k, v in details do
		o[k] = v
	end
	o.Parent = parent
	return o
end

local rgb = Color3.fromHex
local navy = rgb("#10181D")
local card = rgb("#233037")
local ink = rgb("#F1F5F3")
local faint = rgb("#AEC0C5")
local gold = rgb("#FFB65F")
local mint = rgb("#75E0C2")
local px = UDim2.fromOffset

local gui = new(
	user:WaitForChild("PlayerGui"),
	"ScreenGui",
	{ Name = "R6MotionLab", ResetOnSpawn = false, IgnoreGuiInset = true, DisplayOrder = 7 }
)
local dispatch = new(gui, "BindableEvent", { Name = "ReviewCommand" })
local showFrame = nil
local shades = {}
for n = 1, 4 do
	shades[n] = new(gui, "Frame", {
		Name = "Gate" .. n,
		BackgroundColor3 = rgb("#081116"),
		BackgroundTransparency = 0.13,
		BorderSizePixel = 0,
		Visible = false,
		ZIndex = 0,
	})
end
local function framing(full, ratio, factor)
	local height = full.Y / factor
	local side = math.max(0, (full.X - height * ratio) * 0.5)
	local edge = math.max(0, (full.Y - height) * 0.5)
	for i, bar in shades do
		bar.Visible = if showFrame == nil then ratio < 1 else showFrame
		if not bar.Visible then
			continue
		end
		if i <= 2 then
			bar.Size = px(math.round(side), full.Y)
			bar.Position = px(if i == 1 then 0 else math.round(full.X - side), 0)
		else
			bar.Size = px(math.round(full.X - 2 * side), math.round(edge))
			bar.Position = px(math.round(side), if i == 3 then 0 else math.round(full.Y - edge))
		end
	end
end
local top =
	new(gui, "Frame", { Name = "Header", Size = UDim2.new(1, 0, 0, 62), BorderSizePixel = 0, BackgroundColor3 = navy })
local foot = new(gui, "Frame", {
	Name = "Transport",
	Position = UDim2.new(0, 0, 1, -90),
	Size = UDim2.new(1, 0, 0, 90),
	BorderSizePixel = 0,
	BackgroundColor3 = navy,
})

local function label(parent, name, content, position, size, fontSize, tint, heavy)
	return new(parent, "TextLabel", {
		Name = name,
		Text = content,
		TextXAlignment = Enum.TextXAlignment.Left,
		BackgroundTransparency = 1,
		Position = position,
		Size = size,
		TextColor3 = tint,
		TextSize = fontSize,
		TextTruncate = Enum.TextTruncate.AtEnd,
		Font = if heavy then Enum.Font.GothamBold else Enum.Font.GothamMedium,
	})
end
local function button(parent, name, content, position, size, accent)
	local b = new(parent, "TextButton", {
		Name = name,
		Text = content,
		Position = position,
		Size = size,
		TextSize = 14,
		BorderSizePixel = 0,
		BackgroundColor3 = accent or card,
		TextColor3 = if accent then navy else ink,
		Font = Enum.Font.GothamBold,
	})
	new(b, "UICorner", { CornerRadius = UDim.new(0, 7) })
	b.Activated:Connect(function()
		dispatch:Fire(name)
	end)
	return b
end

local title = label(top, "Title", "R6 Motion Lab", px(195, 9), px(270, 25), 19, ink, true)
local sub = label(top, "Subtitle", "Loading", px(195, 33), px(340, 19), 12, faint, false)
local badge = label(top, "Cue", "", UDim2.new(1, -542, 0, 20), px(250, 22), 14, gold, true)
badge.TextXAlignment = Enum.TextXAlignment.Right
local prev = button(top, "prev", "<", UDim2.new(1, -263, 0, 14), px(38, 34))
local take = label(top, "Index", "01 / 03", UDim2.new(1, -221, 0, 14), px(66, 34), 13, ink, true)
take.TextXAlignment = Enum.TextXAlignment.Center
local nextBtn = button(top, "next", ">", UDim2.new(1, -151, 0, 14), px(38, 34))
local hide = button(top, "hide", "Hide H", UDim2.new(1, -101, 0, 14), px(77, 34))
local rail = new(
	foot,
	"TextButton",
	{ Name = "Timeline", BackgroundTransparency = 1, Size = UDim2.new(1, -56, 0, 27), Position = px(28, 4), Text = "" }
)
local line = new(rail, "Frame", {
	Name = "Track",
	Size = UDim2.new(1, 0, 0, 4),
	Position = px(0, 11),
	BorderSizePixel = 0,
	BackgroundColor3 = rgb("#405058"),
})
local progress =
	new(line, "Frame", { Name = "Elapsed", Size = UDim2.fromScale(0, 1), BackgroundColor3 = mint, BorderSizePixel = 0 })
local marks = new(rail, "Folder", { Name = "Marks" })
local thumb = new(rail, "Frame", {
	Name = "Thumb",
	Size = px(12, 12),
	AnchorPoint = Vector2.new(0.5, 0.5),
	Position = UDim2.new(0, 0, 0, 13),
	BackgroundColor3 = ink,
	BorderSizePixel = 0,
	ZIndex = 3,
})
new(thumb, "UICorner", { CornerRadius = UDim.new(1, 0) })
local back = button(foot, "back", "-1", px(24, 37), px(44, 35))
local play = button(foot, "pause", "Play", px(74, 37), px(85, 35), mint)
local forward = button(foot, "forward", "+1", px(165, 37), px(44, 35))
local restart = button(foot, "restart", "Replay", px(221, 37), px(76, 35))
local rate = button(foot, "speed", "1x", px(303, 37), px(56, 35))
local counter = label(foot, "Frame", "", px(384, 37), px(280, 35), 14, ink, true)
local detail = label(foot, "Drawing", "", UDim2.new(1, -536, 0, 37), px(350, 35), 13, faint, false)
detail.TextXAlignment = Enum.TextXAlignment.Right
local mode = button(foot, "mode", "Scene", UDim2.new(1, -160, 0, 37), px(136, 35))

local compare = button(foot, "compare", "Exposure C", UDim2.new(1, -280, 0, 37), px(112, 35))
local check = button(top, "check", "Check  T", UDim2.new(0.5, -65, 0, 14), px(130, 34))
local function resize()
	check.Visible = camera.ViewportSize.X > 1200 and camera.ViewportSize.Y > 485
	local size = camera.ViewportSize
	local compact = size.X < 830 or size.Y < 485
	local narrow = size.X < 560
	local tall = if compact then 44 else 62
	local base = if compact then 68 else 90
	local pad = if compact then 13 else 24
	top.Size = UDim2.new(1, 0, 0, tall)
	foot.Size = UDim2.new(1, 0, 0, base)
	foot.Position = UDim2.new(0, 0, 1, -base)
	title.Position = px(if compact then 150 else 195, if compact then 10 else 9)
	title.Size = px(math.max(0, size.X - title.Position.X.Offset - (if narrow then 106 else 290)), 25)
	title.TextSize = if compact then 14 else 19
	sub.Visible = not compact
	badge.Visible = size.X > 910
	hide.Visible = not narrow and not Input.TouchEnabled
	take.Visible = not narrow
	for _, o in { prev, take, nextBtn, hide } do
		o.Position = UDim2.new(1, o.Position.X.Offset, 0, if compact then 5 else 14)
	end
	if narrow then
		prev.Position = UDim2.new(1, -98, 0, 5)
		nextBtn.Position = UDim2.new(1, -52, 0, 5)
	else
		prev.Position = UDim2.new(1, -263, 0, prev.Position.Y.Offset)
		nextBtn.Position = UDim2.new(1, -151, 0, nextBtn.Position.Y.Offset)
	end
	for _, o in { back, play, forward, restart, rate, mode, compare, counter, detail } do
		o.Position = UDim2.new(o.Position.X.Scale, o.Position.X.Offset, 0, if compact then 27 else 37)
		o.Size = UDim2.new(0, o.Size.X.Offset, 0, if compact then 31 else 35)
	end
	counter.Visible = size.X > 700
	detail.Visible = size.X > 1050
	detail.Size = px(math.min(340, math.max(0, size.X - 920)), 35)
	detail.Position = UDim2.new(1, -305 - detail.Size.X.Offset, 0, if compact then 27 else 37)
	compare.Position = UDim2.new(1, -280, 0, if compact then 27 else 37)
	restart.Visible = not narrow
	rate.Visible = not narrow
	back.Position = px(pad, back.Position.Y.Offset)
	mode.Size = px(if narrow then 96 else 136, if compact then 31 else 35)
	mode.Position = UDim2.new(1, -mode.Size.X.Offset - pad, 0, if compact then 27 else 37)
end
camera:GetPropertyChangedSignal("ViewportSize"):Connect(resize)
resize()
local function reviewLights(style)
	local dark = style == "dusk"
	lighting.Ambient = rgb("#707A8C")
	lighting.OutdoorAmbient = rgb("#8F9AB7")
	lighting.Brightness = if dark then 2.1 else 1.87
	lighting.GeographicLatitude = if dark then -15 else -6
	lighting.ClockTime = 14.55
	lighting.ShadowSoftness = 0.55
	lighting.ColorShift_Top = Color3.fromRGB(6, 4, 2)
	lighting.GlobalShadows = true
	lighting.ExposureCompensation = if dark then 0.14 else 0.06
end

local current = 0
local speedIndex = 1
local speeds = { 1, 0.5, 0.25, 1.5 }
local playing = true
local seconds = 0
local d, view, folder
local useRig = false
local useGuide, previousRig, guide, smoothFile = false, false, nil, nil
local rigs = {}
local source = {}
local rigFailure = nil
local ready = false
-- Studio guides sit on the review rig's anchored root. No parts or assets enter the game.
local angle, focusRole = 0, nil
local labels = { "Shot", "Side", "Front", "Top" }
local directions
local gridVisible = true
local function guides()
	local roles = {}
	for name in d.actors do
		table.insert(roles, name)
	end
	table.sort(roles)
	focusRole = roles[1]
	local actor = d.actors[focusRole]
	local pose = (actor.drive and actor.drive[1]) or actor.parts.Torso[1]
	local facing = pose.LookVector * Vector3.new(1, 0, 1)
	if facing.Magnitude < 0.05 then
		facing = Vector3.new(0, 0, -1)
	end
	facing = facing.Unit
	local side = facing:Cross(Vector3.yAxis)
	directions = { side, facing, Vector3.yAxis }
	if not gridVisible then
		return
	end
	local root = view.folder[focusRole].HumanoidRootPart
	local set = new(view.folder, "Folder", { Name = "R6Guides" })
	local p = d.backdrop
	local space = root.CFrame:ToObjectSpace(CFrame.new(p[1], p[3], -p[2]) * CFrame.Angles(0, math.rad(p[4]), 0))
	local function mark(size, x, y, z, colour)
		new(set, "BoxHandleAdornment", {
			Adornee = root,
			Size = size,
			CFrame = space * CFrame.new(x, y, z),
			Color3 = rgb(colour),
			AlwaysOnTop = false,
			Transparency = 0,
		})
	end
	mark(Vector3.new(400, 0.02, 400), 0, -0.026, 0, "#273139")
	local step = p[7] or 4
	for n = -12, 12 do
		mark(Vector3.new(0.033, 0.009, 96), n * step, -0.007, 0, "#475761")
		mark(Vector3.new(24 * step, 0.009, 0.033), 0, -0.007, n * 4, "#475761")
	end
end
local function outside(state)
	local torso = state.actors[focusRole].Torso
	local at = torso.Position
	local aim = Vector3.new(at.X, math.max(d.backdrop[3] + 2.8, at.Y - 0.1), at.Z)
	local eye = aim + directions[angle] * 13
	if angle == 3 then
		state.camera = CFrame.lookAt(eye, aim, directions[2])
	else
		state.camera = CFrame.lookAt(eye + Vector3.new(0, 0.54, 0), aim)
	end
	state.fov = 33
end

local function clearRigs()
	for _, r in rigs do
		r.destroy()
	end
	table.clear(rigs)
	source = {}
	useRig = false
end
local function setMode(active)
	useGuide = false
	clearRigs()
	rigFailure = nil
	if not active or d.mode == "scene" then
		return
	end
	source.started = os.clock()
	local ok, why = pcall(function()
		for role, a in d.actors do
			rigs[role] = Rig.new(catalog.joints, folder.Clips:FindFirstChild(role), a, view.folder[role])
		end
	end)
	if ok then
		useRig = true
	else
		clearRigs()
		rigFailure = tostring(why)
		warn(why)
	end
end
local function open(i)
	ready = false
	clearRigs()
	if view then
		Rig.release(view.folder)
		view.folder:Destroy()
	end
	current = (i - 1) % #catalog.takes + 1
	folder = storage.Library:WaitForChild(catalog.takes[current])
	d = Player.decode(require(folder:WaitForChild("Take")))
	smoothFile = folder:FindFirstChild("Continuous")
	guide = nil
	view = Player.view(d, { reviewRig = Rig.reserve })
	reviewLights(d.stage)
	camera.CameraType = Enum.CameraType.Scriptable
	camera.FieldOfViewMode = Enum.FieldOfViewMode.Vertical
	camera.CFrame = d.lens[1][1]
	view.place(Player.sample(d, 0))
	view.folder.Parent = workspace
	guides()
	title.Text = d.name:gsub("(%l)(%u)", "%1 %2"):gsub("_", " ")
	take.Text = string.format("%02d  /  %02d", current, #catalog.takes)
	marks:ClearAllChildren()
	for _, f in d.cuts do
		new(marks, "Frame", {
			Name = "Cut",
			Position = UDim2.new((f - 1) / d.frames, 0, 0, 8),
			Size = px(2, 10),
			BackgroundColor3 = faint,
			BorderSizePixel = 0,
		})
	end
	for _, e in d.events do
		new(marks, "Frame", {
			Name = "Event",
			Position = UDim2.new((e[1] - 1) / d.frames, -1, 0, 5),
			Size = px(3, 16),
			BackgroundColor3 = gold,
			BorderSizePixel = 0,
		})
	end
	seconds = 0
	playing = true
	setMode(d.mode == "clip")
	ready = true
end

local function control(action, value)
	if not ready then
		return
	end
	if action == "check" then
		if gui:GetAttribute("Testing") then
			return
		end
		check.Text = "Checking..."
		check.BackgroundColor3 = card
		local ok, result = pcall(require(storage.Check))
		local success = ok and result.failures == 0 and not result.restoreError
		check.BackgroundColor3 = if success then rgb("#1F675F") else rgb("#973831")
		check.Text = if success then result.checks .. " passed" else "See Output"
		if ok then
			gui:SetAttribute("CheckReport", Http:JSONEncode(result))
			print("R6 client playback", Http:JSONEncode(result))
		else
			warn(result)
		end
		return
	end
	if action == "next" then
		open(current + 1)
	elseif action == "prev" then
		open(current - 1)
	elseif action == "open" and value then
		open(value)
	elseif action == "speed" then
		speedIndex = speedIndex % #speeds + 1
	elseif action == "hide" then
		top.Visible = not top.Visible
		foot.Visible = top.Visible
	elseif action == "mode" then
		setMode(not useRig)
	elseif action == "view" then
		angle = if value then value % 4 else (angle + 1) % 4
	elseif action == "floor" then
		gridVisible = not gridVisible
		local guideSet = view.folder:FindFirstChild("R6Guides")
		if guideSet then
			guideSet:Destroy()
		end
		guides()
	elseif action == "frame" then
		if showFrame == nil then
			showFrame = d.aspect < 1
		end
		showFrame = not showFrame
	elseif action == "compare" and smoothFile then
		if useGuide then
			setMode(previousRig)
		else
			previousRig = useRig
			setMode(false)
			guide = guide or Player.decode(require(smoothFile))
			useGuide = true
		end
	elseif action == "restart" then
		seconds = 0
		playing = true
	elseif action == "pause" then
		playing = not playing
	elseif action == "seek" then
		playing = false
		seconds = math.clamp(value, 0, d.duration - 1e-6)
	elseif action == "back" or action == "forward" then
		playing = false
		local tick = math.floor(seconds * d.fps + 1e-5)
		seconds = (tick + (if action == "forward" then 1 else -1)) % d.frames / d.fps
	end
end
dispatch.Event:Connect(control)
local keys = {
	Space = "pause",
	H = "hide",
	T = "check",
	C = "compare",
	G = "frame",
	V = "view",
	F = "floor",
	R = "restart",
	Right = "forward",
	Left = "back",
	Comma = "back",
	Period = "forward",
	Up = "prev",
	Down = "next",
	Tab = "mode",
	M = "mode",
	S = "speed",
	N = "next",
	B = "prev",
}
Input.InputBegan:Connect(function(key, gamepad)
	if gamepad or Input:GetFocusedTextBox() or gui:GetAttribute("Testing") then
		return
	end
	local name = key.KeyCode.Name
	local num = key.KeyCode.Value - Enum.KeyCode.Zero.Value
	if num >= 1 and num <= math.min(9, #catalog.takes) then
		control("open", num)
	else
		control(keys[name])
	end
end)
local drag = nil
local function scrub(x)
	control("seek", (x - rail.AbsolutePosition.X) / rail.AbsoluteSize.X * d.duration)
end
rail.InputBegan:Connect(function(io)
	if io.UserInputType == Enum.UserInputType.MouseButton1 or io.UserInputType == Enum.UserInputType.Touch then
		drag = io
		scrub(io.Position.X)
	end
end)
Input.InputChanged:Connect(function(io)
	if drag and (io == drag or io.UserInputType == Enum.UserInputType.MouseMovement) then
		scrub(io.Position.X)
	end
end)
Input.InputEnded:Connect(function(io)
	if drag and (io == drag or io.UserInputType == Enum.UserInputType.MouseButton1) then
		drag = nil
	end
end)

-- Step each real track through the normal animation phase. Plugin-only stepping never runs in a client.
RunService.PreAnimation:Connect(function()
	if not ready or not useRig then
		return
	end
	source.pending = nil
	for _, r in rigs do
		if not r.cue(seconds) then
			if os.clock() - source.started > 5 then
				clearRigs()
				rigFailure = "Studio clip did not load"
			end
			return
		end
	end
	source.pending = seconds
end)
RunService.PreSimulation:Connect(function()
	if not ready or not useRig or not source.pending then
		return
	end
	local poses = {}
	for role, r in rigs do
		poses[role] = r.read(source.pending, d.fps)
	end
	source.time = source.pending
	source.poses = poses
	source.pending = nil
end)

local function render(delta)
	if not ready then
		return
	end
	if camera:FindFirstChild("_R6CinematicOwner") then
		return
	end
	local speed = speeds[speedIndex]
	if playing then
		seconds = (seconds + delta * speed) % d.duration
	end
	local presented = source.time or seconds
	local preview = if useGuide then guide else d
	local state = Player.sample(preview, presented)
	-- The review follows a travelling clip right up to its wrap. The live clip owns no lens.
	if d.backdrop[6] and state.frame == d.frames then
		local yaw = math.rad(d.backdrop[4])
		local v = Vector3.new(math.cos(yaw), 0, -math.sin(yaw)) * d.backdrop[6]
		local u = math.clamp(presented * d.fps - (d.frames - 1), 0, 1)
		state.camera = d.lens[d.frames][1]:Lerp(d.lens[1][1] + v, u)
		state.fov = d.lens[d.frames][2] + (d.lens[1][2] - d.lens[d.frames][2]) * u
	end
	local actual = useRig and source.poses ~= nil
	if actual then
		state.actors = source.poses
	end
	view.place(state)
	if angle ~= 0 then
		outside(state)
	end
	local f = state.frame
	local full = camera.ViewportSize
	local height = if top.Visible then math.max(80, full.Y - 2 * foot.AbsoluteSize.Y) else full.Y
	local space = math.max(full.Y / height, d.aspect * full.Y / math.max(1, full.X))
	framing(full, d.aspect, space)
	camera.CFrame = state.camera
	camera.Focus = state.camera * CFrame.new(0, 0, -10)
	camera.FieldOfView = math.clamp(math.deg(2 * math.atan(math.tan(math.rad(state.fov * 0.5)) * space)), 1, 120)
	local shot = 1
	for i, m in d.shots do
		if m[1] <= f then
			shot = i
		end
	end
	local cue = ""
	for _, e in d.events do
		if f >= e[1] and f < e[1] + d.fps * 0.5 then
			cue = e[2] .. "   /   F" .. e[1]
		end
	end
	sub.Text = if angle == 0
		then string.format("SHOT %02d   /   V   %s", shot, d.shots[shot][2])
		else string.format("%s  /  %s    V   View     F   Floor", labels[angle + 1], focusRole)
	gui:SetAttribute("View", labels[angle + 1])
	gui:SetAttribute("Floor", gridVisible)
	badge.Text = rigFailure and "Animator unavailable" or cue
	play.Text = if playing then "Pause" else "Play"
	rate.Text = tostring(speed) .. "x"
	mode.Text = if actual then "Animator" elseif useRig then "Loading" else "Scene"
	mode.BackgroundColor3 = if actual then gold else card
	mode.TextColor3 = if actual then navy else ink
	mode.Visible = d.mode ~= "scene"
	compare.Visible = smoothFile ~= nil and full.X > 930
	compare.Text = if useGuide then "Smooth  C" else "Exposed  C"
	compare.BackgroundColor3 = if useGuide then mint else card
	compare.TextColor3 = if useGuide then navy else ink
	progress.Size = UDim2.fromScale(presented / d.duration, 1)
	thumb.Position = UDim2.new(presented / d.duration, 0, 0, 13)
	counter.Text = string.format("F %03d / %03d     %d fps", f, d.frames, d.fps)
	local drawings = {}
	for role, a in preview.actors do
		local key = a.source[f]
		local count = 1
		while a.source[key + count] == key do
			count += 1
		end
		table.insert(drawings, role .. "  " .. key .. " x" .. count)
	end
	table.sort(drawings)
	detail.Text = table.concat(drawings, "      ")
	gui:SetAttribute("Continuous", useGuide)
	gui:SetAttribute("Frame", f)
	gui:SetAttribute("Take", d.name)
	gui:SetAttribute("Clock", presented)
	gui:SetAttribute("Animator", actual)
	gui:SetAttribute("Playing", playing)
	gui:SetAttribute("Error", rigFailure)
end
open(1)
RunService:BindToRenderStep("R6MotionLab", Enum.RenderPriority.Camera.Value + 1, render)
