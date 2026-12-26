-- Exercise the exported kit in Lune without any Roblox place, asset or network dependency.
local fs = require("@lune/fs")
local roblox = require("@lune/roblox")
local luau = require("@lune/luau")
local json = require("@lune/serde")
local args = require("@lune/process").args
local root = roblox.deserializeModel(fs.readFile(args[1]))[1]
local oracle = json.decode("json", fs.readFile(args[2]))
local c = roblox.CFrame
local function matrix(v)
	return c.new(table.unpack(v, 1, 12))
end
assert(root.Name == oracle.name and root.ClassName == "Folder")
local function child(parent, name)
	return assert(parent:FindFirstChild(name), "Missing " .. name)
end
local http = {
	JSONDecode = function(_, s)
		return json.decode("json", s)
	end,
}
local game = {
	GetService = function(_, name)
		return if name == "HttpService" then http else {}
	end,
}
local cache = {}
local function get(obj)
	if cache[obj.Name] then
		return cache[obj.Name]
	end
	local env = {
		CFrame = c,
		Vector3 = roblox.Vector3,
		game = game,
		require = get,
		script = { Parent = {
			WaitForChild = function(_, name)
				return child(root, name)
			end,
		} },
	}
	local value = luau.load(obj.Source, { environment = env, debugName = obj.Name })()
	cache[obj.Name] = value
	return value
end
local n = 0
local function near(got, expected, label)
	local want = matrix(expected)
	local err = (got.Position - want.Position).Magnitude
	local dir = math.max((got.LookVector - want.LookVector).Magnitude, (got.UpVector - want.UpVector).Magnitude)
	assert(err < 0.00015 and dir < 0.0005, string.format("%s distance %.6f angle %.6f", label, err, dir))
	n += 1
end
if oracle.mode ~= "clip" then
	local p = get(child(root, "Player"))
	local d = p.decode(get(child(root, "Take")))
	assert(p.decode(d) == d)
	local scratch
	for _, row in oracle.samples do
		scratch = p.sample(d, row.time, scratch)
		assert(scratch.frame == row.tick, "Wrong frame on seek")
		for role, parts in row.actors do
			for label, frame in parts do
				near(scratch.actors[role][label], frame, label .. " " .. row.tick)
			end
		end
		for name, frame in row.props do
			near(scratch.props[name], frame, name)
		end
		near(scratch.camera, row.lens, "camera")
		assert(math.abs(scratch.fov - row.fov) < 1e-4)
	end
	local seen = {}
	local function cue(label, value, who, f)
		table.insert(seen, { f, label, value, who })
	end
	local last = -1
	for _, v in { 0, 0.021, 0.194, 0.497, 0.526, 0.968, 0.999999 } do
		local t = v * d.duration
		p.crossed(d, last, t, cue)
		p.crossed(d, t, t, cue)
		p.crossed(d, t, last, cue)
		last = t
	end
	assert(#seen == #d.events, "Missing or doubled marker across dropped frames")
	for i, e in d.events do
		for k, v in e do
			assert(seen[i][k] == v)
		end
		local calls = 0
		local function count()
			calls += 1
		end
		local at = (e[1] - 1) / d.fps
		p.crossed(d, at - 0.001, at - 1e-10, count)
		p.crossed(d, at - 1e-10, at + 0.001, count)
		assert(calls == 1, "Subframe event repetition")
	end
	if d.loop then
		near(p.sample(d, d.duration).camera, oracle.samples[1].lens, "loop reset")
		local hits = 0
		p.crossed(d, -1, 1.99999 * d.duration, function()
			hits += 1
		end)
		assert(hits == 2 * #d.events)
	end
end
if oracle.mode ~= "scene" then
	local kit = get(child(root, "Clip"))
	local folder = child(root, "Clips")
	for role, meta in oracle.paths do
		local kfs = child(folder, role)
		assert(kfs.ClassName == "KeyframeSequence" and kfs.Loop == oracle.loop)
		assert(#kfs:GetChildren() == meta.keys)
		local markers = 0
		for _, key in kfs:GetChildren() do
			assert(key.ClassName == "Keyframe")
			local torso = child(child(key, "HumanoidRootPart"), "Torso")
			for _, part in torso:GetChildren() do
				assert(part.ClassName == "Pose")
			end
			for _, marker in key:GetChildren() do
				if marker.ClassName == "KeyframeMarker" then
					markers += 1
				end
			end
		end
		assert(#kit.info(role).events == markers)
		for _, row in meta.grips do
			local part, offset = kit.grip(role, row[1], row[2])
			assert(part == row[3], "Incorrect grip owner at " .. row[2])
			if part then
				near(offset, row[4], part .. " holding " .. row[1])
			end
		end
		for i, pose in meta.samples do
			near(kit.path(role, (i - 1) / kit.fps), pose, role .. " root")
		end
	end
end
print(root.Name, n, "runtime transform checks")
