-- Run on a local Studio client. Seek each presented time and compare what the user sees.
local run = game:GetService("RunService")
local function check(wholeOnly)
	assert(run:IsStudio() and run:IsClient(), "Run this check in the local review client")
	local gui = game:GetService("Players").LocalPlayer.PlayerGui:WaitForChild("R6MotionLab", 5)
	assert(gui and not gui:GetAttribute("Testing"), "Wait for the review to load or finish its current check")
	local lib = script.Parent
	local api = require(lib.Player)
	local names = game:GetService("HttpService"):JSONDecode(require(lib.Catalog)).takes
	local cmd = gui.ReviewCommand
	local saved = gui:GetAttributes()
	local function untilReady(test)
		local deadline = os.clock() + 4
		repeat
			run.Heartbeat:Wait()
		until test() or os.clock() > deadline
		assert(test(), gui:GetAttribute("Error") or "Client clock did not arrive")
	end
	local function move(i, name, want)
		cmd:Fire("open", i)
		untilReady(function()
			return gui:GetAttribute("Take") == name and gui:GetAttribute("Playing")
		end)
		local fresh = api.decode(require(lib.Library[name].Take))
		if (fresh.mode == "clip") ~= want then
			cmd:Fire("mode")
		end
		untilReady(function()
			return gui:GetAttribute("Animator") == want
		end)
		return fresh
	end
	local function seek(tick, time)
		cmd:Fire("seek", time)
		untilReady(function()
			return gui:GetAttribute("Frame") == tick
				and not gui:GetAttribute("Playing")
				and math.abs((gui:GetAttribute("Clock") or -1) - time) < 1e-6
		end)
	end
	local results = { failures = 0, checks = 0, takes = {} }
	local function test()
		-- Always compare the authored camera, even when the animator launches
		-- the test from a diagnostic view. Restore that exact view afterwards.
		cmd:Fire("view", 0)
		untilReady(function()
			return gui:GetAttribute("View") == "Shot"
		end)
		for i, name in names do
			local d = api.decode(require(lib.Library[name].Take))
			local animated = d.mode ~= "scene"
			move(i, name, animated)
			local item = {
				frames = d.frames,
				checks = 0,
				failures = 0,
				worstPosition = 0,
				worstBetween = 0,
				worstAxis = 0,
				worstFov = 0,
				mode = if animated then "Animator" else "Scene",
			}
			results.takes[name] = item
			local function compare(want, actual, label, f, positionOnly, smooth)
				local delta = (want.Position - actual.Position).Magnitude
				local turn = if positionOnly
					then 0
					else math.max(
						(want.LookVector - actual.LookVector).Magnitude,
						(want.UpVector - actual.UpVector).Magnitude
					)
				item.checks += 1
				if f % 1 == 0 then
					item.worstPosition = math.max(item.worstPosition, delta)
				else
					item.worstBetween = math.max(item.worstBetween, delta)
				end
				item.worstAxis = math.max(item.worstAxis, turn)
				if delta > (if smooth then 0.025 else 0.001) or turn > (if smooth then 0.02 else 0.003) then
					item.failures += 1
					item.first = item.first or label .. " F" .. f
				end
			end
			for f = 1, d.frames do
				for _, u in (if wholeOnly == true then { 0 } else { 0, 0.5, 0.875 }) do
					local seconds = (f - 1 + u) / d.fps
					seek(f, seconds)
					local actual = workspace:FindFirstChild(name .. "_Preview")
					assert(actual and gui:GetAttribute("Animator") == animated, "Interrupted playback in " .. name)
					local sample = api.sample(d, seconds)
					for role, parts in sample.actors do
						local mask = if animated then d.actors[role].mask else nil
						for k, want in parts do
							if mask and not table.find(mask, k) then
								continue
							end
							local got = actual[role][k].CFrame
							if mask and not table.find(mask, "Torso") then
								want = parts.Torso:ToObjectSpace(want)
								got = actual[role].Torso.CFrame:ToObjectSpace(got)
							end
							compare(want, got, role .. "." .. k, f + u, false, u > 0 and not d.actors[role].step[f])
						end
					end
					for label, goal in sample.props do
						local marker = actual[label]
						compare(
							goal,
							marker.Adornee.CFrame * marker.CFrame,
							label,
							f + u,
							d.props[label].shape == "cylinder"
						)
					end
					local expectedCamera, expectedFov = sample.camera, sample.fov
					if f == d.frames and d.backdrop[6] then
						-- A tracking preview keeps going across the wrap. Independently derive
						-- the next camera from the exported root path, not the grid pitch.
						local _, actor = next(d.actors)
						local delta = actor.drive[d.frames + 1].Position - actor.drive[1].Position
						local nextEye = d.lens[1][1] + Vector3.new(delta.X, 0, delta.Z)
						expectedCamera = d.lens[f][1]:Lerp(nextEye, u)
						expectedFov = d.lens[f][2] * (1 - u) + d.lens[1][2] * u
					end
					local cam = workspace.CurrentCamera
					compare(expectedCamera, cam.CFrame, "Camera", f + u)
					local size = cam.ViewportSize
					local gate = math.min(
						size.X / d.aspect,
						if gui.Header.Visible then math.max(80, size.Y - 2 * gui.Transport.AbsoluteSize.Y) else size.Y
					)
					local want = math.clamp(
						2 * math.deg(math.atan(size.Y / math.max(1, gate) * math.tan(math.rad(expectedFov / 2)))),
						1,
						120
					)
					local delta = math.abs(cam.FieldOfView - want)
					item.worstFov = math.max(item.worstFov, delta)
					item.checks += 1
					if delta > 0.001 then
						item.failures += 1
						item.first = item.first or "Lens F" .. (f + u)
					end
				end
			end
			results.checks += item.checks
			results.failures += item.failures
		end
	end
	gui:SetAttribute("Testing", true)
	local ok, issue = pcall(test)
	local restore = table.find(names, saved.Take)
	if restore then
		local fine, why = pcall(function()
			move(restore, saved.Take, saved.Animator == true)
			if saved.Continuous then
				cmd:Fire("compare")
			end
			seek(saved.Frame, saved.Clock)
			if saved.Playing then
				cmd:Fire("pause")
			end
		end)
		if not fine then
			results.restoreError = tostring(why)
		end
	end
	local side = table.find({ "Shot", "Side", "Front", "Top" }, saved.View)
	if side then
		cmd:Fire("view", side - 1)
	end
	gui:SetAttribute("Testing", false)
	if not ok then
		error(issue, 2)
	end
	return results
end

return check
