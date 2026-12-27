## Play the result in Roblox

In `game/exports.json`, `kit` names the one file to insert. The other entries identify the role, raw KeyframeSequence file and verification measurements for each gameplay clip. In Studio insert the `.kit.rbxmx` model into ReplicatedStorage using Insert from File. Keep its children together. Alternatively import the loose modules with the same names and hierarchy through your project. The kit contains no auto-running script.

A clip moves a live R6 body. A scene plays a separate performance with its own set of actors, props and camera. A build marked `both` contains both choices. Pick one presentation for a given person. Avoid placing a double over the live character.

### Gameplay

Use the existing controller's action entry and cleanup. Supply the actual take and role names from the export. This example uses the Dash take. In Studio, omitting `assetId` uses the bundled sequence for a temporary preview. A published game needs an authorized animation asset ID for that experience. [AnimationClipProvider](https://create.roblox.com/docs/reference/engine/classes/AnimationClipProvider#RegisterAnimationClip) and [using animations](https://create.roblox.com/docs/animation/using) explain both paths.

```luau
local kit = game:GetService("ReplicatedStorage"):WaitForChild("Dash")
local clip = require(kit.Clip)

local function startStride(character, assetId)
    local humanoid = character:WaitForChild("Humanoid")
    local animator = humanoid:WaitForChild("Animator")
    local h = clip.play(animator, "Scout", {
        assetId = assetId,
        fadeIn = 0.06,
        onEvent = function(name, value, role)
            if name == "Step" then print(role, value) end
        end,
    })
    return h
end
```

- Use the character's in-world, server-created [Animator](https://create.roblox.com/docs/reference/engine/classes/Animator). Start a player track on its controlling client and replicated NPC tracks on the server. Keep damage, displacement, permissions and scoring with the authoritative game code. Markers are presentation cues.
- The handle exposes `h.track` and `h.stop(fadeSeconds)`. Call stop on cancel, replacement and teardown. The kit releases the track when it ends. `onDone(reason)` receives `ended`, `cancelled`, `removed`, `unavailable` or `error`. Use `speed` as a multiplier. `weight` defaults to 1. Allow a deliberate lead-in or use `fadeIn = 0` if a precise first-frame pose matters. See [AnimationTrack](https://create.roblox.com/docs/reference/engine/classes/AnimationTrack).
- `clip.info(role)` returns priority, loop, mask, events and optional nominal stride speed. For a repeating stride with `speed` call `h.setSpeed(horizontalStudsPerSecond)` as actual movement changes. Stop or blend into idle when stopped. Test the entry, first marker, wrap and interrupted exit with the game's base tracks playing.
- Controller travel is separate. `clip.path(role, seconds)` returns the root offset in studs relative to the starting root, clamped to one traversal through `clip.duration`. Use it to compare or drive a controller's requested path, with its usual collision rules. Apply travel once. Accumulate cycles in the controller. A clip alone excludes camera, props and world displacement. Bind game props through the project's usual grip system.
- `local part, relative = clip.grip("Fencer", "Blade", h.track.TimePosition)` returns the part name and the held object's local centre in Roblox axes. The expected world transform is `character[part].CFrame * relative`. Use the actual track's role. If `part` is nil, that object is free or belongs to someone else. Keep one existing weld or prop driver in charge and account for any offset between its handle and the object's centre. Test the last grip and first independent frame.

### Directed scene

Call this on the client. The example uses the NightShift take and a stage origin chosen by the caller. Put the stage on clear ground out of the live player's way. The origin is the floor centre and the default forward direction is Roblox −Z.

```luau
local kit = game:GetService("ReplicatedStorage"):WaitForChild("NightShift")
local player = require(kit.Player)
local take = player.decode(require(kit.Take))

local function show(stageOrigin, serverStart, courierModel, unitModel, coreProp)
    return player.play(take, {
        cast = {Courier = courierModel, Unit = unitModel},
        props = {Core = coreProp},
        origin = stageOrigin,
        startsAt = serverStart,
        onEvent = function(name, value, role, frame)
            print(frame, name, value, role)
        end,
        onDone = function(reason) print(reason) end,
    })
end
```

Pass an absolute `workspace:GetServerTimeNow()` timestamp for shared timing, or omit it to start now. A late join skips past cues. Supply a cloneable R6 Model for every role through `cast` and a cloneable BasePart or Model for every named object through `props`. The project provides these assets. Check the pivot and size. The separate Studio review place reuses the stock rigs and shows temporary guides for props. Check accessory fit on the actual cast. The scene leaves the live character alone. Custom tools, joints, scripts and animated effects need project-specific handling.

The client owns a temporary [Scriptable camera](https://create.roblox.com/docs/reference/engine/classes/Camera) by default. Pause the game's conflicting camera driver while this scene owns the shot. Set `camera = false` to keep the game view. Narrow windows widen the vertical field within the engine limit. Set `contain = false` for the authored vertical field. Watch both phone and desktop framing. Call `handle.stop()` on skip, reset and teardown, especially for loops. On completion, cancellation, expiry, interruption or error the handle releases the stage and restores its camera when it still owns it.

For a custom clock use `player.sample(take, seconds)`. It returns a frame, camera, vertical FOV, actor part and prop transforms in stage space. Use `player.crossed(take, previousSeconds, seconds, callback)` for forward cues. Start at −1 to include F1. Seek without dispatching. A suspended window never replays more than two cycles of events.

### Isolated review

`r6.py lab Preview.rbxlx build/TakeName` makes a separate, unpublished test place. Add further build folders on the same command. Use Play in Studio. Space pauses, arrows step, S cycles speed, R restarts, N and B switch takes, M toggles Animator when available and H hides controls. C switches between authored exposures and continuous movement at the same time, when available. V cycles the authored lens, side, front and top for the first role alphabetically. The extra views hold that actor's initial facing and follow the body. F toggles a floor grid at the lowest starting ground level. These aids stay in the lab. G shows or hides the output frame. The guide opens automatically for portrait shots. T compares displayed transforms at frame times and between frames. Check Output for the first discrepancy. In the Studio client the same test is `require(game.ReplicatedStorage.R6Review.Check)()`.

A clean review place checks the export. In the destination game also check the actual input, server state, base animations, ground, props, camera ownership, death or respawn, rapid replay and return to control. Keep a clear record of what was exercised. Publishing and replacing live assets are separate decisions.

## Check the return to play

Wait for a live player, a stable camera subject and a controllable character before measuring. Trigger the scene through input, record the camera mode and subject before and after, check cues in order, trigger again and move. Inspect the resulting view. A successful restore to a loading camera can leave an empty screen.

Keep still-frame sampling separate from the uninterrupted test. After releasing a held shot, read the camera again on a later render step. Compare the actual captures with the intended shot and reference. A capture can decode correctly while showing only the player spawn. Report any missed cue, frame hitch, missing character, capture interference or untested integration.
