"""Shared CLI options. Keep the command discoverable without importing numerical dependencies."""


def register(commands, ingest, portable=False):
    poses = commands.add_parser(
        "poses", help="Print frame-accurate numerical readings from an existing review"
    )
    poses.add_argument("folder", help="Evidence folder from direct")
    poses.add_argument("--first", type=int, default=1)
    poses.add_argument("--last", type=int)
    poses.add_argument(
        "--part", choices=("right_arm", "left_arm", "right_leg", "left_leg"), nargs="+"
    )
    direct = commands.add_parser(
        "direct", help="Inspect measured Blender playback or test animator decisions on a copy"
    )
    direct.add_argument(
        "folder", help="Measured take, with observations, its source keys and STORY.md"
    )
    direct.add_argument("--out", required=True, help="New review folder, outside this take")
    direct.add_argument("--plan", help="Local direction JSON based on an earlier review")
    direct.add_argument(
        "--guide",
        choices=["off", "m11", "rtmw3d"],
        default="off",
        help="Optional articulated estimate for the animator",
    )
    direct.add_argument(
        "--box", help="Fallback normalized actor rectangle for older RTMW3D studies"
    )
    direct.add_argument("--at", type=int, nargs="+", help="One-based frames to inspect as stills")
    direct.add_argument(
        "--movie", action="store_true", help="Create local matched playback with FFmpeg"
    )
    p = commands.add_parser("block", help="Turn a study into a fresh, editable R6 performance")
    p.add_argument("folder", help="Original study folder with confirmed STORY.md")
    ingest.add_argument(
        "--block",
        action="store_true",
        help="Also solve the reference when this folder has an agreed story",
    )
    ingest.add_argument(
        "--story-text", metavar="BEATS", help="Write the already decided story for a new study"
    )
    how = ingest.add_mutually_exclusive_group()
    how.add_argument("--agree", metavar="REPLY", help="Actual confirmation of those beats")
    how.add_argument("--delegated", metavar="REPLY", help="Actual explicit delegation of the story")
    for cmd in (p, ingest):
        cmd.add_argument(
            "--out", metavar="NEW", help="New candidate directory (default FOLDER/blocked)"
        )
        cmd.add_argument(
            "--detector",
            choices=("auto", "r6", "human"),
            default="auto",
            help="Single R6 block rig or human performance. Auto prefers a confident R6 read.",
        )
        cmd.add_argument(
            "--human-model",
            metavar="MODEL",
            help="Use local RTMW-x .onnx, MediaPipe .task or vision for one human",
        )
        cmd.add_argument(
            "--build",
            action="store_true",
            help="Continue through playback diagnostics and a checked build",
        )
        cmd.add_argument(
            "--retarget",
            choices=("solver", "m11"),
            default="solver",
            help="Use the measured solver or add experimental M11 temporal guides for human video",
        )
        cmd.add_argument(
            "--refinement",
            choices=("auto", "off", "agent", "m12", "both"),
            default="auto",
            help="Compare local edits in Blender. Auto checks human video during a full build.",
        )
        cmd.add_argument(
            "--rounds",
            type=int,
            default=6,
            choices=range(1, 25),
            metavar="N",
            help="Maximum playback proposals per method, from 1 to 24",
        )
        if portable:
            output = cmd.add_mutually_exclusive_group()
            output.add_argument(
                "--fast", action="store_true", help="Build without the optional Blender rig"
            )
            output.add_argument(
                "--render", action="store_true", help="Build and render a clean Blender movie"
            )
        cmd.add_argument("--role", help="One performing role on the existing cast")
        cmd.add_argument(
            "--recording", help="Matching measured R6 out/filmed.json or out/motion.json"
        )
        cmd.add_argument("--source-role", help="Donor role name when using a multi-actor recording")
        cmd.add_argument("--from-frame", type=int, help="First frame of the matching recording")
        cmd.add_argument("--marks", help="Measured block endpoints or guide joints as JSON")
        cmd.add_argument(
            "--view",
            choices=("auto", "front", "back", "left", "right"),
            default="auto",
            help="Camera position relative to the actor. Right means looking at their right side.",
        )
        cmd.add_argument(
            "--support",
            choices=("stand", "free", "auto"),
            default="auto",
            help="Hold both soles, allow leg movement, or infer from the ankle tracks",
        )
        cmd.add_argument(
            "--every",
            type=int,
            default=1,
            help="Detect every Nth frame plus pins and cut boundaries",
        )
        cmd.add_argument(
            "--assist",
            action="store_true",
            help="Use local detection between explicit marks. Marked poses win.",
        )
        cmd.add_argument(
            "--track",
            action="store_true",
            help="Track visible marks between two labelled drawings in the same shot",
        )
        cmd.add_argument(
            "--tripod", action="store_true", help="Keep a single camera position in each shot"
        )
        cmd.add_argument(
            "--travel", action="store_true", help="Estimate lateral travel for a locked camera"
        )
        if not any(a.dest == "frames" for a in cmd._actions):
            cmd.add_argument("--frames", type=int, help="Duration in ticks for untimed stills")
        if not any(a.dest == "box" for a in cmd._actions):
            cmd.add_argument(
                "--box", default="0,0,1,1", help="Subject bounds left,top,right,bottom in 0..1"
            )


def prepare_story(opts):
    """Accept the user's existing decision in one invocation. Never infer it from a clip."""
    from pathlib import Path
    import story

    opts.build = opts.build or getattr(opts, "fast", False) or getattr(opts, "render", False)
    fields = (opts.marks, opts.recording, opts.source_role, opts.role, opts.out, opts.human_model)
    if (
        opts.build
        or any(fields)
        or opts.track
        or opts.refinement != "auto"
        or opts.retarget != "solver"
        or opts.assist
        or opts.travel
        or opts.tripod
        or opts.from_frame is not None
        or opts.every != 1
        or opts.support != "auto"
        or opts.detector != "auto"
        or opts.view != "auto"
    ):
        opts.block = True
    folder = Path(opts.folder)
    note = opts.agree if opts.agree is not None else opts.delegated
    if note is None and opts.story_text is None:
        if opts.block:
            story.require(folder)
        return
    if not (opts.story_text or "").strip() or not (note or "").strip():
        raise ValueError("Pair --story-text with the actual --agree or --delegated reply")
    story.fresh(folder)
    document = folder / story.FILE
    if document.exists() or document.is_symlink():
        raise ValueError("Keep the existing STORY.md. Use the story command to update it.")
    if (
        any(line.lstrip().startswith("#") for line in opts.story_text.splitlines())
        or "[Write the action" in opts.story_text
    ):
        raise ValueError("Write the actual action as plain text under --story-text")
    folder.mkdir(parents=True, exist_ok=True)
    with document.open("x", encoding="utf8") as out:
        out.write("# Animation\n\n## Story\n\n" + opts.story_text.strip() + "\n")
    story.record(folder, note, opts.delegated is not None)
    story.require(folder)
