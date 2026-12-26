"""One plain story per animation. The conversation supplies the decision."""

import argparse
import hashlib
import re
from pathlib import Path

FILE = "STORY.md"
MARK = "\n## Decision\n"
DRAFT = "# Animation\n\n## Story\n\n[Write the action in order and where it ends.]"
PENDING = "\nProposed. Waiting for the user to confirm the beats.\n"
HELP = "Agree the story with the user first. Save the confirmed beats and record their reply with r6.py story FOLDER --agree 'reply'."


def file_at(folder):
    f = Path(folder) / FILE
    if f.is_symlink() or (f.exists() and not f.is_file()):
        raise ValueError("Keep STORY.md as a regular file in the animation folder.")
    return f


def init(folder):
    f = file_at(folder)
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        with f.open("x", encoding="utf8") as out:
            out.write(DRAFT + "\n" + MARK + PENDING)
    return f


def fresh(dest):
    if dest.is_symlink() or (
        dest.exists()
        and (not dest.is_dir() or any(f.name not in (FILE, ".DS_Store") for f in dest.iterdir()))
    ):
        raise ValueError("Choose a fresh animation folder. Keep existing work intact.")
    file_at(dest)


def commit(src, dest):
    """Finish a study without replacing an existing story or partial job."""
    fresh(dest)
    if not dest.exists():
        init(src)
        src.rename(dest)
        return
    init(dest)
    for f in sorted(src.iterdir(), key=lambda p: p.name in ("motion.json", "review.json")):
        if (dest / f.name).exists() or (dest / f.name).is_symlink():
            raise ValueError(f"Preserving new work in {dest / f.name}")
        f.rename(dest / f.name)


def parts(f):
    s = f.read_text(encoding="utf8")
    if s.count(MARK) > 1:
        raise ValueError("Keep one ## Decision at the end of STORY.md.")
    body, _, decision = s.partition(MARK)
    return body.strip(), decision.strip()


def seal(body):
    normal = " ".join(body.split()).encode("utf8")
    return "<!-- story " + hashlib.sha256(normal).hexdigest() + " -->"


def require(folder, required=True):
    f = file_at(folder)
    if not f.exists():
        if not required:
            return None
        raise ValueError("Missing STORY.md. " + HELP)
    body, decision = parts(f)
    if not decision.startswith(("Agreed with user.", "Story explicitly delegated.")):
        raise ValueError("STORY.md is pending. " + HELP)
    if decision.splitlines()[-1] != seal(body):
        raise ValueError(
            "STORY.md changed since agreement. Confirm the changed beats with the user."
        )
    return body


def record(folder, reply, delegated=False):
    f = file_at(folder)
    body, old = parts(f)
    content = re.search(r"(?ms)^## Story[ \t]*\n(.+?)(?=^## |\Z)", body)
    if not content or not content.group(1).strip() or "[Write the action" in body:
        raise ValueError("Write the actual beats under ## Story in STORY.md first.")
    note = " ".join(reply.split())
    if not note:
        raise ValueError("Record the actual user reply.")
    status = "Story explicitly delegated." if delegated else "Agreed with user."
    text = f"{status}\n\n{note}\n\n{seal(body)}"
    if text != old:
        f.write_text(body + "\n" + MARK + "\n" + text + "\n", encoding="utf8")


def main(args):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--agree", metavar="REPLY", help="Only after the user confirmed these beats")
    opt.add_argument(
        "--delegated", metavar="REPLY", help="Only if the user explicitly delegated the story"
    )
    ns = parser.parse_args(args)
    f = init(ns.folder)
    if ns.agree is not None or ns.delegated is not None:
        record(
            ns.folder, ns.agree if ns.agree is not None else ns.delegated, ns.delegated is not None
        )
    print(f, "\n", f.read_text(encoding="utf8").strip())
    try:
        require(ns.folder)
    except ValueError as e:
        print(e)
    return 0
