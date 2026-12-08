"""The program ``overlay_pytest`` runs on the client's machine.

It is one fixed string, rendered as ``python3 -I -c '<program>'``, so it holds
no single quote and no backslash. It lives apart from the registry because it
is long and reviewed as code, not as a template.
"""

from __future__ import annotations

#: The program ``overlay_pytest`` runs, as one fixed argument of
#: ``python3 -I -c '...'``. It holds no single quote and no backslash, so it
#: survives single quoting in POSIX shells and fish. Every refusal prints one
#: line starting ``overlay refused: `` and never runs pytest. The last two lines
#: printed are always ``overlay files replaced=<n> created=<m>`` and
#: ``overlay exit=<n> bundle=<stem>``, where n is pytest's exit code (128 plus
#: the signal for a child a signal killed), 124 for a timeout, 96 for a run
#: that imported the real tree or pytest from the copy, and 97 for a refusal
#: or an internal error. The process itself always exits 0: a client may
#: append its own text after a nonzero exit, and the code travels on the final
#: line. QQQ stands for three double quotes, which this source cannot hold.
_OVERLAY_TEMPLATE = """
import hashlib, json, os, shutil, signal, subprocess, sys, tempfile, time
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass
ROOT_MARKERS = (".git", "pyproject.toml", "setup.py", "setup.cfg")
INI_FILES = ("pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml")
SHARED_FILES = ("tox.ini", "setup.cfg", "pyproject.toml")
CONFIG_NAMES = (("conftest.py", "sitecustomize.py", "usercustomize.py")
                + INI_FILES + SHARED_FILES)
SCRATCH = ".llm-orc-scratch"
IGNORED = (".git", SCRATCH, "__pycache__", ".venv", "venv", "node_modules",
           ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox")
INTERPRETERS = ("./.venv/bin/python", "./venv/bin/python", sys.executable)
MAX_FILES = 20000
TAIL = 3000
TIMEOUT = 90
PREFIX = "llm-orc-overlay-"
STALE = 3600
PROBE = QQQ
import json, sys
import pytest


class Recorder:
    def pytest_configure(self, config):
        ini = config.inipath
        found = {"rootpath": str(config.rootpath),
                 "inipath": str(ini) if ini else None,
                 "plugins": sorted({d.metadata["Name"] for _, d in
                                    config.pluginmanager.list_plugin_distinfo()})}
        print("overlay-config " + json.dumps(found))
        pytest.exit("configuration read", returncode=0)


pytest.main(json.loads(sys.argv[1]), plugins=[Recorder()])
QQQ
CHECK = QQQ
import json, os, sys
import pytest

given = json.loads(sys.argv[1])
root, copy = given["root"], given["copy"]
paths = json.loads(os.environ["OVERLAY_PATHS"])
home = os.path.realpath(pytest.__file__)
if home.startswith(copy + os.sep):
    print("overlay refused: pytest is shadowed by " + os.path.relpath(home, copy))
    sys.exit(96)
for folder in paths:
    for name in ("pytest.py", os.path.join("pytest", "__init__.py")):
        path = os.path.join(folder, name)
        if os.path.exists(path) and os.path.realpath(path).startswith(copy + os.sep):
            print("overlay refused: pytest is shadowed by "
                  + os.path.relpath(os.path.realpath(path), copy))
            sys.exit(96)
os.chdir(copy)
sys.path[0:0] = paths


class Guard:
    def pytest_configure(self, config):
        names = sorted({d.metadata["Name"] for _, d in
                        config.pluginmanager.list_plugin_distinfo()})
        if names != given["plugins"]:
            differ = sorted(set(names) ^ set(given["plugins"]))
            print("overlay refused: pytest plugins differ from the project run: "
                  + ", ".join(differ))
            pytest.exit("plugins differ", returncode=96)


code = int(pytest.main(given["args"], plugins=[Guard()]))
found = []
for module in list(sys.modules.values()):
    try:
        path = getattr(module, "__file__", None)
    except Exception:
        continue
    if not isinstance(path, str):
        continue
    real = os.path.realpath(path)
    if real != root and not real.startswith(root + os.sep):
        continue
    rel = os.path.relpath(real, root)
    if not any(part in given["ignored"] for part in rel.split(os.sep)):
        found.append(rel)
if found:
    print("overlay refused: imported from the real tree: " + sorted(found)[0])
    code = 96
sys.exit(code)
QQQ
child = None


class Refused(Exception):
    pass


def inside(path, root):
    return path == root or path.startswith(root + os.sep)


def read_config(python, root, tests):
    args = json.dumps(["-q", "-p", "no:cacheprovider"] + tests)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        done = subprocess.run(
            [python, "-c", PROBE, args], cwd=root, env=env, timeout=60,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.SubprocessError):
        raise Refused("could not read pytest configuration")
    shown = done.stdout.decode("utf-8", "replace")
    for line in shown.split(chr(10)):
        if line.startswith("overlay-config "):
            try:
                found = json.loads(line[len("overlay-config "):])
                found["rootpath"], found["inipath"], found["plugins"]
                return found
            except (ValueError, KeyError, TypeError):
                break
    raise Refused("could not read pytest configuration" + chr(10)
                  + shown[-500:].rstrip())


def configuration(found, root, copy, work):
    base = os.path.realpath(found["rootpath"])
    if not inside(base, root):
        raise Refused("pytest root is above the project root: " + base)
    home = os.path.normpath(os.path.join(copy, os.path.relpath(base, root)))
    if found["inipath"]:
        ini = os.path.realpath(found["inipath"])
        if not inside(ini, root):
            raise Refused("pytest configuration above the project root: " + ini)
        chosen = os.path.join(copy, os.path.relpath(ini, root))
        return ["-c", chosen, "--rootdir=" + home]
    chosen = os.path.join(work, "empty.ini")
    open(chosen, "w").close()
    return ["-c", chosen, "--rootdir=" + home, "--confcutdir=" + home]


def read_bundle(bundle, stem):
    try:
        with open(bundle, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        raise Refused("bundle unreadable: " + type(exc).__name__)
    try:
        files = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise Refused("bundle is not JSON")
    if not isinstance(files, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in files.items()
    ):
        raise Refused("bundle is not a map of strings")
    if hashlib.sha256(raw).hexdigest() != stem:
        raise Refused("bundle digest does not match its name")
    return files


def check_keys(files):
    for key in files:
        norm = os.path.normpath(key) if key else ""
        bad = (
            not key
            or norm != key
            or key.startswith("/")
            or ".." in key.split("/")
            or os.path.basename(norm).casefold() in CONFIG_NAMES
            or norm.casefold() == "pytest.py"
            or norm.split("/")[0] in (".git", SCRATCH)
        )
        if bad:
            raise Refused("key not allowed: " + repr(key))


def count_files():
    total = 0
    for _dir, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if d not in IGNORED]
        total += len(names)
        if total > MAX_FILES:
            raise Refused("more than %d files to copy" % MAX_FILES)


def lay_over(files, copy):
    real_copy = os.path.realpath(copy)
    replaced = 0
    for key, text in files.items():
        target = os.path.join(copy, key)
        if not inside(os.path.realpath(target), real_copy):
            raise Refused("key resolves outside the copy: " + repr(key))
        replaced += os.path.lexists(target)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
    return replaced, len(files) - replaced


def pick_python():
    for name in INTERPRETERS:
        try:
            probe = subprocess.run(
                [os.path.abspath(name), "-E", "-B", "-c", "import pytest"], timeout=30,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0:
            return os.path.abspath(name)
    raise Refused("no interpreter with pytest (tried "
                  + ", ".join(INTERPRETERS) + ")")


def stop(number, frame):
    raise SystemExit(97)


def sweep(keep):
    cutoff = time.time() - STALE
    holders = [(tempfile.gettempdir(), PREFIX, "", shutil.rmtree),
               (SCRATCH, "", ".bundle", os.remove)]
    for folder, head, tail, remove in holders:
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for name in names:
            path = os.path.join(folder, name)
            if not (name.startswith(head) and name.endswith(tail)):
                continue
            if path == keep or (tail and not os.path.isfile(path)):
                continue
            try:
                if os.lstat(path).st_mtime < cutoff:
                    remove(path)
            except OSError:
                pass


def kill_group():
    if child is None:
        return
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except OSError:
            pass
        time.sleep(1)
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except OSError:
        pass
    child.wait()


def mapped(entry, root, copy):
    real = os.path.realpath(entry)
    if not inside(real, root):
        return None
    rel = os.path.relpath(real, root)
    if any(part in IGNORED for part in rel.split(os.sep)):
        return None
    return os.path.normpath(os.path.join(copy, rel))


def search_path(python, root, copy):
    shown = "import json, sys; print(json.dumps(sys.path))"
    done = subprocess.run(
        [python, "-E", "-B", "-c", shown], timeout=30, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        raise Refused("could not read the interpreter search path")
    probed = [e for e in json.loads(done.stdout.decode("utf-8")) if e]
    first = [m for m in (mapped(e, root, copy) for e in probed) if m]
    src = os.path.join(copy, "src")
    middle = [src] if os.path.isdir(src) else []
    old = [e for e in os.environ.get("PYTHONPATH", "").split(os.pathsep) if e]
    last = [mapped(e, root, copy) or e for e in old]
    seen = []
    for entry in first + middle + [copy] + last:
        if entry not in seen:
            seen.append(entry)
    return seen


def run_tests(python, root, copy, work, tests, settings, plugins):
    global child
    env = dict(os.environ)
    paths = search_path(python, root, copy)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["OVERLAY_PATHS"] = json.dumps(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    args = settings + ["-q", "-p", "no:cacheprovider"] + tests
    given = json.dumps({"root": root, "copy": copy, "args": args,
                        "ignored": list(IGNORED), "plugins": plugins})
    home = os.path.join(work, "home")
    os.mkdir(home)
    child = subprocess.Popen(
        [python, "-E", "-B", "-c", CHECK, given], cwd=home, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = child.communicate(timeout=TIMEOUT)
        code = child.returncode
    except subprocess.TimeoutExpired:
        kill_group()
        out, _ = child.communicate()
        code = 124
    print(out.decode("utf-8", "replace")[-TAIL:].rstrip())
    return 128 - code if code < 0 else code


bundle = sys.argv[1] if len(sys.argv) > 1 else ""
tests = sys.argv[2:]
name = os.path.basename(bundle)
stem = name[:-7] if name.endswith(".bundle") else name
for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(number, stop)
code = 97
replaced = created = 0
work = None
try:
    if not any(os.path.exists(m) for m in ROOT_MARKERS):
        raise Refused("no project root here: no .git, pyproject.toml, "
                      "setup.py or setup.cfg")
    if not bundle:
        raise Refused("no bundle given")
    root = os.path.realpath(os.getcwd())
    sweep(bundle)
    files = read_bundle(bundle, stem)
    check_keys(files)
    count_files()
    if inside(os.path.realpath(tempfile.gettempdir()), root):
        raise Refused("temporary directory is inside the project")
    python = pick_python()
    found = read_config(python, root, tests)
    work = os.path.realpath(tempfile.mkdtemp(prefix=PREFIX))
    copy = os.path.join(work, "tree")
    shutil.copytree(".", copy, symlinks=True, ignore=shutil.ignore_patterns(*IGNORED))
    replaced, created = lay_over(files, copy)
    settings = configuration(found, root, copy, work)
    code = run_tests(python, root, copy, work, tests, settings,
                     found["plugins"])
except Refused as exc:
    print("overlay refused: " + str(exc))
except SystemExit:
    print("overlay refused: terminated")
except Exception as exc:
    print("overlay refused: internal error " + type(exc).__name__ + ": " + str(exc))
finally:
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(number, signal.SIG_IGN)
    kill_group()
    if work:
        shutil.rmtree(work, ignore_errors=True)
    if os.path.dirname(bundle) == SCRATCH and name.endswith(".bundle"):
        try:
            os.remove(bundle)
        except OSError:
            pass
    try:
        os.rmdir(SCRATCH)
    except OSError:
        pass
print("overlay files replaced=%d created=%d" % (replaced, created))
print("overlay exit=%d bundle=%s" % (code, stem))
"""

OVERLAY_PROGRAM = _OVERLAY_TEMPLATE.replace("QQQ", chr(34) * 3)
