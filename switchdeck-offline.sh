#!/bin/bash
# Adds "Minecraft (offline)" icons to the SwitchDeck. They start the game straight from
# the files Prism has already downloaded, with your own player name and worlds, so no
# internet or sign-in check is needed. Needs no sudo, downloads nothing, safe to run again.
# Undo: rm ~/.local/bin/minecraft-offline ~/Desktop/minecraft-offline-*.desktop ~/.local/share/applications/minecraft-offline-*.desktop
set -e
mkdir -p ~/.local/bin ~/.local/share/applications
cat > ~/.local/bin/minecraft-offline <<'PY'
#!/usr/bin/env python3
import json, os, platform, re, shutil, subprocess, sys
HOME = os.path.expanduser("~")
LOG = os.path.join(HOME, "minecraft-offline.log")

def stop(msg):
    print("PROBLEM:", msg); open(LOG, "a").write("PROBLEM: " + msg + "\n")
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        if shutil.which("zenity"): subprocess.run(["zenity", "--error", "--no-markup", "--width=500", "--text=" + msg])
    sys.exit(1)

check = "--check" in sys.argv
name = next((x for x in sys.argv[1:] if not x.startswith("--")), "SwitchDeck 26.4.1")
if not check: open(LOG, "w").close()
P = next((d for d in (HOME + "/.local/share/PrismLauncher",
                      HOME + "/.var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher") if os.path.isdir(d)), None)
if not P: stop("Can't find Prism's folder.")
inst = f"{P}/instances/{name}"
if not os.path.isdir(inst): stop(f"Can't find the Prism instance '{name}'.")
game = inst + ("/.minecraft" if os.path.isdir(inst + "/.minecraft") else "/minecraft")

# Your own signed-in account. Only the name and player ID are read, never the sign-in token.
try: accs = json.load(open(P + "/accounts.json"))["accounts"]
except Exception: accs = []
owned = [a for a in accs if a.get("type") == "MSA" and a.get("profile", {}).get("id")
         and a.get("entitlement", {}).get("ownsMinecraft", True)]
if not owned: stop("Sign in to Prism once with the Microsoft account that owns Minecraft.")
me = next((a for a in owned if a.get("active")), owned[0])["profile"]

cfg = {}
for line in open(inst + "/instance.cfg", errors="replace"):
    k, eq, v = line.rstrip("\n").partition("=")
    if eq: cfg[k] = v.strip('"')

# Which parts make up this version, as saved by Prism.
def meta(uid, ver):
    for f in (f"{inst}/patches/{uid}.json", f"{P}/meta/{uid}/{ver}.json"):
        if os.path.exists(f): return json.load(open(f))
parts, todo = {}, [(c["uid"], c.get("version") or c.get("cachedVersion"))
                   for c in json.load(open(inst + "/mmc-pack.json"))["components"]]
while todo:
    uid, ver = todo.pop(0)
    if uid in parts: continue
    m = meta(uid, ver)
    if not m: stop(f"Part of the game was never downloaded ({uid} {ver}). Start it once in Prism with WiFi on.")
    parts[uid] = m
    todo += [(r["uid"], r.get("equals") or r.get("suggests")) for r in m.get("requires", [])
             if r.get("equals") or r.get("suggests")]
order = sorted(parts.values(), key=lambda m: m.get("order", 0))
mc = parts["net.minecraft"]

ARCH = {"aarch64": "arm64", "arm64": "arm64"}.get(platform.machine(), platform.machine())
def fits(lib):
    ok = not lib.get("rules")
    for r in lib.get("rules", []):
        osn = r.get("os", {}).get("name")
        if osn is None or osn == "linux-" + ARCH or (ARCH == "x86_64" and osn == "linux"): ok = r["action"] == "allow"
    return ok
def path(coord):
    coord, _, ext = coord.partition("@"); g, a, v, *c = coord.split(":")
    return f"{P}/libraries/{g.replace('.', '/')}/{a}/{v}/{a}-{v}{'-' + c[0] if c else ''}.{ext or 'jar'}"
num = lambda v: [int(x) for x in re.findall(r"\d+", v)]
libs = {}
for m in order:
    for l in m.get("libraries", []):
        if not fits(l): continue
        g, a, v, *c = l["name"].split("@")[0].split(":")
        k = (g, a, *c)
        if k not in libs or num(v) >= num(libs[k][0]): libs[k] = (v, path(l["name"]))
cp = [p for _, p in libs.values()] + [path(mc["mainJar"]["name"])]
missing = [p for p in cp if not os.path.exists(p)]
idx = mc["assetIndex"]["id"]
if not os.path.exists(f"{P}/assets/indexes/{idx}.json"): missing.append(f"assets {idx}")
java = cfg.get("JavaPath", "")
if not os.path.exists(java): missing.append("Java")
if missing: stop(f"{len(missing)} game files are missing, first one: {os.path.basename(missing[0])}. Start '{name}' once in Prism with WiFi on.")

u = me["id"]
fill = {"auth_player_name": me["name"], "version_name": mc["version"], "game_directory": game, "assets_root": P + "/assets",
        "assets_index_name": idx, "auth_uuid": u, "auth_access_token": "0", "user_type": "msa", "version_type": "release",
        "auth_session": "0", "user_properties": "{}"}
args = [re.sub(r"\$\{(\w+)\}", lambda x: fill.get(x[1], ""), a) for a in mc["minecraftArguments"].split()]
main = [m["mainClass"] for m in order if m.get("mainClass")][-1]
os.makedirs(inst + "/natives", exist_ok=True)
cmd = [java, "-Xms512m", f"-Xmx{cfg.get('MaxMemAlloc', '2048')}m", "-Djava.library.path=" + inst + "/natives"]
cmd += cfg.get("JvmArgs", "").split() + [x for m in order for x in m.get("+jvmArgs", [])]
cmd += ["-cp", ":".join(cp), main] + args
env = dict(os.environ, SDL_VIDEO_FORCE_EGL="1", MESA_GL_VERSION_OVERRIDE="3.3", MESA_GLSL_VERSION_OVERRIDE="330")
worlds = sorted(os.listdir(game + "/saves")) if os.path.isdir(game + "/saves") else []
print(f"{name}: all {len(cp)} files are here. Player: {me['name']}. Worlds: {', '.join(worlds) or 'none yet'}")
if check: sys.exit(0)
os.chdir(game)
with open(LOG, "a") as log: rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
if rc: stop("Minecraft closed with an error. Details are in minecraft-offline.log in your home folder.")
PY
chmod +x ~/.local/bin/minecraft-offline
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo ~/Desktop)"; mkdir -p "$DESK"
n=0
for v in "SwitchDeck 26.4.1" "SwitchDeck Backup 1.21.1"; do
  if ~/.local/bin/minecraft-offline "$v" --check; then
    f="minecraft-offline-${v##* }.desktop"
    printf '[Desktop Entry]\nType=Application\nName=Minecraft %s (offline)\nExec="%s" "%s"\nIcon=applications-games\nCategories=Game;\nTerminal=false\n' "${v##* }" "$HOME/.local/bin/minecraft-offline" "$v" > ~/.local/share/applications/"$f"
    cp ~/.local/share/applications/"$f" "$DESK/$f"; chmod +x "$DESK/$f"; n=$((n+1))
  fi
done
[ $n -gt 0 ] && echo "Done. $n icon(s) added to the desktop and to the Games menu." || echo "No icon added. See the PROBLEM line."
