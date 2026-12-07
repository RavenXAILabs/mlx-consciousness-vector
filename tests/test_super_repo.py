import ast, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"
)

def test_apache_license_present():
    lic = open(os.path.join(ROOT, "LICENSE"), encoding="utf-8").read()
    assert "Apache License" in lic and "Version 2.0" in lic

def test_manifest_records_all_six_public_repos():
    m = json.load(open(os.path.join(ROOT, "halo_recipe/MANIFEST.json"), encoding="utf-8"))
    assert m["license"] == "Apache-2.0"
    assert len(m["components"]) == 6
    for c in m["components"]:
        assert c["public"] is True
        assert len(c["sha"]) == 40
        target_dir = ROOT if c["target"] == "root" else os.path.join(ROOT, c["target"])
        assert os.path.isdir(target_dir), f"Missing component dir: {target_dir}"

def test_consciousness_probes_json_valid():
    p = os.path.join(ROOT, "data/consciousness_probes.json")
    assert os.path.isfile(p)
    data = json.load(open(p, encoding="utf-8"))
    assert data and len(data) > 0

def test_core_python_files_parse_cleanly():
    for rel in ("src/extract.py", "src/steer.py", "src/ablate.py"):
        src = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        ast.parse(src, filename=rel)

def test_zero_secrets_in_super_repo():
    hits = []
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d != ".git"]
        for fn in files:
            if fn.endswith((".py", ".md", ".json", ".yaml", ".yml", ".toml", ".rs", ".sh")):
                p = os.path.join(root, fn)
                if os.path.getsize(p) > 2_000_000:
                    continue
                txt = open(p, encoding="utf-8", errors="ignore").read()
                if SECRET_RE.search(txt):
                    hits.append(os.path.relpath(p, ROOT))
    assert hits == [], f"Secret pattern hits found: {hits}"
