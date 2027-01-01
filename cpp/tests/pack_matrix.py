# SPDX-License-Identifier: Apache-2.0
# Optional full upstream artifact compatibility test. Model/audio artifacts are not committed.
import argparse,concurrent.futures,gzip,hashlib,json,pathlib,subprocess,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[2]
REV="82df8aaa266baacd80f54f80459028dd24e55b31"
p=argparse.ArgumentParser();p.add_argument("cli",type=pathlib.Path);p.add_argument("fixtures",type=pathlib.Path);p.add_argument("--download",action="store_true");p.add_argument("--pcm",type=pathlib.Path);a=p.parse_args()
a.fixtures.mkdir(parents=True,exist_ok=True)
manifest=json.loads(subprocess.check_output(["git","show",REV+":models.json"],cwd=ROOT))
packs=[m for m in manifest if m["model"].endswith(".tzf.gz")]
def load(entry):
    name=entry["model"].rsplit("/",1)[1]; path=a.fixtures/name.removesuffix(".gz")
    if not path.exists() and a.download:
        url=f"https://raw.githubusercontent.com/dkaraush/tinyasr/{REV}/models/{name}"
        compressed=urllib.request.urlopen(url,timeout=120).read()
        path.write_bytes(gzip.decompress(compressed))
    if not path.exists():return {"model":name,"status":"missing"}
    cmd=[str(a.cli.resolve()),str(path.resolve())]+([str(a.pcm.resolve())] if a.pcm else [])
    out=subprocess.run(cmd,capture_output=True,text=True,encoding="utf-8")
    langs=[x.split()[0] for x in out.stdout.splitlines() if x.strip()]
    expected=entry["languages"]
    passed=out.returncode==0 and all(l.lower().replace("_","-") in {v.lower().replace("_","-") for v in langs} for l in expected)
    return {"model":name,"status":"pass" if passed else "fail","expected":expected,"loaded":langs,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"error":out.stderr.strip()}
# Parallel downloads/metadata loading are bounded. With audio, keep one inference at a time.
with concurrent.futures.ThreadPoolExecutor(max_workers=1 if a.pcm else 4) as ex:
    results=list(ex.map(load,packs))
for r in results:print(json.dumps(r,ensure_ascii=True))
print(json.dumps({"passed":sum(r["status"]=="pass" for r in results),"failed":sum(r["status"]=="fail" for r in results),"missing":sum(r["status"]=="missing" for r in results)}))
if any(r["status"]=="fail" for r in results):raise SystemExit(1)
