# SPDX-License-Identifier: Apache-2.0
# Compare real native raw greedy recognition against independent upstream Rust.
import pathlib,subprocess,sys
native,model,pcm,*mode=sys.argv[1:]
oracle=pathlib.Path(__file__).with_name("zap_oracle.py")
raw=subprocess.run([sys.executable,str(oracle),"greedy",model,pcm,*mode],capture_output=True,check=True,encoding="utf-8")
cpp=subprocess.run([native,model,pcm,*mode],capture_output=True,check=True,encoding="utf-8")
def parse(s):
    lines=s.splitlines()
    tokens=[(int(i),int(frame),float(lp)) for line in lines[:-1] for i,frame,lp in [line.split()]]
    return tokens,lines[-1]
a,at=parse(raw.stdout);b,bt=parse(cpp.stdout)
assert at==bt,(at,bt)
assert [(i,f) for i,f,_ in a]==[(i,f) for i,f,_ in b],(a,b)
error=max((abs(x[2]-y[2]) for x,y in zip(a,b)),default=0)
assert error<0.05,error
print(f"Exact token IDs/frames and text: {len(a)}; log-probability max difference {error:g}")
