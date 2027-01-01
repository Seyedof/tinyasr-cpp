# SPDX-License-Identifier: Apache-2.0
import subprocess,sys,os
native,oracle,model,pcm,*args=sys.argv[1:]
def run(exe):
    return dict((k,float(v)) for k,v in [line.split() for line in subprocess.check_output([exe,model,pcm,*args],text=True,env=dict(os.environ,TINYASR_INT8="scalar",TINYASR_X86="sse2")).splitlines()])
a,b=run(native),run(oracle)
assert a.keys()==b.keys()
rank=lambda scores: sorted(scores,key=lambda k:-scores[k])
delta=max(abs(a[k]-b[k]) for k in a)
assert rank(a)[:5]==rank(b)[:5],(rank(a)[:5],rank(b)[:5])
# Initial numerical milestone, not bit-level equivalence.
assert delta < .005,delta
print(len(a),"language probabilities; same top five",rank(a)[:5],"maximum deviation",delta)
