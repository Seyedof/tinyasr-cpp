# SPDX-License-Identifier: Apache-2.0
# Pass native and upstream-adapter CLI binaries and the same inputs.
import json,subprocess,sys,math,os
native,oracle,*args=sys.argv[1:]
def run(path):
 env=os.environ.copy();env["TINYASR_INT8"]="scalar";env["TINYASR_X86"]="sse2"
 p=subprocess.run([path,*args],capture_output=True,check=True,encoding='utf-8',env=env)
 return [json.loads(x) for x in p.stdout.splitlines() if x]
a,b=run(native),run(oracle)
def eq(a,b):
 if isinstance(a,dict) and isinstance(b,dict):
  # omitted join is the same as false
  keys=a.keys()|b.keys()
  return all(eq(a.get(k,False if k=='join' else None),b.get(k,False if k=='join' else None)) for k in keys)
 if isinstance(a,list) and isinstance(b,list):
  return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
 if isinstance(a,float) or isinstance(b,float):return math.isclose(a,b,abs_tol=0.00005)
 return a==b
assert len(a)==len(b),(len(a),len(b))
for i,(x,y) in enumerate(zip(a,b)):
 assert eq(x,y),(i,x,y)
print('Exact native live event lifecycle across',len(a),'push/finish calls,',sum(map(len,a)),'events')
