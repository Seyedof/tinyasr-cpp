# SPDX-License-Identifier: Apache-2.0
# Compare native file path with exact upstream C API at beam=1.
import subprocess,json,sys,math,os
native,oracle,model,vad,lang,pcm,*args=sys.argv[1:]
beam=args[0] if args else "1"
a=subprocess.run([native,model,vad,lang,pcm,beam,*args[1:]],capture_output=True,check=True,encoding='utf-8',env=dict(os.environ,TINYASR_INT8='scalar',TINYASR_X86='sse2'))
b=subprocess.run([oracle,model,vad,lang,pcm,beam,*args[1:]],capture_output=True,check=True,encoding='utf-8',env=dict(os.environ,TINYASR_INT8='scalar',TINYASR_X86='sse2'))
a,b=[[json.loads(line) for line in s.stdout.splitlines()] for s in (a,b)]
assert len(a)==len(b),(a,b)
for x,y in zip(a,b):
 assert len(x)==len(y),(a,b)
 for left,right in zip(x,y):
  assert left['text']==right['text'],(left,right)
  assert bool(left.get('join'))==bool(right.get('join')),(left,right)
  assert math.isclose(left['start'],right['start'],abs_tol=1e-6),(left,right)
  assert math.isclose(left['end'],right['end'],abs_tol=1e-6),(left,right)
print(f"Native file vs upstream: {len(a)} identical timed piece(s), {sum(map(len,a))} words")
