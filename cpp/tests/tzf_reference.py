# SPDX-License-Identifier: Apache-2.0
# Independent format oracle derived from upstream TZF specification in src/model.rs.
# Emits a compact sample hash; does not distribute models.
import pathlib,struct,sys
raw=pathlib.Path(sys.argv[1]).read_bytes()
pos=0
def read(n):
 global pos
 value=raw[pos:pos+n];pos+=n
 if len(value)!=n:raise ValueError("truncated")
 return value
def number(fmt):return struct.unpack(fmt,read(struct.calcsize(fmt)))[0]
def u8():return number('<B')
def u32():return number('<I')
def string():return read(number('<H'))
def align():
 read((-pos)%4)
magic=read(4)
cfg={string():number('<i') for _ in range(u32())}
text={string():string() for _ in range(u32())} if magic[3]>=ord('3') else {}
tensors={}
import math
for _ in range(u32()):
 key=string()
 integer=magic[3]>=ord('2') and u8()==1
 dims=[u32() for _ in range(u8())]
 total=math.prod(dims)
 if not integer:
  align();data=read(total*4)
  samples=[data[i*4:i*4+4] for i in sorted(set([0,total//2,total-1]))] if total else []
 else:
  bits,group,st=u8(),u32(),u8()
  align();rows=dims[0];k=total//rows;row=((k+group-1)//group)*group
  data=read(rows*row if bits==8 else (rows*row+1)//2)
  align();scales=read(rows*row//group*(2 if st==1 else 4))
  samples=[]
  for i in sorted(set([0,total//2,total-1])):
   r,c=divmod(i,k);j=r*row+c
   code=struct.unpack('<b',data[j:j+1])[0] if bits==8 else ((data[j//2]>>(4*(j%2)))&15)-8
   si=r*(row//group)+c//group;stride=2 if st==1 else 4
   scale=struct.unpack('<e' if st==1 else '<f',scales[si*stride:(si+1)*stride])[0]
   samples.append(struct.pack('<f',code*scale))
 tensors[key]=(dims,samples)
pieces=[string() for _ in range(u32())]
h=14695981039346656037
def add(b):
 global h
 for x in b:h=((h^x)*1099511628211)&0xffffffffffffffff
def add_string(b):add(struct.pack('<Q',len(b)));add(b)
for k,value in sorted(cfg.items()):add_string(k);add(struct.pack('<i',value))
for k,value in sorted(text.items()):add_string(k);add_string(value)
for p in pieces:add_string(p)
for key,(dims,samples) in sorted(tensors.items()):
 add_string(key);add(struct.pack('<Q',len(dims)))
 for d in dims:add(struct.pack('<Q',d))
 for value in samples:add(value)
print(f'{h:016x} {len(tensors)} {len(pieces)} {len(cfg)} {len(text)}')
