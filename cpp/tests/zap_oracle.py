# SPDX-License-Identifier: Apache-2.0
# Build the exact upstream private encoder as a test oracle in an ignored copy, not in the production library.
import pathlib,shutil,subprocess,sys,os
root=pathlib.Path(__file__).resolve().parents[2]
workspace=root/'cpp'/'build'/'zap-rust-oracle'
workspace.mkdir(parents=True,exist_ok=True)
shutil.copytree(root/'src',workspace/'src',dirs_exist_ok=True)
shutil.copyfile(root/'Cargo.toml',workspace/'Cargo.toml')
lib=workspace/'src'/'lib.rs'
with lib.open('a',encoding='utf-8') as out:
 out.write(r'''
pub fn cpp_zap_oracle(model: &[u8], feat: &[f32], chunk: usize, left: usize) -> (Vec<f32>,usize) {
    let mut w=model::Tensors::parse(model).unwrap();
    let (dims,data)=w.take("lang_embed.weight").unwrap();
    let lang=data.f32(&dims);
    let enc=zapformer::ZapEncoder::load(&mut w).unwrap();
    enc.encode(feat,feat.len()/80,&lang[..enc.d0],chunk,left)
}
pub fn cpp_greedy_oracle(model: &[u8], pcm: &[f32], streaming:bool, language:&str) -> (Vec<(u32,u32,f32)>,String) {
    let m=model::Model::from_bytes(model).unwrap();
    let codes:Vec<&str>=m.langs.iter().map(|l|l.code.as_str()).collect();let lang=if language.is_empty(){0}else{one_lang(&codes,language).unwrap()};
    let tokens=if streaming { let mut stream=m.stream(lang); let mut out=Vec::new();for chunk in pcm.chunks(1600) {out.extend(stream.accept(chunk));}out.extend(stream.finish());out } else {m.full(pcm,lang,1,true,None)};
    let result=tokens.iter().map(|t|(t.id,t.frame,t.logp)).collect();
    let mut text=String::new();
    for t in &tokens {
        if t.id!=12 {
            if let Some(piece)=m.pieces.get(t.id as usize) {
                text.push_str(&piece.replace('\u{2581}'," "));
            }
        }
    }
    (result,text.trim_start().to_string())
}
''')
examples=workspace/'examples';examples.mkdir(exist_ok=True)
(examples/'zap.rs').write_text('''
use std::{fs,env,io::Write};
fn main() {
 let args:Vec<String>=env::args().collect();
 let model=fs::read(&args[1]).unwrap();
 let features:Vec<f32>=fs::read(&args[2]).unwrap().chunks_exact(4).map(|f|f32::from_le_bytes(f.try_into().unwrap())).collect();
 let t:usize=args[4].parse().unwrap();
 let feat=&features[..t*80];
 let (values,frames)=tinyasr::cpp_zap_oracle(&model,feat,args[5].parse().unwrap(),args[6].parse().unwrap());
 let mut file=fs::File::create(&args[3]).unwrap();
 for v in values {file.write_all(&v.to_le_bytes()).unwrap();}
 println!("upstream encoder output frames {}",frames);
}
''')
(examples/'greedy.rs').write_text('''
use std::{fs,env};
fn main() {
 let args:Vec<String>=env::args().collect();
 let model=fs::read(&args[1]).unwrap();
 let pcm:Vec<f32>=fs::read(&args[2]).unwrap().chunks_exact(4).map(|f|f32::from_le_bytes(f.try_into().unwrap())).collect();
 let (tokens,text)=tinyasr::cpp_greedy_oracle(&model,&pcm,args.iter().skip(3).any(|s|s=="stream"),args.iter().skip(3).find(|s|s.as_str()!="stream").map(String::as_str).unwrap_or(""));
 for (id,frame,lp) in tokens { println!("{} {} {}",id,frame,lp); }
 println!("{}",text);
}
''')
env=os.environ.copy();env['TINYASR_INT8']='scalar';env['TINYASR_X86']='sse2'
example='greedy' if len(sys.argv)>=4 and sys.argv[1]=='greedy' else 'zap'
arguments=sys.argv[2:] if example=='greedy' else sys.argv[1:]
subprocess.run(['cargo','run','--release','--offline','--manifest-path',str(workspace/'Cargo.toml'),'--example',example,'--',*arguments],env=env,check=True)
