# SPDX-License-Identifier: Apache-2.0
import pathlib,shutil,subprocess,os,sys
root=pathlib.Path(__file__).resolve().parents[2]
w=root/'cpp/build/zap-rust-oracle'
w.mkdir(parents=True,exist_ok=True)
shutil.copytree(root/'src',w/'src',dirs_exist_ok=True)
shutil.copyfile(root/'Cargo.toml',w/'Cargo.toml')
with (w/'src/lib.rs').open('a',encoding='utf-8') as f:
 f.write(r'''
pub fn cpp_para(m: &[u8], texts: &[String], lang: &str) {
 let model=tinypar::TinyPar::from_bytes(m).unwrap();
 let refs:Vec<&str>=texts.iter().map(String::as_str).collect();
 let p=model.predict_probs(&refs,&vec![None;refs.len()],lang);
 for x in p {println!("{} {} {}",x[0],x[1],x[2]);}
 let ws=texts.iter().map(|t|vec![Word{text:t.clone(),start:0.0,end:1.0,join:false}]).collect();
 let out=model.format_all(ws,lang);
 for word in out {print!("{}",if word.text=="\n" {"1"} else if word.text=="\n\n" {"2"} else {"0"});}println!();
}
''')
(w/'examples').mkdir(exist_ok=True)
(w/'examples/para.rs').write_text('''use std::{fs,env};
fn main(){let a:Vec<String>=env::args().collect();let bytes=fs::read(&a[1]).unwrap();let src=fs::read_to_string(&a[2]).unwrap();let s:Vec<String>=src.lines().map(String::from).collect();tinyasr::cpp_para(&bytes,&s,&a[3]);}''')
native,model,text,lang=sys.argv[1:]
env=os.environ.copy();env['TINYASR_X86']='sse2';env['TINYASR_INT8']='scalar'
a=subprocess.check_output([native,model,text,lang],text=True).splitlines()
b=subprocess.check_output(['cargo','run','--release','--offline','--manifest-path',str(w/'Cargo.toml'),'--example','para','--',model,text,lang],env=env,text=True).splitlines()
assert len(a)==len(b) and a[-1]==b[-1],(a,b)
diff=max(abs(float(x)-float(y)) for i,j in zip(a[:-1],b[:-1]) for x,y in zip(i.split(),j.split()))
assert diff<.0002,diff
print('TinyPar maximum probability error',diff,'break sequence',a[-1])
