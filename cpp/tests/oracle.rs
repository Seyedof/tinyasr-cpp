// SPDX-License-Identifier: Apache-2.0
// Reference generator. Copy to examples/cpp_oracle.rs and run with Cargo.
extern crate alloc;
#[path = "../src/fbank.rs"] mod fbank;
mod par {
    pub fn chunks_mut<T,F:Fn(usize,&mut [T])>(v:&mut [T],size:usize,_ops:usize,f:F) {
        for (i,chunk) in v.chunks_mut(size).enumerate() {f(i,chunk);}
    }
}
use std::{env,fs,io::Write};
fn output(path:&str,values:&[f32]) {
    let mut file=fs::File::create(path).unwrap();
    for v in values { file.write_all(&v.to_le_bytes()).unwrap(); }
}
fn main() {
    let args:Vec<String>=env::args().collect();
    assert_eq!(args.len(),5);
    let audio:Vec<f32>=fs::read(&args[1]).unwrap().chunks_exact(4)
        .map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();
    let f=fbank::Fbank::new();
    output(&args[2],&f.frames(&audio,0,fbank::Fbank::num_frames(audio.len())));
    let vad=tinyasr::Vad::from_onnx(&fs::read(&args[3]).unwrap()).unwrap();
    let mut st=tinyasr::VadState::new();
    let values:Vec<f32>=audio.chunks_exact(512).map(|c|vad.chunk(&mut st,c)).collect();
    output(&args[4],&values);
}
