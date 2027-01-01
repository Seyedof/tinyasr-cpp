// SPDX-License-Identifier: Apache-2.0
// Independent upstream oracle, copy to examples/cpp_kernel_oracle.rs.
extern crate alloc;
#[path="../src/kernels.rs"] mod kernels;
#[path="../src/par.rs"] mod par;
#[path="../src/pool.rs"] mod pool;
use std::io::Write;
fn main() {
    let mut f=std::fs::File::create(std::env::args().nth(1).unwrap()).unwrap();
    let (n,k,m,g)=(13,48,5,16);
    let a:Vec<f32>=(0..m*k).map(|i| if i<16 {0.0} else {((i*17%113) as f32-56.0)/23.0}).collect();
    let bias:Vec<f32>=(0..n).map(|j|j as f32/31.0).collect();
    for bits in [4,8] {
        let q=kernels::Quant::new(n,k,g,bits==4,
            |j,p| if bits==4{((j*7+p*3)%16) as i8-8}else{((j*19+p*11)%255) as i16 as i8},
            |j,c| ((j*3+c*2)%11+1) as f32/43.0);
        let l=kernels::Linear{w:kernels::Weight::Int(q),b:Some(bias.clone())};
        for v in l.apply(&a,m){f.write_all(&v.to_le_bytes()).unwrap();}
    }
}
