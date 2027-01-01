// SPDX-License-Identifier: Apache-2.0
// Generates C++ Unicode tables using the Rust standard library's Unicode version.
// The generated data is derived from Unicode property and case mapping data (see UNICODE_LICENSE.txt).
use std::io::{self,Write};
fn ranges(out:&mut impl Write,name:&str,pred:impl Fn(char)->bool) {
    writeln!(out,"constexpr Range {}[]={{",name).unwrap();
    let mut start=None;let mut last=0;
    for i in 0..=0x10ffff {
        if char::from_u32(i).is_some_and(&pred) {
            if start.is_none(){start=Some(i);}last=i;
        }else if let Some(a)=start.take(){writeln!(out,"{{0x{:x},0x{:x}}},",a,last).unwrap();}
    }
    if let Some(a)=start{writeln!(out,"{{0x{:x},0x{:x}}},",a,last).unwrap();}
    writeln!(out,"}};").unwrap();
}
fn map(out:&mut impl Write,name:&str,upper:bool){
    writeln!(out,"constexpr Mapping {}[]={{",name).unwrap();
    for i in 0..=0x10ffff{
        if let Some(c)=char::from_u32(i){
            let v:Vec<char>=if upper{c.to_uppercase().collect()}else{c.to_lowercase().collect()};
            if v.len()!=1||v[0]!=c{
                assert!(v.len()<=3);
                let mut n=[0u32;3];for (i,c) in v.iter().enumerate(){n[i]=*c as u32;}
                writeln!(out,"{{0x{:x},{{0x{:x},0x{:x},0x{:x}}},{} }},",i,n[0],n[1],n[2],v.len()).unwrap();
            }
        }
    }
    writeln!(out,"}};").unwrap();
}
fn main(){
    let mut out=io::BufWriter::new(io::stdout());
    writeln!(out,"// Generated from Rust Unicode {:?}; see cpp/UNICODE_LICENSE.txt.",char::UNICODE_VERSION).unwrap();
    ranges(&mut out,"Alpha",|c|c.is_alphabetic());
    ranges(&mut out,"Alnum",|c|c.is_alphanumeric());
    ranges(&mut out,"Numeric",|c|c.is_numeric());
    ranges(&mut out,"Whitespace",|c|c.is_whitespace());
    ranges(&mut out,"IsUpper",|c|c.is_uppercase());
    ranges(&mut out,"IsLower",|c|c.is_lowercase());
    // Rust str::to_lowercase uses Unicode's context-sensitive final sigma; derive precisely
    // how its own implementation treats each character in the two test contexts.
    ranges(&mut out,"CaseIgnorable",|c| {
        let a=format!("AΣ{}A",c).to_lowercase();let b=format!("AΣ{}",c).to_lowercase();
        a.chars().nth(1)==Some('σ')&&b.chars().nth(1)==Some('ς')
    });
    ranges(&mut out,"Cased",|c|format!("AΣ{}",c).to_lowercase().chars().nth(1)==Some('σ'));
    map(&mut out,"Upper",true);map(&mut out,"Lower",false);
}
