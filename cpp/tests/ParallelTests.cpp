// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Parallel.h"
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <future>
#include <iostream>
int main(){
 try{
  constexpr std::size_t m=48,n=128,k=128;TinyASR::QuantizedWeights q{4,32,k,std::vector<float>(n*k/32,.02F),std::vector<std::uint8_t>(n*k/2,0x5a)};
  TinyASR::Linear linear(TinyASR::TensorWeights{{n,k},std::move(q)});std::vector<float> x(m*k);for(std::size_t i=0;i<x.size();++i){x[i]=std::sin(static_cast<float>(i)*.01F);}
  auto serial=linear.Apply(x,m);auto exec=std::make_shared<TinyASR::Executor>(4);
  auto run=[&](){TinyASR::ParallelScope scope(exec);return linear.Apply(x,m);};
  if(run()!=serial){return 1;}auto future=std::async(std::launch::async,run);if(run()!=serial||future.get()!=serial){return 2;}
  std::atomic<unsigned> calls=0;auto host=std::make_shared<TinyASR::Executor>(3,[&](std::size_t count,const TinyASR::ParallelTask& task){++calls;for(std::size_t i=count;i>0;--i){task(i-1);}});
  {TinyASR::ParallelScope scope(host);if(linear.Apply(x,m)!=serial||!calls){return 3;}}
  return 0;
 }catch(const std::exception& e){std::cerr<<e.what();return 4;}
}
