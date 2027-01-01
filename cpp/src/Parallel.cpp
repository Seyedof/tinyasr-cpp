// SPDX-License-Identifier: Apache-2.0
// Bounded native worker pool. Result ordering is deterministic per independent task.
#include "tinyasr/Parallel.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>
namespace TinyASR{
namespace{thread_local std::shared_ptr<Executor> current;void Serial(std::size_t n,const ParallelTask& f){for(std::size_t i=0;i<n;++i){f(i);}}}
struct Executor::Impl{
    std::size_t threads;
    HostParallelFor host;
    std::mutex gate,state,errorLock;
    std::condition_variable wake,done;
    std::vector<std::thread> workers;
    const ParallelTask* task=nullptr;
    std::size_t generation=0,remaining=0,count=0;
    std::atomic<std::size_t> index=0;
    bool stop=false;
    std::exception_ptr error;
    Impl(std::size_t n,HostParallelFor f):threads(std::clamp<std::size_t>(n,1,64)),host(std::move(f)){}
    ~Impl(){ {std::lock_guard l(state);stop=true;++generation;}wake.notify_all();for(auto& t:workers){if(t.joinable()){t.join();}}}
    void Work(){while(true){auto i=index.fetch_add(1,std::memory_order_relaxed);if(i>=count){break;}try{(*task)(i);}catch(...){std::lock_guard l(errorLock);if(!error){error=std::current_exception();}}}}
    void Worker(){std::size_t seen=0;while(true){std::unique_lock l(state);wake.wait(l,[&]{return stop||generation!=seen;});if(stop){return;}seen=generation;l.unlock();Work();l.lock();if(--remaining==0){done.notify_one();}}}
    void Run(std::size_t n,const ParallelTask& f){
        if(n<=1||threads<=1){Serial(n,f);return;}
        // Unlike waiting for the first caller's parallel step, another call may run on its own thread.
        std::unique_lock only(gate,std::try_to_lock);if(!only.owns_lock()){Serial(n,f);return;}
        if(host){std::exception_ptr failure;std::mutex errors;host(n,[&](std::size_t i){try{f(i);}catch(...){std::lock_guard l(errors);if(!failure){failure=std::current_exception();}}});if(failure){std::rethrow_exception(failure);}return;}
        if(workers.empty()){for(std::size_t i=1;i<threads;++i){workers.emplace_back([this]{Worker();});}}
        {std::lock_guard l(state);task=&f;count=n;index.store(0,std::memory_order_relaxed);remaining=workers.size();error={};++generation;}
        wake.notify_all();Work();std::unique_lock l(state);done.wait(l,[&]{return remaining==0;});task=nullptr;
        if(error){std::rethrow_exception(error);}
    }
};
Executor::Executor(std::size_t threads,HostParallelFor host):m_impl(std::make_unique<Impl>(threads,std::move(host))){}
Executor::~Executor()=default;
std::size_t Executor::Threads()const noexcept{return m_impl->threads;}
void Executor::Run(std::size_t n,const ParallelTask& f){m_impl->Run(n,f);}
ParallelScope::ParallelScope(std::shared_ptr<Executor> exec):m_previous(std::move(current)){current=std::move(exec);}
ParallelScope::~ParallelScope(){current=std::move(m_previous);}
void ParallelFor(std::size_t n,std::size_t work,const ParallelTask& f){if(current&&work>=(1U<<19)){current->Run(n,f);}else{Serial(n,f);}}
}
