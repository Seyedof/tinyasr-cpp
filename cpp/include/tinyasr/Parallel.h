// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <functional>
#include <memory>
namespace TinyASR {
using ParallelTask=std::function<void(std::size_t)>;
using HostParallelFor=std::function<void(std::size_t,const ParallelTask&)>;
class Executor{
public:
    explicit Executor(std::size_t threads,HostParallelFor host={});
    ~Executor();
    std::size_t Threads()const noexcept;
    void Run(std::size_t tasks,const ParallelTask& work);
private:
    struct Impl;std::unique_ptr<Impl> m_impl;
};
// Scoped per-call execution context, independent concurrent calls.
class ParallelScope{
public:
    explicit ParallelScope(std::shared_ptr<Executor> exec);
    ~ParallelScope();
    ParallelScope(const ParallelScope&)=delete;
    ParallelScope& operator=(const ParallelScope&)=delete;
private:
    std::shared_ptr<Executor> m_previous;
};
void ParallelFor(std::size_t tasks,std::size_t work,const ParallelTask& task);
}
