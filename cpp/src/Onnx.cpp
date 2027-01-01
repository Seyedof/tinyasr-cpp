// SPDX-License-Identifier: Apache-2.0
// Native translation of upstream src/onnx.rs, dkaraush/tinyasr 82df8aa.
#include "tinyasr/Onnx.h"
#include <bit>
#include <limits>
#include <optional>
#include <stdexcept>
namespace TinyASR::Onnx {
namespace {
using Bytes = std::span<const std::uint8_t>;
[[noreturn]] void Fail(const char* message) { throw std::runtime_error(message); }
std::uint64_t Varint(Bytes bytes, std::size_t& pos) {
    std::uint64_t value = 0;
    for (unsigned shift=0; shift<64; shift+=7) {
        if (pos == bytes.size()) { Fail("ONNX model: truncated"); }
        const auto c = bytes[pos++];
        if (shift == 63 && (c & 0x7f) > 1) { Fail("ONNX model: bad varint"); }
        value |= std::uint64_t(c & 0x7f) << shift;
        if (!(c & 0x80)) { return value; }
    }
    Fail("ONNX model: bad varint");
}
std::uint64_t Little(Bytes bytes) {
    std::uint64_t result = 0;
    for (std::size_t i=0; i<bytes.size(); ++i) { result |= std::uint64_t(bytes[i]) << (i*8); }
    return result;
}
struct Field {
    std::uint64_t number{}, integer{};
    unsigned type{};
    Bytes bytes;
    Bytes AsBytes() const {
        if (type != 2) { Fail("ONNX model: unexpected field type"); }
        return bytes;
    }
    std::string AsString() const {
        auto b = AsBytes();
        std::string out(reinterpret_cast<const char*>(b.data()), b.size());
        // Protobuf string fields are UTF-8. Reject invalid byte sequences.
        for (std::size_t i=0; i<b.size();) {
            unsigned c=b[i++], count=0; std::uint32_t code=0, min=0;
            if (c<128) { continue; }
            if (c>=0xc2 && c<=0xdf) { count=1; code=c&31; min=0x80; }
            else if (c>=0xe0 && c<=0xef) { count=2; code=c&15; min=0x800; }
            else if (c>=0xf0 && c<=0xf4) { count=3; code=c&7; min=0x10000; }
            else { Fail("ONNX model: bad name"); }
            if (i+count>b.size()) { Fail("ONNX model: bad name"); }
            while (count--) {
                c=b[i++]; if ((c&0xc0)!=0x80) { Fail("ONNX model: bad name"); }
                code=(code<<6)|(c&63);
            }
            if (code<min || code>0x10ffff || (code>=0xd800 && code<=0xdfff)) { Fail("ONNX model: bad name"); }
        }
        return out;
    }
    std::int64_t Int() const {
        if (type != 0) { Fail("ONNX model: unexpected field type"); }
        return std::bit_cast<std::int64_t>(integer);
    }
    void Ints(std::vector<std::int64_t>& out) const {
        if (type == 0) { out.push_back(Int()); }
        else if (type == 2) {
            std::size_t p=0;
            while (p<bytes.size()) { out.push_back(std::bit_cast<std::int64_t>(Varint(bytes,p))); }
        } else { Fail("ONNX model: unexpected field type"); }
    }
    void Floats(std::vector<float>& out) const {
        if (type == 5) { out.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(integer))); }
        else if (type == 2) {
            for (std::size_t i=0;i+4<=bytes.size();i+=4) {
                out.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(Little(bytes.subspan(i,4)))));
            }
        } else { Fail("ONNX model: unexpected field type"); }
    }
};
class Fields {
public:
    explicit Fields(Bytes bytes):m_bytes(bytes) {}
    std::optional<Field> Next() {
        if (m_pos==m_bytes.size()) { return std::nullopt; }
        const auto key=Varint(m_bytes,m_pos);
        Field field; field.number=key>>3; field.type=static_cast<unsigned>(key&7);
        if (field.type==0) { field.integer=Varint(m_bytes,m_pos); }
        else if (field.type==1) { Take(8); }
        else if (field.type==2) { field.bytes=Take(Varint(m_bytes,m_pos)); }
        else if (field.type==5) { field.integer=Little(Take(4)); }
        else { Fail("ONNX model: unsupported field type"); }
        return field;
    }
private:
    Bytes Take(std::uint64_t n) {
        if (n>m_bytes.size()-m_pos) { Fail("ONNX model: truncated"); }
        auto b=m_bytes.subspan(m_pos,static_cast<std::size_t>(n)); m_pos+=b.size(); return b;
    }
    Bytes m_bytes;
    std::size_t m_pos=0;
};
template<class T> std::vector<T> Convert(const std::vector<std::int64_t>& values) {
    std::vector<T> result; result.reserve(values.size());
    for (auto x:values) { result.push_back(static_cast<T>(x)); }
    return result;
}
template<class T> std::vector<T> Raw(Bytes raw) {
    std::vector<T> result; result.reserve(raw.size()/sizeof(T));
    for(std::size_t i=0;i+sizeof(T)<=raw.size();i+=sizeof(T)) {
        const auto n=Little(raw.subspan(i,sizeof(T)));
        if constexpr (sizeof(T)==4) { result.push_back(std::bit_cast<T>(static_cast<std::uint32_t>(n))); }
        else if constexpr (sizeof(T)==8) { result.push_back(std::bit_cast<T>(n)); }
        else { result.push_back(std::bit_cast<T>(static_cast<std::uint8_t>(n))); }
    }
    return result;
}
std::pair<std::string,Tensor> ReadTensor(Bytes bytes) {
    std::vector<std::int64_t> dims, i32s, i64s;
    std::vector<float> floats;
    std::int64_t type=0; std::string name; Bytes raw;
    Fields fields(bytes);
    while (auto field=fields.Next()) {
        switch(field->number) {
            case 1:field->Ints(dims);break;
            case 2:type=field->Int();break;
            case 4:field->Floats(floats);break;
            case 5:field->Ints(i32s);break;
            case 7:field->Ints(i64s);break;
            case 8:name=field->AsString();break;
            case 9:raw=field->AsBytes();break;
            default:break;
        }
    }
    std::size_t n=1;
    for(auto d:dims) {
        if (d<0 || static_cast<std::uint64_t>(d)>std::numeric_limits<std::size_t>::max()) { Fail("ONNX model: negative tensor size"); }
        if (d && n>std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(d)) { Fail("ONNX model: tensor too large"); }
        n*=static_cast<std::size_t>(d);
    }
    Tensor t;
    switch(type) {
        case 1:t.data=raw.empty()?std::move(floats):Raw<float>(raw);break;
        case 2:t.data=raw.empty()?Convert<std::uint8_t>(i32s):Raw<std::uint8_t>(raw);break;
        case 3:t.data=raw.empty()?Convert<std::int8_t>(i32s):Raw<std::int8_t>(raw);break;
        case 6:t.data=raw.empty()?Convert<std::int32_t>(i32s):Raw<std::int32_t>(raw);break;
        case 7:t.data=raw.empty()?std::move(i64s):Raw<std::int64_t>(raw);break;
        default:t.data=std::vector<std::uint8_t>();break;
    }
    if (std::visit([](const auto& v){return v.size();},t.data)!=n && type!=9 && type!=8 && type!=0) {
        Fail("ONNX model: tensor size does not match its shape");
    }
    return {std::move(name),std::move(t)};
}
}
std::vector<float> Tensor::Floats() const {
    return std::visit([](const auto& v){std::vector<float> result; result.reserve(v.size()); for (auto x:v) { result.push_back(static_cast<float>(x)); } return result;},data);
}
Graph Graph::Parse(Bytes bytes) {
    Graph graph; bool found=false;
    Fields fields(bytes);
    while (auto field=fields.Next()) {
        if (field->number==7) { graph.ReadGraph(field->AsBytes(),0);found=true; }
    }
    if (!found) { Fail("not an ONNX model"); }
    return graph;
}
const Tensor& Graph::Get(const std::string& name) const {
    auto i=m_tensors.find(name); if (i==m_tensors.end()) { Fail("ONNX model: a weight is missing"); }
    return i->second;
}
bool Graph::Contains(const std::string& name) const { return m_tensors.contains(name); }
std::size_t Graph::Size() const noexcept { return m_tensors.size(); }
void Graph::ReadGraph(Bytes bytes,std::size_t depth) {
    if(depth>8) { Fail("ONNX model: subgraphs nested too deep"); }
    Fields fields(bytes);
    while(auto f=fields.Next()) {
        if(f->number==1) { ReadNode(f->AsBytes(),depth); }
        else if(f->number==5) { auto [name,t]=ReadTensor(f->AsBytes());m_tensors.insert_or_assign(std::move(name),std::move(t)); }
    }
}
void Graph::ReadNode(Bytes bytes,std::size_t depth) {
    std::string op; std::optional<std::string> output;std::optional<Tensor> value;
    Fields fields(bytes);
    while(auto f=fields.Next()) {
        if(f->number==2 && !output) { output=f->AsString(); }
        else if(f->number==4) { op=f->AsString(); }
        else if(f->number==5) {
            Fields attrs(f->AsBytes());
            while(auto a=attrs.Next()) {
                if(a->number==5) { value=ReadTensor(a->AsBytes()).second; }
                else if(a->number==6) { ReadGraph(a->AsBytes(),depth+1); }
            }
        }
    }
    if(op=="Constant" && value && output) { m_tensors.insert_or_assign(std::move(*output),std::move(*value)); }
}
}
