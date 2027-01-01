// SPDX-License-Identifier: Apache-2.0
// Native translation of TZF1–TZF7 weight storage from src/model.rs (82df8aa).
#include "tinyasr/Tzf.h"
#include <bit>
#include <limits>
#include <stdexcept>
namespace TinyASR {
namespace {
constexpr auto Bad="model file: corrupted tensor header";
constexpr auto Truncated="model file: truncated";
constexpr auto Missing="model file: a tensor is missing (corrupted or wrong version?)";
constexpr auto Shape="model file: a tensor has an unexpected shape (corrupted or wrong version?)";
constexpr auto InvalidSetting="model file: a setting is missing or out of range (corrupted or wrong version?)";
[[noreturn]] void Fail(const char* what) {throw std::runtime_error(what);}
std::size_t Multiply(std::size_t a,std::size_t b) {
    if(b&&a>std::numeric_limits<std::size_t>::max()/b) { Fail(Bad); }
    return a*b;
}
std::size_t Product(std::span<const std::size_t> dims) {
    std::size_t n=1;
    for(auto d:dims) { n=Multiply(n,d); }
    return n;
}
std::size_t DivCeil(std::size_t n,std::size_t d) { return n/d+(n%d!=0); }
std::uint32_t Le(std::span<const std::uint8_t> bytes) {
    std::uint32_t result=0;
    for(std::size_t i=0;i<bytes.size();++i) {result|=std::uint32_t(bytes[i])<<(i*8);}
    return result;
}
float F16(std::uint16_t h) {
    const std::uint32_t sign=(h>>15),e=(h>>10)&31,m=h&1023;
    std::uint32_t bits;
    if(e==0) {
        if(m==0) {bits=sign<<31;}
        else {
            std::uint32_t exponent=113,mantissa=m;
            while(!(mantissa&1024)) {mantissa<<=1;--exponent;}
            bits=(sign<<31)|(exponent<<23)|((mantissa&1023)<<13);
        }
    } else if(e==31) {bits=(sign<<31)|(255u<<23)|(m<<13);}
    else {bits=(sign<<31)|((e+112)<<23)|(m<<13);}
    return std::bit_cast<float>(bits);
}
std::vector<float> ReadFloat(std::span<const std::uint8_t> raw,bool half) {
    const std::size_t stride=half?2:4;
    std::vector<float> values;values.reserve(raw.size()/stride);
    for(std::size_t i=0;i+stride<=raw.size();i+=stride) {
        auto bits=Le(raw.subspan(i,stride));
        values.push_back(half?F16(static_cast<std::uint16_t>(bits)):std::bit_cast<float>(bits));
    }
    return values;
}
void CheckUtf8(std::span<const std::uint8_t> bytes) {
    for(std::size_t i=0;i<bytes.size();) {
        unsigned c=bytes[i++],count=0;std::uint32_t code=0,min=0;
        if(c<128){continue;}
        if(c>=0xc2&&c<=0xdf){count=1;code=c&31;min=0x80;}
        else if(c>=0xe0&&c<=0xef){count=2;code=c&15;min=0x800;}
        else if(c>=0xf0&&c<=0xf4){count=3;code=c&7;min=0x10000;}
        else{Fail("model file: bad utf-8");}
        if(i+count>bytes.size()){Fail("model file: bad utf-8");}
        while(count--){c=bytes[i++];if((c&0xc0)!=0x80){Fail("model file: bad utf-8");}code=(code<<6)|(c&63);}
        if(code<min||code>0x10ffff||(code>=0xd800&&code<=0xdfff)){Fail("model file: bad utf-8");}
    }
}
}
std::int8_t QuantizedWeights::Code(std::size_t r,std::size_t c) const {
    if(c>=row||!row||r>std::numeric_limits<std::size_t>::max()/row){Fail(Bad);}
    const auto i=r*row+c;
    if(bits==8){return std::bit_cast<std::int8_t>(codes.at(i));}
    if(bits!=4){Fail(Bad);}
    const auto b=codes.at(i/2);
    return static_cast<std::int8_t>(i%2?b>>4:b&15)-8;
}
float QuantizedWeights::Scale(std::size_t r,std::size_t c) const {
    if(!group||!row||group>row||c>=row||r>std::numeric_limits<std::size_t>::max()/(row/group)){Fail(Bad);}
    return scales.at(r*(row/group)+c/group);
}
float QuantizedWeights::Value(std::size_t r,std::size_t c) const{return static_cast<float>(Code(r,c))*Scale(r,c);}
bool QuantizedWeights::PerRow(std::size_t k) const noexcept{return bits==8&&row==k&&group==k;}
std::vector<float> TensorWeights::Floats() const {
    if(auto dataPtr=std::get_if<std::vector<float>>(&data)){return *dataPtr;}
    const auto& q=std::get<QuantizedWeights>(data);
    if(dimensions.empty()){Fail(Bad);}
    const auto n=dimensions[0],k=Product(std::span<const std::size_t>(dimensions).subspan(1));
    std::vector<float> out;out.reserve(Multiply(n,k));
    for(std::size_t r=0;r<n;++r){for(std::size_t c=0;c<k;++c){out.push_back(q.Value(r,c));}}
    return out;
}
Tzf Tzf::Parse(std::span<const std::uint8_t> bytes) {
    Tzf model;model.m_size=bytes.size();model.m_source=std::vector<std::uint8_t>(bytes.begin(),bytes.end());model.ParseHeaders();return model;
}
Tzf Tzf::ParseFile(const std::filesystem::path& path) {
    Tzf model;
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if(!file){Fail("model file: cannot open");}
    const auto len=file.tellg();
    if(len<0||static_cast<std::uint64_t>(len)>std::numeric_limits<std::size_t>::max()){Fail("model file: cannot stat");}
    model.m_size=static_cast<std::size_t>(len);
    model.m_source=std::move(file);
    model.ParseHeaders();return model;
}
std::vector<std::uint8_t> Tzf::Read(std::size_t offset,std::size_t size) {
    if(offset>m_size||size>m_size-offset){Fail(Truncated);}
    if(auto data=std::get_if<std::vector<std::uint8_t>>(&m_source)) {
        return std::vector<std::uint8_t>(data->begin()+offset,data->begin()+offset+size);
    }
    auto& file=std::get<std::ifstream>(m_source);
    if(size>static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())){Fail(Truncated);}
    std::vector<std::uint8_t> bytes(size);
    file.seekg(static_cast<std::streamoff>(offset));
    if(!file||!file.read(reinterpret_cast<char*>(bytes.data()),static_cast<std::streamsize>(size))){Fail(Truncated);}
    return bytes;
}
std::size_t Tzf::Skip(std::size_t size) {
    if(size>m_size-m_pos){Fail(Truncated);}
    auto start=m_pos;m_pos+=size;return start;
}
std::vector<std::uint8_t> Tzf::Sequential(std::size_t size){return Read(Skip(size),size);}
void Tzf::Align(){Skip((4-m_pos%4)%4);}
std::uint8_t Tzf::U8(){return Sequential(1)[0];}
std::uint16_t Tzf::U16(){return static_cast<std::uint16_t>(Le(Sequential(2)));}
std::uint32_t Tzf::U32(){return Le(Sequential(4));}
std::string Tzf::String(){
    auto b=Sequential(U16());CheckUtf8(b);return std::string(b.begin(),b.end());
}
void Tzf::ParseHeaders() {
    const auto magic=Sequential(4);
    if(magic[0]!='T'||magic[1]!='Z'||magic[2]!='F'||magic[3]<'1'||magic[3]>'7'){Fail("not a tinyasr model file (TZF1/TZF2/TZF3/TZF4/TZF5/TZF6/TZF7)");}
    const bool version2=magic[3]>='2',version3=magic[3]>='3';
    for(std::uint32_t count=U32();count;--count){auto key=String();m_config[std::move(key)]=std::bit_cast<std::int32_t>(U32());}
    if(version3){for(std::uint32_t count=U32();count;--count){auto key=String();m_text[std::move(key)]=String();}}
    for(std::uint32_t count=U32();count;--count) {
        auto key=String();
        const bool integer=version2&&U8()==1;
        Metadata meta;
        for(unsigned dims=U8();dims;--dims){meta.dims.push_back(U32());}
        const auto n=Product(meta.dims);
        if(!integer) {
            Align();meta.rawLength=Multiply(n,4);meta.rawOffset=Skip(meta.rawLength);
        } else {
            meta.bits=U8();meta.group=U32();meta.scaleType=U8();
            if(meta.dims.empty()||!n||!meta.group){Fail(Bad);}
            Align();const auto rows=meta.dims[0];meta.row=Multiply(DivCeil(n/rows,meta.group),meta.group);
            const auto total=Multiply(rows,meta.row);
            if(meta.bits==8){meta.rawLength=total;}
            else if(meta.bits==4){meta.rawLength=DivCeil(total,2);}
            else{Fail("model file: unsupported integer width");}
            meta.rawOffset=Skip(meta.rawLength);Align();
            meta.scaleLength=Multiply(total/meta.group,meta.scaleType==1?2:4);meta.scaleOffset=Skip(meta.scaleLength);
        }
        m_tensors.insert_or_assign(std::move(key),std::move(meta));
    }
    for(std::uint32_t count=U32();count;--count){m_pieces.push_back(String());}
}
const std::map<std::string,std::int32_t>& Tzf::Config() const noexcept{return m_config;}
const std::map<std::string,std::string>& Tzf::Text() const noexcept{return m_text;}
const std::vector<std::string>& Tzf::Pieces() const noexcept{return m_pieces;}
std::vector<std::string> Tzf::TensorNames() const {
    std::vector<std::string> names;names.reserve(m_tensors.size());
    for(const auto& entry:m_tensors){names.push_back(entry.first);}return names;
}
std::size_t Tzf::Setting(const std::string& key,std::size_t low,std::size_t high) const {
    const auto i=m_config.find(key);
    if(i==m_config.end()||i->second<0){Fail(InvalidSetting);}
    const auto value=static_cast<std::size_t>(i->second);
    if(value<low||value>high){Fail(InvalidSetting);}return value;
}
bool Tzf::Has(const std::string& key) const{return m_tensors.contains(key);}
TensorWeights Tzf::Take(const std::string& key) {
    auto i=m_tensors.find(key);if(i==m_tensors.end()){Fail(Missing);}
    auto meta=std::move(i->second);m_tensors.erase(i);
    auto raw=Read(meta.rawOffset,meta.rawLength);
    TensorWeights result;result.dimensions=std::move(meta.dims);
    if(!meta.bits){result.data=ReadFloat(raw,false);}
    else {
        auto scales=ReadFloat(Read(meta.scaleOffset,meta.scaleLength),meta.scaleType==1);
        result.data=QuantizedWeights{meta.bits,meta.group,meta.row,std::move(scales),std::move(raw)};
    }
    return result;
}
std::vector<float> Tzf::Vector(const std::string& key,std::size_t size) {
    auto values=Take(key).Floats();if(values.size()!=size){Fail(Shape);}return values;
}
float Tzf::Scalar(const std::string& key){return Vector(key,1)[0];}
}
