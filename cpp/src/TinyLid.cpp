// SPDX-License-Identifier: Apache-2.0
// Native TinyLID v1 port of src/lid/mod.rs.
#include "tinyasr/TinyLid.h"
#include "tinyasr/Parallel.h"
#include "tinyasr/Kernels.h"
#include "tinyasr/Vad.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <cctype>
#include <stdexcept>
namespace TinyASR {
namespace {
using F=std::vector<float>;
constexpr std::size_t FFT=400,BINS=201,HOP=160,MAX=480000;
float Half(std::uint16_t h){
    const auto s=(static_cast<std::uint32_t>(h)>>15)<<31;auto e=(h>>10)&31;std::uint32_t m=h&1023;
    if(e==0){if(!m){return std::bit_cast<float>(s);}e=113;while(!(m&1024)){m<<=1;--e;}}
    else if(e==31){e=255;}else{e+=112;}
    return std::bit_cast<float>(s|(static_cast<std::uint32_t>(e)<<23)|((m&1023)<<13));
}
struct Reader{
    std::span<const std::uint8_t> data;std::size_t at=0;
    std::span<const std::uint8_t> Take(std::size_t n){if(n>data.size()-at){throw std::runtime_error("Truncated TLID");}auto x=data.subspan(at,n);at+=n;return x;}
    unsigned U8(){return Take(1)[0];}
    std::uint32_t U32(){auto b=Take(4);return b[0]|(std::uint32_t(b[1])<<8)|(std::uint32_t(b[2])<<16)|(std::uint32_t(b[3])<<24);}
    F F32(std::size_t n){if(n>(data.size()-at)/4){throw std::runtime_error("Truncated TLID");}F x(n);for(auto& v:x){v=std::bit_cast<float>(U32());}return x;}
    TensorWeights Weight(std::size_t r,std::size_t c){
        auto kind=U8();if(U32()!=r||U32()!=c||!r||!c||r>SIZE_MAX/c){throw std::runtime_error("Bad TLID shape");}
        const auto n=r*c;TensorWeights w{{r,c},F{}};
        if(kind==0){w.data=F32(n);}else if(kind==1){
            const auto g=U32();if(!g||n%g||n%2){throw std::runtime_error("Bad TLID group");}
            QuantizedWeights q{4,g,c,{}, {}};q.scales.reserve(n/g);
            for(std::size_t i=0;i<n/g;++i){auto b=Take(2);q.scales.push_back(Half(static_cast<std::uint16_t>(b[0]|(b[1]<<8))));}
            auto pk=Take(n/2);q.codes.assign(pk.begin(),pk.end());if(c%g!=0){ F vals(n);for(std::size_t i=0;i<n;++i){vals[i]=(static_cast<float>((q.codes[i/2]>>(4*(i%2)))&15)-8)*q.scales[i/g];}w.data=std::move(vals);}else{w.data=std::move(q);}
        }else{throw std::runtime_error("Bad TLID tensor kind");}return w;
    }
    F Vec(std::size_t n){return Weight(n,1).Floats();}
    Linear Lin(std::size_t r,std::size_t c,bool bias=true){
        auto w=Weight(r,c);if(auto* q=std::get_if<QuantizedWeights>(&w.data);q&&(c%q->group||q->group%16)){w.data=w.Floats();}
        return Linear(std::move(w),bias?Vec(r):F{});
    }
    Linear Qkv(std::size_t d,float scale){
        auto q=Weight(d,d);auto qb=Vec(d);auto k=Weight(d,d);auto v=Weight(d,d);auto vb=Vec(d);
        F bias(3*d);for(std::size_t i=0;i<d;++i){bias[i]=qb[i]*scale;bias[2*d+i]=vb[i];}
        TensorWeights out{{3*d,d},F{}};
        auto* a=std::get_if<QuantizedWeights>(&q.data);auto* b=std::get_if<QuantizedWeights>(&k.data);auto* c=std::get_if<QuantizedWeights>(&v.data);
        if(a&&b&&c&&a->group==b->group&&a->group==c->group&&d%a->group==0&&a->group%16==0){
            auto w=*a;for(auto& x:w.scales){x*=scale;}for(auto x:{b,c}){w.scales.insert(w.scales.end(),x->scales.begin(),x->scales.end());w.codes.insert(w.codes.end(),x->codes.begin(),x->codes.end());}out.data=std::move(w);
        }else{auto x=q.Floats();for(auto& f:x){f*=scale;}for(auto* p:{&k,&v}){auto z=p->Floats();x.insert(x.end(),z.begin(),z.end());}out.data=std::move(x);}
        return Linear(std::move(out),std::move(bias));
    }
};
float Exp(float x){const float t=std::clamp(x*std::numbers::log2e_v<float>,-126.0F,126.0F),i=std::floor(t),f=t-i;return std::bit_cast<float>(static_cast<std::uint32_t>(i+127)<<23)*(1+f*(0.6931472F+f*(0.2402265F+f*(0.05550411F+f*(0.009618129F+f*0.001333355F)))));}
float Ln(float x){const auto b=std::bit_cast<std::uint32_t>(x);const auto e=std::bit_cast<std::int32_t>(b-0x3f3504f3U)>>23;const float m=std::bit_cast<float>(b-(static_cast<std::uint32_t>(e)<<23));const float z=(m-1)/(m+1),zz=z*z,p=2+zz*(0.6666667F+zz*(0.4F+zz*(0.2857143F+zz*(0.2222222F+zz*0.1818182F))));return static_cast<float>(e)*std::numbers::ln2_v<float>+z*p;}
float Dot(std::span<const float> a,std::span<const float> b){float v[8]{};std::size_t j=0;for(;j+8<=a.size();j+=8){for(std::size_t i=0;i<8;++i){v[i]+=a[j+i]*b[j+i];}}float tail=0;for(;j<a.size();++j){tail+=a[j]*b[j];}return std::accumulate(std::begin(v),std::end(v),0.0F)+tail;}
void Soft(std::span<float> x){const auto m=*std::max_element(x.begin(),x.end());float sums[8]{};for(std::size_t i=0;i<x.size();++i){x[i]=Exp(x[i]-m);sums[i%8]+=x[i];}const float inv=1/std::accumulate(std::begin(sums),std::end(sums),0.F);for(auto& v:x){v*=inv;}}
void Gelu(F& x){for(auto& v:x){const float z=v*0.7071067811865475F,t=1/(1+0.3275911F*std::abs(z));const float poly=t*(0.2548296F+t*(-0.28449674F+t*(1.4214137F+t*(-1.453152F+t*1.0614054F))));const float e=1-poly*Exp(-z*z);v=0.5F*v*(1+(z<0?-e:e));}}
struct Norm{F w,b;void Apply(F& x)const{const auto d=w.size();for(std::size_t at=0;at<x.size();at+=d){auto r=std::span<float>(x).subspan(at,d);const float mean=std::accumulate(r.begin(),r.end(),0.0F)*(1/static_cast<float>(d));float var=0;for(auto v:r){var+=(v-mean)*(v-mean);}const float inv=1/std::sqrt(var*(1/static_cast<float>(d))+1e-5F);for(std::size_t i=0;i<d;++i){r[i]=(r[i]-mean)*inv*w[i]+b[i];}}}};
struct Layer{Norm ln1;Linear qkv,o;Norm ln2;Linear fc1,fc2;};
F Col(std::span<const float> x,std::size_t frames,std::size_t ch,std::size_t rows,std::size_t stride){
    F out(rows*ch*3);for(std::size_t t=0;t<rows;++t){for(std::size_t j=0;j<3;++j){const auto at=static_cast<std::int64_t>(t*stride+j)-1;if(at>=0&&static_cast<std::size_t>(at)<frames){for(std::size_t i=0;i<ch;++i){out[t*ch*3+i*3+j]=x[static_cast<std::size_t>(at)*ch+i];}}}}return out;
}
std::string Lower(std::string s){for(auto& c:s){c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));}return s;}
std::string Base(const std::string& s){return s.substr(0,s.find_first_of("-_"));}
bool Allows(const std::string& a,const std::string& l){const auto x=Lower(a),y=Lower(l);return x==y||Base(x)==y||(Base(x)==x&&x==Base(y));}
std::string Rename(std::string s){return s=="ckb"?"ku-Sorani":s=="kmr"?"ku-Kurmanji":s;}
}
struct TinyLid::Impl{
    std::size_t mels,d,heads;std::vector<std::string> langs;std::vector<std::vector<std::size_t>> sisters;
    Linear mel,conv1,conv2;std::vector<Layer> layers;Norm ln;F pool,bias;Norm norm;Linear head;F pos;
    std::array<float,FFT> hann;std::array<std::pair<float,float>,FFT> tw400;std::array<std::pair<float,float>,8> tw16;std::array<std::pair<float,float>,25> tw25;std::optional<Vad> vad;std::shared_ptr<Executor> executor;
    Impl(std::size_t nm,std::size_t dim,std::size_t h,std::vector<std::string> l,std::vector<std::vector<std::size_t>> s,Linear mf,Linear c1,Linear c2,std::vector<Layer> layers_,Norm ln_,F p,F b,Norm no,Linear he):
        mels(nm),d(dim),heads(h),langs(std::move(l)),sisters(std::move(s)),mel(std::move(mf)),conv1(std::move(c1)),conv2(std::move(c2)),layers(std::move(layers_)),ln(std::move(ln_)),pool(std::move(p)),bias(std::move(b)),norm(std::move(no)),head(std::move(he)),pos(1500*d){
        const auto half=d/2;const double inc=std::log(10000.0)/static_cast<double>(half-1);
        for(std::size_t t=0;t<1500;++t){for(std::size_t i=0;i<half;++i){const auto a=static_cast<double>(t)*std::exp(-inc*static_cast<double>(i));pos[t*d+i]=static_cast<float>(std::sin(a));pos[t*d+half+i]=static_cast<float>(std::cos(a));}}
        for(std::size_t n=0;n<FFT;++n){const auto a=2*std::numbers::pi*static_cast<double>(n)/FFT;hann[n]=static_cast<float>(.5-.5*std::cos(a));tw400[n]={static_cast<float>(std::cos(-a)),static_cast<float>(std::sin(-a))};}
        for(std::size_t n=0;n<8;++n){const auto a=-2*std::numbers::pi*static_cast<double>(n)/16;tw16[n]={static_cast<float>(std::cos(a)),static_cast<float>(std::sin(a))};}
        for(std::size_t n=0;n<25;++n){const auto a=-2*std::numbers::pi*static_cast<double>(n)/25;tw25[n]={static_cast<float>(std::cos(a)),static_cast<float>(std::sin(a))};}
    }
    static void Fft5(std::array<float,5>& r,std::array<float,5>& i){
        constexpr float C1=.309017F,S1=.9510565F,C2=-.809017F,S2=.58778524F;
        const auto t1r=r[1]+r[4],t1i=i[1]+i[4],t2r=r[2]+r[3],t2i=i[2]+i[3],t3r=r[1]-r[4],t3i=i[1]-i[4],t4r=r[2]-r[3],t4i=i[2]-i[3],r0=r[0],i0=i[0];
        r[0]=r0+t1r+t2r;i[0]=i0+t1i+t2i;
        const auto m1r=r0+C1*t1r+C2*t2r,m1i=i0+C1*t1i+C2*t2i,m2r=r0+C2*t1r+C1*t2r,m2i=i0+C2*t1i+C1*t2i;
        const auto s1r=S1*t3i+S2*t4i,s1i=-(S1*t3r+S2*t4r),s2r=S2*t3i-S1*t4i,s2i=-(S2*t3r-S1*t4r);
        r[1]=m1r+s1r;i[1]=m1i+s1i;r[4]=m1r-s1r;i[4]=m1i-s1i;r[2]=m2r+s2r;i[2]=m2i+s2i;r[3]=m2r-s2r;i[3]=m2i-s2i;
    }
    void Power(std::span<const float> x,std::span<float> out)const{
        constexpr std::size_t bitrev[16]={0,8,4,12,2,10,6,14,1,9,5,13,3,11,7,15};
        float gr[16][25]{},gi[16][25]{};
        for(std::size_t n2=0;n2<25;++n2){float rr[16]{},ii[16]{};
            for(std::size_t n1=0;n1<16;++n1){auto idx=25*n1+n2;rr[bitrev[n1]]=x[idx]*hann[idx];}
            for(std::size_t s=0;s<16;s+=2){auto a=rr[s],b=rr[s+1];rr[s]=a+b;rr[s+1]=a-b;}
            for(std::size_t len=4;len<=16;len*=2){auto half=len/2,step=16/len;for(std::size_t s=0;s<16;s+=len){for(std::size_t k=0;k<half;++k){auto [c,d]=tw16[k*step];auto a=s+k,b=s+k+half;auto xr=rr[b]*c-ii[b]*d,xi=rr[b]*d+ii[b]*c;rr[b]=rr[a]-xr;ii[b]=ii[a]-xi;rr[a]+=xr;ii[a]+=xi;}}}
            for(std::size_t k1=0;k1<16;++k1){auto [c,d]=tw400[(k1*n2)%FFT];gr[k1][n2]=rr[k1]*c-ii[k1]*d;gi[k1][n2]=rr[k1]*d+ii[k1]*c;}}
        for(std::size_t k1=0;k1<16;++k1){std::array<std::array<float,5>,5> tr{},ti{};
            for(std::size_t m2=0;m2<5;++m2){std::array<float,5> r{},i{};for(std::size_t z=0;z<5;++z){r[z]=gr[k1][z*5+m2];i[z]=gi[k1][z*5+m2];}Fft5(r,i);
                for(std::size_t q1=0;q1<5;++q1){auto [c,d]=tw25[(q1*m2)%25];tr[q1][m2]=r[q1]*c-i[q1]*d;ti[q1][m2]=r[q1]*d+i[q1]*c;}}
            for(std::size_t q1=0;q1<5;++q1){Fft5(tr[q1],ti[q1]);for(std::size_t q2=0;q2<5;++q2){auto k=16*(5*q2+q1)+k1;if(k<BINS){out[k]=tr[q1][q2]*tr[q1][q2]+ti[q1][q2]*ti[q1][q2];}}}}
    }
    F LogMel(std::span<const float> a)const{
        const auto frames=a.size()/HOP;F power(frames*BINS),win(FFT);const auto last=static_cast<std::int64_t>(a.size()-1);
        for(std::size_t t=0;t<frames;++t){for(std::size_t j=0;j<FFT;++j){auto i=static_cast<std::int64_t>(t*HOP+j)-static_cast<std::int64_t>(FFT/2);if(i<0){i=-i;}if(i>last){i=2*last-i;}win[j]=a[static_cast<std::size_t>(std::clamp<std::int64_t>(i,0,last))];}
            Power(win,std::span<float>(power).subspan(t*BINS,BINS));}
        auto x=mel.Apply(power,frames);float max=-std::numeric_limits<float>::max();for(auto& v:x){v=Ln(std::max(v,1e-10F))*std::numbers::log10e_v<float>;max=std::max(max,v);}for(auto& v:x){v=(std::max(v,max-8)+4)/4;}return x;
    }
    F Classify(const F& x,std::size_t frames,std::size_t valid)const{
        auto h=conv1.Apply(Col(x,frames,mels,frames,1),frames);Gelu(h);const auto t=frames/2;
        auto a=conv2.Apply(Col(h,frames,d,t,2),t);Gelu(a);for(std::size_t i=0;i<a.size();++i){a[i]+=pos[i];}
        for(std::size_t layer=0;layer<layers.size();++layer){const auto& l=layers[layer];const auto rows=layer+1==layers.size()?valid:t,dh=d/heads;
            h=a;l.ln1.Apply(h);auto qkv=l.qkv.Apply(h,t);F ctx(rows*d),scores(t);
            for(std::size_t hd=0;hd<heads;++hd){const auto j0=hd*dh;for(std::size_t i=0;i<rows;++i){auto q=std::span<const float>(qkv).subspan(i*3*d+j0,dh);
                for(std::size_t j=0;j<t;++j){float dot=0;auto key=std::span<const float>(qkv).subspan(j*3*d+d+j0,dh);for(std::size_t k=0;k<dh;++k){dot+=q[k]*key[k];}scores[j]=dot;}Soft(scores);
                for(std::size_t j=0;j<t;++j){for(std::size_t k=0;k<dh;++k){ctx[i*d+j0+k]+=scores[j]*qkv[j*3*d+2*d+j0+k];}}}}
            auto o=l.o.Apply(ctx,rows);a.resize(rows*d);for(std::size_t i=0;i<a.size();++i){a[i]+=o[i];}
            h=a;l.ln2.Apply(h);auto f=l.fc1.Apply(h,rows);Gelu(f);o=l.fc2.Apply(f,rows);for(std::size_t i=0;i<a.size();++i){a[i]+=o[i];}
        }
        ln.Apply(a);F scores(valid),pooled(d);for(std::size_t i=0;i<valid;++i){scores[i]=Dot(std::span<const float>(a).subspan(i*d,d),pool)+bias[0];}Soft(scores);
        for(std::size_t i=0;i<valid;++i){for(std::size_t j=0;j<d;++j){pooled[j]+=scores[i]*a[i*d+j];}}norm.Apply(pooled);auto probs=head.Apply(pooled,1);Soft(probs);return probs;
    }
};
TinyLid TinyLid::Load(const std::filesystem::path& path){std::ifstream f(path,std::ios::binary);if(!f){throw std::runtime_error("Cannot read TLID");}std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(f)),{});return Parse(data);}
TinyLid TinyLid::Parse(std::span<const std::uint8_t> b){
    Reader r{b};auto magic=r.Take(4);if(std::string(magic.begin(),magic.end())!="TLID"||r.U32()!=1){throw std::runtime_error("Invalid TLID version");}
    std::size_t m=r.U32(),d=r.U32(),heads=r.U32(),layers=r.U32(),nl=r.U32();
    if(!heads||d<4||d%heads||d%2||d>8192||layers>64||!m||m>1024||!nl||nl>4096){throw std::runtime_error("Invalid TLID header");}
    std::vector<std::size_t> ffn(layers);for(auto& f:ffn){f=r.U32();if(!f||f>65536){throw std::runtime_error("Invalid TLID FFN");}}
    std::vector<std::string> langs;std::vector<std::vector<std::string>> names(nl);
    for(std::size_t i=0;i<nl;++i){auto b=r.Take(r.U8());std::string raw(b.begin(),b.end());auto split=raw.find('\0');langs.push_back(Rename(raw.substr(0,split)));if(split!=std::string::npos){auto rest=raw.substr(split+1);while(!rest.empty()){auto p=rest.find(',');names[i].push_back(Rename(rest.substr(0,p)));if(p==std::string::npos){break;}rest.erase(0,p+1);}}}
    std::vector<std::vector<std::size_t>> sisters(nl);auto index=[&](const std::string& c)->std::optional<std::size_t>{for(std::size_t i=0;i<nl;++i){if(Lower(c)==Lower(langs[i])){return i;}}return {};};
    bool named=std::any_of(names.begin(),names.end(),[](auto& n){return !n.empty();});
    if(named){for(std::size_t i=0;i<nl;++i){for(auto& n:names[i]){auto j=index(n);if(j&&*j!=i){sisters[i].push_back(*j);}}}}
    else{for(const auto& group:std::vector<std::vector<std::string>>{{"uk","ru","be"},{"id","ms"},{"bs","hr","sr"},{"cs","sk"},{"da","no","nb","nn"},{"hi","ur","mr"},{"bg","mk"},{"zh","yue"},{"th","lo"}}){for(auto& a:group){for(auto& b:group){if(a!=b){auto i=index(a),j=index(b);if(i&&j){sisters[*i].push_back(*j);}}}}}}
    Linear mel(TensorWeights{{m,BINS},r.F32(m*BINS)});auto c1=r.Lin(d,m*3),c2=r.Lin(d,d*3);std::vector<Layer> ll;
    auto norm=[&](){return Norm{r.Vec(d),r.Vec(d)};};
    for(auto f:ffn){ll.push_back({norm(),r.Qkv(d,1/std::sqrt(static_cast<float>(d/heads))),r.Lin(d,d),norm(),r.Lin(f,d),r.Lin(d,f)});}
    auto ln=norm();auto po=r.Weight(1,d).Floats(),bi=r.Vec(1);auto no=norm();auto he=r.Lin(nl,d);if(r.at!=b.size()){throw std::runtime_error("Trailing TLID bytes");}
    return TinyLid(std::make_shared<Impl>(m,d,heads,std::move(langs),std::move(sisters),std::move(mel),std::move(c1),std::move(c2),std::move(ll),std::move(ln),std::move(po),std::move(bi),std::move(no),std::move(he)));
}
const std::vector<std::string>& TinyLid::Languages()const{return m_impl->langs;}
F TinyLid::Predict(std::span<const float> audio,LidMode mode,bool parallel)const{ParallelScope scope(parallel?m_impl->executor:nullptr);auto n=std::min(MAX,audio.size()),padded=mode==LidMode::Exact?MAX:std::max<std::size_t>(1,(n+319)/320)*320;F x(padded);std::copy_n(audio.begin(),n,x.begin());return m_impl->Classify(m_impl->LogMel(x),padded/HOP,std::clamp<std::size_t>(n/320,1,padded/320));}
F TinyLid::Restrict(std::span<const float> p,std::span<const std::string> allowed)const{
    auto n=std::min(p.size(),Languages().size());std::vector<bool> ok(n);std::optional<std::size_t> other;for(std::size_t i=0;i<n;++i){ok[i]=std::any_of(allowed.begin(),allowed.end(),[&](auto& a){return Allows(a,Languages()[i]);});if(Languages()[i]=="other"){other=i;}}
    if(std::none_of(ok.begin(),ok.end(),[](bool b){return b;})){return F(p.begin(),p.end());}
    F out(p.size());for(std::size_t i=0;i<n;++i){if(ok[i]||other==i){out[i]+=p[i];continue;}std::optional<std::size_t> j;for(auto s:m_impl->sisters[i]){if(s<n&&ok[s]&&(!j||p[s]>=p[*j])){j=s;}}if(!j){j=other;}if(j){out[*j]+=p[i];}}
    auto sum=std::accumulate(out.begin(),out.end(),0.0F);if(sum>0){for(auto& f:out){f/=sum;}}return out;
}
std::size_t TinyLid::MelBins()const noexcept{return m_impl->mels;}
F TinyLid::LogMel30s(std::span<const float> a)const{F x(MAX);std::copy_n(a.begin(),std::min(a.size(),MAX),x.begin());auto mel=m_impl->LogMel(x);F out(mel.size());for(std::size_t i=0;i<MAX/HOP;++i){for(std::size_t j=0;j<m_impl->mels;++j){out[j*(MAX/HOP)+i]=mel[i*m_impl->mels+j];}}return out;}
void TinyLid::SetExecutor(std::shared_ptr<Executor> exec){m_impl->executor=std::move(exec);}
void TinyLid::SetVad(std::span<const std::uint8_t> bytes){m_impl->vad=Vad::FromOnnx(bytes);}
std::optional<std::vector<std::pair<std::size_t,std::size_t>>> TinyLid::SpeechRanges(std::span<const float> a)const{
    if(!m_impl->vad){return{};}std::vector<std::pair<std::size_t,std::size_t>> ranges,out;VadState st;std::optional<std::size_t> start,quiet;std::size_t end=0;
    for(std::size_t at=0;at+Vad::Chunk<=a.size();at+=Vad::Chunk){auto p=m_impl->vad->Predict(st,std::span<const float,Vad::Chunk>(a.data()+at,Vad::Chunk));end=at+Vad::Chunk;
        if(!start){if(p>.5F){start=at;quiet.reset();}}else if(p>.35F){quiet.reset();}else{if(!quiet){quiet=at;}if(end-*quiet>=1600){if(*quiet-*start>=4000){ranges.emplace_back(*start,*quiet);}start.reset();quiet.reset();}}}
    if(start&&quiet.value_or(end)-*start>=4000){ranges.emplace_back(*start,quiet.value_or(end));}
    for(auto [s,e]:ranges){s=s>3200?s-3200:0;e=std::min(e+3200,a.size());if(!out.empty()&&s<=out.back().second){out.back().second=std::max(e,out.back().second);}else{out.emplace_back(s,e);}}return out;
}
std::optional<std::pair<std::string,float>> TinyLid::Detect(std::span<const float> a,std::span<const std::string> candidates)const{
    F speech;if(auto ranges=SpeechRanges(a)){for(auto [s,e]:*ranges){speech.insert(speech.end(),a.begin()+s,a.begin()+e);}a=speech;}
    if(a.empty()){return{};}auto p=Restrict(Predict(a),candidates);std::optional<std::size_t> best;std::string code;
    for(std::size_t i=0;i<p.size();++i){auto& l=Languages()[i];auto it=std::find_if(candidates.begin(),candidates.end(),[&](auto& c){return Allows(c,l);});if(candidates.empty()?l=="other"||l=="nospeech":it==candidates.end()){continue;}
        if(!best||p[i]>=p[*best]){best=i;code=(it!=candidates.end()&&it->size()>=l.size())?*it:l;}}
    if(!best){return{};}return std::pair{code,p[*best]};
}
F TinyLid::Resample(std::span<const float> a,unsigned from,unsigned to){
    if(from==to||a.empty()){return F(a.begin(),a.end());}if(from<1000||to<1000||from>768000||to>768000){return{};}
    auto g=std::gcd(from,to),up=to/g,down=from/g,phases=std::min(up,4096U);const double cutoff=std::min(1.0,static_cast<double>(to)/from);const auto half=static_cast<std::size_t>(std::ceil(16/cutoff)),taps=2*half;F table(phases*taps);
    for(unsigned phase=0;phase<phases;++phase){std::vector<double> w(taps);double norm=0;for(std::size_t j=0;j<taps;++j){const auto dist=static_cast<double>(j)-static_cast<double>(half)+1-static_cast<double>(phase)/phases,x=dist*cutoff;w[j]=(std::abs(x)<1e-9?1:std::sin(std::numbers::pi*x)/(std::numbers::pi*x))*std::max(0.0,.5+.5*std::cos(std::numbers::pi*dist/half));norm+=w[j];}for(std::size_t j=0;j<taps;++j){table[phase*taps+j]=static_cast<float>(w[j]/norm);}}
    F out(a.size()*up/down);for(std::size_t i=0;i<out.size();++i){const auto pos=i*down,phase=(pos%up)*phases/up;const auto start=static_cast<std::int64_t>(pos/up)-static_cast<std::int64_t>(half)+1;auto row=std::span<const float>(table).subspan(phase*taps,taps);
        if(start>=0&&static_cast<std::size_t>(start)+taps<=a.size()){out[i]=Dot(a.subspan(static_cast<std::size_t>(start),taps),row);}else{float acc=0,norm=0;for(std::size_t j=0;j<taps;++j){auto at=start+static_cast<std::int64_t>(j);if(at>=0&&static_cast<std::size_t>(at)<a.size()){acc+=row[j]*a[static_cast<std::size_t>(at)];norm+=row[j];}}out[i]=std::abs(norm)>1e-9F?acc/norm:0;}}return out;
}
F TinyLid::PredictResampled(std::span<const float> audio,unsigned rate,LidMode mode,bool parallel)const{if(rate==16000){return Predict(audio,mode,parallel);}if(rate<1000||rate>768000){return{};}return Predict(Resample(audio.first(std::min<std::size_t>(audio.size(),30ULL*rate+1024)),rate,16000),mode,parallel);}
}
