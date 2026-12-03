#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <climits>
using namespace std;
using V=vector<int>;
using U=uint64_t;
struct RNG{U x; U next(){U z=(x+=0x9e3779b97f4a7c15ULL);z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}int idx(int n){U t=U(-U(n))%n,v;do{v=next();}while(v<t);return v%n;}};
const int S=16,T=160,K=24;
struct Step{array<pair<int,int>,3+K> m;};
struct Problem{int n,opt; bool tsp; V d; U salt=0; bool near=false; vector<V> nn;
 void candidates(){if(!near)return;for(int u=0;u<n;++u){V y(n);iota(y.begin(),y.end(),0);y.erase(y.begin()+u);partial_sort(y.begin(),y.begin()+16,y.end(),[&](int a,int b){int l=d[u*n+a],r=d[u*n+b];return l==r?a<b:l<r;});y.resize(16);nn.push_back(y);}}
 int score(const V&x)const{int val=0,tm=0;for(int i=0;i<n;++i){int u=x[i];if(tsp)val+=d[u*n+x[(i+1)%n]];else {tm+=d[u];val+=d[n+u]*max(0,tm-d[2*n+u]);}}return val;}
 V start(int s)const{RNG r{salt+U(509781+s)};V x(n);iota(x.begin(),x.end(),0);for(int i=n-1;i>0;--i)swap(x[i],x[r.idx(i+1)]);
 if(tsp){for(int i=1;i<n;++i){int k=i;for(int j=i+1;j<n;++j)if(d[x[i-1]*n+x[j]]<d[x[i-1]*n+x[k]])k=j;swap(x[i],x[k]);}}
 else stable_sort(x.begin(),x.end(),[&](int a,int b){return d[2*n+a]<d[2*n+b];});return x;}
 vector<Step> tape(int s)const{vector<Step> v(T); RNG r{salt+U(6312041+s)};for(auto &u:v)for(int j=0;j<K+3;j++){auto &p=u.m[j];if(near&&j>=3){p={r.idx(n),r.idx(16)};continue;}int a,b;do{a=r.idx(n);b=r.idx(n);}while(a==b||(tsp&&abs(a-b)==n-1));if(tsp&&a>b)swap(a,b);p={a,b};}return v;}
 void move(V&x,int a,int b)const{if(tsp)reverse(x.begin()+a,x.begin()+b+1);else if(a<b)rotate(x.begin()+a,x.begin()+a+1,x.begin()+b+1);else rotate(x.begin()+b,x.begin()+a,x.begin()+a+1);}
 int delta(const V&x,int a,int b)const{int z=x[(a+n-1)%n],l=x[a],r=x[b],q=x[(b+1)%n];return d[z*n+r]+d[l*n+q]-d[z*n+l]-d[r*n+q];}
 int improve(V&x,int val,const Step&st,bool strong)const{
 if(strong){for(int j=0;j<3;j++){auto p=st.m[j];move(x,p.first,p.second);}val=score(x);}
 for(int j=3;j<3+K;j++){auto p=st.m[j];int a=p.first,b=p.second;
 if(near){int target=nn[x[(a+n-1)%n]][b];b=int(find(x.begin(),x.end(),target)-x.begin());if(a==b)continue;if(a>b)swap(a,b);if(b-a==n-1)continue;}
 if(tsp){int dv=delta(x,a,b);if(dv<0){move(x,a,b);val+=dv;}}
 else{move(x,a,b);int v=score(x);if(v<val)val=v;else move(x,b,a);}}
 return val;}
 V certificate(){if(tsp||n>20)return {};int siz=1<<n;V dur(siz),dp(siz),last(siz);
 for(int m=1;m<siz;m++){int bit=__builtin_ctz(m);dur[m]=dur[m&(m-1)]+d[bit];int best=INT_MAX;
 for(int k=m;k;k&=k-1){int j=__builtin_ctz(k);int v=dp[m^(1<<j)]+d[n+j]*max(0,dur[m]-d[2*n+j]);if(v<best){best=v;last[m]=j;}}dp[m]=best;}
 opt=dp.back();V x;for(int m=siz-1;m;){int j=last[m];x.push_back(j);m^=1<<j;}reverse(x.begin(),x.end());if(score(x)!=opt)throw runtime_error("DP");return x;}
};
struct Result{string a,g;int at40,at80,v;V x;};
Result run(const Problem&p,const V&init,const vector<Step>&tape,const string&policy){
 V x=init,best=x;int v=p.score(x),bv=v,age=0;Result r{};
 for(int t=0;t<T;t++){bool g=age>=8,b=policy.empty()?g:policy.at(t)=='1';r.a+=b?'1':'0';r.g+=g?'1':'0';int old=v;v=p.improve(x,v,tape[t],b);age=(b||v<old)?0:age+1;if(v<bv){bv=v;best=x;}if(t==39)r.at40=bv;if(t==79)r.at80=bv;}
 if(p.score(best)!=bv||p.score(x)!=v||(p.n<=20||p.tsp?bv<p.opt:false))throw runtime_error("score");r.v=bv;r.x=best;return r;}
string seq(const V&x){string a;for(auto i:x){if(!a.empty())a+=':';a+=to_string(i);}return a;}
int main(int argc,char**argv){if(argc!=7)return 2;string name=argv[1],loc=argv[5];Problem p{stoi(argv[2]),stoi(argv[3]),string(argv[4])=="T",{}};
 string bank=argv[6];
 if(bank!="0"){U h=14695981039346656037ULL;for(unsigned char c:name){h^=c;h*=1099511628211ULL;}p.salt=h;}
 string raw=bank=="0"?"/raw/":bank=="1"?"/raw_independent/":bank=="3"?"/raw_near/":"/raw_external/";p.d.resize(p.tsp?p.n*p.n:3*p.n);ifstream f(loc+"/bin/"+name+".bin",ios::binary);if(!f.read((char*)p.d.data(),p.d.size()*sizeof(int)))return 3;
 p.near=bank=="3";p.candidates();V cert=p.certificate();ofstream of(loc+raw+name+".csv");
 of<<"row,donor,initial,b40,b80,final,opt,actions,trigger,sequence\n";
 {ofstream c(loc+raw+name+".cert");c<<p.opt<<"\n"<<seq(cert)<<"\n";}
 vector<V> init(S); vector<vector<Step>> tapes(S);vector<Result> live(S);
 string zero(T,'0'),one(T,'1'),period(T,'0');for(int t=7;t<T;t+=8)period[t]='1';
 auto emit=[&](int i,int j,const Result&a){of<<i<<","<<j<<","<<p.score(init[i])<<","<<a.at40<<","<<a.at80<<","<<a.v<<","<<p.opt<<","<<a.a<<","<<a.g<<","<<seq(a.x)<<"\n";};
 for(int i=0;i<S;i++){init[i]=p.start(i);tapes[i]=p.tape(i);live[i]=run(p,init[i],tapes[i],"");emit(i,-1,live[i]);}
 for(int i=0;i<S;i++)for(int j=0;j<S+3;j++){auto a=run(p,init[i],tapes[i],j<S?live[j].a:j==S?zero:j==S+1?one:period);
 if(j==i&&(a.x!=live[i].x||a.g!=live[i].g||a.at40!=live[i].at40||a.at80!=live[i].at80))throw runtime_error("self replay");emit(i,j,a);}
}
