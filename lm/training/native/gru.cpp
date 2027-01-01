// SPDX-License-Identifier: LGPL-2.1-or-later
// Independent Debug benchmark. Every call recomputes the entire candidate set.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "nlohmann/json.hpp"
#include "onnxruntime_cxx_api.h"
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
#ifndef GRU_WIDTH
#define GRU_WIDTH 320
#endif
#ifndef GRU_VOCAB_SIZE
#define GRU_VOCAB_SIZE 5483
#endif
constexpr int W=GRU_WIDTH, L=3, V=GRU_VOCAB_SIZE;
double now_ms(){return std::chrono::duration<double,std::milli>(Clock::now().time_since_epoch()).count();}
long status_kb(const std::string& key){std::ifstream f("/proc/self/status");std::string line;while(std::getline(f,line))if(line.rfind(key+":",0)==0)return std::stol(line.substr(key.size()+1));return -1;}
double percentile(std::vector<double> x,double q){std::sort(x.begin(),x.end());return x.at(size_t(q*(x.size()-1)));}
struct Row{std::string id,event;bool reset=false;std::vector<int64_t> context;std::vector<std::vector<int64_t>> ids;int nodes=0,depth=0;};
struct Detail{bool on=false;double ort_ms=0,pack_copy_ms=0,prefix_ms=0,trie_ms=0,quant_ms=0,head_ms=0;size_t runs=0,core_rows=0,head_rows=0;};

class Baseline {
  Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"gru-baseline"};
  Ort::SessionOptions opts;
  std::unique_ptr<Ort::Session> session;
  Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
  struct State{std::vector<float> h,lp;};
public:
  Detail detail;
  Baseline(const std::string& path,int threads,bool profile){detail.on=profile;opts.SetIntraOpNumThreads(threads);opts.SetInterOpNumThreads(1);opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);session=std::make_unique<Ort::Session>(env,path.c_str(),opts);}
  std::vector<State> step(const std::vector<int64_t>& ids,const std::vector<State>& states){
    double begin=detail.on?now_ms():0;
    int64_t b=ids.size();std::vector<float> hs(L*b*W,0);
    for(int64_t n=0;n<b;++n)for(int l=0;l<L;++l)if(!states[n].h.empty())std::copy_n(states[n].h.data()+l*W,W,hs.data()+(l*b+n)*W);
    int64_t ishape[]={b},hshape[]={L,b,W};std::vector<Ort::Value> ins;
    ins.push_back(Ort::Value::CreateTensor<int64_t>(mem,const_cast<int64_t*>(ids.data()),ids.size(),ishape,1));
    ins.push_back(Ort::Value::CreateTensor<float>(mem,hs.data(),hs.size(),hshape,3));
    const char* names[]={"ids","state"};const char* outputs[]={"logp","next_state"};
    double run_start=detail.on?now_ms():0;
    auto out=session->Run(Ort::RunOptions{nullptr},names,ins.data(),2,outputs,2);
    double run_end=detail.on?now_ms():0;
    auto lp=out[0].GetTensorData<float>();auto nh=out[1].GetTensorData<float>();std::vector<State> result(b);
    for(int64_t n=0;n<b;++n){result[n].lp.assign(lp+n*V,lp+(n+1)*V);result[n].h.resize(L*W);for(int l=0;l<L;++l)std::copy_n(nh+(l*b+n)*W,W,result[n].h.data()+l*W);}
    if(detail.on){detail.ort_ms+=run_end-run_start;detail.pack_copy_ms+=(run_start-begin)+(now_ms()-run_end);++detail.runs;detail.core_rows+=b;detail.head_rows+=b;}
    return result;
  }
  std::vector<double> score(const Row& r){
    double begin=detail.on?now_ms():0;
    State state;state=step({2},{state})[0];for(auto id:r.context)state=step({id},{state})[0];
    double after_prefix=detail.on?now_ms():0;
    struct Node{std::map<int64_t,int> child;int parent=-1;int64_t token=0;double score=0;State state;};
    std::vector<Node> nodes(1);nodes[0].state=std::move(state);std::vector<int> leaves;
    for(auto& seq:r.ids){int p=0;for(auto id:seq){auto it=nodes[p].child.find(id);int q;if(it==nodes[p].child.end()){q=nodes.size();nodes[p].child[id]=q;Node n;n.parent=p;n.token=id;nodes.push_back(std::move(n));}else q=it->second;p=q;}leaves.push_back(p);}
    double after_trie=detail.on?now_ms():0;
    std::vector<int> level{0};
    while(!level.empty()){
      std::vector<int> next,active;std::vector<int64_t> ids;std::vector<State> states;
      for(int p:level)for(auto [token,q]:nodes[p].child){nodes[q].score=nodes[p].score+nodes[p].state.lp[token];next.push_back(q);if(!nodes[q].child.empty()){active.push_back(q);ids.push_back(token);states.push_back(nodes[p].state);}}
      if(!ids.empty()){auto out=step(ids,states);for(size_t i=0;i<active.size();++i)nodes[active[i]].state=std::move(out[i]);}level=std::move(next);
    }
    if(detail.on){detail.prefix_ms+=after_prefix-begin;detail.trie_ms+=after_trie-after_prefix;}
    std::vector<double> result;for(int p:leaves)result.push_back(nodes[p].score);return result;
  }
};

class Partitioned {
  Ort::ThreadingOptions tp;
  std::unique_ptr<Ort::Env> env;
  Ort::SessionOptions opts;
  std::unique_ptr<Ort::Session> core,head,quant,projection,prefix;
  Ort::MemoryInfo mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
  std::string mode,hidden_name;
  int chunk;
  struct Node{std::map<int64_t,int> child;int parent=-1,hrow=-1;int64_t token=0;double edge=0,score=0;std::array<float,L*W> h{};};
  std::vector<Node> nodes;
  std::vector<int> leaves,level,next,active,parents,head_nodes,edge_nodes;
  std::vector<int64_t> tokens,edges;
  std::vector<float> states,hidden,scales;
  std::vector<uint8_t> quantized,zeros;
  std::map<int64_t,int> projection_index;
  std::vector<float> projection_values,projection_batch,core_output,prefix_values;
  using Hidden=std::array<float,L*W>;
  bool cache_on=false;
  std::vector<int64_t> previous_context;
  std::vector<Hidden> prefix_cache;
  struct CachedFrontier{std::vector<std::vector<int64_t>> paths;std::vector<Hidden> states;};
  std::vector<CachedFrontier> previous_frontiers;
  size_t cache_bytes_peak=0;
  std::vector<int64_t> path(int p){std::vector<int64_t> v;while(p>0){v.push_back(nodes[p].token);p=nodes[p].parent;}std::reverse(v.begin(),v.end());return v;}

  void core_step(const std::vector<int64_t>& ids,const std::vector<int>& src,const std::vector<int>& dst){
    int64_t b=ids.size();states.resize(L*b*W);
    for(int64_t i=0;i<b;++i)for(int l=0;l<L;++l)std::copy_n(nodes[src[i]].h.data()+l*W,W,states.data()+(l*b+i)*W);
    int64_t ishape[]={b},hshape[]={L,b,W},pshape[]={b,3*W};
    std::vector<Ort::Value> input;
    const char* names[]={"ids","state"};
    if(projection){
      projection_batch.resize(b*3*W);
      for(int64_t i=0;i<b;++i)std::copy_n(projection_values.data()+projection_index.at(ids[i])*3*W,3*W,projection_batch.data()+i*3*W);
      input.push_back(Ort::Value::CreateTensor<float>(mem,projection_batch.data(),projection_batch.size(),pshape,2));
      names[0]="/inputs.0/Gemm_output_0";
    }else input.push_back(Ort::Value::CreateTensor<int64_t>(mem,const_cast<int64_t*>(ids.data()),ids.size(),ishape,1));
    input.push_back(Ort::Value::CreateTensor<float>(mem,states.data(),states.size(),hshape,3));
    const char* outputs[]={"next_state"};
    double start=detail.on?now_ms():0;
    core_output.resize(L*b*W);
    auto output=Ort::Value::CreateTensor<float>(mem,core_output.data(),core_output.size(),hshape,3);
    core->Run(Ort::RunOptions{nullptr},names,input.data(),2,outputs,&output,1);
    if(detail.on){detail.ort_ms+=now_ms()-start;++detail.runs;detail.core_rows+=b;}
    auto h=core_output.data();
    for(int64_t i=0;i<b;++i)for(int l=0;l<L;++l)std::copy_n(h+(l*b+i)*W,W,nodes[dst[i]].h.data()+l*W);
  }

  void save_frontier(const std::vector<int>& frontier){
    int64_t b=frontier.size();hidden.resize(b*W);
    for(int64_t i=0;i<b;++i)std::copy_n(nodes[frontier[i]].h.data()+(L-1)*W,W,hidden.data()+i*W);
    int64_t shape[]={b,W};auto in=Ort::Value::CreateTensor<float>(mem,hidden.data(),hidden.size(),shape,2);
    if(mode=="split"){
      const char* names[]={hidden_name.c_str()};const char* outputs[]={"logp"};
      double start=detail.on?now_ms():0;
      auto out=head->Run(Ort::RunOptions{nullptr},names,&in,1,outputs,1);
      if(detail.on){detail.head_ms+=now_ms()-start;detail.head_rows+=b;}
      auto lp=out[0].GetTensorData<float>();
      for(int64_t i=0;i<b;++i)for(auto [token,q]:nodes[frontier[i]].child)nodes[q].edge=lp[i*V+token];
    }else{
      const char* names[]={"h"};const char* outputs[]={"q","scale","zero"};
      double start=detail.on?now_ms():0;
      auto out=quant->Run(Ort::RunOptions{nullptr},names,&in,1,outputs,3);
      if(detail.on)detail.quant_ms+=now_ms()-start;
      auto q=out[0].GetTensorData<uint8_t>();float scale=*out[1].GetTensorData<float>();uint8_t zero=*out[2].GetTensorData<uint8_t>();
      for(int64_t i=0;i<b;++i){nodes[frontier[i]].hrow=head_nodes.size();head_nodes.push_back(frontier[i]);scales.push_back(scale);zeros.push_back(zero);quantized.insert(quantized.end(),q+i*W,q+(i+1)*W);}
    }
  }

  void batched_head(){
    for(size_t first=0;first<head_nodes.size();first+=chunk){
      int64_t b=std::min(size_t(chunk),head_nodes.size()-first);edges.clear();edge_nodes.clear();
      for(int64_t i=0;i<b;++i)for(auto [token,q]:nodes[head_nodes[first+i]].child){edges.push_back(i);edges.push_back(token);edge_nodes.push_back(q);}
      int64_t qshape[]={b,W},sshape[]={b},eshape[]={int64_t(edge_nodes.size()),2};
      std::array<Ort::Value,4> inputs{
        Ort::Value::CreateTensor<uint8_t>(mem,quantized.data()+first*W,b*W,qshape,2),
        Ort::Value::CreateTensor<float>(mem,scales.data()+first,b,sshape,1),
        Ort::Value::CreateTensor<uint8_t>(mem,zeros.data()+first,b,sshape,1),
        Ort::Value::CreateTensor<int64_t>(mem,edges.data(),edges.size(),eshape,2)};
      const char* names[]={"q","scales","zeros","edges"};const char* outputs[]={"edge_logp"};
      double start=detail.on?now_ms():0;
      auto out=head->Run(Ort::RunOptions{nullptr},names,inputs.data(),4,outputs,1);
      if(detail.on){detail.head_ms+=now_ms()-start;detail.head_rows+=b;}
      auto values=out[0].GetTensorData<float>();
      for(size_t i=0;i<edge_nodes.size();++i)nodes[edge_nodes[i]].edge=values[i];
    }
  }

public:
  Detail detail;
  size_t context_hits=0,context_total=0,frontier_hits=0,frontier_total=0,invalidations=0,cache_resets=0;
  size_t cache_peak_bytes(){return cache_bytes_peak;}
  Partitioned(const std::string& dir,int threads,const std::string& variant,int head_chunk,bool profile,int graph_level,int spinning,bool caching=false):mode(variant),chunk(head_chunk),cache_on(caching){
    if(chunk<1)throw std::invalid_argument("Head chunk must be positive");detail.on=profile;
    tp.SetGlobalIntraOpNumThreads(threads);tp.SetGlobalInterOpNumThreads(1);tp.SetGlobalSpinControl(spinning);
    env=std::make_unique<Ort::Env>(tp,ORT_LOGGING_LEVEL_ERROR,"gru-partitioned");
    opts.DisablePerSessionThreads();opts.SetGraphOptimizationLevel(static_cast<GraphOptimizationLevel>(graph_level));
    bool projected=mode=="projected"||mode=="projected-scan";
    std::string core_file=projected?"core-projected.onnx":(mode=="batched-static"?"core-static.onnx":"core.onnx");
    core=std::make_unique<Ort::Session>(*env,(dir+"/"+core_file).c_str(),opts);
    if(projected)projection=std::make_unique<Ort::Session>(*env,(dir+"/input-projection.onnx").c_str(),opts);
    if(mode=="projected-scan")prefix=std::make_unique<Ort::Session>(*env,(dir+"/prefix-scan.onnx").c_str(),opts);
    if(mode=="split"){
      head=std::make_unique<Ort::Session>(*env,(dir+"/frontier-head.onnx").c_str(),opts);
      Ort::AllocatorWithDefaultOptions allocator;hidden_name=head->GetInputNameAllocated(0,allocator).get();
    }else{
      quant=std::make_unique<Ort::Session>(*env,(dir+"/frontier-quant.onnx").c_str(),opts);
      std::string filename=mode=="batched-lse"?"batched-head-logsumexp.onnx":"batched-head-softmax.onnx";
      head=std::make_unique<Ort::Session>(*env,(dir+"/"+filename).c_str(),opts);
    }
    nodes.reserve(512);quantized.reserve(512*W);scales.reserve(512);zeros.reserve(512);head_nodes.reserve(512);
  }

  std::vector<double> score(const Row& r){
    // Scratch buffers persist; all recurrent state and all scores reset per query.
    nodes.clear();nodes.emplace_back();leaves.clear();head_nodes.clear();quantized.clear();scales.clear();zeros.clear();
    double begin=detail.on?now_ms():0;
    if(projection){
      // Input embedding/first-layer linear projection is token-only because
      // its activation scale is the original fixed quantized embedding scale.
      // Compute distinct tokens once within this query, never across queries.
      std::set<int64_t> unique{2};for(auto t:r.context)unique.insert(t);for(auto& seq:r.ids)unique.insert(seq.begin(),seq.end());
      std::vector<int64_t> ids(unique.begin(),unique.end());projection_index.clear();
      for(size_t i=0;i<ids.size();++i)projection_index[ids[i]]=i;
      int64_t shape[]={int64_t(ids.size())};auto tensor=Ort::Value::CreateTensor<int64_t>(mem,ids.data(),ids.size(),shape,1);
      const char* names[]={"ids"};const char* outputs[]={"/inputs.0/Gemm_output_0"};
      auto out=projection->Run(Ort::RunOptions{nullptr},names,&tensor,1,outputs,1);
      auto data=out[0].GetTensorData<float>();projection_values.assign(data,data+ids.size()*3*W);
    }
    if(cache_on&&r.reset){prefix_cache.clear();previous_context.clear();previous_frontiers.clear();++cache_resets;}
    bool root_same=cache_on&&!prefix_cache.empty()&&r.context==previous_context;
    if(cache_on){
      std::vector<int64_t> seq{2};seq.insert(seq.end(),r.context.begin(),r.context.end());
      std::vector<int64_t> old{2};old.insert(old.end(),previous_context.begin(),previous_context.end());
      size_t hit=0;while(hit<seq.size()&&hit<old.size()&&hit<prefix_cache.size()&&seq[hit]==old[hit])++hit;
      context_hits+=hit;context_total+=seq.size();prefix_cache.resize(hit);
      if(hit)nodes[0].h=prefix_cache.back();
      for(size_t i=hit;i<seq.size();++i){core_step({seq[i]},{0},{0});prefix_cache.push_back(nodes[0].h);}
    }else if(prefix){
      std::vector<int64_t> ids{2};ids.insert(ids.end(),r.context.begin(),r.context.end());prefix_values.resize(ids.size()*3*W);
      for(size_t i=0;i<ids.size();++i)std::copy_n(projection_values.data()+projection_index.at(ids[i])*3*W,3*W,prefix_values.data()+i*3*W);
      int64_t state_shape[]={L,1,W},seq_shape[]={int64_t(ids.size()),1,3*W};
      std::array<float,L*W> zero{};
      std::array<Ort::Value,2> input{
        Ort::Value::CreateTensor<float>(mem,zero.data(),zero.size(),state_shape,3),
        Ort::Value::CreateTensor<float>(mem,prefix_values.data(),prefix_values.size(),seq_shape,3)};
      const char* names[]={"initial_state","projected_prefix"};const char* outputs[]={"final_state"};
      double start=detail.on?now_ms():0;
      auto out=prefix->Run(Ort::RunOptions{nullptr},names,input.data(),2,outputs,1);
      std::copy_n(out[0].GetTensorData<float>(),L*W,nodes[0].h.data());
      if(detail.on){detail.ort_ms+=now_ms()-start;++detail.runs;detail.core_rows+=ids.size();}
    }else{core_step({2},{0},{0});for(auto token:r.context)core_step({token},{0},{0});}
    double after_prefix=detail.on?now_ms():0;
    for(auto& seq:r.ids){int p=0;for(auto token:seq){auto it=nodes[p].child.find(token);int q;if(it==nodes[p].child.end()){q=nodes.size();nodes[p].child[token]=q;nodes.emplace_back();nodes[q].parent=p;nodes[q].token=token;}else q=it->second;p=q;}leaves.push_back(p);}
    double after_trie=detail.on?now_ms():0;
    level.assign(1,0);save_frontier(level);
    std::vector<CachedFrontier> current_frontiers;
    bool safe=root_same;size_t depth=0;
    while(!level.empty()){
      next.clear();active.clear();parents.clear();tokens.clear();
      for(int p:level)for(auto [token,q]:nodes[p].child)if(!nodes[q].child.empty()){active.push_back(q);parents.push_back(p);tokens.push_back(token);}
      if(!active.empty()){
        CachedFrontier f;
        if(cache_on){for(int p:active)f.paths.push_back(path(p));frontier_total+=active.size();}
        bool hit=cache_on&&safe&&depth<previous_frontiers.size()&&f.paths==previous_frontiers[depth].paths;
        if(hit){for(size_t i=0;i<active.size();++i)nodes[active[i]].h=previous_frontiers[depth].states[i];frontier_hits+=active.size();}
        else{if(cache_on&&safe)++invalidations;safe=false;core_step(tokens,parents,active);}
        save_frontier(active);
        if(cache_on){for(int p:active)f.states.push_back(nodes[p].h);current_frontiers.push_back(std::move(f));}
        ++depth;
      }level=active;
    }
    if(mode!="split")batched_head();
    for(size_t i=1;i<nodes.size();++i)nodes[i].score=nodes[nodes[i].parent].score+nodes[i].edge;
    if(detail.on){detail.prefix_ms+=after_prefix-begin;detail.trie_ms+=after_trie-after_prefix;}
    std::vector<double> result;result.reserve(leaves.size());for(int p:leaves)result.push_back(nodes[p].score);
    if(cache_on){
      // No edge probabilities or complete results survive. All vocabulary
      // heads and candidate sums were computed during this request.
      size_t bytes=prefix_cache.capacity()*sizeof(Hidden)+previous_context.capacity()*sizeof(int64_t);
      auto count=[&](const std::vector<CachedFrontier>& fs){size_t n=fs.capacity()*sizeof(CachedFrontier);for(auto& f:fs){n+=f.states.capacity()*sizeof(Hidden)+f.paths.capacity()*sizeof(std::vector<int64_t>);for(auto& p:f.paths)n+=p.capacity()*sizeof(int64_t);}return n;};
      bytes+=count(previous_frontiers)+count(current_frontiers);cache_bytes_peak=std::max(cache_bytes_peak,bytes);
      previous_context=r.context;previous_frontiers=std::move(current_frontiers);
    }
    return result;
  }
};

int main(int argc,char** argv){try{
  std::map<std::string,std::string> a;for(int i=1;i+1<argc;i+=2)a[argv[i]]=argv[i+1];
  auto mode=a.at("--mode");int threads=std::stoi(a.at("--threads"));
  int limit=a.count("--limit")?std::stoi(a["--limit"]):10000000;
  int chunk=a.count("--chunk")?std::stoi(a["--chunk"]):32;
  int graph=a.count("--graph")?std::stoi(a["--graph"]):99;
  int spinning=a.count("--spinning")?std::stoi(a["--spinning"]):1;
  bool profile=a.count("--profile")&&a["--profile"]=="1";
  bool caching=a.count("--cache")&&a["--cache"]=="1";
  int warmup=a.count("--warmup")?std::stoi(a["--warmup"]):3;
  double sustain=a.count("--seconds")?std::stod(a["--seconds"]):30;
  std::ifstream input(a.at("--input"));if(!input)throw std::runtime_error("Input unavailable");
  std::vector<Row> rows;std::string line;
  while(std::getline(input,line)&&int(rows.size())<limit){auto j=json::parse(line);Row row;row.id=j.at("id");row.event=j.value("event",std::string("independent"));row.reset=j.value("reset",false);row.context=j.at("context_ids").get<std::vector<int64_t>>();row.ids=j.at("candidate_ids").get<std::vector<std::vector<int64_t>>>();
    std::set<std::vector<int64_t>> prefixes;for(auto& seq:row.ids){row.depth=std::max(row.depth,int(seq.size()));for(size_t n=1;n<=seq.size();++n)prefixes.emplace(seq.begin(),seq.begin()+n);}row.nodes=prefixes.size();rows.push_back(std::move(row));}
  if(rows.empty())throw std::runtime_error("No frozen input groups");
  long before=status_kb("VmRSS");double load=now_ms();std::unique_ptr<Baseline> baseline;std::unique_ptr<Partitioned> optimized;std::function<std::vector<double>(const Row&)> score;
  if(mode=="baseline"){baseline=std::make_unique<Baseline>(a.at("--model"),threads,profile);score=[&](auto& r){return baseline->score(r);};}
  else if(mode=="split"||mode=="batched"||mode=="batched-lse"||mode=="batched-static"||mode=="projected"||mode=="projected-scan"){optimized=std::make_unique<Partitioned>(a.at("--graphs"),threads,mode,chunk,profile,graph,spinning,caching);score=[&](auto& r){return optimized->score(r);};}
  else throw std::invalid_argument("Unknown mode");
  load=now_ms()-load;long loaded=status_kb("VmRSS");
  for(size_t i=0;i<std::min(size_t(warmup),rows.size());++i)score(rows[i]);
  Detail* detail=baseline?&baseline->detail:&optimized->detail;*detail=Detail{};detail->on=profile;
  long warm=status_kb("VmRSS"),peak=warm;std::vector<double> times;times.reserve(100000);json cache_trace=json::array();
  std::ofstream scores(a.at("--scores"));if(!scores)throw std::runtime_error("Score output unavailable");
  double start=now_ms(),checksum=0;size_t calls=0;int cycles=0;
  do{for(auto& row:rows){
    size_t ch=optimized?optimized->context_hits:0,fh=optimized?optimized->frontier_hits:0,inv=optimized?optimized->invalidations:0;
    double t=now_ms();auto values=score(row);double dt=now_ms()-t;times.push_back(dt);
    if(caching&&cycles==0)cache_trace.push_back({{"id",row.id},{"event",row.event},{"context_hits",optimized->context_hits-ch},{"frontier_hits",optimized->frontier_hits-fh},{"dependency_invalidations",optimized->invalidations-inv}});
    if(values.size()!=row.ids.size())throw std::runtime_error("Candidate count changed");for(double v:values){if(!std::isfinite(v)||v>1e-4)throw std::runtime_error("Invalid score");checksum+=v;}
    if(cycles==0)scores<<json({{"id",row.id},{"scores",values}}).dump()<<"\n";
    ++calls;if(calls%16==0)peak=std::max(peak,status_kb("VmRSS"));
  }++cycles;}while(now_ms()-start<sustain*1000);
  double elapsed=now_ms()-start;peak=std::max(peak,status_kb("VmRSS"));long high=status_kb("VmHWM");
  if(a.count("--latencies")){std::ofstream f(a["--latencies"]);json shapes=json::array();for(auto& r:rows)shapes.push_back({{"id",r.id},{"event",r.event},{"context_chars",r.context.size()},{"candidates",r.ids.size()},{"nodes",r.nodes},{"depth",r.depth}});f<<json({{"samples_ms",times},{"group_index","sample index modulo groups"},{"groups",shapes},{"cache_trace_first_cycle",cache_trace}}).dump();}
  json result={{"mode",mode},{"threads",threads},{"chunk",chunk},{"graph",graph},{"spinning",spinning},{"profile",profile},{"groups",rows.size()},{"calls",calls},{"cycles",cycles},{"load_ms",load},{"elapsed_ms",elapsed},{"p50_ms",percentile(times,.5)},{"p95_ms",percentile(times,.95)},{"p99_ms",percentile(times,.99)},{"rss_before_kb",before},{"rss_loaded_kb",loaded},{"rss_warm_kb",warm},{"rss_peak_kb",peak},{"rss_hwm_kb",high},{"rss_delta_mib",(peak-before)/1024.0},{"rss_hwm_delta_mib",(high-before)/1024.0},{"checksum",checksum}};
  if(profile)result["detail"]={{"ort_core_or_combined_ms",detail->ort_ms},{"pack_copy_ms",detail->pack_copy_ms},{"prefix_ms",detail->prefix_ms},{"trie_build_ms",detail->trie_ms},{"quant_ms",detail->quant_ms},{"head_ms",detail->head_ms},{"core_runs",detail->runs},{"core_rows",detail->core_rows},{"head_rows",detail->head_rows}};
  result["width"]=W;result["cache"]=caching;result["warmup"]=warmup;result["first_score_ms"]=times.front();
  if(optimized)result["cache_stats"]={{"context_hits",optimized->context_hits},{"context_total",optimized->context_total},{"frontier_hits",optimized->frontier_hits},{"frontier_total",optimized->frontier_total},{"dependency_invalidations",optimized->invalidations},{"context_resets",optimized->cache_resets},{"peak_owned_cache_bytes",optimized->cache_peak_bytes()}};
  std::cout<<result.dump()<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"gru_speed_error: "<<e.what()<<std::endl;return 1;}}
