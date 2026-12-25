// Same teacher segments as the tensor gate. No trace copies during timing.
int replay_wall(const nlohmann::json &p, const Weights &w,const char* file) {
  using Clock=std::chrono::steady_clock;
  Model model(w,64);
  ofstream out(file);
  out.exceptions(ios::failbit|ios::badbit);
  out<<"repeat,backend,case,start,rows,wall_ms,custom_calls\n";
  for(int rep=-2;rep<9;rep++){
    for(auto &t:p.at("teachers")){
      vector<int> ids=t.at("input_ids");
      vector<vector<float>> gold;
      for(int trial=0;trial<2;trial++){
        backend=((trial+rep+2)%2)?3:0;
        model.reset(t.at("offset"));
        size_t idx=0;
        for(auto &seg:t.at("segments")){
          int start=seg.at("start"),end=seg.at("end");
          vector<int> input(ids.begin()+start,ids.begin()+end);
          int calls=replacements;
          check_cuda(cudaDeviceSynchronize());
          auto begin=Clock::now();
          auto logits=model.forward(input);
          check_cuda(cudaDeviceSynchronize());
          double ms=chrono::duration<double,milli>(Clock::now()-begin).count();
          if(!trial)gold.push_back(logits);
          else if(gold.at(idx)!=logits)throw runtime_error("untraced replay mismatch");
          idx++;
          out<<rep<<","<<backend<<","<<t.at("name").get<string>()<<","<<start<<","<<input.size()<<","<<ms<<","<<replacements-calls<<"\n";
        }
      }
    }
  }
  return 0;
}
