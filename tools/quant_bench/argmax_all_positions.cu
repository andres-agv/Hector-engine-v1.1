// argmax en cada posicion con la ruta generica del grafo (Qwen3 y demas). Con capas de
// atencion lineal (familia Qwen3.5, Qwen4) reserva tambien su estado, como una sesion, y si
// el modelo trae torre visual escribe la posicion de cada token en sus tres ejes.
//
//     argmax_all_positions <modelo.hnf> <ids separados por comas> <salida.bin> [logits.npy]
//
// Con el cuarto argumento guarda además los logits de cada posición, [posiciones, vocabulario] en
// float32, para medir la fidelidad con compare_forced.py (KL, los cinco primeros) igual que un GGUF.
#include "src/hnf_loader.hpp"
#include "src/graph_builder.hpp"
#include "src/kv_cache.hpp"
#include "src/linear_state.hpp"
#include "src/qsa_state.hpp"
#include "kernels/kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
using namespace helios;
int main(int argc, char** argv) {
    std::vector<int32_t> toks; { std::string cur;
        for (const char* q=argv[2]; ; ++q){ if(*q==','||!*q){toks.push_back(atoi(cur.c_str()));cur.clear();if(!*q)break;} else cur+=*q; } }
    const uint32_t S=(uint32_t)toks.size();
    EngineConfig cfg; cfg.scratch_pool.auto_fraction=0.0f; cfg.scratch_pool.min_size_bytes=0;
    HnfLoader L;
    if(!L.open(argv[1])){printf("no carga\n");return 1;}
    // El QSA del Qwen4 solo lo lee el flash decode (graph_blocks.cpp).
    if(L.config().get<int64_t>("indexer_budget",0)>0) cfg.use_flash_decode=true;
    Engine engine(cfg);
    kernels::register_all_kernels(engine);
    if(!L.load_block(BLOCK_TEXT_MODEL,engine)){printf("no carga\n");return 1;}
    const auto config=L.config();
    GraphBuilder b;
    const auto arch=b.detect_architecture(engine,"text",config);
    b.allocate_scratch(engine,config,arch,1,1);
    LinearState linear;
    if(arch.has_linear()) linear.allocate(engine,"_kv",arch);
    QsaState qsa; qsa.allocate(engine,"_kv",arch,S+8,1);   // el indexador QSA del Qwen4
    KVCacheConfig kc;
    kc.num_layers=config.num_hidden_layers(); kc.num_kv_heads=config.num_key_value_heads();
    kc.head_dim=config.head_dim(); kc.max_batch_size=1; kc.max_seq_len=S+8;
    KVCache kv; if(!kv.allocate(kc)){printf("kv fallo\n");return 1;}
    for(uint32_t l=0;l<kc.num_layers;l++){
        TensorInfo ki; ki.ptr=kv.k_cache(l);
        ki.shape={kc.max_batch_size,kc.max_seq_len,kc.num_kv_heads,kc.head_dim};
        ki.dtype=dtype::FP16(); ki.owns_memory=false;
        ki.size_bytes=(size_t)kc.max_batch_size*kc.max_seq_len*kc.num_kv_heads*kc.head_dim*2;
        TensorInfo vi=ki; vi.ptr=kv.v_cache(l);
        engine.tensors().register_tensor("_kv.layer"+std::to_string(l)+".k",ki);
        engine.tensors().register_tensor("_kv.layer"+std::to_string(l)+".v",vi);
    }
    const uint32_t V=config.vocab_size();
    void* tk=engine.tensors().allocate_and_register("t",{1,1},dtype::INT32());
    std::vector<int32_t> am(S); std::vector<half> h(V);
    std::vector<float> todos; if(argc>4) todos.reserve(size_t(S)*V);
    for(uint32_t p=0;p<S;p++){
        cudaMemcpy(tk,&toks[p],4,cudaMemcpyHostToDevice);
        engine.update_device_cache_pos((int32_t)p,1);
        if(arch.rope_axes3){
            const int32_t row[3]={(int32_t)p,(int32_t)p,(int32_t)p};
            cudaMemcpy(engine.tensors().get("_s.rope3")->ptr,row,sizeof(row),cudaMemcpyHostToDevice);
        }
        engine.execute(b.build_forward_cached(engine,config,arch,"t",1,1,"_kv",p,kc.max_seq_len));
        engine.sync();
        auto* lg=b.get_logits(engine);
        cudaMemcpy(h.data(),lg->ptr,(size_t)V*2,cudaMemcpyDeviceToHost);
        uint32_t best=0; float bv=-1e30f;
        for(uint32_t i=0;i<V;i++){float x=__half2float(h[i]); if(x>bv){bv=x;best=i;}}
        am[p]=(int32_t)best;
        if(argc>4) for(uint32_t i=0;i<V;i++) todos.push_back(__half2float(h[i]));
        if(p%200==0) fprintf(stderr,"\r  %u/%u",p,S);
    }
    fprintf(stderr,"\r  %u/%u\n",S,S);
    FILE* f=fopen(argv[3],"wb"); fwrite(am.data(),4,S,f); fclose(f);
    if(argc>4){
        std::string header="{'descr': '<f4', 'fortran_order': False, 'shape': ("+std::to_string(S)+", "+std::to_string(V)+"), }";
        while((10+header.size()+1)%64) header+=' ';
        header+='\n';
        std::ofstream o(argv[4],std::ios::binary);
        o.write("\x93NUMPY\x01\x00",8);
        const uint16_t n=uint16_t(header.size());
        o.write(reinterpret_cast<const char*>(&n),2);
        o.write(header.data(),std::streamsize(header.size()));
        o.write(reinterpret_cast<const char*>(todos.data()),std::streamsize(todos.size()*sizeof(float)));
        if(!o){fprintf(stderr,"no pude escribir %s\n",argv[4]);return 1;}
    }
    return 0;
}
