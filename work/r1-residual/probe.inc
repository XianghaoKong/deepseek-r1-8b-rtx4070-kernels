extern "C" __declspec(dllexport) void r1_norm_prepare() {}
extern "C" __declspec(dllexport) void r1_norm_finish() {}
static void r1_probe(ggml_cgraph *g,int i,int skip) {
    if(i>=75 && i<g->n_nodes-35) return;
    auto t=g->nodes[i];
    fprintf(stderr,"[node],%d,%d,%lld,%s,%s,%d",g->n_nodes,i,(long long)t->ne[1],ggml_op_name(t->op),t->name,skip);
    for(int j=i;j<=i+skip;j++) {
        auto v=g->nodes[j];
        fprintf(stderr,",%s:%s:%p",ggml_op_name(v->op),v->name,v->data);
        for(int k=0;k<2 && v->src[k];k++) fprintf(stderr,"/%s:%p",v->src[k]->name,v->src[k]->data);
    }
    fprintf(stderr,"\n");
}
