#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) readonly buffer Input { float x[]; };
layout(set=0,binding=1,std430) readonly buffer Weight { float16_t w[]; };
layout(set=0,binding=2,std430) writeonly buffer Output { float y[]; };
layout(set=0,binding=3,std430) readonly buffer Other { float z[]; };
layout(set=0,binding=4,std430) readonly buffer Ids { int ids[]; };
// The rows of all sequences stand one behind the other. For each row: its position
// in the sequence, and the length of the sequence above the first 13 bits. Behind
// them, if there are several sequences, the first row of each attention tile and
// then the first and the last row (exclusive) of each sequence.
layout(set=0,binding=5,std430) readonly buffer Places { int places[]; };
layout(set=0,binding=6,std430) readonly buffer Values { float v[]; };
layout(push_constant) uniform Params {
    uint op; uint rows; uint cols; uint inner;
    uint seq; uint heads; uint kv_heads; uint dim;
    uint flags; uint offset; uint stride; uint window;
    float eps; float theta; float scale; float unused;
} p;
float gelu(float a) {
    // Abramowitz-Stegun erf approximation avoids dependence on GLSL vendor intrinsics.
    float q=abs(a)*0.7071067811865475;
    float t=1.0/(1.0+0.3275911*q);
    float e=1.0-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*exp(-q*q);
    return 0.5*a*(1.0+sign(a)*e);
}
#ifdef COOPERATIVE
// A subgroup multiplies a block of ROW_TILES by COLUMN_TILES tiles of 16x16, and
// takes DEPTH_TILES tiles along k at a time. So every tile it loads serves several
// products, and a load uses whole cache lines: the weights of one output lie side
// by side, but those of the next output a whole row away. Each output tile still
// adds up its products over k in the same order as one tile alone would.
// Reading the rows is most of the remaining work. So a block has more columns than
// rows, a thread reads four values at once, and whole tiles go straight to the output.
// p.inner is a multiple of 64 and p.cols of 16.
const uint ROW_TILES=2, COLUMN_TILES=4, DEPTH_TILES=4;
// Neighbouring subgroups work on neighbouring blocks: GROUP_ROWS by GROUP_COLUMNS
// blocks are done before the next ones begin, so that their rows and weights are
// read from the card's cache and not each time from its memory.
const uint GROUP_ROWS=4, GROUP_COLUMNS=4;
#define MATRIX(type,use) coopmat<type, gl_ScopeSubgroup, 16, 16, use>
layout(set=0,binding=0,std430) readonly buffer InputVectors { vec4 x4[]; };
// Subgroups in a workgroup. The host sets it, because shared memory that nobody
// uses costs the card room for other workgroups.
layout(constant_id=0) const uint SUBGROUPS=4;
shared f16vec4 tile_a[SUBGROUPS*ROW_TILES*DEPTH_TILES*64];
shared float tile_c[SUBGROUPS*256];
void main() {
    uint block=(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x)*gl_NumSubgroups+gl_SubgroupID;
    uint row_blocks=(p.rows+ROW_TILES*16-1)/(ROW_TILES*16);
    uint column_blocks=(p.cols+COLUMN_TILES*16-1)/(COLUMN_TILES*16);
    if(block>=row_blocks*column_blocks) return;
    uint band=block/(GROUP_ROWS*column_blocks), place=block%(GROUP_ROWS*column_blocks);
    uint band_rows=min(GROUP_ROWS,row_blocks-band*GROUP_ROWS);
    uint group=place/(band_rows*GROUP_COLUMNS); place%=band_rows*GROUP_COLUMNS;
    uint group_columns=min(GROUP_COLUMNS,column_blocks-group*GROUP_COLUMNS);
    uint row=(band*GROUP_ROWS+place/group_columns)*ROW_TILES*16;
    uint column=(group*GROUP_COLUMNS+place%group_columns)*COLUMN_TILES*16;
    uint row_tiles=min(ROW_TILES,(p.rows-row+15)/16);
    uint column_tiles=min(COLUMN_TILES,(p.cols-column)/16);
    // In vectors of four values, except `k` and the places in the weights.
    const uint depth=DEPTH_TILES*4;
    uint base_a=gl_SubgroupID*ROW_TILES*DEPTH_TILES*64, base_c=gl_SubgroupID*256;
    MATRIX(float,gl_MatrixUseAccumulator) c[ROW_TILES*COLUMN_TILES];
    [[unroll]] for(uint t=0;t<ROW_TILES*COLUMN_TILES;t++) c[t]=MATRIX(float,gl_MatrixUseAccumulator)(0.0);
    for(uint k=0;k<p.inner;k+=DEPTH_TILES*16) {
        for(uint j=gl_SubgroupInvocationID;j<row_tiles*16*depth;j+=gl_SubgroupSize) {
            uint r=row+j/depth;
            tile_a[base_a+j]=(r<p.rows)?f16vec4(x4[(r*p.inner+k)/4+j%depth]):f16vec4(0.0);
        }
        subgroupMemoryBarrierShared(); subgroupBarrier();
        MATRIX(float16_t,gl_MatrixUseA) a[ROW_TILES*DEPTH_TILES];
        [[unroll]] for(uint r=0;r<ROW_TILES;r++) if(r<row_tiles)
            [[unroll]] for(uint e=0;e<DEPTH_TILES;e++)
                coopMatLoad(a[r*DEPTH_TILES+e],tile_a,base_a+r*16*depth+e*4,depth,gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]] for(uint q=0;q<COLUMN_TILES;q++) if(q<column_tiles)
            [[unroll]] for(uint e=0;e<DEPTH_TILES;e++) {
                MATRIX(float16_t,gl_MatrixUseB) b;
                coopMatLoad(b,w,(column+q*16+p.offset)*p.inner+k+e*16,p.inner,gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for(uint r=0;r<ROW_TILES;r++) if(r<row_tiles)
                    c[r*COLUMN_TILES+q]=coopMatMulAdd(a[r*DEPTH_TILES+e],b,c[r*COLUMN_TILES+q]);
            }
        subgroupBarrier();
    }
    [[unroll]] for(uint r=0;r<ROW_TILES;r++) [[unroll]] for(uint q=0;q<COLUMN_TILES;q++) if(r<row_tiles && q<column_tiles) {
        uint t=r*COLUMN_TILES+q, first=(row+r*16)*p.cols+column+q*16;
        if(row+r*16+16<=p.rows) {
            if((p.flags&1)!=0) {
                MATRIX(float,gl_MatrixUseAccumulator) other;
                coopMatLoad(other,z,first,p.cols,gl_CooperativeMatrixLayoutRowMajor);
                c[t]=c[t]+other;
            }
            coopMatStore(c[t],y,first,p.cols,gl_CooperativeMatrixLayoutRowMajor);
            continue;
        }
        // The last rows don't fill a tile, and behind them lies something else.
        coopMatStore(c[t],tile_c,base_c,16,gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared(); subgroupBarrier();
        for(uint j=gl_SubgroupInvocationID;j<256;j+=gl_SubgroupSize) {
            if(row+r*16+j/16<p.rows) {
                uint index=first+j/16*p.cols+j%16;
                y[index]=tile_c[base_c+j]+(((p.flags&1)!=0)?z[index]:0.0);
            }
        }
        subgroupBarrier();
    }
}
#elif defined(ATTENTION)
// Tiled attention with an online softmax; no sequence-squared buffer exists.
// One workgroup owns a tile of consecutive query positions for one query head
// and walks the keys a tile at a time. Each key/value tile is read from global
// memory once into shared memory and then serves every query of the tile.
// `p.inner` threads share one query: each owns eight vec4 slices of the head,
// interleaved so that neighbouring threads touch neighbouring shared words.
// The head is zero-padded to `p.inner`*32 channels; padding adds zeros only.
// Queries, keys and values are read four at a time, so the width of a head and
// the places where values begin have to be multiples of four.
// The first p.cols positions are the same in every sequence and stand there once,
// in the first rows. So a key below p.cols is read from there.
layout(set=0,binding=0,std430) readonly buffer QueryVectors { vec4 x4[]; };
layout(set=0,binding=3,std430) readonly buffer KeyVectors { vec4 z4[]; };
layout(set=0,binding=6,std430) readonly buffer ValueVectors { vec4 v4[]; };
shared vec4 key_tile[512];
shared vec4 value_tile[512];
shared float partial_score[2048];
float key_score(uint key, uint query, uint lanes, float scale) {
    float s=0.0;
    for(uint l=0;l<lanes;l++) s+=partial_score[key*64+query*lanes+l];
    return s*scale;
}
void main() {
    uint t=gl_LocalInvocationID.x;
    uint lanes=p.inner, width=lanes*8;     // threads per query; padded head width in vec4
    uint queries=64/lanes, keys=512/width; // query positions per workgroup; keys per tile
    uint tiles=gl_NumWorkGroups.x/p.heads;
    uint tile=gl_WorkGroupID.x%tiles, head=gl_WorkGroupID.x/tiles;
    uint kh=head/(p.heads/p.kv_heads);
    uint lane=t%lanes, query=t/lanes;
    uint row=((p.flags&2)!=0)?places[p.rows+tile]:tile*queries;
    uint first=places[row]&8191, length=places[row]>>13;
    uint base=row-first; // the row of key k is base+k, or k if all sequences share it
    uint pos=first+query, last=min(first+queries,length)-1;
    bool live=pos<length;
    uint qbase=(base+min(pos,length-1))*p.heads*p.dim+head*p.dim;
    bool causal=(p.flags&1)!=0;
    vec4 q[8], acc[8];
    [[unroll]] for(uint j=0;j<8;j++) {
        uint d=(lane+lanes*j)*4;
        q[j]=(live && d<p.dim)?x4[(qbase+d)/4]:vec4(0.0); acc[j]=vec4(0.0);
    }
    // Key range any query of this tile can see; per-query limits are applied below.
    uint lo=0, hi=length;
    if(causal) hi=last+1;
    if(p.window!=0) { lo=(first>p.window)?first-p.window:0; hi=min(hi,last+p.window+1); }
    float scale=inversesqrt(float(p.dim));
    float maximum=-3.402823466e+38, denominator=0.0;
    for(uint start=lo;start<hi;start+=keys) {
        barrier(); // every thread has finished reading the previous tile
        for(uint e=t;e<keys*width;e+=64) {
            uint key=start+e/width, d=(e%width)*4;
            vec4 kv=vec4(0.0), vv=vec4(0.0);
            if(key<hi && d<p.dim) {
                uint kr=(key<p.cols)?key:base+key, place=kh*p.dim+d;
                kv=z4[(kr*p.kv_heads*p.dim+place)/4];
                vv=v4[(kr*p.stride+p.offset+place)/4];
            }
            key_tile[e]=kv; value_tile[e]=vv;
        }
        memoryBarrierShared(); barrier();
        // Four keys per step give the compiler independent dot-product chains.
        for(uint k=0;k<keys;k+=4) {
            vec4 s=vec4(0.0);
            [[unroll]] for(uint j=0;j<8;j++) {
                uint slot=lane+lanes*j;
                s.x+=dot(q[j],key_tile[k*width+slot]);
                s.y+=dot(q[j],key_tile[(k+1)*width+slot]);
                s.z+=dot(q[j],key_tile[(k+2)*width+slot]);
                s.w+=dot(q[j],key_tile[(k+3)*width+slot]);
            }
            partial_score[k*64+t]=s.x;
            partial_score[(k+1)*64+t]=s.y;
            partial_score[(k+2)*64+t]=s.z;
            partial_score[(k+3)*64+t]=s.w;
        }
        memoryBarrierShared(); barrier();
        uint count=min(keys,hi-start);
        float next=maximum;
        for(uint k=0;k<count;k++) {
            uint key=start+k;
            if(!live || (causal && key>pos)) continue;
            if(p.window!=0 && abs(int(key)-int(pos))>int(p.window)) continue;
            next=max(next,key_score(k,query,lanes,scale));
        }
        float correction=exp(maximum-next);
        denominator*=correction;
        [[unroll]] for(uint j=0;j<8;j++) acc[j]*=correction;
        for(uint k=0;k<count;k++) {
            uint key=start+k;
            if(!live || (causal && key>pos)) continue;
            if(p.window!=0 && abs(int(key)-int(pos))>int(p.window)) continue;
            float probability=exp(key_score(k,query,lanes,scale)-next);
            denominator+=probability;
            [[unroll]] for(uint j=0;j<8;j++) acc[j]+=probability*value_tile[k*width+lane+lanes*j];
        }
        maximum=next;
    }
    if(!live) return;
    [[unroll]] for(uint j=0;j<8;j++) {
        uint d=(lane+lanes*j)*4;
        [[unroll]] for(uint c=0;c<4;c++) if(d+c<p.dim) y[qbase+d+c]=acc[j][c]/max(denominator,1e-30);
    }
}
#elif defined(NORM)
// LayerNorm or RMSNorm, one workgroup to a row of at most 1024 columns. The sums
// go through the columns in order, so that they round the same on every card. One
// thread adds them up, from shared memory that all threads have filled.
shared float row_values[1024];
shared float row_mean, row_scale;
void main() {
    uint i=gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x;
    if(i>=p.rows) return;
    uint base=i*p.cols;
    for(uint k=gl_LocalInvocationID.x;k<p.cols;k+=64) row_values[k]=x[base+k];
    memoryBarrierShared(); barrier();
    if(gl_LocalInvocationID.x==0) {
        float mean=0.0, variance=0.0;
        if(p.flags==0) {
            for(uint k=0;k<p.cols;k++) mean+=row_values[k];
            mean=mean/float(p.cols);
        }
        for(uint k=0;k<p.cols;k++) {float a=row_values[k]-mean; variance+=a*a;}
        row_mean=mean;
        row_scale=inversesqrt(variance/float(p.cols)+p.eps);
    }
    memoryBarrierShared(); barrier();
    for(uint k=gl_LocalInvocationID.x;k<p.cols;k+=64) y[base+k]=(row_values[k]-row_mean)*row_scale*float(w[k]);
}
#else
void main() {
    uint i=(gl_WorkGroupID.y*gl_NumWorkGroups.x+gl_WorkGroupID.x)*64+gl_LocalInvocationID.x;
    if(p.op==0) { // embedding gather
        if(i>=p.rows*p.cols) return;
        y[i]=float(w[uint(ids[i/p.cols])*p.cols+i%p.cols]);
    } else if(p.op==1) { // row-major linear projection; weights are [output,input]
        if(i>=p.rows*p.cols) return;
        uint row=i/p.cols, col=i%p.cols;
        float a=0.0;
        for(uint k=0;k<p.inner;k++) a+=float(float16_t(x[row*p.inner+k]))*float(w[(col+p.offset)*p.inner+k]);
        if((p.flags&1)!=0) a+=z[i];
        y[i]=a;
    } else if(p.op==3) { // residual addition
        if(i<p.rows*p.cols) y[i]=x[i]+z[i];
    } else if(p.op==4) { // GELU-GLU (ModernBERT) or SwiGLU (Qwen3)
        if(i>=p.rows*p.cols) return;
        float a=x[(i/p.cols)*p.stride+i%p.cols];
        float b=(p.flags==0)?x[(i/p.cols)*p.stride+p.cols+i%p.cols]:z[i];
        y[i]=((p.flags==0)?gelu(a):a/(1.0+exp(-a)))*b;
    } else if(p.op==5) { // split-half RoPE, including a slice of fused QKV
        if(i>=p.rows*p.cols) return;
        uint row=i/p.cols, channel=i%p.cols, d=channel%p.dim;
        uint mate=(d<p.dim/2)?channel+p.dim/2:channel-p.dim/2;
        float angle=float(places[row]&8191)*pow(p.theta,-float(d%(p.dim/2))*2.0/float(p.dim));
        y[i]=x[row*p.stride+p.offset+channel]*cos(angle)
            +x[row*p.stride+p.offset+mate]*sin(angle)*((d<p.dim/2)?-1.0:1.0);
    } else if(p.op==7) { // manifest-defined pooling
        if(i>=p.rows*p.cols) return;
        uint batch=i/p.cols, channel=i%p.cols;
        uint from=(p.offset==0)?0:places[p.offset+2*batch], to=(p.offset==0)?p.seq:places[p.offset+2*batch+1];
        float a=0.0;
        if(p.flags==0) a=x[from*p.cols+channel];
        else if(p.flags==1) for(uint row=from;row<to;row++) a+=x[row*p.cols+channel];
        else a=x[(to-1)*p.cols+channel];
        y[i]=(p.flags==1)?a/float(to-from):a;
    } else if(p.op==8) { // dense-head activation
        if(i<p.rows*p.cols) y[i]=gelu(x[i]);
    } else if(p.op==9) { // sigmoid, or yes/no-only softmax
        if(i>=p.rows) return;
        float logit=(p.flags==0)?x[i]:x[i*2]-x[i*2+1];
        y[i]=1.0/(1.0+exp(-logit));
    } else if(p.op==10) { // L2-normalized embedding
        if(i>=p.rows) return;
        float sum=0.0; for(uint k=0;k<p.cols;k++) sum+=x[i*p.cols+k]*x[i*p.cols+k];
        float inverse=inversesqrt(max(sum,1e-30));
        for(uint k=0;k<p.cols;k++) y[i*p.cols+k]=x[i*p.cols+k]*inverse;
    } else if(p.op==11) {
        if(i<p.rows) y[i]=x[i];
    } else if(p.op==12) {
        if(i<p.rows) y[i]=1.0/(1.0+exp(z[i]-x[i]));
    } else if(p.op==13) {
        if(i<p.rows) y[i]=1.0/(1.0+exp(-x[i]-float(w[0])));
    }
}
#endif
