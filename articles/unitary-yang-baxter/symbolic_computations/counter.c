/* Optional direct backtracking evaluator for finite conjugation colourings.
 * No floating point arithmetic or approximate pruning is used.
 * All group labels are in [0,q). Operations are planned in Python.
 * This file is used only with trusted, internally checked data.
 */
#include <stdint.h>
#include <limits.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef struct {
    int q, r, nreps, steps, ncross;
    const int16_t *L, *inv, *H, *fibre;
    const int32_t *offsets, *ops, *cross, *reps;
    const int64_t *weights;
    int64_t *hist;
    int error;
} Problem;

static void solve(Problem *p, int *x, int k, int seeds, int64_t w) {
    const int q=p->q;
    for (; k<p->steps; ++k) {
        const int32_t *m=p->ops+4*k;
        int o=m[1], a=m[2], b=m[3];
        switch(m[0]) {
        case 0: /* The first seed is fixed by a transitive group action. */
            if (!seeds) {
                x[o]=0;
                seeds++;
                break;
            }
            if (seeds==1) {
                for(int j=0;j<p->nreps;++j) {
                    x[o]=p->reps[j];
                    solve(p,x,k+1,2,w*p->weights[j]);
                }
            } else {
                for(int t=0;t<q;++t) {
                    x[o]=t;
                    solve(p,x,k+1,seeds+1,w);
                }
            }
            return;
        case 1: x[b]=p->L[x[o]*q+x[a]];break;
        case 2: x[a]=p->inv[x[o]*q+x[b]];break;
        case 3: if(p->L[x[o]*q+x[a]]!=x[b]) return;break;
        case 4: {
            int t=(q+1)*x[a]+x[b];
            int begin=p->offsets[t],end=p->offsets[t+1],base=q*x[a];
            if(end==begin+1) {x[o]=p->fibre[base+begin];break;}
            for(int j=begin;j<end;++j) {
                x[o]=p->fibre[base+j];
                solve(p,x,k+1,seeds,w);
            }
            return;
        }
        default:p->error=1;return;
        }
    }
    int value=0;
    if(p->r>1) {
        for(int k=0;k<p->ncross;++k) {
            const int32_t *t=p->cross+3*k;
            value+=t[2]*p->H[q*x[t[0]]+x[t[1]]];
        }
        value=(value%p->r+p->r)%p->r;
    }
    if(p->hist[value]>INT64_MAX-w) {p->error=2;return;}
    p->hist[value]+=w;
}

EXPORT int evaluate(int q,int r,int nreps,int steps,int ncross,
    const int16_t *L,const int16_t *inv,const int16_t *H,const int16_t *fibre,
    const int32_t *offsets,const int32_t *ops,const int32_t *cross,
    const int32_t *reps,const int64_t *weights,int64_t *hist) {
    int x[256]={0};
    if (q<1||q>32767||r<1||r>32767||ncross<0||ncross>256||steps<1||steps>512)
        return -1;
    Problem p={q,r,nreps,steps,ncross,L,inv,H,fibre,offsets,ops,cross,reps,weights,hist,0};
    solve(&p,x,0,0,q);
    return p.error;
}
