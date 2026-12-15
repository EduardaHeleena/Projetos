#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
void layernorm_forward(float* out, float* mean, float* rstd,
                       float* inp, float* weight, float* bias,
                       int B, int T, int C) {
    // reference: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
    // both inp and out are (B,T,C) of the activations
    // mean and rstd are (B,T) buffers, to be used later in backward pass
    // at each position (b,t) of the input, the C-dimensional vector
    // of activations gets normalized, then scaled and shifted
    float eps = 1e-5f;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // seek to the input position inp[b,t,:]
            float* x = inp + b * T * C + t * C;
            // calculate the mean
            float m = 0.0f;
            for (int i = 0; i < C; i++) {
                m += x[i];
            }
            m = m/C;
            // calculate the variance (without any bias correction)
            float v = 0.0f;
            for (int i = 0; i < C; i++) {
                float xshift = x[i] - m;
                v += xshift * xshift;
            }
            v = v/C;
            // calculate the rstd (reciprocal standard deviation)
            float s = 1.0f / sqrtf(v + eps);
            // seek to the output position in out[b,t,:]
            float* out_bt = out + b * T * C + t * C;
            for (int i = 0; i < C; i++) {
                float n = (s * (x[i] - m)); // normalize
                float o = n * weight[i] + bias[i]; // scale and shift
                out_bt[i] = o; // write
            }
            // cache the mean and rstd for the backward pass later
            mean[b * T + t] = m;
            rstd[b * T + t] = s;
        }
    }
}
void layernorm_omp(float* out, float* mean, float* rstd,
                       float* inp, float* weight, float* bias,
                       int B, int T, int C) {
    // reference: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
    // both inp and out are (B,T,C) of the activations
    // mean and rstd are (B,T) buffers, to be used later in backward pass
    // at each position (b,t) of the input, the C-dimensional vector
    // of activations gets normalized, then scaled and shifted
    float eps = 1e-5f;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // seek to the input position inp[b,t,:]
            float* x = inp + b * T * C + t * C;
            // calculate the mean
            float m = 0.0f;
            for (int i = 0; i < C; i++) {
                m += x[i];
            }
            m = m/C;
            // calculate the variance (without any bias correction)
            float v = 0.0f;
            for (int i = 0; i < C; i++) {
                float xshift = x[i] - m;
                v += xshift * xshift;
            }
            v = v/C;
            // calculate the rstd (reciprocal standard deviation)
            float s = 1.0f / sqrtf(v + eps);
            // seek to the output position in out[b,t,:]
            float* out_bt = out + b * T * C + t * C;
            for (int i = 0; i < C; i++) {
                float n = (s * (x[i] - m)); // normalize
                float o = n * weight[i] + bias[i]; // scale and shift
                out_bt[i] = o; // write
            }
            // cache the mean and rstd for the backward pass later
            mean[b * T + t] = m;
            rstd[b * T + t] = s;
        }
    }
}

#define B 4
#define T 128
#define C 768
#define N (B*T*C)
float x[N],w[C],bias[C],ref[N],out[N],m0[B*T],s0[B*T],m1[B*T],s1[B*T];
int compare(float *a,float *b,int n){
 float max=0; int ok=1;
 for(int i=0;i<n;i++){float e=fabsf(a[i]-b[i]); if(!isfinite(b[i]) || e>1e-5f+1e-5f*fabsf(a[i])) ok=0; if(e>max)max=e;}
 printf("erro max=%g; %s\n",max,ok?"OK":"FALHA"); return ok;
}
int main(){
 for(int i=0;i<N;i++) x[i]=sinf(i*.013f)+.1f*cosf(i*.007f);
 for(int i=0;i<C;i++){w[i]=1.f+.01f*(i%7);bias[i]=.02f*(i%5);}
 omp_set_dynamic(0);
 double start=omp_get_wtime();
 for(int r=0;r<30;r++)layernorm_forward(ref,m0,s0,x,w,bias,B,T,C);
 double ts=(omp_get_wtime()-start)/30;
 printf("sequencial: %.6f s\n",ts);
 for(int p=1;p<=4;p*=2){
 omp_set_num_threads(p); int actual=0;
 #pragma omp parallel
 { 
 #pragma omp single
 actual=omp_get_num_threads();
 }
 layernorm_omp(out,m1,s1,x,w,bias,B,T,C);
 start=omp_get_wtime();
 for(int r=0;r<30;r++)layernorm_omp(out,m1,s1,x,w,bias,B,T,C);
 double tp=(omp_get_wtime()-start)/30;
 printf("threads solicitadas=%d reais=%d tempo=%.6f speedup=%.3f\n",p,actual,tp,ts/tp);
 if(!(compare(ref,out,N)&compare(m0,m1,B*T)&compare(s0,s1,B*T)))return 1;
 } return 0;
}
