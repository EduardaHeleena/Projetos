#include <math.h>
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

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define CK(x) do{cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(1);}}while(0)
__global__ void norm(float *out,float *mean,float *rstd,const float *x,const float *w,const float *bias,int rows,int C){
 int row=blockIdx.x*blockDim.x+threadIdx.x;
 if(row>=rows)return;
 int base=row*C; float m=0,v=0;
 for(int i=0;i<C;i++)m+=x[base+i]; m/=C;
 for(int i=0;i<C;i++){float d=x[base+i]-m;v+=d*d;} v/=C;
 float s=1.f/sqrtf(v+1e-5f);
 for(int i=0;i<C;i++)out[base+i]=(x[base+i]-m)*s*w[i]+bias[i];
 mean[row]=m;rstd[row]=s;
}

__global__ void norm_v2(
    float *out,
    float *mean,
    float *rstd,
    const float *x,
    const float *w,
    const float *bias,
    int rows,
    int C
) {
    // Identificacao do token e da thread
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int base = row * C;

    if (row >= rows)
        return;

    // Memoria compartilhada entre as threads
    __shared__ float parcial[128];
    __shared__ float media;
    __shared__ float desvio;

    // ETAPA 1: Soma parcial dos canais
    float soma = 0.0f;

    for (int i = tid; i < C; i += blockDim.x) {
        soma += x[base + i];
    }

    parcial[tid] = soma;

    __syncthreads();

    // ETAPA 2: Reducao paralela para calcular a media
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2) {

        if (tid < stride) {
            parcial[tid] += parcial[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0) {
        media = parcial[0] / C;
        mean[row] = media;
    }

    __syncthreads();

    // ETAPA 3: Calculo parcial da variancia
    float variancia = 0.0f;

    for (int i = tid; i < C; i += blockDim.x) {
        float d = x[base + i] - media;
        variancia += d * d;
    }

    parcial[tid] = variancia;

    __syncthreads();

    // ETAPA 4: Reducao paralela da variancia
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2) {

        if (tid < stride) {
            parcial[tid] += parcial[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0) {
        desvio = 1.0f / sqrtf(
            parcial[0] / C + 1e-5f
        );

        rstd[row] = desvio;
    }

    __syncthreads();

    // ETAPA 5: Normalizacao paralela dos canais
    for (int i = tid; i < C; i += blockDim.x) {

        float n = (x[base + i] - media) * desvio;

        out[base + i] = n * w[i] + bias[i];
    }
}

#define B 4
#define T 128
#define C 768
#define N (B*T*C)
float x[N],w[C],bias[C],ref[N],out[N],m0[B*T],s0[B*T],m1[B*T],s1[B*T];
float *upload(float *p,int n){float *d;CK(cudaMalloc((void**)&d,n*sizeof(float)));CK(cudaMemcpy(d,p,n*sizeof(float),cudaMemcpyHostToDevice));return d;}
int compare(float *a,float *b,int n){float max=0;int ok=1;for(int i=0;i<n;i++){float e=fabsf(a[i]-b[i]);if(!isfinite(b[i])||e>1e-5f+1e-5f*fabsf(a[i]))ok=0;if(e>max)max=e;}printf("erro max=%g %s\n",max,ok?"OK":"FALHA");return ok;}
int main(){
 for(int i=0;i<N;i++)x[i]=sinf(i*.013f)+.1f*cosf(i*.007f);
 for(int i=0;i<C;i++){w[i]=1.f+.01f*(i%7);bias[i]=.02f*(i%5);}
 layernorm_forward(ref,m0,s0,x,w,bias,B,T,C);
 float *dx=upload(x,N),*dw=upload(w,C),*db=upload(bias,C),*dy,*dm,*ds;
 CK(cudaMalloc((void**)&dy,N*sizeof(float)));CK(cudaMalloc((void**)&dm,B*T*sizeof(float)));CK(cudaMalloc((void**)&ds,B*T*sizeof(float)));
 int threads=128,blocks=B*T;
 norm_v2<<<blocks,threads>>>(dy,dm,ds,dx,dw,db,B*T,C);CK(cudaGetLastError());CK(cudaDeviceSynchronize());
 CK(cudaMemcpy(out,dy,N*sizeof(float),cudaMemcpyDeviceToHost));CK(cudaMemcpy(m1,dm,B*T*sizeof(float),cudaMemcpyDeviceToHost));CK(cudaMemcpy(s1,ds,B*T*sizeof(float),cudaMemcpyDeviceToHost));
 int ok=compare(ref,out,N)&compare(m0,m1,B*T)&compare(s0,s1,B*T);
 
const int warmup = 20;
const int repeticoes = 1000;
const int rodadas = 5;

cudaEvent_t inicio, fim;

CK(cudaEventCreate(&inicio));
CK(cudaEventCreate(&fim));

for (int rodada = 0; rodada < rodadas; rodada++) {

    for (int k = 0; k < 2; k++) {

        // Alterna a ordem das versoes entre as rodadas
        int versao = (rodada + k) % 2;

        // Aquecimento da GPU
        for (int i = 0; i < warmup; i++) {

            if (versao == 0) {
                norm<<<4,128>>>(
                    dy,dm,ds,dx,dw,db,B*T,C
                );
            } else {
                norm_v2<<<512,128>>>(
                    dy,dm,ds,dx,dw,db,B*T,C
                );
            }
        }

        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        // Inicio da medicao
        CK(cudaEventRecord(inicio));

        for (int i = 0; i < repeticoes; i++) {

            if (versao == 0) {
                norm<<<4,128>>>(
                    dy,dm,ds,dx,dw,db,B*T,C
                );
            } else {
                norm_v2<<<512,128>>>(
                    dy,dm,ds,dx,dw,db,B*T,C
                );
            }
        }

        CK(cudaGetLastError());

        // Fim da medicao
        CK(cudaEventRecord(fim));
        CK(cudaEventSynchronize(fim));

        float tempo = 0.0f;

        CK(cudaEventElapsedTime(
            &tempo, inicio, fim
        ));

        printf(
            "Rodada %d | CUDA V%d | %.9f ms\n",
            rodada + 1,
            versao + 1,
            tempo / repeticoes
        );
    }
}

CK(cudaEventDestroy(inicio));
CK(cudaEventDestroy(fim));

cudaFree(dx);cudaFree(dw);cudaFree(db);cudaFree(dy);cudaFree(dm);cudaFree(ds);return !ok;
}
