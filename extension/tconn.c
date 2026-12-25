#include <stdlib.h>
#include <string.h>
typedef struct { double d; int n; } N;
static double *D; static int *P; static N *Q; static long cap_n, cap_q;
static long push(long m, double d, int n){
  if(m>=cap_q){cap_q=cap_q?cap_q*2:1<<20;Q=realloc(Q,cap_q*sizeof(N));}
  long i=m; while(i&&Q[(i-1)/2].d>d){Q[i]=Q[(i-1)/2];i=(i-1)/2;} Q[i].d=d;Q[i].n=n; return m+1;}
static long pop(long m, N*t){
  *t=Q[0]; N e=Q[--m]; long i=0; for(;;){long c=2*i+1; if(c>=m)break; if(c+1<m&&Q[c+1].d<Q[c].d)c++; if(Q[c].d>=e.d)break; Q[i]=Q[c]; i=c;} if(m)Q[i]=e; return m;}
/* same search, cells the net already uses carry no penalty, output is global */
int path2(const float*M,const float*H,const unsigned char*O,int L,int FH,int FW,const int*dir,int xl,int xh,int yl,int yh,double pf,double via,int s,int t,int*out,int mx,double wa,double wb){
  int h=yh-yl+1,w=xh-xl+1,hw=h*w; long n=(long)L*hw;
  if(n>cap_n){free(D);free(P);D=malloc(n*sizeof(double));P=malloc(n*sizeof(int));cap_n=n;}
  for(long i=0;i<n;i++)D[i]=1e300;
  long m=0; D[s]=0;P[s]=-1;m=push(m,0,s); N c;
  while(m){ m=pop(m,&c); int u=c.n; if(c.d>D[u])continue; if(u==t)break;
    int z=u/hw,r=u%hw,y=r/w,x=r%w; long gu=((long)z*FH+yl+y)*FW+xl+x;
    float cu=11.0f-M[gu]; if(cu<0||O[gu])cu=0; double ou=(M[gu]<0&&!O[gu])?-M[gu]:0; double hu=(H&&!O[gu])?H[gu]:0;
    for(int k=0;k<4;k++){ int v; double q;
      if(k<2){ if(z==0)continue; int hz=dir[z]==0; long gv;
        if(hz){int x2=x+(k?1:-1); if(x2<0||x2>=w)continue; v=u+(k?1:-1); gv=gu+(k?1:-1);}
        else {int y2=y+(k?1:-1); if(y2<0||y2>=h)continue; v=u+(k?w:-w); gv=gu+(k?FW:-FW);}
        float cv=11.0f-M[gv]; if(cv<0||O[gv])cv=0; double ov=(M[gv]<0&&!O[gv])?-M[gv]:0;
        q=cu+cv+pf*(ou+ov)+hu; if(H&&!O[gv])q+=H[gv]; q=wa*10.0+wb*q;
      } else { int z2=z+(k==3?1:-1); if(z2<0||z2>=L)continue; v=u+(k==3?hw:-hw); q=via; }
      double nd=c.d+q; if(nd<D[v]){D[v]=nd;P[v]=u;m=push(m,nd,v);} } }
  int k=0; if(D[t]>=1e300)return -1; for(int u=t;u!=-1&&k<mx;u=P[u]){int z=u/hw,r=u%hw;out[k++]=(int)(((long)z*FH+yl+r/w)*FW+xl+r%w);} return k;}
