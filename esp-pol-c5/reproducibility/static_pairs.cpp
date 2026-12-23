// Double precision water postprocessing on saved coordinates. No integration.
#include <algorithm>
#include <cmath>
struct V {double x,y,z;};
struct M {V r[3];};
static_assert(sizeof(M)==9*sizeof(double), "dense 3x3 matrices required");
inline V operator+(V u,V v){return {u.x+v.x,u.y+v.y,u.z+v.z};}
inline V operator-(V u,V v){return {u.x-v.x,u.y-v.y,u.z-v.z};}
inline V operator*(double s,V u){return {s*u.x,s*u.y,s*u.z};}
inline double dot(V u,V v){return u.x*v.x+u.y*v.y+u.z*v.z;}
inline V mv(const M& a,V u){return {dot(a.r[0],u),dot(a.r[1],u),dot(a.r[2],u)};}
inline double inner(const M& a,const M& b){return dot(a.r[0],b.r[0])+dot(a.r[1],b.r[1])+dot(a.r[2],b.r[2]);}
inline M outer(V u,V v){return {{u.x*v,u.y*v,u.z*v}};}
inline M operator+(M u,const M& v){for(int k=0;k<3;k++) u.r[k]=u.r[k]+v.r[k];return u;}
inline M operator*(double f,M u){for(V& r:u.r)r=f*r;return u;}
inline M sym(V u,V v){return outer(u,v)+outer(v,u);}
struct Link {int i,j;};
struct Tensor {V r; double a,b;};
static_assert(sizeof(Link)==8 && sizeof(Tensor)==40,"check structure packing");
inline V image(V u,double L){
    return {u.x-L*std::nearbyint(u.x/L),u.y-L*std::nearbyint(u.y/L),u.z-L*std::nearbyint(u.z/L)};
}
extern "C" void polar(int count,const Link *ij,const Tensor *pair,const V *dip,V *out){
    for(int t=0;t<count;t++){
        auto [i,j]=ij[t];auto [r,a,b]=pair[t];
        out[i]=out[i]+((-a)*dip[j]+(b*dot(dip[j],r))*r);
        out[j]=out[j]+((-a)*dip[i]+(b*dot(dip[i],r))*r);
    }
}
// Antisymmetric force from the four charge, dipole and quadrupole contractions.
// Quadrupole traces are zero. The dipole term includes the induced dipole when specified.
inline V fixed(V r,double qi,double qj,V di,V dj,const M& I,const M& J,const double *b){
    V u=mv(I,r),v=mv(J,r);
    double a=dot(di,r),c=dot(dj,r),g=dot(r,u),h=dot(r,v);
    double t1=qi*c-qj*a+dot(di,dj);
    double t2=qi*h+qj*g-a*c+2*(dot(di,v)-dot(dj,u)+inner(I,J));
    double t3=c*g-a*h-4*dot(u,v);
    V d1=qi*dj-qj*di;
    V d2=2*(qi*v+qj*u+mv(J,di)-mv(I,dj))-(c*di+a*dj);
    V d3=g*dj-h*di+2*(c*u-a*v)-4*(mv(I,v)+mv(J,u));
    V d4=2*(g*v+h*u);
    return (b[0]*qi*qj+b[1]*t1+b[2]*t2+b[3]*t3+b[4]*g*h)*r-(b[0]*d1+b[1]*d2+b[2]*d3+b[3]*d4);
}
inline void target(V r,double q,V d,const M& Q,V mu,const double *p,const double *c,V& field,M& H){
    V v=mv(Q,r);
    double a=dot(d,r),b=dot(mu,r),h=dot(v,r);
    field=field+(p[0]*q+p[1]*a+p[2]*h+c[1]*b)*r-p[0]*d-2*p[1]*v-c[0]*mu;
    // Isotropic terms do no work on orientations of traceless moments.
    H=H+(p[1]*q+p[2]*a+p[3]*h+c[2]*b)*outer(r,r)+2*p[1]*Q+
        (-1.)*sym(r,p[1]*d+2*p[2]*v+c[1]*mu);
}
extern "C" void pairs(int count,const Link *ij,double L,double cutoff,const V *x,const double *q,const V *d,const M *Q,
                      const double *damp,const double *table,int K,Tensor *pair,V *out,const V *mu,V *force,M *H){
    for(int t=0;t<count;t++){
        auto [i,j]=ij[t];
        V r=image(x[i]-x[j],L);
        double rr=dot(r,r),length=std::sqrt(rr),inv=1/rr;
        double z=length*(K/cutoff);
        int cell=std::min(K-1,int(z));
        double u=z-cell;
        double w[4]={-u*(u-1)*(u-2)/6,(u+1)*(u-1)*(u-2)/2,-(u+1)*u*(u-2)/2,(u+1)*u*(u-1)/6};
        const double *a=table+5*cell;
        bool intra=i/3==j/3;
        double y=length/(damp[i]*damp[j]),tau=.39*y*y*y;
        double ex=tau<45?std::exp(-tau):0;
        double s[5]={1,1+tau,1+tau+.6*tau*tau,1+tau+tau*tau*(18+9*tau)/35,0};
        double bare=1/length,p[5],c[5],diff[5];
        for(int m=0;m<(mu?5:3);m++){
            bare*=(2*m+1)*inv;
            double far=w[0]*a[m]+w[1]*a[5+m]+w[2]*a[10+m]+w[3]*a[15+m];
            p[m]=(intra?0:bare)-far;
            c[m]=p[m]-(intra?0:bare*ex*s[m]);
            diff[m]=p[m]-c[m];
        }
        if(!mu){
            auto field=[&](V v,int k){
                V h=mv(Q[k],v);
                return (c[0]*q[k]+c[1]*dot(d[k],v)+c[2]*dot(v,h))*v-c[0]*d[k]-2*c[1]*h;
            };
            out[i]=out[i]+field(r,j);out[j]=out[j]+field((-1.)*r,i);
            if(intra){
                c[0]+=inv/length*(1-ex);
                c[1]+=3*inv*inv/length*(1-ex*(1+tau));
            }
            pair[t]={r,c[0],c[1]};
        }else{
            V f=fixed(r,q[i],q[j],d[i]+mu[i],d[j]+mu[j],Q[i],Q[j],c);
            if(!intra && ex>0)
                f=f+fixed(r,q[i],q[j],d[i],d[j],Q[i],Q[j],diff);
            if(intra){
                // Intra-water permanent moments are excluded. Mutual induced interactions remain.
                double b2=3*inv*inv/length*(1-ex*(1+tau)),b3=15*inv*inv*inv/length*(1-ex*s[2]);
                double a1=dot(mu[i],r),a2=dot(mu[j],r);
                f=f+(b2*dot(mu[i],mu[j])-b3*a1*a2)*r+b2*(a2*mu[i]+a1*mu[j]);
            }
            force[i]=force[i]+f;force[j]=force[j]-f;
            target(r,q[j],d[j],Q[j],mu[j],p,c,out[i],H[i]);
            target((-1.)*r,q[i],d[i],Q[i],mu[i],p,c,out[j],H[j]);
        }
    }
}
// Tensor-product deposit or interpolation of the potential and its derivatives.
// The last index of w contains W, W', W'', W''' in physical units.
struct Jet {double a,b,c,d;};
extern "C" void transfer(int n,int N,int P,const int *id,const Jet *w,const double *q,const V *d,
                         const M *Q,double *grid,V *field,V *force,M *hessian){
    for(int u=0;u<n;u++){
        V f{},E{}; M H{};
        int first=3*P*u;
        for(int i=first;i<first+P;i++){
            Jet x=w[i];
            for(int j=first+P;j<first+2*P;j++){
                Jet y=w[j];
                int base=(id[i]*N+id[j])*N;
                double a=x.a*y.a,b=x.b*y.a,c=x.a*y.b;
                if(field==nullptr){
                    double v0=d[u].x*b+d[u].y*c,v1=d[u].z*a,v2=0;
                    if(Q){
                        auto &R=Q[u].r;
                        v0+=q[u]*a+R[0].x*x.c*y.a+R[1].y*x.a*y.c+2*R[0].y*x.b*y.b;
                        v1+=2*(R[0].z*b+R[1].z*c);
                        v2=R[2].z*a;
                    }
                    for(int k=first+2*P;k<first+3*P;k++){
                        const Jet &z=w[k];
                        grid[base+id[k]]+=v0*z.a+v1*z.b+v2*z.c;
                    }
                }else{
                    double g=0,h=0,m=0,l=0;
                    for(int k=first+2*P;k<first+3*P;k++){
                        const Jet &z=w[k];double phi=grid[base+id[k]];
                        g+=phi*z.a; h+=phi*z.b;
                        if(force){m+=phi*z.c;l+=phi*z.d;}
                    }
                    E=E-V{b*g,c*g,a*h};
                    if(force){
                        double xx=x.c*y.a,yy=x.a*y.c,xy=x.b*y.b;
                        M t={{V{xx*g,xy*g,b*h},V{xy*g,yy*g,c*h},V{b*h,c*h,a*m}}};
                        H=H+t;
                        auto &R=Q[u].r;
                        f=f-mv(t,d[u])-V{
                          g*(R[0].x*x.d*y.a+2*R[0].y*x.c*y.b+R[1].y*x.b*y.c)+2*h*(R[0].z*xx+R[1].z*xy)+R[2].z*b*m,
                          g*(R[0].x*x.c*y.b+2*R[0].y*x.b*y.c+R[1].y*x.a*y.d)+2*h*(R[0].z*xy+R[1].z*yy)+R[2].z*c*m,
                          h*(R[0].x*xx+2*R[0].y*xy+R[1].y*yy)+2*m*(R[0].z*b+R[1].z*c)+R[2].z*a*l};
                    }
                }
            }
        }
        if(field)field[u]=E;
        if(force){force[u]=f+q[u]*E; hessian[u]=H;}
    }
}
// Energy at fixed dipoles for verification. Constants independent of positions
// (including rotationally invariant self terms) cancel from the difference.
extern "C" double energy(int count,const Link *ij,double L,double cutoff,const V *x,const double *q,const V *d,
                         const M *Q,const double *damp,const double *table,int K,const V *mu){
    double sum=0,tail=0;
    for(int t=0;t<count;t++){
        auto [i,j]=ij[t];
        V r=image(x[i]-x[j],L);
        double rr=dot(r,r),length=std::sqrt(rr),inv=1/rr;
        double z=length*(K/cutoff);
        int cell=std::min(K-1,int(z));
        double u=z-cell;
        double w[4]={-u*(u-1)*(u-2)/6,(u+1)*(u-1)*(u-2)/2,-(u+1)*u*(u-2)/2,(u+1)*u*(u-1)/6};
        const double *a=table+5*cell;
        bool intra=i/3==j/3;
        double y=length/(damp[i]*damp[j]),tau=.39*y*y*y;
        double ex=tau<45?std::exp(-tau):0;
        double s[5]={0,1,1+tau,1+tau+.6*tau*tau,0};
        double bare=1/length,p[5],c[5];
        for(int m=0;m<5;m++){
            if(m>0)bare*=(2*m-1)*inv;
            double far=w[0]*a[m]+w[1]*a[5+m]+w[2]*a[10+m]+w[3]*a[15+m];
            p[m]=(intra?0:bare)-far;
            c[m]=p[m]-(intra?0:bare*ex*s[m]);
        }
        V v=mv(Q[i],r),h=mv(Q[j],r);
        double vi=dot(r,v),vj=dot(r,h);
        double ai=dot(d[i],r),aj=dot(d[j],r),bi=dot(mu[i],r),bj=dot(mu[j],r);
        double vpp=p[0]*q[i]*q[j]+p[1]*(q[i]*aj-q[j]*ai+dot(d[i],d[j]))
               +p[2]*(q[i]*vj+q[j]*vi-ai*aj+2*(dot(d[i],h)-dot(d[j],v)+inner(Q[i],Q[j])))
               +p[3]*(aj*vi-ai*vj-4*dot(v,h))+p[4]*vi*vj;
        double vpu=c[1]*(q[i]*bj-q[j]*bi+dot(d[i],mu[j])+dot(mu[i],d[j]))
               +c[2]*(-ai*bj-aj*bi+2*(dot(mu[i],h)-dot(mu[j],v)))+c[3]*(bj*vi-bi*vj);
        if(intra){
            c[1]+=inv/length*(1-ex);
            c[2]+=3*inv*inv/length*(1-ex*(1+tau));
        }
        double vuu=c[1]*dot(mu[i],mu[j])-c[2]*bi*bj;
        double step=(vpp+vpu+vuu)-tail, temp=sum+step;
        tail=(temp-sum)-step;sum=temp;
    }
    return sum;
}
