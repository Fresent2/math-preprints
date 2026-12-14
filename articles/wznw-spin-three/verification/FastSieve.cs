// Exact stable-core sieve for the critical pencil, with checked integer arithmetic.
// Compile by csc /checked+ /optimize+ /out:FastSieve.exe FastSieve.cs
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
class JetSieve {
    struct Row : IComparable<Row> {
        public int id,e,s,c,a,b,key,t0,t1,t2;
        public int CompareTo(Row x) {
            int i=key.CompareTo(x.key);return i==0?id.CompareTo(x.id):i;
        }
        public Row Add(int x,int m) {
            Row y=this; int v=Math.Abs(x)*m,l=x*x*m*(m+1);
            y.e+=v; y.s+=v*(x-1); y.c+=v*(x*x-1);
            y.a+=5*v*(x*x*x-1)+6*l*(1-x); y.b+=l;
            return y;
        }
        public Row Finish(int i) {
            Row y=this; y.id=i;y.b+=e*(e-1);
            int r=((a-8*c)%108+108)%108;
            y.key=(s*18+c%18)*108+r;
            return y;
        }
    }
    static int[] x,cost;
    static int[,] count;
    static int ptr,sz,part,mod;
    static Row[] list;
    static StreamWriter file;
    static long pairs,finite,stable,survive;
    static int prime=1000003;
    static long[] inv=new long[300];
    static long[,] tr=new long[200,200],pair=new long[200,200];
    static long[] single=new long[200];
    static bool filter=true; static int h0;
    static int t(int x){return x+100;}
    static long pow(long x,int n){
        long w=1;while(n!=0){if(n%2==1)w=w*x%prime;x=x*x%prime;n/=2;}return w;
    }
    static void Init(int n){
        var f=new List<int>();var g=new List<int>();
        for(int i=1;i<=n;i++){
            f.Add(i+1);g.Add(i);
            if(i>=2){f.Add(1-i);g.Add(i);}
        }
        x=f.ToArray();cost=g.ToArray();
        count=new int[x.Length+1,n+1];count[x.Length,0]=1;
        for(int i=x.Length-1;i>=0;i--)for(int j=0;j<=n;j++)
            count[i,j]=count[i+1,j]+(j<cost[i]?0:count[i,j-cost[i]]);
        for(int i=1;i<inv.Length;i++){
            inv[i]=pow(i,prime-2);if(inv[i]*i%prime!=1)throw new Exception();
        }
        for(int a=-n-1;a<=n+1;a++)if(a!=0){
            long h=0;int r=Math.Abs(a);
            for(int i=1;i<r;i++)h=(h+inv[i]*inv[i])%prime;
            single[t(a)]=(4L*a*r*(a*a*h-(r-1L)*(5*r+2)*inv[3]))%prime;
            pair[t(a),t(a)]=(4L*a*r*(a*a*h-(r-1)))%prime;
            for(int b=-n-1;b<=n+1;b++)if(b!=0&&b!=a){
                long g1=inv[Math.Abs(a-b)];
                tr[t(a),t(b)]=(4L*a*a*Math.Abs(b)*(2*a-b)*g1%prime)*g1%prime;
            }
        }
        for(int a=-n-1;a<=n+1;a++)for(int b=-n-1;b<=n+1;b++)if(a*b!=0&&a!=b)
            pair[t(a),t(b)]=(tr[t(a),t(b)]+tr[t(b),t(a)]-8L*Math.Abs(a*b)*(a+b))%prime;
    }
    static void Gen(int h,int k,Row w){
        if(h==0){
            Row z=w.Finish(ptr++);
            if(((z.s%mod)+mod)%mod==part){
                if(sz==list.Length)Array.Resize(ref list,sz+sz/2+128);
                
                int terms=Decode(h0,z,z1);
                z.t0=(int)Tau(z1,terms,0);
                int y1=(int)Tau(z1,terms,1),y2=(int)Tau(z1,terms,2);
                z.t2=(int)((y2-2L*y1+z.t0)*inv[2]%prime);
                z.t1=y1-z.t0-z.t2;
                list[sz++]=z;
            }
            return;
        }
        for(int i=k;i<x.Length&&cost[i]<=h;i++)
            for(int m=1;m*cost[i]<=h;m++)if(count[i+1,h-m*cost[i]]!=0)
                Gen(h-m*cost[i],i+1,w.Add(x[i],m));
    }
    struct Term { public int a,m; }
    static int Decode(int h,Row w,Term[] z) {
        int j=w.id,k=0;Row y=new Row();
        for(int i=0;i<x.Length&&h>0;i++) {
            int c=cost[i];
            for(int m=1;m*c<=h;m++) {
                int g=count[i+1,h-m*c];
                if(j<g){
                    z[k++]=new Term{a=x[i],m=m};h-=m*c;y=y.Add(x[i],m);break;
                }
                j-=g;
            }
        }
        y=y.Finish(w.id);
        if(h!=0||j!=0||y.s!=w.s||y.c!=w.c||y.e!=w.e||y.a!=w.a||y.b!=w.b)
            throw new Exception("decode");
        return k;
    }
    static long Tau(Term[] z,int k,int m1){
        z[k]=new Term{a=1,m=m1};
        long s=0;
        for(int i=0;i<=k;i++){
            int a=t(z[i].a);long m=z[i].m,mm=m*(m-1)/2%prime;
            s=(s+m*single[a]+mm*pair[a,a])%prime;
            for(int j=0;j<i;j++){
                int b=t(z[j].a);long l=z[j].m;
                s=(s+m*l%prime*pair[a,b]+mm*l%prime*tr[a,b]+l*(l-1)/2*m%prime*tr[b,a])%prime;
            }
        }
        return s;
    }
    static Term[] z1=new Term[100],z2=new Term[100];
    static string Expand(Term[] z,int k){
        var w=new List<int>();
        for(int i=0;i<k;i++)for(int j=0;j<z[i].m;j++)w.Add(z[i].a);
        return string.Join(",",w);
    }
    static void Compare(int h,Row x,Row y){
        pairs++;
        int e=x.e-y.e,a=x.a-y.a,b=x.b-y.b;
        int d=-1;int lo=Math.Max(h,Math.Max(x.e,y.e));
        if(e!=0){
            int u=6*b-a;
            if(u%(12*e)!=0)return;
            d=u/(12*e);
            if(d<lo)return;
            finite++;
        } else {
            if(a!=6*b)return;
            stable++;
        }
        
        if(filter){
            if(d!=-1){
                long m=d-x.e,n=d-y.e;
                long tf=x.t0-y.t0+(x.t1+x.t2*m%prime)*m-(y.t1+y.t2*n%prime)*n;
                if(tf%prime!=0)return;
            } else {
                long A=x.t2-y.t2,B=x.t1-y.t1,C=x.t0-y.t0;
                long L=((B*B-4L*A*C)%prime+prime)%prime;
                if(pow(L,(prime-1)/2)==prime-1)return;
                if(A%prime==0&&B%prime==0&&C%prime!=0)return;
            }
        }
        int k=Decode(h,x,z1),l=Decode(h,y,z2);
        if(filter&&d!=-1&&(Tau(z1,k,d-x.e)-Tau(z2,l,d-y.e))%prime!=0)throw new Exception("polynomial");
        survive++;
        file.WriteLine("{0}\t{1}\t{2}\t{3}\t{4}",h,d,lo,Expand(z1,k),Expand(z2,l));
    }
    static void Run(int h){
        Stopwatch sw=Stopwatch.StartNew();
        int n=count[0,h];h0=h;
        mod=1+n/3000000;
        list=new Row[n/mod*11/10+100];
        pairs=stable=finite=survive=0;
        int total=0;
        for(part=0;part<mod;part++){
            ptr=0;sz=0;Gen(h,0,new Row());
            if(ptr!=n)throw new Exception("count");
            total+=sz;Array.Sort(list,0,sz);
            for(int i=0;i<sz;i++){
                Row w=list[i];
                for(int j=i+1;j<sz&&list[j].key==w.key;j++)
                    Compare(h,w,list[j]);
            }
        }
        if(total!=n)throw new Exception("partition");
        list=null;file.Flush();
        Console.WriteLine("{0} {1} {2} {3} {4} {5} {6}",h,n,pairs,finite,stable,survive,sw.ElapsedMilliseconds);
    }
    static void Main(string[] a){
        int lo=int.Parse(a[0]),n=int.Parse(a[1]);
        if(n>60||lo<0||lo>n)throw new Exception("range");
        filter=a.Length<4; Init(n);
        Console.WriteLine("modular test of isolated solutions and discriminants {0}, p={1}",filter,prime);
        Console.WriteLine("h cores pairs isolated families residual milliseconds");
        using(file=new StreamWriter(a[2])){
            for(int h=lo;h<=n;h++)Run(h);
        }
    }
}
