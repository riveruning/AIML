import java.util.*;

// Offline search on public training kitchens only. JDK 17+, no libraries.
// A layer represents one simultaneous tick. Collapse equivalent facings
// (facing another floor square has no effect on a subsequent interaction).
public class JointSearch {
    static final int INF=200, N=512;
    int w,h,n,numPots,nc;
    int[] dx={0,0,1,-1}, dy={-1,1,0,0};
    int[][] cell=new int[16][16];
    int[] xx=new int[N], yy=new int[N], target=new int[N];
    int[][] walk=new int[N][6], mask=new int[N][4], dist=new int[N][N];
    int[][] near=new int[N][8];
    int[][][] stands=new int[16][16][];
    int[][] which=new int[16][16];
    int[] cx=new int[17],cy=new int[17];
    int[][] fromCounter=new int[17][8];
    String[] grid;
    int a0,b0,width,variant;
    double looseOnion=2.6,load=2.4,speed=0.15,plate=2.0,decay=0.08;
    static int kind(char c) {
        return switch(c){case 'O'->1;case 'B'->2;case 'X'->3;case 'P'->4;default->0;};
    }
    JointSearch(String[] args) {
        width=Integer.parseInt(args[0]);
        variant=Integer.parseInt(args[1]);
        if(variant>=10){
            Random rng=new Random(variant*511L);
            looseOnion=1.5+2.1*rng.nextDouble();
            load=0.9+2.4*rng.nextDouble();
            speed=0.055+0.25*rng.nextDouble();
            plate=1.45+2.6*rng.nextDouble();
            decay=0.18*rng.nextDouble();
        }
        grid=Arrays.copyOfRange(args,6,args.length);
        w=grid[0].length(); h=grid.length;
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            if(grid[y].charAt(x)==' ') {
                cell[y][x]=++n; xx[n]=x; yy[n]=y;
            }
        }
        a0=cell[Integer.parseInt(args[3])][Integer.parseInt(args[2])]*5;
        b0=cell[Integer.parseInt(args[5])][Integer.parseInt(args[4])]*5;
        for (int u=1;u<=n;u++) {
            Arrays.fill(dist[u],INF); dist[u][u]=0;
            for(int d=0;d<4;d++) {
                int v=cell[yy[u]+dy[d]][xx[u]+dx[d]];
                if(v!=0) dist[u][v]=1;
            }
        }
        for(int k=1;k<=n;k++) for(int i=1;i<=n;i++) for(int j=1;j<=n;j++)
            dist[i][j]=Math.min(dist[i][j],dist[i][k]+dist[k][j]);
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            if(cell[y][x]!=0) continue;
            int[] adj=new int[4];int count=0,sep=0;
            for(int d=0;d<4;d++){
                int i=x-dx[d],j=y-dy[d];
                if(i>=0&&j>=0&&j<h&&i<w&&cell[j][i]>0){
                    int u=cell[j][i];
                    for(int k=0;k<count;k++)sep=Math.max(sep,dist[adj[k]][u]);
                    adj[count++]=u;
                }
            }
            stands[y][x]=Arrays.copyOf(adj,count);
            int t=kind(grid[y].charAt(x));
            if(t==4)t+=numPots++;
            if(t==0&&sep>=4&&nc<16 && (variant<10 || variant%5!=0 || sep>=INF)) {
                t=8+nc; cx[nc]=x; cy[nc]=y; nc++;
            }
            which[y][x]=t;
        }
        if(numPots>2||n>99) throw new IllegalArgumentException();
        for(int l=5;l<5*(n+1);l++){
            int u=l/5,face=l%5,tt=0;
            if(face!=4) tt=which[yy[u]+dy[face]][xx[u]+dx[face]];
            target[l]=tt;
            Arrays.fill(near[l],INF);
            for(int y=0;y<h;y++)for(int x=0;x<w;x++) {
                int t=which[y][x];
                if(t>0&&t<8)
                    for(int v:stands[y][x]) near[l][t]=Math.min(near[l][t],dist[u][v]+(tt==t?0:1));
            }
            near[l][6]=Math.min(near[l][4],near[l][5]);
            for(int i=0;i<4;i++){
                int avail=16;
                for(int d=0;d<4;d++){
                    int x=xx[u]+dx[d],y=yy[u]+dy[d],v=cell[y][x],t=which[y][x];
                    walk[l][d]=(v>0?v*5+4:u*5+d);
                    if(v!=0 || (d!=face&&use(t,i))) avail|=1<<d;
                }
                walk[l][4]=walk[l][5]=l;
                if(use(tt,i))avail|=32;
                mask[l][i]=avail;
            }
        }
        if(target[a0]==0)a0=a0/5*5+4;
        if(target[b0]==0)b0=b0/5*5+4;
        for(int c=0;c<nc;c++){
            Arrays.fill(fromCounter[c],INF);
            for(int u:stands[cy[c]][cx[c]]) for(int t=1;t<=6;t++)
                fromCounter[c][t]=Math.min(fromCounter[c][t],near[5*u+4][t]);
        }
    }
    static boolean use(int t,int inv){
        return switch(t) {case 0->false;case 1,2->inv==0;case 3->inv==3;
                           case 4,5->inv==1||inv==2;default->true;};
    }
    // Packed state holds both oriented positions, inventories, pots and
    // up to 16 bridge counters. Score and backpointers live outside it.
    static long pack(int a,int b,int x,int y,int p,int q,int items){
        return a | b<<9 | x<<18 | y<<20 | p<<22 | (long)q<<27 | ((long)items<<32);
    }
    static long hash(long z){
        z=(z^(z>>>33))*0xff51afd7ed558ccdL;
        return z^(z>>>32);
    }
    static double pot(int t){
        return t>20?(23-t)*4.35:13.85+(20-t)*0.17;
    }
    double progress(int pos,int inv,int p,int q,int active,int loose,boolean second) {
        int[] d=near[pos];
        if(inv==3)return 19.45-0.15*Math.min(15,d[3]);
        if(inv==1){
            int r=Math.min(p>20?d[4]:INF,q>20?d[5]:INF);
            if(r==INF)r=d[6];
            if(variant>=10&&p<=20&&(q<=20||numPots==1)&&loose>0)return 0.25;
            return load-speed*Math.min(10,r) + (r==INF && loose<2?0.7:0);
        }
        if(inv==2){
            int r=Math.min(p<=20?d[4]:INF,q<=20?d[5]:INF);
            int left=Math.min(p,q);
            if(active==0 || (second&&active<2)) return -0.4;
            return plate-0.12*Math.min(12,r)-decay*Math.max(0,left-7);
        }
        int r=Math.min(d[1],active>0&&Math.min(p,q)<14?d[2]:INF);
        if(loose!=0||r==INF)r=Math.min(r,d[6]);
        return -0.13*Math.min(10,r);
    }
    double score(int a,int b,int i,int j,int p,int q,int items,int end){
        double v=pot(p)+pot(q);
        int active=(p<=20?1:0)+(q<=20?1:0);
        int onions=0,plates=0;
        for(int l=items;l!=0;) {
            int k=Integer.numberOfTrailingZeros(l)/2;
            int z=(l>>>(k*2))&3;
            l&=~(3<<(k*2));
            if(z==1){
                if(++onions<=3)v+=looseOnion-0.08*Math.min(fromCounter[k][6],10);
            }else if(z==2){
                if(++plates<=1&&active>0)v+=1.25;
            }else v+=17.2;
        }
        v+=progress(a,i,p,q,active,onions,false)+progress(b,j,p,q,active,onions,i==2);
        if(variant%3==2&&variant<10){
            if(p<=20)v+=1.25;
            if(q<=20)v+=1.25;
            if(p<=4||q<=4)v+=(i==2||j==2?1.25:-1.0);
        }
        if(end<24){
            if(p>20||p>=end)v-=pot(p);
            if(q>20||q>=end)v-=pot(q);
            if(i==1)v-=2;
            if(j==1)v-=2;
        }
        return v;
    }
    long[] table,states,rank,cur;
    int[] codes,cost,idx,oldCost;
    int tableMask,used,best,first;
    int[][] hist;
    int[] group=new int[65536];
    int tick;
    void add(int a,int b,int i,int j,int p,int q,int items,int parent,int ac,int reward) {
        if(p>0&&p<=20)p--;
        if(q>0&&q<=20)q--;
        long key=pack(a,b,i,j,p,q,items);
        int slot=((int)hash(key))&tableMask;
        while(table[slot]!=0 && table[slot]!=key)slot=(slot+1)&tableMask;
        int c=oldCost[parent]+reward*1000000 - ((p==0?1:0)+(q==0?1:0))*1450-reward*tick*18;
        int k;
        if(table[slot]==0){
            k=used++; idx[slot]=k;table[slot]=key;
        }else{
            k=idx[slot];
            if(c<=cost[k])return;
        }
        states[k]=key;
        codes[k]=(parent<<6)|ac;
        cost[k]=c;
        double f=c/50000.0 + score(a,b,i,j,p,q,items,400-tick);
        double jitter=variant>=10?(variant%4)*0.15:(variant/3)*0.09;
        f+=jitter*((int)(hash(key+37L*tick+179L*variant)) / 2147483648.0);
        rank[k]=(((long)(f*100000))<<32)|k;
    }
    void expand(int parent) {
        long z=cur[parent];
        int a=(int)z&511,b=((int)z>>>9)&511,x=((int)z>>>18)&3,y=((int)z>>>20)&3;
        int p0=((int)z>>>22)&31,q0=((int)z>>>27)&31,initial=(int)(z>>>32);
        for(int r=mask[a][x];r!=0;r&=r-1){
            int u=Integer.numberOfTrailingZeros(r),A=walk[a][u];
            int i=x,p=p0,q=q0,s=initial,n=0;
            if(u==5){
                int t=target[a];
                if(t==1||t==2)i=t;
                else if(t==3){i=0;n++;}
                else if(t==4||t==5){
                    int old=t==4?p:q;
                    if(i==1&&old>20){old--;i=0;}
                    else if(i==2&&old==0){old=23;i=3;}
                    else continue;
                    if(t==4)p=old;else q=old;
                }else{
                    int off=(t-8)*2,o=(s>>>off)&3;
                    if((o==0)==(i==0))continue;
                    s^=(i|o)<<off;i=o;
                }
            }
            for(int rr=mask[b][y];rr!=0;rr&=rr-1){
                int v=Integer.numberOfTrailingZeros(rr),B=walk[b][v];
                if(A/5==B/5||(A/5==b/5&&B/5==a/5))continue;
                int j=y,pp=p,qq=q,ss=s,ns=n;
                if(v==5){
                    int t=target[b];
                    if(t==1||t==2)j=t;
                    else if(t==3){j=0;ns++;}
                    else if(t==4||t==5){
                        int old=t==4?pp:qq;
                        if(j==1&&old>20){old--;j=0;}
                        else if(j==2&&old==0){old=23;j=3;}
                        else continue;
                        if(t==4)pp=old;else qq=old;
                    }else{
                        int off=(t-8)*2,o=(ss>>>off)&3;
                        if((o==0)==(j==0))continue;
                        ss^=(j|o)<<off;j=o;
                    }
                }
                add(A,B,i,j,pp,qq,ss,parent,6*u+v,ns);
            }
        }
    }
    public void solve(){
        int size=width*36;
        int len=Integer.highestOneBit(size)*4;
        table=new long[len];idx=new int[len];tableMask=len-1;
        states=new long[size];rank=new long[size];cost=new int[size];codes=new int[size];
        cur=new long[width];oldCost=new int[width];hist=new int[401][width];
        cur[0]=pack(a0,b0,0,0,23,23,0);
        int live=1;
        String solution="";
        for(tick=1;tick<=400;tick++) {
            Arrays.fill(table,0);used=0;
            for(int par=0;par<live;par++)expand(par);
            Arrays.sort(rank,0,used);
            Arrays.fill(group,0);
            live=0;
            int limit=Math.max(8,width/(variant>=10?100:20));
            for(int r=used-1;r>=0&&live<width;r--){
                int k=(int)rank[r];
                long key=states[k];
                int g=((int)hash(key>>>18))&65535;
                if(++group[g]>limit&&live>width/20)continue;
                cur[live]=key;oldCost[live]=cost[k];hist[tick][live]=codes[k];
                // This rounded priority is only for candidate extraction.
                // plan_kitchens.py replays every action to count real orders.
                int orders=(int)Math.round(cost[k]/1000000.0);
                if(orders>best) {
                    best=orders;first=tick;
                    char[] path=new char[tick*2];
                    for(int t=tick,h=live;t>0;t--){
                        int code=hist[t][h];h=code>>>6;
                        path[2*t-2]=(char)('0'+(code&63)/6);
                        path[2*t-1]=(char)('0'+(code&63)%6);
                    }
                    solution=new String(path);
                }
                live++;
            }
        }
        System.out.println(best+" "+first+" "+solution);
    }
    public static void main(String[] args) {
        new JointSearch(args).solve();
    }
}
