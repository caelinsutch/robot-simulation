// A stamped mass marking in millimetres on two panels.
float inkLine(vec2 p,vec2 a,vec2 b){
    vec2 u=b-a;
    return length(p-a-u*clamp(dot(p-a,u)/dot(u,u),0.,1.));
}
float massMark(vec2 p){
    vec2 a=p+vec2(13.,0.);
    float d=min(inkLine(a,vec2(-6,10),vec2(6,10)),inkLine(a,vec2(-6,10),vec2(-6,0)));
    d=min(d,inkLine(a,vec2(-6,0),vec2(1,0)));
    d=min(d,inkLine(a,vec2(-6,-10),vec2(1,-10)));
    d=min(d,abs(length(vec2(max(0.,a.x-1.),a.y+5.))-5.)+max(0.,1.-a.x));
    float five=d-1.85;
    vec2 k=p-vec2(3.,-4.);
    d=inkLine(k,vec2(-3,-6),vec2(-3,6));
    d=min(d,inkLine(k,vec2(-3,-1),vec2(4,6)));
    d=min(d,inkLine(k,vec2(-1,1),vec2(4,-6)));
    vec2 g=p-vec2(15.,-4.);
    float ring=abs(length(g*vec2(1.15,1.))-6.);
    d=min(d,max(ring,min(g.y, g.x-2.4)));
    d=min(d,inkLine(g,vec2(.3,0),vec2(5,0)));
    d=min(d,inkLine(g,vec2(5,0),vec2(5,-3)));
    return min(five,d-1.08);
}
float pebble(vec2 p){
    vec2 cell=floor(p);
    vec2 offset=vec2(grain(vec3(cell,2)),grain(vec3(cell,9)))-.5;
    vec2 xy=fract(p)-.5-.18*offset;
    return 1.-smoothstep(.14,.44,length(xy));
}
void rubber(inout float height,out float polish){
    vec3 q=normalize(rest);
    float seam=120.*min(abs(q.z),min(abs(q.x),abs(q.y)));
    float px=max(.035,1000.*max(length(dFdx(rest)),length(dFdy(rest))));
    float channel=1.-smoothstep(1.25-px*.4,1.76+px*.4,seam);
    vec3 w=pow(abs(q),vec3(6.));
    w/=dot(w,vec3(1.));
    vec3 cell=q*52.;
    float pits=dot(w,vec3(pebble(cell.yz),pebble(cell.xz),pebble(cell.xy)));
    pits=mix(pits,.29,smoothstep(.43,1.36,px))-.29;
    float worn=grain3(q*4.1)+.54*grain3(q*16.);
    float micro=grain3(rest*2700.)*(1.-smoothstep(.09,.52,px));
    vec3 axis=normalize(vec3(1.,-1.,1.));
    vec3 side=normalize(vec3(1.,1.,0.));
    vec3 up=cross(axis,side);
    vec2 st=120.*vec2(dot(side,q)*sign(dot(q,axis)),dot(up,q));
    float ink=(1.-smoothstep(-px*.6,px*.6,massMark(st)))*step(.9,abs(dot(axis,q)));
    ink*=clamp(.86+.44*micro+.18*pits+.13*worn,.0,1.);
    float valve=120.*length(q-normalize(vec3(-.59,-.64,.49)));
    float plug=1.-smoothstep(4.7-.4*px,5.2+.4*px,valve);
    float hole=1.-smoothstep(.55-.3*px,1.1+.3*px,valve);
    base*=vec3(1.22,1.14,1.05)*(1.+.35*worn+.29*pits+.21*micro);
    base=mix(base,vec3(.73,.61,.43),ink);
    base=mix(base,vec3(.013,.008,.006)*(1.+.24*worn),max(plug,channel));
    base*=1.-.83*hole;
    height=(.00029*pits+.000038*micro)*(1.-max(plug,channel))+.00003*ink
           -.00038*plug-.00046*hole;
    polish=clamp(.57+.44*worn+.22*pits-.38*channel,0.,1.);
    rough=21.+68.*polish;
}
float basketShade(){
    vec3 b=transpose(mat3(basketPose))*(P-basketPose[3].xyz);
    vec2 q=abs(mat2(.973666,.227978,-.227978,.973666)*b.xy);
    if(material==7){
        float h=clamp((b.z+.103)/.214,0.,1.);
        vec2 edge=q-mix(vec2(.269,.194),vec2(.306,.216),h);
        float wall=length(max(edge,0.))+min(max(edge.x,edge.y),0.)-mix(.037,.043,h);
        float gap=length(vec2(max(0.,abs(wall-.015)-.014),max(0.,abs(b.z-.004)-.107)));
        float bed=length(vec2(max(0.,wall),abs(b.z+.087)));
        return 1.-.69*exp(-min(gap,bed)*49.);
    }
    vec3 delta=ball-P;
    float r=max(length(delta),.12);
    float ao=clamp(dot(n,delta)/r,0.,1.)*.0144/(r*r);
    return (1.-.86*ao)*(1.-.46*exp(-max(P.z-.01,0.)*84.));
}

void cane(inout float height){
    scannedSurface();
    // Dry fibres follow the long axis of each wall and the transverse base.
    vec3 b=transpose(mat3(basketPose))*(P-basketPose[3].xyz);
    b.xy=mat2(.973666,.227978,-.227978,.973666)*b.xy;
    bool end=abs(b.x)-abs(b.y)>.083;
    vec3 r=b.z<-.079?b.yxz:(end?b.yxz:b);
    float px=max(length(dFdx(b)),length(dFdy(b)));
    float fibre=grain3(r*vec3(145.,2710.,2550.))*(1.-smoothstep(.00012,.00068,px));
    float split=grain3(r*vec3(49.,919.,1050.))*(1.-smoothstep(.00041,.0016,px));
    float cut=grain3(r*vec3(16.,237.,222.));
    base*=1.+.35*fibre+.29*split+.19*cut;
    height=.000061*fibre+.000092*split+.00013*cut;
    rough=44.+18.*cut+19.*split;
}
