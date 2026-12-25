uniform mat4 basketPose;
float matEdge(vec2 p){
    vec2 q=vec2(.95,1.58)-abs(p-vec2(-1.55,-.24));
    return min(q.x,q.y);
}
void woolPile(inout float height){
    vec2 p=P.xy+vec2(1.55,.24);
    float pixel=max(.00001,.55*length(fwidth(p)));
    if(uv.x<0.){
        float twist=cos(uv.y*3260.+uv.x*102.)*(1.-smoothstep(.00025,.001,pixel));
        float yarn=grain3(P*1860.)*(1.-smoothstep(.00018,.00065,pixel));
        float knot=exp(-abs(uv.y-.006)*540.);
        base=vec3(.67,.547,.384)*(-uv.x+.14*twist+.31*yarn-.23*knot);
        height=.000063*twist+.000044*yarn;
        rough=13.;
        return;
    }
    // Model paired cut ends on a staggered grid. Vary the lay and
    // colour by knot, while filtering out unresolved strands in wide shots.
    float brush=paperNoise(p*vec2(9.,5.))+.46*paperNoise(p*vec2(28.,18.));
    float detailWeight=1.-smoothstep(.00049,.0021,pixel);
    float grainWeight=1.-smoothstep(.00012,.00066,pixel);
    vec2 pitch=vec2(443.,516.);
    vec2 row=p*pitch+vec2(.18*sin(41.*p.y),.14*sin(36.*p.x))+.32*brush;
    row.x+=.5*mod(floor(row.y),2.);
    vec2 id=floor(row);
    float tone=grain(vec3(id,9.))-.5;
    float skew=grain(vec3(id,31.))-.5;
    vec2 cell=fract(row)-.5;
    vec2 end=cell-.18*vec2(skew,tone);
    end.y+=end.x*skew*.64;
    float crown=exp(-dot(end,end)*5.3);
    end.x=abs(end.x)-.18;
    float tuft=.64*crown+.36*exp(-dot(end,end)*16.)-.41;
    float fuzz=grain3(vec3(p*vec2(3350.,2420.),3.));
    float split=paperNoise(vec2(p.x*2680.+p.y*1010.,p.y*909.));
    float lint=(.53*fuzz+.47*split)*grainWeight;
    float directional=dot(v,normalize(vec3(.18,.92,.29)));
    // The original dye belongs to the entire knot. Blend adjacent
    // knot colours only at the displaced tips and at small footprints.
    vec2 st=uv-(cell-.31*vec2(skew,tone))*vec2(.468,-.299)/pitch;
    vec2 dx=dFdx(uv),dy=dFdy(uv);
    vec3 knot=textureGrad(albedo,st,dx,dy).rgb;
    vec3 dye=mix(base,pow(knot,vec3(2.2)),.88*detailWeight);
    float y=dot(dye,vec3(.2126,.7152,.0722));
    base=max(vec3(.004),mix(vec3(y),dye,1.13))*vec3(.84,.73,.67);
    base*=max(.25,1.+detailWeight*(.55*tuft+.35*tone)+.55*lint+
        .19*brush+.23*directional*(brush+.42));
    height=.00081*tuft*detailWeight+.00019*lint+.00021*brush;
    // Recently compressed wool has less relief and directional sheen.
    // Use world coordinates so tracks stay behind after the object moves.
    vec2 stPile=p/vec2(1.9,3.16)+.5;
    vec3 pile=textureLod(cover,stPile,0.).rgb;
    float press=clamp(pile.r,0.,1.);
    float rake=dot(pile.gb,v.xy);
    height=height*(1.-.54*press)-.0013*press;
    base*=1.-press*(.22+.10*directional)+.19*rake;
    float edge=matEdge(P.xy);
    float binding=1.-smoothstep(.005,.009,edge);
    float along=(.95-abs(p.x)<1.58-abs(p.y))?p.y:p.x;
    float cord=sin(2900.*along+462.*P.z)*(1.-smoothstep(.00032,.0014,pixel));
    base=mix(base,vec3(.099,.021,.019)*(1.+.32*cord+.33*lint),binding);
    height+=.00023*cord*binding;
    rough=8.+13.*press;
}
float fabricOnWool(){
    vec2 pixel=(P.xy+vec2(2.51,1.82))*500.;
    float covered=0.;
    vec2 axis=vec2(.88,.475);
    // Narrow contact cores under individual yarns, spreading out
    // into a softer penumbra as the hem lifts away from the rug.
    for(int i=0;i<16;i++){
        float u=float(i)/16.;
        vec2 st=pixel+axis*(.38+19.*u*u);
        axis=mat2(-.737,.676,-.676,-.737)*axis;
        if(any(lessThan(st,vec2(0.)))||any(greaterThanEqual(st,vec2(960.,1580.))))continue;
        float z=texelFetch(drapeDepth,ivec2(st)+ivec2(0,1640),0).r*.154;
        covered+=1.-smoothstep(.002,.019+.089*u,z-P.z);
    }
    return 1.-.74*covered/16.;
}
float rugShade(){
    vec3 q=transpose(mat3(basketPose))*(P-basketPose[3].xyz);
    vec2 footprint=abs(mat2(.973666,.227978,-.227978,.973666)*q.xy)-vec2(.272,.194);
    float gap=length(vec2(max(0.,length(max(footprint,0.))-.066),max(0.,abs(q.z+.1015)-.0145)));
    float shade=1.-.63*exp(-gap*79.)-.29*exp(-gap*17.);
    // Project the solid angle occupied by the medicine ball onto a
    // horizontal irradiance receiver. The soft footprint widens in flight.
    vec3 toBall=ball-P;
    float range=max(.12,length(toBall));
    float blocked=.0144*clamp(toBall.z/range,0.,1.)/(range*range);
    shade*=1.-.92*blocked;
    if(material==8 && uv.x>=0.)shade*=fabricOnWool();
    if(material==2){
        float edge=max(-matEdge(P.xy),0.);
        shade*=1.-.58*exp(-edge*233.)-.18*exp(-edge*58.);
        vec2 ends=abs(P.xy-vec2(-1.55,-.24));
        vec2 st=vec2((P.x+2.51)/1.92,(ends.y-1.572)/.128+step(-.24,P.y)*.5);
        vec2 grad=vec2(1./1.92,1./.128);
        vec2 dx=dFdx(P.xy)*grad,dy=dFdy(P.xy)*grad;
        if(ends.x<.96&&ends.y>1.572&&ends.y<1.636)
            shade*=1.-.78*textureGrad(cover,st,dx,dy).r;
    }
    return shade;
}

// Cosine-weighted occlusion from the chassis and the bevelled table.
// Receiver height in base coordinates tracks lift and small chassis tilt.
float groundVisibility(){
    vec3 q=(P-basePose[3].xyz)*mat3(basePose);
    vec2 st=q.xy/1.8;
    vec2 table=(P.xy-vec2(.91,0.))/vec2(2.4,3.2);
    float edge=1.-smoothstep(.41,.5,max(abs(st.x),abs(st.y)));
    float border=1.-smoothstep(.41,.5,max(abs(table.x),abs(table.y)));
    vec3 blocked=texture(groundMap,.5+st).rgb;
    float oak=texture(groundMap,.5+table).a;
    float lift=max(0.,-q.z);
    float base=mix(blocked.r,blocked.g,min(1.,lift/.075));
    base=mix(base,blocked.b,clamp((lift-.075)/.165,0.,1.));
    base*=1.-smoothstep(.24,.78,lift);
    return (1.-.89*edge*base)*(1.-.75*border*oak);
}
