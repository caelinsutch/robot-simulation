// Two local samples per fruit: the centre and the long axis of the peel.
// The occluder is a prolate ellipsoid in the current body pose.
uniform vec3 citrus[6],peelFeet[3];
uniform vec3 bowlFoot,bowlUp;
// Apply narrow contact attenuation after the specular and diffuse terms.
// Plane and peel occlude one another, including in the reflected view.
float peelContact(vec3 face){
    float factor=1.;
    for(int i=0;i<3;i++){
        vec3 foot=peelFeet[i]-P;
        if(dot(foot,foot)>.0016)continue;
        if(material==-7){
            float z=peelFeet[i].z;
            float lift=min(abs(z-.74),abs(z-.94));
            float facing=smoothstep(.14,.72,-face.z);
            factor*=1.-.86*facing*exp(-lift*234.-abs(foot.z)*186.);
        }else if(face.z>.8){
            float gap=abs(foot.z)+dot(foot.xy,foot.xy)/.051;
            factor*=1.-.84*exp(-gap*338.);
        }
    }
    return factor;
}
float fruitShade(vec3 face){
    float shade=1.;
    for(int i=0;i<3;i++){
        vec3 d=citrus[2*i]-P;
        if(dot(d,d)>.018)continue;
        float along=dot(d,citrus[2*i+1]);
        float radial=max(0.,dot(d,d)-along*along);
        float gap=max(0.,sqrt(radial+.61*along*along)-.0246);
        float side=smoothstep(-.009,.018,dot(face,d));
        shade*=1.-side*(.35*exp(-gap*71.)+.48*exp(-gap*311.));
    }
    if(material!=-6){
        vec3 q=P-bowlFoot;
        float z=dot(q,bowlUp);
        float r=length(q-bowlUp*z);
        float gap=max(0.,r-.07);
        if(dot(bowlUp,face)>.55&&z<.004)
            shade*=1.-.92*exp(-gap*50.-abs(z)*75.);
        if(material==-7&&r<.11){
            float well=.0145+2.2*r*r;
            shade*=1.-.63*exp(-abs(z-well)*142.)*smoothstep(.0,.7,-dot(face,bowlUp));
        }
    }
    return shade;
}

void scannedSurface(){
    // Mirrored UV islands and image rows increasing downward in the bake.
    vec4 texel=texture(detail,uv);
    vec3 dx=dFdx(P),dy=dFdy(P);
    vec2 du=dFdx(uv),dv=dFdy(uv);
    vec3 t=dx*dv.y-dy*du.y,b=dy*du.x-dx*dv.x;
    float handed=sign(du.x*dv.y-du.y*dv.x);
    bool peel=material==-7;
    if(min(dot(t,t),dot(b,b))>1e-20){
        vec2 tilt=texel.rg*2.-1.;
        vec3 local=handed*(normalize(t)*tilt.x-normalize(b)*tilt.y);
        n=normalize(n+local*(peel?.49:.77));
    }
    if(material==-25)return;
    base*=mix(1.,texel.b,peel?.44:.67);
    if(peel){
        float age=grain3(rest*110.);
        base*=vec3(1.,.97,.93)*(1.+age*.068);
        rough=93.-38.*age;
    }else{
        rough=mix(116.,22.,texel.a);
        base*=vec3(.96,.93,.89);
    }
}

// Scanned leaf, stem and pottery normals. UV rows point down in the atlas.
// The leaf surface is thin, so its relief reverses on the underside.
void plantSurface(bool leaf,out float height,out float polish){
    vec4 scan=texture(detail,uv);
    vec3 a=dFdx(P),b=dFdy(P);
    vec2 u=dFdx(uv),w=dFdy(uv);
    vec3 t=a*w.y-b*u.y,s=b*u.x-a*w.x;
    float side=dot(N,v)<0.?-1.:1.;
    if(min(dot(t,t),dot(s,s))>1e-20){
        vec2 xy=scan.rg*2.-1.;
        vec3 bump=sign(u.x*w.y-u.y*w.x)*(normalize(t)*xy.x-normalize(s)*xy.y);
        n=normalize(n+bump*side*(leaf?.72:.86));
    }
    height=0.;
    polish=clamp(1.-scan.a,.04,.96);
    if(leaf){
        base*=vec3(1.09,1.14,.95);
        if(side<0.)base=mix(base,vec3(.13,.16,.062),.15);
    }else if(material==-18){
        base*=mix(1.,scan.b,.72);
    }else{
        // Fired clay is porous and has a low, broad specular response.
        float px=max(length(a),length(b));
        float fine=grain3(rest*1100.)*(1.-smoothstep(.00035,.0015,px));
        float slip=grain3(rest*84.);
        base*=1.+.15*slip+.26*fine;
        height=.000071*fine+.000094*slip;
        // Dissolved salts collect in pores as irrigation water wicks
        // through the wall. Exclude the stems and soil in the same scan.
        float clay=smoothstep(.015,.077,base.r-base.g);
        float band=material==-16?.59:P.z>.9?1.13:.233;
        float z=P.z-band;
        float run=grain3(P*vec3(63.,63.,8.));
        float rim=abs(z+.048*run+.009*slip);
        float salt=clay*(.46+.43*fine)*smoothstep(.04,.43,run+slip*.73+.23*fine)
                   *(.48*exp(-rim*18.)+.52*exp(-rim*290.));
        base=mix(base,vec3(.58,.48,.35),salt);
        height+=.00018*salt;
        polish*=.44-.35*salt;
    }
    rough=mix(12.,119.,polish);
}

// The scaled pair share one UV atlas and have separate wheel axes.
uniform vec3 vaseCenters[2],vaseUp[2];
void vaseGlaze(out float height,out float polish){
    int id=uv.x>1.5?1:0;
    float scale=id==1?.23:.37;
    vec3 up=vaseUp[id];
    vec3 q=(P-vaseCenters[id])/scale;
    float z=dot(q,up)+.5;
    vec3 radial=q-(z-.5)*up;
    float inside=1.-smoothstep(-.06,.04,dot(radial,n)-.12*dot(up,n));
    float well=inside*(1.-smoothstep(.14,1.,z));
    float foot=1.-smoothstep(.005,.029,z);
    float clay=grain3(rest*86.);
    float furrow=sin(z*584.+clay*2.);
    float lip=smoothstep(.986,.998,z+.004*clay);
    scannedSurface();
    float roughMap=texture(detail,uv).a;
    polish=(1.-smoothstep(.18,.74,roughMap))*(1.-foot)*(.94-.6*well);
    base*=mix(vec3(1.),vec3(.87,.96,.99),float(id))*(1.+.043*clay+.009*furrow-.18*foot-.43*well);
    base*=1.-vec3(.09,.15,.23)*lip;
    rough=mix(17.,203.,polish);
    height=.000052*clay+.000018*furrow;
}

float vaseShadow(){
    float shade=1.;
    for(int i=0;i<2;i++){
        float h=i==0?.37:.23;
        vec3 p=(P-vaseCenters[i])/h+.5*vaseUp[i];
        float edge=max(0.,length(p.xy)-.24);
        float gap=abs(p.z);
        shade*=1.-max(0.,vaseUp[i].z)*(.62*exp(-edge*41.-gap*50.)+.31*exp(-edge*9.-gap*11.));
    }
    return shade;
}
