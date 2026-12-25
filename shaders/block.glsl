// Solid wood, in local millimetres. All six cuts sample the same trunk.
vec3 woodColour(vec3 p,float pixel,vec3 localN,vec3 pigment,out float height,out float polish){
    vec3 q=p+vec3(0.,.075*p.x+.28*sin(p.z*.23),.45*sin(p.x*.15));
    q.yz+=1.6*vec2(grain3(q*.054),grain3(q*.047+5.));
    vec2 centre=q.yz+vec2(42.,-12.);
    float radius=length(centre);
    float rings=radius*.39+.17*sin(radius*1.13)+.34*cos(radius*.49)
               +.085*grain3(q*vec3(.075,.39,.38));
    float phase=fract(rings);
    float late=1.-smoothstep(.018,.165,abs(phase-.24));
    float growth=(.5*cos(rings*6.283)+1.15*late-.19)
                 *(1.-smoothstep(.19,.51,pixel*.49));
    float fibres=grain3(q*vec3(.22,2.1,2.8))*(1.-smoothstep(.16,.54,pixel));
    float fines=grain3(q*vec3(.44,6.4,7.1))*(1.-smoothstep(.044,.18,pixel));
    float pores=smoothstep(.11,.37,-fines-.48*fibres+.065*growth);
    float stain=grain3(q*vec3(.08,.23,.16));
    float oil=grain3(q*vec3(.10,.089,.09)+41.);
    float end=localN.x*localN.x;
    // Distance to the nearest edge along each face. Worn-through patches
    // follow the eased profile and join continuously around the corners.
    vec3 d=25.-abs(p);
    float edge=min(max(d.x,d.y),min(max(d.x,d.z),max(d.y,d.z)));
    float corner=max(d.x,max(d.y,d.z));
    float scuff=grain3(p*.34)+.52*grain3(p*1.27)+.26*grain3(p*3.92);
    float loss=1.62*scuff+.45+.85*exp(-corner*.48)-edge;
    float aa=clamp(pixel*.79,.046,1.1);
    float raw=smoothstep(-aa,aa,loss);
    float rub=smoothstep(-1.65,.47,loss);
    float speck=grain3(p*.96)+.46*grain3(p*3.6);
    float nicks=smoothstep(.525,.64,speck)*(1.-smoothstep(.25,1.,pixel));
    raw=max(raw,nicks*.44);
    vec3 maple=vec3(.73,.454,.218)*(1.-.22*end);
    vec3 dye=pigment*vec3(.60,1.03,2.1);
    dye*=1.+.30*oil+.24*stain-.21*end;
    dye.g+=.035*(stain+.5*oil);
    vec3 base=mix(dye,maple,.22*rub+.78*raw);
    base*=1.-.18*growth+.245*fibres+.21*fines-.24*pores+.13*scuff;
    height=-.000019*growth+.000025*fibres+.000009*fines-.000024*pores
           -.000084*raw-.000045*nicks;
    polish=clamp(.55+.57*oil+.22*stain+.32*rub-.66*raw-.32*pores,0.,1.);
    return base;
}

void hardwood(inout float height,out float polish,out float moisture){
    vec3 p=rest*1000.;
    float pixel=max(length(dFdx(p)),length(dFdy(p)));
    base=woodColour(p,pixel,transpose(mat3(model))*n,base,height,polish);
    vec3 axis=abs(p);
    int i=axis.x>max(axis.y,axis.z)?0:axis.y>axis.z?1:2;
    vec2 st=vec2(p[(i+1)%3],p[(i+2)%3])/50.+.5;
    st=(.5+31.*clamp(st,0.,1.))/32.;
    st.y=(float(2*i)+step(0.,p[i])+st.y)/6.;
    vec2 history=textureLod(cover,st,0.).rg;
    float pore=grain3(p*vec3(.13,.58,.47));
    moisture=smoothstep(.01,.94,history.x*(.94+.33*pore));
    float tint=history.y*(.7+.51*pore);
    base*=mix(vec3(1.),vec3(.78,.69,.58),moisture)*exp(-tint*vec3(.06,.16,.23));
    height*=1.-.49*moisture;
    rough=mix(31.+104.*polish,199.,moisture);
}

uniform mat4 cubePose;
uniform vec3 cubeDye;

// The same 1.25 mm eased edges as hardwood.rounded_block, in metres.
float boxGap(vec3 p){
    vec3 q=abs(p)-.02375;
    return length(max(q,0.))+min(0.,max(max(q.x,q.y),q.z))-.00125;
}
bool blockHit(vec3 origin,vec3 ray,inout float path,out vec3 face,out vec3 point){
    vec3 p=(origin-cubePose[3].xyz)*mat3(cubePose);
    if(dot(p,p)>(path+.044)*(path+.044))return false;
    vec3 d=ray*mat3(cubePose);
    vec3 inv=mix(vec3(-1.),vec3(1.),step(vec3(0.),d))/max(abs(d),vec3(1e-9));
    vec3 a=(-.025-p)*inv,b=(.025-p)*inv;
    vec3 lo=min(a,b),hi=max(a,b);
    float t=max(max(lo.x,lo.y),max(lo.z,.000003));
    float end=min(min(hi.x,hi.y),min(hi.z,path));
    for(int j=0;j<18&&t<end;j++){
        vec3 hit=p+d*t;
        float gap=boxGap(hit);
        if(gap<.000003){
            vec3 offset=hit-clamp(hit,vec3(-.02375),vec3(.02375));
            if(dot(offset,offset)<1e-14)return false;
            face=mat3(cubePose)*normalize(offset);
            point=hit;
            path=t;
            return true;
        }
        t+=gap;
    }
    return false;
}

vec3 wetMaple(vec3 point,vec3 face,float px){
    float depth,finish;
    vec3 wood=woodColour(point*1000.,max(.045,1000.*px),face*mat3(cubePose),
                         cubeDye,depth,finish);
    return wood*vec3(.78,.69,.58);
}
