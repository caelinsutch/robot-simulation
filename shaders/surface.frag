#version 410 core
in vec3 P,N,rest;
in vec4 shortening;
in vec2 horizon;
flat in int linenPanel;
in float localBlock;
uniform sampler2D cloth,detail,cover;
uniform samplerCube workshop,kitchen;
uniform float beamWeight;
uniform vec3 diffuseGain;
uniform bool capture;
uniform vec4 mirrorDepth;
uniform int pad;
uniform vec3 ball;
in vec2 uv;
uniform vec3 color,eye;
uniform mat4 basePose,mountPose;
uniform float mountSpan;
uniform sampler2D groundMap;
uniform sampler2D albedo;
uniform sampler2DShadow map0,map1,map2;
uniform mat4 light0,light1,light2;
uniform int material;
uniform bool daylight,indirect,moving;
uniform sampler3D bounce;
uniform mat4 sunVP;
uniform mat4 vp;
uniform sampler2DShadow aperture;
uniform float solarSplit;
uniform sampler2D blockers;
layout(location=0) out vec4 lit;
layout(location=1) out vec4 geom;
layout(location=2) out vec4 diffuse;
layout(location=3) out vec4 baked;
float shadow(vec3 n,mat4 lightVP,sampler2DShadow shadowMap){
    vec4 s=lightVP*vec4(P+n*.006,1);
    vec3 q=s.xyz/s.w*.5+.5;
    // Project geometric tangents before any lanes leave the shadow test.
    // The bumped normal already uses derivatives and cannot be differentiated.
    vec4 tx=lightVP*vec4(dFdx(P),0.);
    vec4 ty=lightVP*vec4(dFdy(P),0.);
    if(s.w<=0. || q.z>1.)return .65;
    float coverage=1.-smoothstep(.31,.49,max(abs(q.x-.5),abs(q.y-.5)));
    if(coverage==0.)return .65;
    // Tilt the shadow test plane to match the receiver. Rotate the
    // samples along a spiral to remove the square steps on curved shells.
    vec3 dx=tx.xyz-(s.xyz/s.w)*tx.w;
    vec3 dy=ty.xyz-(s.xyz/s.w)*ty.w;
    float det=dx.x*dy.y-dx.y*dy.x;
    vec2 slope=vec2(dx.z*dy.y-dy.z*dx.y,dx.x*dy.z-dy.x*dx.z)*
                 sign(det)/max(abs(det),1e-12);
    slope=clamp(slope,vec2(-.25),vec2(.25));
    float k=0.;
    vec2 d=vec2(1.,0.);
    for(int i=0;i<16;i++){
        d=mat2(-.737,.676,-.676,-.737)*d;
        vec2 off=d*sqrt((float(i)+.5)/16.)*.0026;
        k+=textureLod(shadowMap,q+vec3(off,dot(off,slope)-.00016),0.);
    }
    return mix(.65,k/16.,coverage);
}
float grain(vec3 v){
    v=fract(v*.1031);
    v+=dot(v,v.yzx+33.33);
    return fract((v.x+v.y)*v.z);
}
vec3 n,v,base;
float rough;
uniform mat4 jaws[4];
uniform vec3 fingerMin[2],fingerSpan[2];
uniform int jawCount;

// Each rigid finger carries two RGB volumes of cosine-weighted coverage
// for the positive and negative local axes. The odd term is the first
// angular moment. Interpolate the even term with squared direction cosines.
float handShade(vec3 face){
    float visible=1.;
    vec3 size=vec3(textureSize(bounce,0));
    for(int i=0;i<jawCount;i++){
        int k=i%2;
        mat3 axes=mat3(jaws[i]);
        vec3 local=(P-jaws[i][3].xyz)*axes;
        vec3 st=(local-fingerMin[k])/fingerSpan[k];
        if(any(lessThan(st,vec3(0.)))||any(greaterThan(st,vec3(1.))))continue;
        vec3 p=clamp(st*size.x,.5,size.x-.5);
        p.z+=90.+float(2*k)*size.x;
        vec3 pos=textureLod(bounce,p/size,0.).rgb;
        vec3 neg=textureLod(bounce,(p+vec3(0.,0.,size.x))/size,0.).rgb;
        vec3 dir=face*axes;
        float blocked=.5*(dot(pos+neg,dir*dir)+dot(pos-neg,dir));
        visible*=1.-.81*clamp(blocked,0.,1.);
    }
    return max(.13,visible);
}
uniform int finishID;
in float visibility;
float alpha;
vec3 f0;
vec3 schlick(float cosine){
    return mix(f0,vec3(1.),pow(1.-clamp(cosine,0.,1.),5.));
}
// GGX with joint masking and shadowing. The incident light factors in
// this shader already include the Lambertian 1/pi normalisation.
vec3 coatedSurface(vec3 l,float radius){
    float nl=max(dot(n,l),0.),nv=max(dot(n,v),.001);
    vec3 h=normalize(l+v);
    float nh=max(0.,dot(n,h));
    float a2=alpha*alpha+radius*radius;
    float denom=1.-nh*nh*(1.-a2);
    float D=a2/max(denom*denom,1e-7);
    float vis=.5/max(nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2),.001);
    vec3 F=schlick(dot(l,h));
    return ((1.-F)*base+F*(D*vis))*nl;
}

// The low pile of the woven sofa and cushions scatters grazing light.
// Charlie distribution with Neubelt visibility. The incident illumination
// below already includes the diffuse 1/pi, so the ratio includes pi.
#define UPHOLSTERY_SHEEN
bool upholstered(){
    return material==13 || material==17 || material==11 || (pad>=0 && pad<6);
}
vec3 textileResponse(vec3 l){
    float nl=max(dot(n,l),.0);
    float nv=max(dot(n,v),.001);
    vec3 h=l+v;
    float nh2=clamp(dot(n,h)*dot(n,h)/max(dot(h,h),1e-6),0.,1.);
    float inverseWidth=material==11?1.65:2.35;
    float distribution=(2.+inverseWidth)*.5*pow(1.-nh2,.5*inverseWidth);
    float masking=.25/max(.045,nl+nv-nl*nv);
    vec3 tint=mix(vec3(1.),sqrt(clamp(base,0.,1.)),.74);
    float loft=material==11?.34:material==13?.26:.22;
    return base*(1.-.21*loft)+tint*(loft*distribution*masking);
}

vec3 illuminate(vec3 source, vec3 power, float fall){
    vec3 l=source-P;
    float d=dot(l,l);
    l=normalize(l);
    if(finishID!=0||material==21)return coatedSurface(l,.13/sqrt(.1+d))*power/(1.+d*fall);
    vec3 h=normalize(l+v);
    float nl=max(dot(n,l),0.);
    float nh=clamp(dot(n,h),0.,1.);
    if(upholstered())return textileResponse(l)*nl*power/(1.+d*fall);
    float spec=pow(nh,rough)*(.006+rough*.001);
    return (base+spec)*nl*power/(1.+d*fall);
}
// Six 35 x 30 x 15 irradiance grids stacked along Z, one per signed axis.
// Offset toward the receiving hemisphere to avoid sampling inside furniture.
vec3 indirectLight(){
    vec3 st=clamp((P+.125*n+vec3(3.5,3.,0.))/vec3(7.,6.,3.),vec3(0.),vec3(1.));
    float z=clamp(st.z,.034,.966);
    vec3 layer=vec3(0.,1.,2.)+3.*step(n,vec3(0.));
    vec3 w=n*n;
    // The room field occupies the first 90 slices. Clamp within the
    // original 35 by 30 footprint before sampling the larger texture.
    vec2 xy=clamp(st.xy*vec2(35.,30.),vec2(.5),vec2(34.5,29.5));
    vec3 dims=vec3(textureSize(bounce,0));
    return w.x*texture(bounce,vec3(xy,(layer.x+z)*15.)/dims).rgb
          +w.y*texture(bounce,vec3(xy,(layer.y+z)*15.)/dims).rgb
          +w.z*texture(bounce,vec3(xy,(layer.z+z)*15.)/dims).rgb;
}
#include "sun.glsl"
#include "emitters.glsl"
// Project the reflected ray to the room boundary before sampling the local
// probe. This preserves the window position as the eye and wrist move.
vec3 roomReflection(vec3 r,float lod){
    vec3 plane=mix(vec3(-3.32,-3.,.01),vec3(3.48,2.91,2.9),step(vec3(0),r));
    vec3 dist=abs(plane-P)/max(abs(r),vec3(.0001));
    vec3 hit=P+r*min(dist.x,min(dist.y,dist.z));
    vec3 table=textureLod(workshop,hit-vec3(.85,-.15,1.23),lod).rgb;
    vec3 range=textureLod(kitchen,hit-vec3(.23,2.28,1.21),lod).rgb;
    vec3 reflected=mix(table,range,smoothstep(.7,2.1,P.y));
    // Replace the open-window part of the fixed reflection probes where
    // the reflected ray crosses a drawn panel. Broaden with roughness.
    if(r.x<-.01&&P.x> -3.1&&curtainClosure>0.){
        vec2 q=abs(P.yz+vec2(.8,-1.75)+r.yz*((-3.12-P.x)/r.x));
        float blur=.008*exp2(lod);
        float d=max(max(q.x-1.38,q.y-.85),1.01*(1.-curtainClosure)-q.x);
        vec3 linen=daylight?vec3(.52,.49,.43):vec3(.074,.053,.033);
        reflected=mix(reflected,linen,(1.-smoothstep(-blur,blur,d))*smoothstep(0.,blur,curtainClosure));
    }
    if(daylight){
        vec3 dull=mix(reflected,vec3(dot(reflected,vec3(.213,.715,.072))),.18);
        reflected=mix(dull*vec3(.76,.84,.93),reflected,beamWeight);
    }
    return reflected;
}
// Under the smoked stereo covers, place the apparent lens depth at the
// live MuJoCo optical centres. Lens diameters and coatings are illustrative.
uniform mat4 headView;
uniform float stereo;
vec3 cameraGlass(){
    vec3 p=(headView*vec4(P,1.)).xyz;
    p.x-=step(.5*stereo,p.x)*stereo;
    vec3 dir=mat3(headView)*refract(-v,n,.667);
    vec2 point=p.xy-dir.xy*p.z/max(dir.z,.18);
    float r=length(point)*1000.;
    float w=clamp(fwidth(r),.18,1.);
    float rim=1.-smoothstep(w*.2,.46+w,abs(r-8.6));
    float bezel=1.-smoothstep(w*.2,.3+w,abs(r-6.65));
    float optical=1.-smoothstep(6.-w,6.+w,r);
    vec3 curved=transpose(mat3(headView))*normalize(vec3(point*94.,-1.));
    vec3 env=roomReflection(reflect(-v,curved),1.35);
    float pupil=smoothstep(2.6-w,2.6+w,r);
    vec3 coating=vec3(.008,.022,.035)*pupil+.088*env*vec3(.49,.82,1.);
    return (vec3(.015,.018,.021)*(rim+.56*bezel)+optical*coating)*smoothstep(.15,.48,dir.z);
}
// Hide the two selvages baked into the denim scan using adjacent plain cloth.
vec4 weaveSample(sampler2D tex,vec2 p){
    float u=fract(p.x);
    float seam=min(abs(u-.404),abs(u-.926));
    return mix(texture(tex,p+vec2(.22,0.)),texture(tex,p),smoothstep(.038,.079,seam));
}
// Integrate nearby occluders on the actual opposing surface. Reverse
// depth for the fabric receiver. Both views share the same 96 cm span.
float contactShade(bool back, bool coverSide){
    vec3 q=(P+vec3(3.16,1.61,-.24))/vec3(.96,2.72,.96);
    if(back)q=q.zyx;
    if(any(lessThan(q,vec3(0.)))||any(greaterThan(q,vec3(1.))))return 1.;
    float tile=(back?1.:0.)+(coverSide?2.:0.);
    float depth=coverSide?1.-q.z:q.z;
    float blocked=0.;
    vec2 axis=vec2(.83,.56);
    for(int i=0;i<18;i++){
        float radius=.002+.004*float(i);
        axis=mat2(-.737,.676,-.676,-.737)*axis;
        vec2 st=q.xy+axis*radius/vec2(.96,2.72);
        if(any(lessThan(st,vec2(0.)))||any(greaterThanEqual(st,vec2(1.))))continue;
        st.x=.25*(tile+st.x);
        st.y*=680./float(textureSize(drapeDepth,0).y);
        float other=textureLod(drapeDepth,st,0.).r;
        float h=(other-depth)*.96;
        blocked+=float(other<1.)*(1.-smoothstep(.002,.095,h))*smoothstep(-.085,-.01,h);
    }
    return 1.-.80*blocked/18.;
}
// The shade is 1.09 m tall with 32 hoops. Evaluate transmission on the
// cylindrical surface, so the paper grain stays attached as the eye moves.
float paperNoise(vec2 st){
    vec2 i=floor(st), f=fract(st);
    f=f*f*(3.-2.*f);
    return mix(mix(grain(vec3(i,2)),grain(vec3(i+vec2(1.,0.),2)),f.x),
               mix(grain(vec3(i+vec2(0.,1.),2)),grain(vec3(i+1.,2)),f.x),f.y)-.5;
}
vec3 paperShade(){
    vec2 xy=P.xy-vec2(-3.04,1.58);
    float theta=atan(xy.y,xy.x);
    float z=P.z-1.27;
    vec2 st=vec2(theta*.214,z);
    // Integrate the falloff from two diffused light sources along the post.
    vec2 dz=vec2(z-.205,z+.205);
    vec2 lobes=1./(1.+dz*dz*16.);
    float glow=.18+dot(lobes,vec2(1.18,.98));
    float pitch=1.08/31.;
    float spacing=abs(fract((P.z-.73)/pitch+.5)-.5)*pitch;
    float aa=max(.00035,fwidth(z)*.55);
    float hoop=1.-smoothstep(.0018-aa,.0018+aa,spacing);
    float seam=abs(fract(theta*.63662+.29)-.5)*.336;
    float join=1.-smoothstep(.001,.0045,seam);
    float end=1.-smoothstep(.533,.539,abs(z));
    float density=.15*paperNoise(st*32.)+.11*paperNoise(st*113.);
    density+=.23*paperNoise(st*vec2(230.,890.))*(1.-smoothstep(.0006,.004,aa));
    float transmit=(.86+.14*abs(dot(v,n)))*(1.+density);
    transmit*=1.-.49*hoop-.12*exp(-spacing*192.);
    transmit*=1.-.38*join;
    transmit*=.24+.76*end;
    return vec3(1.62,.893,.352)*glow*transmit;
}
uniform sampler2D fixedLamp,movingLamp;
float lampVisibility(){
    vec3 d=P+.005*n-vec3(-3.04,1.58,1.27);
    vec3 a=abs(d);
    float major=max(a.x,max(a.y,a.z));
    if(major<.2 || major>5.95)return 1.;
    int face=major==a.x?0:major==a.y?1:2;
    vec3 q=face==0?d.yzx:face==1?d.zxy:d;
    vec2 tile=vec2(float(face),step(q.z,0.));
    vec2 st=.5+.4*q.xy*vec2(1.,sign(q.z))/major;
    vec3 axis=face==0?n.yzx:face==1?n.zxy:n;
    float den=dot(q,axis);
    if(den>=-.02)return 1.;
    // Estimate the blocker distance, then enlarge the footprint in
    // proportion to the separation from the receiving surface.
    vec2 dir=vec2(.91,.414);
    float sum=0.,count=0.,light=0.;
    float width=min(.079,.045/major);
    for(int j=0;j<2;j++){
        int samples=j==0?8:18;
        for(int i=0;i<samples;i++){
            dir=mat2(-.737,.676,-.676,-.737)*dir;
            vec2 delta=width*sqrt(float(i)/float(samples))*dir;
            vec2 t=(tile+st+delta)/vec2(3.,2.);
            float depth=min(textureLod(fixedLamp,t,0.).x,textureLod(movingLamp,t,0.).x);
            float blocker=1./mix(1./.18,1./6.,depth);
            vec2 offset=delta*vec2(1.,sign(q.z))*2.5;
            float slope=dot(offset,axis.xy)*major/den;
            float receiver=major/max(.1,1.+slope);
            float gap=receiver-blocker;
            if(gap>.002+receiver*.003 && depth<1.){
                if(j==0){sum+=gap/blocker;count+=1.;}
            }else if(j==1)light+=1.;
        }
        if(j==0)width=clamp(.4*.19*sum/(major*max(count,1.)),.003,.093);
    }
    return mix(light/18.,1.,smoothstep(4.8,5.95,major));
}
#include "patina.glsl"
#include "appliances.glsl"
vec3 stripReflection(vec3 ray,float width);
#include "faucet.glsl"
uniform mat4 teaspoonPose;
uniform vec4 spoonWake,blockWake[2];
uniform vec4 spoonFilm[15];
float teaspoonShade(){
    vec3 q=(P-teaspoonPose[3].xyz)*mat3(teaspoonPose);
    if(any(greaterThan(abs(q),vec3(.108,.054,.058))))return 1.;
    // Soft occlusion below the dish and the slightly raised grip.
    float x=clamp(q.x,-.022,.064);
    float a=smoothstep(-.014,.068,x);
    float h=.010-.0088*a;
    float handle=length(vec2(q.x-x,q.y))/(.005+.004*a);
    float bowl=length((q.xy+vec2(.047,0.))/vec2(.023,.015));
    float d=min(length(vec2(handle,(q.z-h)/.009)),length(vec2(bowl,(q.z-.003)/.018)));
    return 1.-.66*exp(-d*d*1.12)-.16*exp(-d*d*.24);
}
uniform int jacket;
uniform mat4 bookPose[10];
uniform vec3 bookHalf[10];
uniform vec4 linenBounds[2];
uniform vec3 linenPatch[50];
float linenShade(vec3 face){
    // Approximate each patch by a soft disk of about 42 mm across.
    float blocked=0.;
    for(int k=0;k<2;++k){
        if(distance(P,linenBounds[k].xyz)>=linenBounds[k].w)continue;
        for(int i=0;i<25;++i){
            vec3 offset=linenPatch[k*25+i]-P;
            float z=dot(offset,face);
            float planar=max(0.,dot(offset,offset)-z*z);
            float spread=.00056+z*z;
            float w=.00056/(spread+planar);
            blocked+=w*w*smoothstep(-.003,.002,z)*(1.-smoothstep(.045,.102,z));
        }
    }
    return 1.-.69*(1.-exp(-1.65*blocked));
}
// Short-range diffuse occlusion from the closed volumes. Use the current
// rigid poses so pulling one out also exposes the sides of its neighbours.
uniform vec3 slipCenters[9],slipAcross;
float paperShadeAt(vec3 p){
    vec3 q=p-slipCenters[4];
    if(dot(q,q)>.015)return 1.;
    float x=dot(q,slipAcross);
    float outside=max(0.,abs(x)-.029);
    if(outside>.022)return 1.;
    float dist=1.;
    for(int j=0;j<8;j++){
        vec3 a=p-slipCenters[j]-x*slipAcross;
        vec3 b=slipCenters[j+1]-slipCenters[j];
        float t=clamp(dot(a,b)/max(dot(b,b),.000001),j==0?-.5:0.,j==7?1.5:1.);
        vec3 v=a-t*b;
        dist=min(dist,dot(v,v));
    }
    float gap=sqrt(dist+outside*outside);
    return 1.-.51*exp(-gap*640.)-.23*exp(-gap*134.);
}
float bookShade(vec3 face){
    float shade=1.;
    for(int i=0;i<10;i++){
        vec3 p=P-bookPose[i][3].xyz;
        if(dot(p,p)>.073)continue;
        mat3 basis=mat3(bookPose[i]);
        vec3 q=transpose(basis)*p;
        vec3 halfBox=bookHalf[i];
        vec3 delta=clamp(q,-halfBox,halfBox)-q;
        float d=length(delta);
        if(d>.086||d<.00001)continue;
        vec3 axis=transpose(basis)*face;
        float support=dot(abs(axis),halfBox)-dot(q,axis);
        float facing=smoothstep(-.0005,.022,support);
        shade=min(shade,1.-facing*(.41*exp(-d*52.)+.33*exp(-d*266.)));
    }
    return shade;
}
#include "ceramic.glsl"
#include "hardware.glsl"
#include "plaster.glsl"
#include "block.glsl"
#include "tableware.glsl"
#include "fruit.glsl"
#include "stools.glsl"
#include "tray.glsl"
#include "rug.glsl"
#include "wicker.glsl"
// Lengths in millimetres on the undeformed fabric. A short thick section
// on one yarn catches light independently of the yarn crossing above it.
void wovenFace(vec2 mm, bool wool, inout float height) {
    vec2 pitch=wool?vec2(1.57,1.41):vec2(.88,.78);
    vec2 st=mm/pitch;
    vec2 px=fwidth(st);
    vec2 aa=1.-smoothstep(vec2(.25),vec2(.57),px);
    vec2 wobble=vec2(paperNoise(mm*vec2(.19,.042)),
                     paperNoise(mm*vec2(.033,.23)+23.));
    st+=.19*wobble;
    vec2 roll=.5+.5*cos(6.283185*st);
    // Alternate which strand passes over the other at each crossing.
    float over=.5+.5*cos(3.141593*st.x)*cos(3.141593*st.y);
    float warp=paperNoise(st*vec2(.94,.038));
    float weft=paperNoise(st*vec2(.046,.91)+17.);
    float slub=dot(vec2(warp,weft),1.-smoothstep(vec2(.36),vec2(1.1),px));
    float ridges=dot(aa*(roll-.5),mix(vec2(.31,.69),vec2(.69,.31),over));
    float nap=paperNoise(mm*.036+4.)+.48*paperNoise(mm*.093);
    float fleck=paperNoise(st*vec2(.48,.082)+7.)*smoothstep(.12,.36,warp)*aa.x;
    base*=1.+.14*slub+.22*ridges+.10*nap+.29*fleck;
    height+=(wool?1.45:1.)*(.00012*ridges+.000085*slub+.00012*fleck);
    rough*=1.+.24*nap+.17*slub;
}

// Minute gathers radiate from the stitching. Each starts in a different
// place on the edge and dies away before reaching the middle of a panel.
float stitchGather(vec2 panel) {
    float relief=0.;
    for(int j=0;j<2;j++){
        vec2 q=j==0?panel:panel.yx;
        float inward=(1.-abs(q.x))*255.;
        float along=255.*q.y;
        float phase=along/28.+float(j)*.32;
        float id=floor(phase);
        vec3 key=vec3(id,sign(q.x),float(j)+31.);
        float seed=grain(key);
        float across=28.*(fract(phase)-.5)+(seed-.5)*9.;
        across+=inward*(grain(key+3.)-.5)*.35;
        float d=across/(1.6+.083*inward);
        float taper=exp(-inward/(10.+18.*seed))*smoothstep(0.,4.,inward);
        taper*=1.-smoothstep(.28,.49,abs(fract(phase)-.5));
        relief+=taper*(.45*exp(-.52*(d-1.3)*(d-1.3))-exp(-d*d))*(.3+.7*grain(key+9.));
    }
    return relief;
}

// Compressive strains follow the two yarn directions and both biases.
// Vary amplitude, keeping the valleys anchored in material coordinates.
float gatheredPanel(vec2 panel, float edge, bool small) {
    vec2 xy=panel*(small?vec2(90.,80.):vec2(215.,212.));
    vec4 w=smoothstep(vec4(small?.002:.006),vec4(small?.022:.133),shortening);
    w*=w;
    float load=max(max(w.x,w.y),max(w.z,w.w));
    w*=load/max(.001,dot(w,vec4(1.)));
    float fade=smoothstep(.012,.12,edge);
    float sum=0.;
    vec2 axis=vec2(1.,0.);
    for(int j=0;j<4;j++){
        if(j==1)axis=vec2(0.,1.);
        if(j==2)axis=vec2(.7071,.7071);
        if(j==3)axis=vec2(.7071,-.7071);
        vec2 q=vec2(dot(xy,axis),dot(xy,vec2(-axis.y,axis.x)));
        float scale=small?.51:1.;
        q/=scale;
        // A long bias fold and shorter satellite tucks. Each peters out
        // before the next patch so no fixed spacing crosses the panel.
        float px=length(fwidth(q));
        float warp=paperNoise(q*vec2(.009,.015)+float(j)*5.);
        q.x+=14.*warp+.075*q.y;
        for(int k=0;k<2;k++){
            vec2 size=k==0?vec2(49.,177.):vec2(32.,104.);
            vec2 st=q/size+vec2(.38,.57)+float(k)*vec2(.48,.31);
            vec3 id=vec3(floor(st),float(j*2+k)+11.);
            float seed=grain(id);
            vec2 center=vec2(seed,grain(id+9.));
            vec2 d=fract(st)-.5;
            vec2 local=(d-(center-.5)*vec2(.48,.27))*size;
            float along=local.y/size.y;
            float arc=local.x+local.y*(grain(id+21.)-.5)*.38;
            arc+=along*along*size.x*(seed-.5)*1.6;
            float width=mix(.073,.154,grain(id+34.))*size.x;
            float x=arc/width;
            float y=along*(2.55+2.*grain(id+2.));
            float valley=exp(-x*x);
            float rim=exp(-.38*pow(abs(x-1.6),2.));
            float taper=exp(-y*y)*(1.-smoothstep(.31,.5,max(abs(d.x),abs(d.y))));
            float aa=1.-smoothstep(.52,1.33,px/width);
            sum+=w[j]*aa*taper*(.62*rim-valley)*(.5+.77*grain(id+3.))*(k==0?1.:.67);
        }
    }
    return sum*fade;
}
// Approximate the solid angle covered by the lower crust. Average the
// footprint over a pixel to keep submillimetre shadows stable in robot RGB.
uniform vec4 crustFeet[50],crustBounds[2];
uniform int crustGroup;
float crustShade(float pixel){
    float visibility=1.;
    for(int g=0;g<2;g++){
        vec4 box=crustBounds[g];
        if(any(greaterThan(abs(P.xy-box.xy),box.zw)))continue;
        for(int i=0;i<crustGroup;i++){
            vec4 flake=crustFeet[g*crustGroup+i];
            vec3 q=P-flake.xyz;
            if(q.z>.0001||q.z<-.009)continue;
            float r2=flake.w*flake.w;
            float extent=r2+pixel*pixel*.16;
            float d2=dot(q,q);
            if(d2<9.*extent)
                visibility*=1.-.74*r2/(extent+d2)*exp(-.39*d2/extent);
        }
    }
    return max(.19,visibility);
}
// Vector area of a pane projected onto the unit sphere around the cloth.
vec3 paneEdge(vec3 a,vec3 b){
    vec3 axis=cross(a,b);
    float len=length(axis);
    return axis*(atan(len,dot(a,b))/max(len,.000001));
}

float paneLight(vec2 span,vec2 z,float depth,vec3 face){
    if(span.x>=span.y)return 0.;
    z-=P.z;
    vec3 a=vec3(-depth,span.x,z.x), b=vec3(-depth,span.y,z.x);
    vec3 c=vec3(-depth,span.y,z.y), d=vec3(-depth,span.x,z.y);
    vec3 area=paneEdge(a,b)+paneEdge(b,c)+paneEdge(c,d)+paneEdge(d,a);
    return max(0.,dot(area,face))*.15915494;
}

vec3 linenLight(vec3 normal){
    vec3 face=normal.x<0.?-normal:normal;
    float depth=max(.01,P.x+3.30);
    vec2 reach=depth/max(horizon,vec2(.001));
    vec3 total=vec3(0.);
    for(int i=0;i<2;i++){
        vec2 span=(i==0?vec2(-1.732,-.843):vec2(-.757,.132))-P.y;
        span=vec2(max(span.x,-reach.x),min(span.y,reach.y));
        total+=skyColor[0]*paneLight(span,vec2(.943,1.659),depth,face);
        total+=skyColor[1]*paneLight(span,vec2(1.741,2.437),depth,face);
    }
    // Broad scattering through adjacent folds and off the reveal.
    vec2 aperture=atan((vec2(.2,2.49)-P.yz)/depth)-atan((vec2(-1.8,.89)-P.yz)/depth);
    return total*vec3(.34,.29,.23)+vec3(.32,.34,.38)*aperture.x*aperture.y*.101321*diffuseGain;
}

void main(){
    // The orbit viewer can still look in from outside the apartment.
    bool inHall=eye.x<4.79&&abs(eye.y-.89)<.79&&eye.z<2.5;
    if((eye.x>3.45&&!inHall&&P.x>3.307)||(eye.y< -2.95&&P.y< -2.825))discard;
    v=normalize(eye-P);
    vec3 flatN=normalize(cross(dFdx(P),dFdy(P)));
    vec2 bedding=P.xy+vec2(.54,-1.19)*(P.z-.94);
    float slabPixel=max(.00002,length(fwidth(bedding))*.68);
    n=normalize(N);
    if(dot(n,v)<0.)n=-n;
    if(material==0||material==2||material==4||material==16)n=flatN;
    bool slab=material==16&&P.z>.879&&P.z<.941&&P.y>2.219&&P.y<2.941
              &&P.x> -1.851&&P.x<3.151;
    bool worktop=slab&&stoneMirror&&abs(P.z-.94)<.0001&&flatN.z>.99;
    bool tabletop=tableMirror&&material==2&&abs(P.z-.74)<.0001&&flatN.z>.99
                  &&abs(P.x-.91)<.371&&abs(P.y)<.781;
    bool parquet=material==2&&abs(P.z)<.0001&&flatN.z>.99;
    vec3 branch=vec3(0.);
    bool welt=(material==13||material==17) && uv.x>1.;
    vec2 scanUV=welt?uv-vec2(1.,0.):uv;
    if(material==2)scanUV=figuredWalnut(branch);
    if(material==-23)scanUV=cabinetCut();
    if(material==-24)scanUV=vec2(.5+atan(rest.x,-rest.y)/6.283185,1.-uv.x);
    bool plant=material<=-14&&material>=-18;
    bool leaf=material==-14||material==-15;
    vec4 dye=material==15?vec4(1.):texture(albedo,scanUV);
    if(leaf&&dye.a<.5)discard;
    vec3 c=dye.rgb*color/(leaf?dye.a:1.);
    base=pow(c,vec3(2.2));
    rough=material==3?56.:material==2?80.:material==1?6.:28.;
    // Wool borders share the hoop mesh in the exported room.
    bool border=material==4 && P.z<.03;
    bool emitter=material==4 && !border;
    bool shade=emitter && P.z<2.;
    bool pillow=material==13||material==17;
    bool entryMetal=material==5&&uv.x<=-6.&&uv.x>=-8.;
    bool tapPart=material==-13||(material==5&&uv.x< -9.);
    bool tapBrass=tapPart&&(uv.x> -10.5||uv.x< -13.5);
    float soaked=0.,polish=0.,steelWet=0.;
    bool towel=material==-3;
    bool sheet=material==11||material==12||towel;
    bool linen=material==-12&&linenPanel!=0;
    bool ring=material==-12&&!linen;
    float layers=0.;
    bool fabric=linen||border||material==1||material==8||sheet||pillow;
    float fuzz=grain(floor(((sheet||pillow||linen)?vec3(uv,0.):rest)*640.));
    float height=0.;
    float linenPass=1.;
    if(linen){
        vec2 l=uv*vec2(1.72,1.);
        float side=min(l.x,1.72-l.x);
        float edge=min(side-.018,min(l.y-.079,1.706-l.y-.056));
        float px=max(.0001,fwidth(edge));
        layers=1.-smoothstep(-px,px,edge);
        float stitch=(1.-smoothstep(.00042,.00086+px,abs(edge)))*min(1.,.001/px);
        // Explicit footprint keeps the weave stable on nearly edge-on pleats.
        vec2 st=l*1.72;
        vec2 footprint=fwidth(st)*vec2(textureSize(cloth,0));
        float level=log2(max(1.,max(footprint.x,footprint.y)));
        float seam=min(abs(fract(st.x)-.404),abs(fract(st.x)-.926));
        float thread=mix(textureLod(cloth,st+vec2(.22,0.),level).r,
                         textureLod(cloth,st,level).r,smoothstep(.038,.079,seam))-.415;
        float yarn=paperNoise(l*vec2(195.,6.));
        float slub=paperNoise(l*vec2(19.,376.));
        linenPass=(1.-.63*layers)*(1.-.32*stitch-.17*yarn-.14*slub+.13*(fuzz-.5));
        // A grazing view sees more overlapping threads through the weave.
        linenPass*=.23+.77*exp(1.3-1.3/max(.12,abs(dot(n,v))));
        base*=vec3(.97,.99,1.)*(1.+1.54*thread+.115*yarn+.084*slub-.28*stitch-.09*layers);
        height=.0011*thread+.00021*yarn+.00056*layers-.00049*stitch;
        wovenFace(l*1000.,false,height);
        rough=7.;
    }else if(ring){
        base=vec3(.43,.19,.048)*(.89+.19*fuzz);
        rough=92.;
    }else if(material==8){
        woolPile(height);
    }else if(material==11 && uv.x>1.5){
        float yarn=uv.x-2.;
        float fleck=paperNoise(uv*vec2(761.,29.));
        float twist=sin(uv.y*121.+uv.x*387.)*(1.-smoothstep(.012,.044,fwidth(uv.y)));
        base=mix(vec3(.34,.082,.019),vec3(.78,.45,.205),smoothstep(.82,1.,yarn));
        base*=yarn*(1.+.37*fleck+.16*twist);
        rough=8.;
        height=.000068*twist+.0001*fleck;
    }else if(fabric){
        vec3 p=rest*2.;
        if(sheet || pillow)p=vec3(uv*2.,0.);
        if(towel)p.xy=uv*vec2(1.46,2.86);
        vec3 w=abs(normalize(cross(dFdx(rest),dFdy(rest))));
        w*=w;
        if(sheet || pillow)w=vec3(0,0,1);
        float weave=dot(w,vec3(weaveSample(cloth,p.yz).r,weaveSample(cloth,p.xz).r,weaveSample(cloth,p.xy).r))-.415;
        bool fullCover=material==13;
        bool throwFace=material==11;
        float clothScale=fullCover?.58:throwFace?.78:1.;
        base*=max(.42,1.+clothScale*(1.85*weave+.21*(fuzz-.5)));
        height=.0022*weave;
        vec4 micro=weaveSample(detail,p.yz)*w.x+weaveSample(detail,p.xz)*w.y+weaveSample(detail,p.xy)*w.z;
        height+=.0012*(micro.a-.5);
        vec2 threads=2.*micro.xy-1.;
        if(material==13 && scanUV.y>.5){
            vec4 scanned=texture(cover,scanUV);
            threads=.62*threads+4.2*(2.*scanned.xy-1.);
            rough=mix(23.,4.,scanned.a);
        }
        vec3 weaveN=w.x*vec3(0.,threads)+w.y*vec3(threads.x,0.,threads.y)+w.z*vec3(threads,0.);
        if(material!=13 || scanUV.y<.5)rough=mix(14.,3.,micro.a);
        if(sheet||pillow){
            // Follow the local warp and weft as the cloth rotates and folds.
            vec3 dx=dFdx(P),dy=dFdy(P);
            vec2 du=dFdx(uv),dv=dFdy(uv);
            vec3 warp=dx*dv.y-dy*du.y,weft=dy*du.x-dx*dv.x;
            if(min(dot(warp,warp),dot(weft,weft))>1e-20)
                weaveN=sign(du.x*dv.y-du.y*dv.x)*(threads.x*normalize(warp)-threads.y*normalize(weft));
        }
        n=normalize(n+.18*(weaveN-n*dot(n,weaveN)));
        if(sheet){
            vec2 inset=min(uv,1.-uv);
            float edge=min(inset.x,inset.y);
            float hem=1.-smoothstep(.002,.006+fwidth(edge),abs(edge-.013));
            if(material==12||towel){
                // A rolled edge with ~3 mm lockstitches. Filter out distant threads.
                float along=inset.x<inset.y?uv.y*75.:uv.x*67.;
                if(towel)along=inset.x<inset.y?uv.y*96.:uv.x*49.;
                float visible=1.-smoothstep(.22,.52,fwidth(along));
                float stitch=hem*visible*smoothstep(-.9,-.1,cos(6.283185*along));
                float roll=1.-smoothstep(.004,.018+fwidth(edge),edge);
                height=.38*height+.00031*roll-.00028*hem+.00024*stitch;
                base*=1.+.12*roll-.32*hem+.48*stitch;
                if(marks[0].w>0.){
                    float phase=marks[0].x*52.;
                    float fold=pressedFold(uv,phase)+.68*pressedFold(uv.yx,phase+2.);
                    height+=.00024*fold;
                    base*=1.+.046*fold;
                }
            }else{
                // Broken twill in material coordinates. Reverse the diagonal
                // every 23 mm and filter the yarns at the projected footprint.
                vec2 metres=uv*vec2(1.09,1.21);
                wovenFace(metres*1000.,true,height);
                float rib=(metres.x+abs(fract(metres.y/.046)-.5)*.046)*216.;
                float twill=cos(6.283* rib)*(1.-smoothstep(.22,.55,fwidth(rib)));
                float along=inset.x<inset.y?metres.y:metres.x;
                float loop=along*166.;
                float stitch=smoothstep(-.42,.45,cos(loop*6.283))*
                    (1.-smoothstep(.23,.52,fwidth(loop)))*
                    (1.-smoothstep(.002,.006+fwidth(edge),edge));
                base*=1.-.31*hem+.085*twill;
                base=mix(base,vec3(.77,.37,.13),.72*stitch);
                height+=.00032*twill-.002*hem+.0013*stitch;
            }
            float stripe=1.-smoothstep(.006,.008+fwidth(edge),abs(edge-.046));
            stripe+=1.-smoothstep(.001,.003+fwidth(edge),abs(edge-.063));
            if(towel){
                // Dyed yarns run through the fabric and around the rolled edge.
                vec2 mm=inset*vec2(148.,288.);
                vec2 px=max(fwidth(mm),vec2(.06));
                vec2 band=1.-smoothstep(vec2(2.2)-px*.5,vec2(2.2)+px*.5,abs(mm-13.));
                vec2 pin=1.-smoothstep(vec2(.54)-px*.5,vec2(.54)+px*.5,abs(abs(mm-13.)-4.6));
                vec2 ink=clamp(band+pin*min(vec2(1.),1.1/px),0.,1.);
                float dye=ink.x+.82*ink.y*(1.-ink.x);
                vec3 thread=marks[2].y<2.5?vec3(.48,.064,.048):vec3(.046,.176,.226);
                base*=mix(vec3(1.),thread,dye);
                // Faint, broken tide line from a previous wipe, fixed to the yarns.
                vec2 wipe=(uv-vec2(.28+.39*fract(marks[2].x*31.),.61))*vec2(1.,1.94);
                float mottled=paperNoise(uv*vec2(14.,29.));
                float wetEdge=length(wipe)+.067*mottled+.018*paperNoise(uv*112.)-.19;
                float teaMark=(1.-smoothstep(-.044,.02,wetEdge))*.31
                              +.34*(1.-smoothstep(.002,.017+fwidth(wetEdge),abs(wetEdge)));
                base*=1.-vec3(.24,.52,.8)*teaMark*marks[3].w;
                float slub=grain(floor(vec3(uv*vec2(240.,25.),7.)))-.5;
                base*=1.+.13*slub;
                height+=.00021*slub+.00012*dye;
            }else base=mix(base,vec3(.86,.54,.30)*(1.+weave),stripe*.55);
            if(material==12||towel){
                // This map lives in the weave and follows both sides through folds.
                vec2 shift=vec2(paperNoise(uv*58.),paperNoise(uv.yx*87.));
                vec2 sampleUV=uv+.013*shift;
                vec3 moisture=texture(cover,sampleUV).rgb;
                // A few damp surface yarns darken before the full thickness
                // of the textile saturates. Clear rinse leaves no pigment.
                float rinse=1.-exp(-57.*moisture.b);
                base*=1.-.18*rinse;
                float wetFibres=smoothstep(.012,.62,moisture.r*(1.+.32*weave));
                float tannin=smoothstep(.035,.88,moisture.g);
                base*=mix(vec3(1.),vec3(.49,.40,.34),wetFibres);
                vec3 stained=base*vec3(.78,.55,.37);
                base=mix(base,mix(stained,vec3(.045,.021,.011)*(1.+weave),.38),tannin);
                // Deposit a broken tide line along strong gradients of peak
                // tea uptake. A uniform soak or clear rinse has no boundary.
                vec2 cell=1./vec2(textureSize(cover,0));
                vec2 front=vec2(
                    texture(cover,sampleUV+vec2(cell.x,0.)).g-texture(cover,sampleUV-vec2(cell.x,0.)).g,
                    texture(cover,sampleUV+vec2(0.,cell.y)).g-texture(cover,sampleUV-vec2(0.,cell.y)).g);
                float gradient=length(front);
                float residue=moisture.g*(1.+.17*weave+.24*shift.x);
                float line=1.-smoothstep(.009,.035+.16*gradient+fwidth(residue),abs(residue-.105));
                float pigment=line*smoothstep(.018,.19,gradient)*smoothstep(.025,.085,moisture.g);
                pigment*=1.-smoothstep(.006,.082,moisture.r);
                base*=1.-vec3(.16,.32,.48)*pigment*(.85+.36*shift.y);
                height*=1.-.43*wetFibres;
                // Surface water catches light on saturated fibres. Residual
                // tannin stays matte when capillary flow empties the pores.
                soaked=smoothstep(.52,.97,moisture.r)*clamp(.73+.78*weave,.16,1.);
                rough=mix(rough,35.+53.*soaked,wetFibres);
            }
        }
        if(welt){
            // Tightly wrapped bias tape has less loft than the cover.
            height*=.12;
            rough=13.;
            base*=.78;
            base*=1.-.45*exp(-max(length(P-ball)-.12,0.)*76.);
        }else if(pillow){
            vec2 panel=material==17?(uv-vec2(.249,.749))/vec2(.207,.206):
                    (uv-vec2(.249,uv.y>.5?.749:.249))/.216;
            float edge=1.-max(abs(panel.x),abs(panel.y));
            float piping=1.-smoothstep(.001,.012+fwidth(edge),abs(edge-.013));
            float join=1.-smoothstep(.001,.010+fwidth(edge),abs(edge-.029));
            // A sunken stitch line inside the cord, in panel coordinates.
            bool small=material==17;
            float scale=small?.42:1.;
            // Keep individual yarn relief below the height of the seam.
            height*=small?.18:.31;
            wovenFace(panel*(small?vec2(97.,87.):vec2(268.,263.)),false,height);
            if(!small){
                float puckering=stitchGather(panel);
                base*=1.+.21*puckering;
                height+=.0021*puckering;
                // The actual sewn cord supplies the silhouette and shadow.
                join=1.-smoothstep(.001,.006+fwidth(edge),abs(edge-.014));
                piping*=.35;
            }
            float gathered=gatheredPanel(panel,edge,small);
            height+=.00285*scale*gathered;
            base*=1.+.32*gathered;
            float along=abs(panel.x)>abs(panel.y)?panel.y:panel.x;
            // Lockstitch on a rounded inset rectangle. Use a whole
            // number of stitches per side so the needle holes meet.
            vec2 q=abs(panel)-.892;
            vec2 arc=max(q,vec2(0.));
            float corner=length(arc);
            float lateral=(corner+min(max(q.x,q.y),0.)-.051)*scale*.21;
            float turns=atan(min(arc.x,arc.y),max(1e-6,max(arc.x,arc.y)));
            float path=min(min(abs(panel.x),abs(panel.y)),.892)+turns*.051;
            float phase=path*(small?23.:57.)/(.892+.051*.785398);
            float pitch=scale*.21*(.892+.051*.785398)/(small?23.:57.);
            float longitudinal=(fract(phase)-.5)*pitch;
            float px=max(.00001,.48*fwidth(lateral));
            float visible=1.-smoothstep(.22,.54,fwidth(phase));
            float dist=length(vec2(lateral,max(abs(longitudinal)-pitch*.30,0.)));
            float radius=small?.00024:.00030;
            float thread=(1.-smoothstep(radius*.55,radius+px,dist))*visible*min(1.,radius/px);
            float hole=length(vec2(lateral,pitch*.5-abs(longitudinal)));
            float pit=(1.-smoothstep(.00009,.00052+px,hole))*visible;
            height+=scale*(.00082*piping-.00075*join)+.00021*thread-.00024*pit;
            base=mix(base,vec3(.78,.59,.38),thread*.74)*(1.-.48*pit);
            if(small){
                // Short gathering creases where the seam takes up excess fabric.
                float fold=along*41.+2.*sin(13.*along)+edge*6.;
                float relief=sin(fold)*exp(-edge*8.)*smoothstep(0.,.038,edge);
                height+=.00084*relief;
                base*=1.+.105*relief;
            }
            base*=1.+.14*piping-(small?.36:.155)*join;
            base*=1.-.45*exp(-max(length(P-ball)-.12,0.)*76.);
        }
        if(pad>=0 && pad<6){
            float seam=uv.x,along=uv.y;
            float px=max(.0001,fwidth(seam));
            float join=1.-smoothstep(.00045,.00155+px,abs(abs(seam)-.0047));
            float cord=1.-smoothstep(.001,.0036+px,abs(seam));
            float thread=along*245.;
            float stitch=(1.-smoothstep(.21,.57,fwidth(thread)))*smoothstep(-.48,.13,cos(thread*6.283));
            base*=1.+.14*cord+(-.56+.40*stitch)*join;
            height+=.00032*stitch*join;
            float load=clamp(length(P-rest)*22.,0.,1.);
            float gather=sin(142.*along+sin(51.*along)*2.+seam*32.);
            float wrinkles=exp(-abs(seam+.021)*38.)*gather;
            // Brushing changes how the velvet nap catches the window light.
            float seed=float(pad)*6.65;
            vec2 face=vec2(rest.y,pad<3?rest.x:rest.z);
            float brushing=paperNoise(face*vec2(9.,6.)+seed)+.52*paperNoise(face*vec2(24.,10.)+seed);
            float rake=dot(v,normalize(vec3(.62,.23,.76)));
            base*=1.+(.15+.095*rake)*brushing;
            // Flattened yarn remains biased after release. Read the pressure
            // history in the undeformed panel frame, never across a seam.
            vec2 st=vec2((face.x+1.14-.89*float(pad%3))/.88+.5,
                         pad<3?(face.y+2.95)/.70:(face.y-.55)/.52);
            vec2 pxNap=1./vec2(textureSize(cover,0));
            st.y=(st.y+float(pad))/6.;
            st.y=clamp(st.y,float(pad)/6.+1.5*pxNap.y,float(pad+1)/6.-1.5*pxNap.y);
            float pressed=textureLod(cover,st,0.).r;
            float fall=textureLod(cover,st+vec2(0.,pxNap.y),0.).r
                      -textureLod(cover,st-vec2(0.,pxNap.y),0.).r;
            float sideFall=textureLod(cover,st+vec2(pxNap.x,0.),0.).r
                          -textureLod(cover,st-vec2(pxNap.x,0.),0.).r;
            float skin=pad<3?smoothstep(.478,.54,rest.z):smoothstep(-2.97,-2.884,rest.x+.16*(rest.z-.747));
            float sheen=dot(v,pad<3?vec3(.94,.33,0.):vec3(0.,.33,.94));
            float crushed=clamp(pressed*(1.+.27*brushing),0.,1.);
            base*=1.+skin*(crushed*(.44*sheen-.17)+.33*(sideFall*v.y+fall*sheen));
            height-=.0016*pressed*skin;
            rough+=skin*crushed*12.;
            // Ambient attenuation at the split between neighbouring cushions.
            float side=abs(rest.y+1.14-.89*float(pad%3));
            base*=1.-.30*smoothstep(.395,.443,side);
            height+=(.00042+.0014*load)*wrinkles;
            base*=1.+(.045+.13*load)*wrinkles;
        }
    }else if(material==7){
        rubber(height,polish);
    }else if(material==-11){
        cane(height);
    }else if(material==18){
        hardwood(height,polish,steelWet);
    }else if(material==-9){
        leather(height);
    }else if(material==2||material==-8||material==-20||material==-23){
        vec4 micro=texture(detail,scanUV);
        vec3 dx=dFdx(P),dy=dFdy(P);
        vec2 tx=dFdx(scanUV),ty=dFdy(scanUV);
        vec3 t=dx*ty.y-dy*tx.y,b=dy*tx.x-dx*ty.x;
        float orient=sign(tx.x*ty.y-tx.y*ty.x);
        if(min(dot(t,t),dot(b,b))>1e-20)
            n=normalize(n+orient*.68*(normalize(t)*(micro.x*2.-1.)-normalize(b)*(micro.y*2.-1.)));
        rough=mix(126.,24.,micro.a);
        if(material==-23)cabinetOil(height,polish);
        else if(material==-20)stoolFinish(height);
        else if(material==-8){
            float edge=smoothstep(.034,.041,traySpace().z);
            base*=1.+edge*.18;
            rough+=32.;
        }else if(parquet){
            floorFinish(micro.a,polish);
        }else if(P.z>=.6799 && P.z<.741 && abs(P.y)<.781 && abs(P.x-.91)<.371)walnut(height,flatN);
        if(material==2&&abs(P.z-.740)<.001 && flatN.z>.98){
            if(branch.z>0.)branchWood(branch,scanUV,height);
            residue(0,height);
        }
    }else if(plant){
        plantSurface(leaf,height,polish);
    }else if(material==-25){
        vaseGlaze(height,polish);
    }else if(material==-6||material==-7){
        scannedSurface();
    }else if(tapPart){
        mixer(height,polish);
    }else if(material==-19){
        vec3 local=(P-teaspoonPose[3].xyz)*mat3(teaspoonPose);
        vec2 p=local.xy;
        if(dot(flatN,teaspoonPose[2].xyz)<0.){
            for(int i=0;i<15;i++){
                vec3 diff=local-spoonFilm[i].xyz;
                steelWet+=spoonFilm[i].w*exp(-dot(diff,diff)*47000.);
            }
            steelWet=smoothstep(.07,.82,steelWet+.044*paperNoise(p*541.));
        }
        float grainLine=paperNoise(p*vec2(73.,2300.));
        float fading=1.-smoothstep(.00015,.00085,length(fwidth(p)));
        float smudge=paperNoise(p*140.);
        polish=clamp(.78+.33*smudge+.21*grainLine*fading,0.,1.);
        height=.000006*grainLine*fading+.000019*smudge;
        rough=190.+210.*polish;
        height+=.000105*steelWet;
    }else if(material==14){
        rough=112.;
        base*=.94+.12*fuzz;
        steelWet=uv.x>.5?strainer(height):sinkFilm(height);
    }else if(material==-24){
        float brush=grain3(rest*vec3(63.,63.,4380.));
        float curl=grain3(rest*74.);
        float seam=1.-smoothstep(.001,.0028,abs(scanUV.x-1.));
        float paper=step(.029,uv.x)*step(.015,uv.y);
        float edge=min(uv.x-.029,(uv.y-.015)*6.);
        float fold=exp(-abs(edge)*250.);
        vec3 tin=vec3(.29,.245,.184)*(1.+.36*brush+.21*curl);
        base=mix(tin,base*(1.+.063*curl+.09*fuzz-.19*seam-.28*fold),paper);
        height=mix(.000024*brush,.000043*curl+.000014*fuzz+.00012*seam,paper);
        polish=1.-paper;
        rough=mix(19.,158.,polish);
        if(uv.y<-.99){
            // The crimp gathers radial wrinkles just inside the bead.
            vec2 xy=rest.xy;
            float r=clamp(uv.y+2.,0.,1.);
            float crimp=smoothstep(.56,.975,r);
            float press=grain3(vec3(xy*188.,31.));
            float folds=grain3(vec3(xy*780./max(.4,r),12.));
            float foil=grain3(vec3(xy*404.,6.));
            float dimple=sin(1850.*(r+.0003*press));
            polish=1.;
            height=.00016*press+.000071*foil+crimp*(.00034*folds+.000014*dimple);
            rough=105.+44.*foil;
            if(uv.y< -2.5){
                height=.000026*foil+.000018*press;
                rough=74.+15.*foil;
                base=vec3(.5,.48,.44);
            }
            base=vec3(.38,.37,.35)*(1.+.23*press+.11*foil-.65*crimp);
        }
    }else if(material==21){
        stoneware(height,steelWet);
        // Exposed clay scatters broadly. Fired glaze retains a tight
        // reflection except where the finish has been cut or stained.
        float glaze=smoothstep(13.,162.,rough);
        alpha=mix(.39,.066,glaze);
        f0=mix(vec3(.024),vec3(.042),glaze);
        base*=mix(.89,.79,glaze);
    }else if(material==15){
        float rim=smoothstep(.806,.897,uv.x);
        float flow=uv.y>=2.?0.:clamp(uv.y,0.,1.);
        if(uv.y<0.)base=mix(base,vec3(.042,.075,.088),clamp(-uv.y,0.,1.));
        // The mug interior is traced through the fill below. Keep only
        // weak volumetric scatter in the clear fraction of the surface.
        if(uv.x>=0.&&uv.y>=-1.&&uv.y<0.)base*=mix(1.,.056,-uv.y);
        base*=1.+flow*vec3(.57,1.15,1.15);
        float wave=paperNoise(vec2(P.z*136.+liquidTime*126.,P.y*220.));
        if(uv.y< -1.5)flow=.31;
        height=.00058*wave*flow;
        if(uv.y< -2.5){
            float dist=length(P.xy-vec2(.23,2.54));
            float strike=int(uv.x+.5)==rinsing+1 && rinsing>=0 ? tapState.y : 0.;
            height=strike*exp(-dist*25.)*(.00085*sin(475.*dist-81.*tapState.x)+.00042*sin(810.*dist-121.*tapState.x));
        }
        if(uv.x>=0. && uv.y<=0. && uv.y>=-1. && spoonWake.w>.001){
            float d=length(P-spoonWake.xyz);
            height+=.00062*spoonWake.w*exp(-35.*d)*sin(550.*d-58.*liquidTime);
        }
        if(uv.y<0.&&uv.y>=-1.&&tapState.w<0.){
            float reach=length(P.xy-vec2(.23,2.54));
            float strike=exp(-reach*43.)*tapState.y;
            height+=strike*(.00137*sin(660.*reach-79.*tapState.x)+.00065*sin(1080.*reach-118.*tapState.x));
        }
        if(uv.x>=0. && uv.y<=0. && uv.y>=-1.){
            float gap=boxGap((P-cubePose[3].xyz)*mat3(cubePose));
            height+=.0011*exp(-max(0.,gap)/.00272);
            int mug=length((cupFrame[0]*vec4(P,1.)).xyz)<.072?0:1;
            vec4 pulse=blockWake[mug];
            if(pulse.w>.001){
                vec2 point=(cupFrame[mug]*vec4(P,1.)).xy;
                float distance=length(point-pulse.xy);
                float phase=distance*270.-pulse.z*63.;
                height+=pulse.w*(.0013*sin(phase)+.00045*sin(phase*1.77+1.2));
            }
        }
        base*=1.+rim*vec3(3.6,2.8,1.6);
        rough=160.;
    }else if(material==-4){
        // Diamond cut grip. Filter out patterns smaller than two pixels.
        vec2 pitch=vec2(uv.x*30.,uv.y*18.);
        vec2 line=vec2(pitch.x+pitch.y,pitch.x-pitch.y);
        float visible=1.-smoothstep(.19,.59,max(fwidth(line.x),fwidth(line.y)));
        float grip=1.-smoothstep(.986,1.,abs(uv.x));
        vec2 ridges=smoothstep(vec2(.24),vec2(.49),abs(fract(line)-.5));
        float groove=max(ridges.x,ridges.y);
        float cut=grip*mix(.43,groove,visible);
        // Handling burnishes the high points. Oxide survives inside the
        // diamond cuts and around the collars. Sample in mesh space so
        // the variation follows the upper doors through their swing.
        float tarnish=grain3(rest*83.)+.46*grain3(rest*365.);
        float oxide=smoothstep(-.14,.47,tarnish)*(.38+.62*cut);
        polish=grip*(1.-cut)*(.74-.4*tarnish);
        base*=mix(vec3(1.),vec3(.56,.61,.39),oxide);
        base*=vec3(1.,.96,.88)*(1.05-.34*cut+.09*tarnish);
        height=-.00014*cut+.000013*fuzz;
        rough=111.-52.*grip+32.*polish-25.*oxide;
    }else if(material==-5){
        paintedFront(height,polish);
    }else if(material==-27){
        millwork(height);
    }else if(entryMetal){
        polish=entryPolish();
        rough=39.+115.*polish;
        base*=polish;
    }else if(material==5){
        rough=98.;
        base*=.96+.08*fuzz;
    }else if(material==16){
        if(slab){
            // Recover the six-millimetre bullnose from the baked bevel.
            // Keep the cutout and short returns on their own face normals.
            if(P.y<2.226 && P.z>.934 && abs(flatN.x)<.01)
                n=normalize(vec3(0.,P.y-2.226,P.z-.934));
            quartzite(bedding,slabPixel,height);
            if(P.z>.936 && flatN.z>.98)residue(2,height);
        }else{
            plaster(flatN,height);
        }
    }else if(material==9){
        rough=120.;
        height=.00004*fuzz;
    }else if(material==-2){
        backsplash(height,flatN);
    }else if(material==-21){
        wallFitting(height);
    }else if(material==19){
        // Woven case cloth over two boards. UVs run over the whole jacket.
        vec2 mm=vec2(abs(uv.x-.5)*457.,uv.y*284.);
        float joint=exp(-pow(abs(mm.x-26.)*.82,2.));
        float dist=min(226.-mm.x,min(mm.y,284.-mm.y)-1.7);
        float fibre=paperNoise(mm*vec2(2.2,4.7));
        float thread=paperNoise(mm*vec2(5.3,1.4));
        float px=length(fwidth(mm));
        float nap=(fibre+thread)*(1.-smoothstep(.08,.65,px));
        float scuff=(1.-smoothstep(.18,1.62,dist))*(.22+.24*paperNoise(mm*.48)+.23*fibre);
        float stamp=smoothstep(.49,.85,c.g)*smoothstep(.49,.84,c.r);
        base=mix(base,vec3(.44,.295,.134),clamp(scuff,0.,1.));
        base*=(.97+.18*nap+.065*paperNoise(mm*.13))*(1.-.28*joint);
        height=.000035*nap-.00046*joint-.000067*stamp;
        rough=17.+59.*stamp;
    }else if(material==20){
        float line=uv.y+.00013*sin(uv.x*47.)+.000046*paperNoise(uv*210.);
        float fine=paperNoise(vec2(17.,line*6800.))*(1.-smoothstep(.00008,.00047,fwidth(line)));
        float sections=paperNoise(vec2(9.,line*403.));
        float age=paperNoise(uv*vec2(29.,145.));
        base*=vec3(.86,.807,.72)*(.965+.155*sections+.26*fine+.087*age);
        height=.000048*fine+.000061*sections;
        rough=8.;
    }else if(material==10){
        base*=.97+.06*fuzz;
        height=.00011*fuzz;
        rough=36.;
    }
    if(material==-29)doorPaint(height);
    if(material==-28)vestibule(height);
    if(material==-1){
        base=mix(vec3(.22,.076,.018),vec3(.85,.61,.29),uv.x)*(.93+.28*fuzz);
        base*=mix(vec3(1.),vec3(.46,.32,.19),uv.y);
        rough=mix(9.,24.,uv.y);
    }
    if(material==-26){
        if(dot(N,v)<0.)base=mix(vec3(.83,.812,.739),base,.08);
        float fold=exp(-abs(1.-uv.y-.277+.005*uv.x)*170.);
        base*=.97+.04*fuzz-.12*fold;
        vec3 fibre=texture(cover,uv).rgb;
        float dye=fibre.g*(.91+.18*fuzz);
        float rim=smoothstep(.035,.14,dye)*(1.-smoothstep(.14,.32,dye));
        float stain=.38*sqrt(max(0.,dye))+.18*rim;
        base*=exp(-vec3(.44,1.12,1.97)*stain);
        polish=smoothstep(.015,.83,fibre.r);
        base*=1.-.29*sqrt(max(0.,fibre.r));
        height=.000026*fuzz+.000043*fibre.b;
        rough=mix(8.,64.,polish);
    }
    if(material==-22){
        if(uv.x<0.){
            base=vec3(.38,.052,.022);
            rough=136.;
        }else{
            rough=6.;
            height=.000037*fuzz;
        }
    }
    if(material>=22)appliances(height);
    float wet=steelWet;
    if(material==19 && jacket>=0){
        mat4 pose=bookPose[jacket];
        vec3 q=transpose(mat3(pose))*(P-pose[3].xyz);
        vec3 size=bookHalf[jacket];
        if(abs(q.z)>size.z-.0011){
            float side=q.z>0.?1.:-1.;
            vec2 st=.5+.5*q.xy*vec2(1.,side)/size.xy;
            st.y=.25*(clamp(st.y,.004,.996)+2.*float(jacket)+(side<0.?1.:0.));
            vec3 film=texture(cover,st).rgb;
            float depth=film.r+film.g;
            float tea=film.r/max(.001,depth);
            float rim=smoothstep(.04,.38,film.b)*(1.-smoothstep(.42,.9,film.b));
            wet=smoothstep(.021,.155,depth);
            base*=exp(-vec3(.26,.63,1.)*(.13*film.b+.43*rim+tea*min(depth*.66,1.)));
            base*=1.-.27*wet;
            height=mix(height,.00084*(1.-exp(-2.3*depth)),wet);
            rough=mix(rough,173.,wet);
        }
    }
    if(material==2||material==16||material==25){
        if(flatN.z>.96){
            wet=rinsedFoot(height);
            wet=max(wet,spilledTea(height));
        }else wet=edgeFilm(height);
    }
    float edgePolish=0.,mottling=0.;
    bool fastener=finishID!=0&&uv.x< -100.;
    if(finishID!=0&&!fastener){
        edgePolish=easedEdges();
        height+=surfaceRelief(mottling);
    }
    vec3 a=cross(dFdy(P),n),b=cross(n,dFdx(P));
    float det=dot(dFdx(P),a);
    vec3 slope=(a*dFdx(height)+b*dFdy(height))*sign(det)/max(abs(det),1e-9);
    n=normalize(n-slope/max(1.,length(slope)*4.));
    if(finishID!=0){
        // Painted shell, anodized metal, elastomer, optical glass,
        // printed polymer, motor enclosure and satin cast housing.
        float width=finishID==2?.28:finishID==3?.71:(finishID==4||finishID==8)?.105:
                    finishID==5?.53:finishID==6?.39:finishID==7?.33:.38;
        float micro=grain(floor(rest*2600.));
        float variation=grain(floor(rest*510.));
        width+=.03*(variation-.5)+.026*(micro-.5)+.075*mottling;
        width=max(.095,width-edgePolish*.085);
        vec3 dx=dFdx(n),dy=dFdy(n);
        alpha=sqrt(pow(width,4.)+min(.026,.14*(dot(dx,dx)+dot(dy,dy))));
        f0=finishID==2?vec3(.65,.69,.74):finishID==7?vec3(.17,.18,.19):
           (finishID==4||finishID==8)?vec3(.052,.058,.065):vec3(.039);
        base=max(base,vec3(.0065))*(.982+.036*micro);
        if((finishID==4||finishID==8))base=vec3(.003,.005,.008);
        if(finishID==2)base*=.055;
        base*=1.+(finishID==3?.12:.035)*mottling;
        if(finishID==3)base+=vec3(.004,.008,.005)*edgePolish;
        if(fastener){
            bool washer=uv.x< -101.5;
            f0=washer?vec3(.46,.44,.4):vec3(.16,.17,.18);
            alpha=(washer?.19:.105)+.04*micro;
            base=vec3(.009,.01,.011);
        }
    }
    vec3 ambient=mix(vec3(.064,.041,.035),vec3(.141,.109,.094),n.z*.5+.5);
    float edge=pow(1.-clamp(dot(n,v),0.,1.),3.);
    vec3 light=base*ambient;
    float key=shadow(n,light0,map0);
    float window=daylight?1.:shadow(n,light1,map1);
    float dining=shadow(n,light2,map2);
    light+=roomFixtures(key,dining,shade?0.:mix(.11,1.,lampVisibility()));
    if(!daylight)light+=nightWindow(window);
    if(fabric&&!upholstered())light+=edge*.015+fuzz*.002;
    if(finishID!=0)light+=base*.068;

    if(material==5&&!tapPart&&!entryMetal)light+=base*(.1+edge*.65);
    // Diffuse spill from the three recessed fixtures and reflected floor light.
    float top=smoothstep(1.10,2.8,P.z)*smoothstep(.9,2.85,P.y);
    float bulbs=.48+.52*pow(.5+.5*cos((P.x-.32)*4.),2.);
    light+=base*vec3(.71,.47,.36)*top*bulbs;
    light+=base*vec3(.3,.145,.073)*smoothstep(2.1,2.85,P.y)*smoothstep(.5,1.,P.z);
    // Recessed strip along the underside of the upper cabinets.
    light+=base*(stripLight()+landingSpill());
    vec3 directSun=vec3(0.);
    vec3 staticLight=vec3(0.);
    if(daylight){
        light*=.39;
        if(beamWeight>0.)directSun=sunLight(flatN);
        if(leaf){
            // Transmit through the visible side of the blade. Shadowing
            // uses the opposite hemisphere and the actual window opening.
            vec3 s=normalize(vec3(-1.,-.14,.335));
            vec3 through=base*vec3(.38,.52,.22);
            if(dot(flatN,s)<0.)
                directSun+=through*max(0.,-dot(n,s))*sunlightCoverage(-flatN,s)*vec3(2.95,2.02,1.12);
            light+=through*skyFrom(-n);
        }
        if(linen && beamWeight>0.){
            vec3 s=normalize(vec3(-1.,-.14,.335));
            if(dot(flatN,s)<0.)
                directSun+=base*vec3(2.95,2.02,1.12)*(.155*linenPass)*max(0.,-dot(n,s))*sunlightCoverage(-flatN,s);
        }
        directSun*=beamWeight;
        light+=directSun;
        if(linen)light+=base*linenLight(n)*linenPass;
        else light+=upholstered()?skyIntegral(n,true):base*skyIrradiance();
        if(material==1||linen)light+=base*vec3(.082,.089,.11);
        if(indirect)staticLight=base*indirectLight()*vec3(2.02,2.24,2.55);
        if(linen)staticLight*=.32; // Avoid double counting the panel's own transmission.
        light+=staticLight;
    }
    if(!capture&&(material==8||parquet)){
        float factor=rugShade()*groundVisibility();
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(!capture&&((material==16&&abs(P.z-.94)<.004)||(material==2&&abs(P.z-.74)<.005)||material==19||material==20)){
        float factor=bookShade(flatN)*paperShadeAt(P);
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(!capture&&(material==16||material==2)&&P.z>.67&&P.z<.952){
        float factor=linenShade(flatN);
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    float wareVisibility=1.;
    if(!capture&&(material==21||material==19||((material==2||material==16||material==14||material==25)&&n.z>.35&&P.z>.69&&P.z<1.04))){
        wareVisibility=potteryShade();
        float factor=teaspoonShade();
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(!capture&&mountSpan>0.&&material==2&&abs(P.z-.74)<.001&&flatN.z>.98){
        vec2 local=((P-mountPose[3].xyz)*mat3(mountPose)).xy/mountSpan;
        float fade=1.-smoothstep(.40,.5,max(abs(local.x),abs(local.y)));
        wareVisibility*=1.-.84*fade*texture(groundMap,local+.5).r;
    }
    if(!capture&&(material==2||material==16||material==25)&&flatN.z>.65){
        if(crustGroup>0)wareVisibility*=crustShade(length(fwidth(P.xy)));
        float factor=pantryShade();
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(!capture&&(material==-7||material==-6||material==2||material==16||material==21)){
        vec3 face=material==16||material==2?flatN:normalize(N);
        if(material!=-6)wareVisibility*=peelContact(face);
        float factor=fruitShade(face);
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(!capture&&(material==-9||material==-8||material==2||material==16)){
        float factor=trayOcclusion();
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(!capture && (material==2||material==16||material==25) && flatN.z>.85)
        wareVisibility*=cupboardContact()*vaseShadow();
    if(parquet&&!capture){
        float factor=stoolShade();
        light=directSun+(light-directSun)*factor;
        staticLight*=factor;
    }
    if(material>=22&&material!=25)light+=base*coldLight();
    if(material==26)light+=vec3(2.5,3.3,4.)*refrigeratorOpen;
    if(finishID!=0){
        // Occlusion is baked inside each rigid link. Other links can move.
        float ao=clamp(visibility,0.,1.);
        if(mountSpan>0. && length(P.xy-mountPose[3].xy)<.09)
            ao*=.32+.68*smoothstep(.74,.749,P.z);
        light*=.28+.72*ao;
        if(!capture){
            if(finishID==8)light+=cameraGlass();
            vec3 reflected=reflect(-v,n);
            vec3 env=roomReflection(reflected,mix(.75,6.,sqrt(alpha)));
            vec3 F=schlick(dot(n,v));
            light+=env*F*(.23+.77*ao)/(1.+alpha);
        }
    }else if(!capture){
        if(material==-22 && uv.x<0.){
            vec3 ray=reflect(-v,n);
            float enamel=.053+.53*pow(1.-clamp(dot(n,v),0.,1.),5.);
            light=mix(light,roomReflection(ray,1.8)+stripReflection(ray,.018),enamel);
        }
        if(material==22){
            vec3 ray=reflect(-v,n);
            vec3 side=vec3(0.,0.,.17);
            if(uv.y<2.08 && P.z>.655)side=.17*cross(n,vec3(0.,0.,1.));
            vec3 env=roomReflection(ray,4.25)*.5+.25*(roomReflection(ray+side,4.25)+roomReflection(ray-side,4.25));
            vec3 film=roomReflection(ray,5.8)*vec3(.86,.81,.74);
            light=.57*light+mix(env,film,fingerOil)*vec3(.44,.47,.5)*(.72+.55*edge);
        }
        if(material==25){
            float F=.077+.72*pow(1.-clamp(dot(n,v),0.,1.),5.);
            vec3 r=reflect(-v,n);
            vec3 image=roomReflection(r,1.6)+stripReflection(r,.014);
            if(hobMirror && flatN.z>.99){
                vec2 st=(P.xy-vec2(1.74,2.28))/vec2(.98,.52);
                // The top of a wet print redirects the reflected tile image.
                vec2 offset=n.xy*vec2(.29,.55)*smoothstep(0.,.45,wet);
                vec4 reflected=textureLod(detail,st+offset,.55+3.7*grease);
                F=mix(F,.028+.89*pow(1.-clamp(dot(n,v),0.,1.),5.),wet);
                image=mix(image,reflected.rgb,smoothstep(.0,.96,reflected.a));
            }
            light=mix(light,image,F*(1.-.54*grease));
        }
        if(soaked>0.){
            vec3 ray=reflect(-v,n);
            vec3 env=roomReflection(ray,4.1);
            if(P.y>1.96)env+=stripReflection(ray,.14);
            light=mix(light,env,soaked*(.026+.27*edge));
        }
        bool metal=(material==-24&&polish>.5)||material==-19||tapBrass||ring||material==14||(material==5&&!tapPart)||material==-4;
        bool stone=material==16&&P.z>.875&&P.z<.95&&P.y>2.2;
        if(plant){
            vec3 rim=roomReflection(reflect(-v,n),mix(5.65,2.75,polish));
            float f=mix(.015,.043,polish)+edge*(.05+.31*polish);
            light=mix(light,rim,f);
        }else if(tabletop||worktop){
            light=finishReflection(light,wet,worktop);
        }else if(parquet&&floorMirror){
            light=floorLight(light,polish);
        }else if((material==19&&wet>0.)||metal||stone||material==-25||material==-23||material==-20||material==7||material==-11||material==-8||material==-9||material==-7||material==-6||material==29||material==21||material==18||material==9||material==10||material==-5||material==15||material==2){
            float lod=material==7?mix(5.8,3.55,polish):material==18?mix(5.7,3.3,polish):material==15?1.5:material==14?3.25:material==-4?mix(3.35,2.15,smoothstep(.97,1.,abs(uv.x))):material==5?2.8:material==-7?3.1:material==29?2.38:material==21?mix(1.55,5.4,smoothstep(.055,.39,alpha)):material==9?2.9:material==2?5.4:4.7;
            if(entryMetal)lod=mix(5.2,1.95,polish);
            if(material==19)lod=.8;
            if(material==-25)lod=mix(5.35,2.1,polish);
            if(material==14)lod=uv.x>.5?2.68:3.52;
            if(tapBrass)lod=mix(4.38,2.83,polish);
            if(material==-19)lod=mix(3.7,1.58,polish);
            if(material==-4)lod+=.71-1.35*polish;
            if(material==-5||material==-23)lod=mix(4.9,2.35,polish);
            vec3 env=roomReflection(reflect(-v,n),mix(lod,1.35,wet));
            float grazing=pow(1.-clamp(dot(n,v),0.,1.),5.);
            if(P.y>1.96)env+=stripReflection(reflect(-v,n),mix(material==21?.028:metal?.063:stone?.16:.08,.019,wet));
            if(material==15 && uv.x>=0. && uv.y<=0. && uv.y>=-1.)
                env=steepedTea(env,reflect(-v,n));
            if(metal){
                vec3 tint=material==14?vec3(.72,.78,.84):vec3(.96,.59,.22);
                if(tapBrass){
                    tint=vec3(.95,.783,.505)*(.89+.17*polish)*mixerFinish;
                    env=mixerReflection(env,lod);
                }
                if(entryMetal)tint=mix(vec3(.017,.011,.006),vec3(.95,.64,.3),polish);
                if(material==-24)tint=uv.y< -2.5?vec3(.84,.81,.76):uv.y<-.99?vec3(.68,.68,.66)*(1.-.55*smoothstep(.64,.99,uv.y+2.)):vec3(.73,.65,.51);
                if(material==-19)tint=vec3(.66,.69,.72)*(.83+.21*polish)*(1.-vec3(.06,.19,.32)*steelWet);
                if(material==-4)tint=vec3(.86,.55,.24)*clamp(base.r*1.98,.55,1.);
                if(material==14&&P.z<.95&&abs(P.y-2.54)<.25&&abs(P.x-.23)<.37){
                    tint*=basinTint;
                    if(uv.x>.5)env*=drainVisibility;
                    tint*=.84+.22*paperNoise(P.xy*16.)+.37*steelWet;
                    tint*=.96+.09*paperNoise(vec2(P.x*37.+P.y*17.,(P.y+P.z)*284.));
                }
                light=light*.24+env*mix(tint,vec3(1.),grazing)*.88;
            }else{
                float f0=material==15?.025:material==2?.022:material==21?mix(.044,.017,smoothstep(.06,.39,alpha)):.041;
                float F=mix(mix(f0,.47,grazing),mix(.071,.94,grazing),wet);
                light=mix(light,env,F);
            }
        }
    }
    if(material==15&&uv.y<0.&&(uv.x<0.||uv.y< -1.)){
        vec3 water=tapLight(max(0.,-uv.x),light);
        light=mix(light,water,pow(clamp(-uv.y,0.,1.),2.));
    }else if(material==15&&uv.x<0.&&textureSize(albedo,0).x>1){
        // Millimetres of tea along a chord. Thin regions transmit the
        // underlying scene while retaining the curved surface reflections.
        float cosine=clamp(dot(v,n),0.,1.);
        float radius=-uv.x;
        vec3 bend=refract(-v,n,1./1.333);
        bool onSteel=uv.y>=2.;
        // The spoon returns light through the layer a second time.
        float path=onSteel?2.*radius/max(.65,-dot(n,bend)):2.*radius*max(.17,cosine);
        float strength=onSteel?mix(1.,.06,clamp(uv.y-2.,0.,1.)):1.;
        // Full mug overflow stores the mixed rinse fraction above 1.
        if(!onSteel && uv.y>1.)strength=1.-(uv.y-1.)/.99;
        vec3 through=exp(-path*strength*vec3(.094,.26,.52));
        vec2 dims=vec2(textureSize(albedo,0));
        vec2 shift=(vp*vec4(bend+v,0.)).xy;
        vec2 behind=gl_FragCoord.xy/dims+shift*min(.045,(onSteel?.001:.005)*radius);
        vec3 background=textureLod(albedo,behind,0.).rgb;
        float fresnel=.021+.979*pow(1.-cosine,5.);
        light=light*(1.-.66*through)+background*through*(1.-fresnel)
             +.53*fresnel*roomReflection(reflect(-v,n),1.25);
    }
    if(material==15 && uv.x>=0. && uv.y<=0. && uv.y>=-1.)
        light=teaBubbles(light);
    if(!capture && finishID==0 && (material==18||pillow||sheet||material==2||
        material==16||material==21||material==19||material==-19||material==-9||
        material==-8||material==-6||material==-7||material==-26||material==-24||
        material==14||material==25||pad>=0)){
        wareVisibility*=handShade(flatN);
    }
    if(material==-2){
        if(uv.y>0.&&!capture)light=glazed(light);
        if(uv.y>0.||uv.y==-1.)light*=plateShadow();
        if(uv.y< -4.5 && taskLights)light+=vec3(6.2,4.72,3.25)*(daylight?.39:1.);
    }
    if(material==-21&&!capture){
        if(abs(uv.x-6.)<.5)light+=taskLights?vec3(.08,.094,.055):vec3(2.9,.72,.064);
        else if(abs(uv.x-1.)>.5){
            vec3 ray=reflect(-v,n);
            light+=(.027+.29*edge)*(roomReflection(ray,3.6)+stripReflection(ray,.063));
        }
    }
    // Store the strength of the glossy lobe for the reflection pass.
    if(material==7||material==-11){
        float factor=basketShade();
        light*=factor;
        staticLight*=factor;
    }
    if(material==7&&P.x<-2.2&&P.z<.76)
        light*=contactShade(false,true);
    if(pad>=0){
        if(pad<3 && P.z>.44)light*=contactShade(false,false);
        if(pad>=3 && P.x>-3.04)light*=contactShade(true,false);
        light*=1.-.57*exp(-max(length(P-ball)-.12,0.)*24.);
    }
    if(material==13||material==11){
        if(P.z<.67)light*=contactShade(false,true);
        if(P.x< -2.71)light*=contactShade(true,true);
        light*=1.-.68*exp(-max(length(P-ball)-.12,0.)*44.);
    }
    float gloss=material==14?.44:material==15?.22:(material==9||material==21)?.105:material==10?.022:material==2?.034:material==5?.49:(finishID==4||finishID==8)?.23:finishID==7?.085:finishID!=0?.025:0.;
    if(material==-29)gloss=.024;
    if(material==-27)gloss=.032;
    if(entryMetal)gloss=.33*polish;
    if(material==-2&&uv.y>0.)gloss=tileMirror?0.:.128;
    if(material==14)gloss*=drainVisibility;
    if(tapPart)gloss=tapBrass?.16+.16*polish:0.;
    if(material==-22 && uv.x<0.)gloss=.106;
    if(material==-19)gloss=.63;
    if(material==25)gloss=.34;
    if(material==29)gloss=.076;
    if(material==-7)gloss=.052;
    if(material==7)gloss=.018+.036*polish;
    if(material==-11)gloss=.029;
    if(material==18)gloss=.012+.047*polish;
    if(material==-26)gloss=.065*polish;
    if(material==-25)gloss=.015+.075*polish;
    if(material==-24)gloss=.009+.32*polish;
    if(material==-23)gloss=.023+.043*polish;
    if(material==-8||material==-20)gloss=.049;
    if(material==-9)gloss=.019;
    if(material==22)gloss=.09*(1.-.78*fingerOil);
    gloss=mix(gloss,.34,wet)+.045*soaked;
    if((material==25&&hobMirror)||(parquet&&floorMirror)||tabletop||worktop)gloss=0.;
    // Also attenuate probe reflections, screen reflections and live bounce.
    // A double layer cannot occlude more than the entire hemisphere.
    // Leave the directional shadow map and direct beam unchanged.
    if(material==21 && uv.x<2.)wareVisibility*=1.-.83*clamp(localBlock,0.,1.);
    if(sheet||material==13)
        wareVisibility*=.23+.77*exp(-1.6*max(localBlock,0.));
    light=directSun+(light-directSun)*wareVisibility;
    staticLight*=wareVisibility;
    gloss*=wareVisibility;
    if(emitter)light=shade?paperShade()+light*.17:vec3(3.4,2.1,1.15);
    if(material==-28 && P.x>3.54){
        vec3 delta=vec3(4.13,.89,2.368)-P;
        float lamp=max(0.,dot(n,normalize(delta)))/(.42+dot(delta,delta));
        float edge=min(4.79-P.x,min(P.y-.1,1.68-P.y));
        float corner=1.-.21*exp(-max(0.,edge)*12.);
        light=base*corner*(vec3(.32,.222,.137)+vec3(1.55,1.01,.57)*lamp)+light*.09;
        if(uv.x>5.5)light=vec3(6.1,4.66,2.74);
        staticLight*=.09;
        directSun*=.09;
    }
    // Restrict negative transfer to the baked component. Reserve headroom
    // for HDR values and use square-root encoding to retain dim shadows.
    baked=vec4(sqrt(max(staticLight,vec3(0.))*.5),1.);
    lit=vec4(light,mirrorDepth==vec4(0.)?gloss:dot(mirrorDepth,vec4(P,1.)));
    geom=vec4(n,length(P-eye));
    // Keep direct sun out of the local visibility term. Its own shadow
    // pass already accounts for occlusion along that specific light ray.
    vec3 luma=vec3(.213,.715,.072);
    float sunFraction=dot(directSun,luma)/max(.001,dot(light,luma));
    // Store the sun fraction on opposite halves for live and baked geometry.
    float share=(moving?.496:.504)+(moving?-.496:.496)*clamp(sunFraction,0.,1.);
    diffuse=emitter?vec4(0.,0.,0.,1.):vec4(base*wareVisibility,share);
}
